"""Turn a recorded sweep into the room's impulse response.

Step 3 of the room-acoustics / impulse-response mapper.

Usage:
    python analyze.py                               # newest folder in recordings/
    python analyze.py recordings/20261214_180000    # a specific one

Saves h.wav and plots.png into the same folder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

SPEED_OF_SOUND = 343.0  # m/s at 20 C


def newest_recording() -> Path:
    folders = sorted((Path(__file__).parent / "recordings").glob("*/recorded.wav"))
    if not folders:
        raise SystemExit("No recordings found. Run record.py first.")
    return folders[-1].parent  # names are dates, so the last one is the newest


def band_window(freqs: np.ndarray, f_start: float, f_end: float) -> np.ndarray:
    """1 inside the range the sweep played, 0 outside, with smooth edges."""
    low, high = f_start * 1.25, f_end * 0.9
    w = np.zeros_like(freqs)
    w[(freqs >= low) & (freqs <= high)] = 1
    rise = (freqs >= f_start) & (freqs < low)
    fall = (freqs > high) & (freqs <= f_end)
    w[rise] = 0.5 * (1 - np.cos(np.pi * (freqs[rise] - f_start) / (low - f_start)))
    w[fall] = 0.5 * (1 + np.cos(np.pi * (freqs[fall] - high) / (f_end - high)))
    return w


def deconvolve(played: np.ndarray, recorded: np.ndarray, fs: int,
               f_start: float, f_end: float) -> np.ndarray:
    """H = Y / X, then back to time."""
    # long enough that the end of h cannot wrap around onto the start
    n = 2 ** int(np.ceil(np.log2(len(played) + len(recorded))))
    X = np.fft.rfft(played, n)
    Y = np.fft.rfft(recorded, n)
    power = np.abs(X) ** 2
    # Same as Y / X, but the tiny extra term stops division by (almost) zero
    H = Y * np.conj(X) / (power + 1e-6 * power.max())
    H *= band_window(np.fft.rfftfreq(n, 1 / fs), f_start, f_end)
    return np.fft.irfft(H, n)


def find_arrivals(h: np.ndarray, fs: int, peak: int, count: int = 5):
    """Strongest spikes in the 30 ms after the direct sound: [(ms, strength), ...]."""
    size = np.abs(h[peak:peak + int(0.030 * fs)]) / abs(h[peak])
    gap = int(0.001 * fs)  # treat anything closer than 1 ms as the same spike
    size[:gap] = 0         # skip the direct sound itself
    found = []
    for _ in range(count):
        i = int(np.argmax(size))
        if size[i] < 0.1:  # weaker than -20 dB
            break
        found.append((1000 * i / fs, float(size[i])))
        size[max(i - gap, 0):i + gap] = 0
    return sorted(found)


def reverb_time(h: np.ndarray, fs: int, peak: int):
    """Schroeder curve and T20. Returns (curve in dB, RT60 or None)."""
    # background noise: a quiet stretch before the direct sound
    noise = np.mean(h[peak - int(0.5 * fs):peak - int(0.1 * fs)] ** 2)

    tail = h[peak:peak + int(1.5 * fs)] ** 2
    block = int(0.010 * fs)
    end = len(tail)
    for start in range(0, len(tail) - block, block):
        if tail[start:start + block].mean() < 2 * noise:
            end = start  # h has sunk into the noise: stop summing here
            break
    tail = tail[:max(end, block)]

    energy = np.cumsum(tail[::-1])[::-1]  # energy still to come
    curve = 10 * np.log10(energy / energy[0])

    # the noise must be well below the range we fit
    level = 10 * np.log10(tail[:block].max() / max(noise, 1e-20))
    fit = (curve <= -5) & (curve >= -25)
    if level < 35 or curve.min() > -25 or fit.sum() < 10:
        return curve, None
    t = np.arange(len(curve)) / fs
    slope = np.polyfit(t[fit], curve[fit], 1)[0]  # dB per second
    return curve, -60 / slope


def response(h: np.ndarray, fs: int, peak: int, f_start: float, f_end: float):
    """How strong each pitch is, smoothed, with the typical level at 0 dB."""
    piece = h[peak - int(0.005 * fs):peak + int(0.5 * fs)]
    power = np.abs(np.fft.rfft(piece, 2 ** 17)) ** 2
    freqs = np.fft.rfftfreq(2 ** 17, 1 / fs)
    centres = np.geomspace(f_start * 1.25, f_end * 0.9, 300)
    half = 2 ** (1 / 24)  # average over 1/12 of an octave
    db = np.array([10 * np.log10(power[(freqs >= c / half) & (freqs <= c * half)].mean())
                   for c in centres])
    return centres, db - np.median(db)


def main() -> None:
    p = argparse.ArgumentParser(description="Get the impulse response from a recording.")
    p.add_argument("folder", nargs="?", type=Path)
    folder = p.parse_args().folder or newest_recording()

    settings = json.loads((folder / "settings.json").read_text())
    fs, played = wavfile.read(folder / "played.wav")
    _, recorded = wavfile.read(folder / "recorded.wav")
    f_start, f_end = settings["f_start"], settings["f_end"]

    h = deconvolve(played.astype(float), recorded.astype(float), fs, f_start, f_end)
    # rotate so there is always room to look before the direct sound
    h = np.roll(h, fs)
    peak = int(np.argmax(np.abs(h)))  # the direct sound is the tallest spike

    arrivals = find_arrivals(h, fs, peak)
    curve, rt60 = reverb_time(h, fs, peak)
    freqs, db = response(h, fs, peak, f_start, f_end)

    print(f"Analyzed {folder}")
    print("Strongest arrivals after the direct sound:")
    for ms, strength in arrivals:
        metres = SPEED_OF_SOUND * ms / 1000
        print(f"  {ms:5.1f} ms later  {20 * np.log10(strength):6.1f} dB  "
              f"({metres:.2f} m longer path)")
    if not arrivals:
        print("  none above -20 dB")
    if rt60 is None:
        print("Reverb time: not reliable (echoes too close to the noise). Try a louder sweep.")
    else:
        print(f"Reverb time (RT60): {rt60:.2f} s")

    shown = h[peak - int(0.005 * fs):peak + int(1.0 * fs)] / abs(h[peak])
    wavfile.write(folder / "h.wav", fs, shown.astype(np.float32))

    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(10, 10))
    ms = (np.arange(len(shown)) / fs - 0.005) * 1000
    a1.plot(ms, shown, lw=0.7)
    a1.set(xlim=(-2, 30), title="h: direct sound and early echoes",
           xlabel="ms after the direct sound", ylabel="height (direct = 1)")
    a2.plot(np.arange(len(curve)) / fs, curve)
    a2.set(title="Schroeder curve: energy still left", xlabel="seconds", ylabel="dB")
    a3.semilogx(freqs, db)
    a3.set(title="Which pitches are strong or weak (speaker + room + mic)",
           xlabel="Hz", ylabel="dB")
    for ax in (a1, a2, a3):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / "plots.png", dpi=110)
    print(f"Saved h.wav and plots.png in {folder}")
    plt.show()


if __name__ == "__main__":
    main()
