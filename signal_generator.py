"""Test signal generator: logarithmic (exponential) sine sweep.

Step 1 of the room-acoustics / impulse-response mapper.

The sweep follows Farina's formulation:

    x(t) = sin( 2*pi * f1 * T / ln(f2/f1) * (exp(t/T * ln(f2/f1)) - 1) )

with instantaneous frequency f(t) = f1 * (f2/f1)^(t/T), so frequency rises
exponentially (equal time per octave).  A raised-cosine fade at both ends
keeps the speaker from clicking.

Usage:
    python signal_generator.py                       # 10 s, 20 Hz-20 kHz -> sweep.wav
    python signal_generator.py -d 8 -o my_sweep.wav --plot
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from scipy.io import wavfile


@dataclass(frozen=True)
class SweepSpec:
    """Parameters that fully describe a sweep (needed later for the inverse filter)."""

    f_start: float = 20.0
    f_end: float = 20_000.0
    duration: float = 10.0       # seconds, of the sweep itself (excluding padding)
    sample_rate: int = 48_000
    fade_in: float = 0.05        # seconds
    fade_out: float = 0.05       # seconds
    amplitude: float = 0.5       # linear peak, 0..1 (0.5 = -6 dBFS headroom)
    pre_silence: float = 0.0     # seconds of silence before the sweep
    post_silence: float = 0.0    # seconds of silence after (lets the room tail ring out)

    def validate(self) -> None:
        nyq = self.sample_rate / 2
        if not 0 < self.f_start < self.f_end:
            raise ValueError("Need 0 < f_start < f_end")
        if self.f_end >= nyq:
            raise ValueError(f"f_end ({self.f_end} Hz) must be below Nyquist ({nyq} Hz)")
        if self.duration <= 0:
            raise ValueError("duration must be positive")
        if not 0 < self.amplitude <= 1:
            raise ValueError("amplitude must be in (0, 1]")
        if min(self.fade_in, self.fade_out, self.pre_silence, self.post_silence) < 0:
            raise ValueError("fades and silences must be >= 0")
        if self.fade_in + self.fade_out > self.duration:
            raise ValueError("fades are longer than the sweep")


def _fade_window(n: int, n_in: int, n_out: int) -> np.ndarray:
    """Unity window with half-Hann (raised-cosine) ramps at both ends."""
    w = np.ones(n)
    if n_in > 0:
        w[:n_in] = 0.5 * (1 - np.cos(np.pi * np.arange(n_in) / n_in))
    if n_out > 0:
        w[n - n_out:] = 0.5 * (1 + np.cos(np.pi * np.arange(n_out) / n_out))
    return w


def generate_sweep(spec: SweepSpec = SweepSpec()) -> np.ndarray:
    """Return the playback signal as a float64 mono array in [-amplitude, amplitude]."""
    spec.validate()
    fs = spec.sample_rate
    n = int(round(spec.duration * fs))
    t = np.arange(n) / fs

    k = np.log(spec.f_end / spec.f_start)
    phase = 2 * np.pi * spec.f_start * spec.duration / k * np.expm1(t / spec.duration * k)
    sweep = np.sin(phase)

    sweep *= _fade_window(n, int(round(spec.fade_in * fs)), int(round(spec.fade_out * fs)))
    sweep *= spec.amplitude

    pre = np.zeros(int(round(spec.pre_silence * fs)))
    post = np.zeros(int(round(spec.post_silence * fs)))
    return np.concatenate([pre, sweep, post])


def save_wav(path: str, signal: np.ndarray, sample_rate: int) -> None:
    """Write a 32-bit float mono WAV (no quantisation noise, no clipping surprises)."""
    wavfile.write(path, sample_rate, signal.astype(np.float32))


def _plot(signal: np.ndarray, spec: SweepSpec) -> None:
    import matplotlib.pyplot as plt  # optional dependency, only for --plot

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))
    t = np.arange(len(signal)) / spec.sample_rate
    ax1.plot(t, signal, lw=0.4)
    ax1.set(xlabel="Time [s]", ylabel="Amplitude", title="Exponential sine sweep")
    ax2.specgram(signal, NFFT=4096, Fs=spec.sample_rate, noverlap=3072, cmap="magma")
    ax2.set(xlabel="Time [s]", ylabel="Frequency [Hz]", yscale="symlog", ylim=(10, spec.sample_rate / 2))
    fig.tight_layout()
    plt.show()


def main() -> None:
    p = argparse.ArgumentParser(description="Generate a logarithmic sine sweep test signal.")
    p.add_argument("-o", "--output", default="sweep.wav")
    p.add_argument("--f-start", type=float, default=20.0)
    p.add_argument("--f-end", type=float, default=20_000.0)
    p.add_argument("-d", "--duration", type=float, default=10.0, help="sweep length in seconds")
    p.add_argument("-r", "--sample-rate", type=int, default=48_000)
    p.add_argument("--fade", type=float, default=0.05, help="fade in/out length in seconds")
    p.add_argument("--amplitude", type=float, default=0.5)
    p.add_argument("--pre-silence", type=float, default=0.0)
    p.add_argument("--post-silence", type=float, default=0.0)
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()

    spec = SweepSpec(a.f_start, a.f_end, a.duration, a.sample_rate, a.fade, a.fade,
                     a.amplitude, a.pre_silence, a.post_silence)
    sig = generate_sweep(spec)
    save_wav(a.output, sig, spec.sample_rate)
    print(f"Wrote {a.output}: {len(sig) / spec.sample_rate:.2f} s, {spec.sample_rate} Hz, "
          f"{spec.f_start:g}-{spec.f_end:g} Hz, peak {np.abs(sig).max():.3f}")
    if a.plot:
        _plot(sig, spec)


if __name__ == "__main__":
    main()
