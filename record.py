"""Play the sweep through a speaker and record it with a microphone.

Step 2 of the room-acoustics / impulse-response mapper.

Usage:
    python record.py --list          # show audio devices
    python record.py                 # measure with the system default devices
    python record.py --device 4,5    # pick input,output by number from --list

Writes three files into recordings/<date_time>/:
    played.wav     exactly what was sent to the speaker
    recorded.wav   what the microphone heard (same length)
    settings.json  the sweep settings, needed by the next step
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd

from signal_generator import SweepSpec, generate_sweep, save_wav


def to_db(value: float) -> float:
    """Height (0..1) to dBFS. The tiny floor avoids log10(0)."""
    return 20 * np.log10(max(value, 1e-9))


def parse_device(text: str | None):
    """'4,5' -> (4, 5) meaning (input, output). None means system default."""
    if text is None:
        return None
    parts = [int(x) for x in text.split(",")]
    return parts[0] if len(parts) == 1 else (parts[0], parts[1])


def check(recorded: np.ndarray, spec: SweepSpec) -> list[str]:
    """Print the levels and return a list of problems with the recording."""
    fs = spec.sample_rate
    start = int(spec.pre_silence * fs)
    end = start + int(spec.duration * fs)

    peak = float(np.abs(recorded).max())
    # RMS = typical height over a stretch of samples
    noise = float(np.sqrt(np.mean(recorded[:start] ** 2)))
    signal = float(np.sqrt(np.mean(recorded[start:end] ** 2)))
    snr = to_db(signal) - to_db(noise)

    print(f"  loudest sample : {to_db(peak):6.1f} dBFS")
    print(f"  room noise     : {to_db(noise):6.1f} dBFS")
    print(f"  sweep level    : {to_db(signal):6.1f} dBFS  ({snr:.0f} dB above the noise)")

    problems = []
    if peak >= 0.99:
        problems.append("Clipping: turn the mic input or the speaker volume down.")
    if peak < 0.01:
        problems.append("Very quiet: check the mic is selected and not muted, or turn the volume up.")
    if snr < 20:
        problems.append("Sweep is barely above the noise: raise the volume or make the room quieter.")
    return problems


def main() -> None:
    p = argparse.ArgumentParser(description="Play a sweep and record the room.")
    p.add_argument("--list", action="store_true", help="show audio devices and exit")
    p.add_argument("--device", help="input,output device numbers, e.g. 4,5")
    # small speakers make almost no sound below ~100 Hz
    p.add_argument("--f-start", type=float, default=100.0)
    p.add_argument("--f-end", type=float, default=20_000.0)
    p.add_argument("-d", "--duration", type=float, default=10.0)
    p.add_argument("-r", "--sample-rate", type=int, default=48_000)
    p.add_argument("--amplitude", type=float, default=0.5)
    p.add_argument("--post-silence", type=float, default=2.0)
    a = p.parse_args()

    if a.list:
        print(sd.query_devices())
        return

    spec = SweepSpec(f_start=a.f_start, f_end=a.f_end, duration=a.duration,
                     sample_rate=a.sample_rate, amplitude=a.amplitude,
                     pre_silence=1.0,  # used to measure the room noise
                     post_silence=a.post_silence)
    played = generate_sweep(spec).astype(np.float32)

    input(f"Volume moderate, room quiet. Press Enter to play {len(played) / spec.sample_rate:.0f} s...")

    # playrec plays and records at the same time
    recorded = sd.playrec(played, samplerate=spec.sample_rate, channels=1,
                          dtype="float32", device=parse_device(a.device))
    sd.wait()
    status = sd.get_status()
    recorded = recorded[:, 0]  # table with one column -> plain list

    folder = Path(__file__).parent / "recordings" / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    save_wav(str(folder / "played.wav"), played, spec.sample_rate)
    save_wav(str(folder / "recorded.wav"), recorded, spec.sample_rate)
    (folder / "settings.json").write_text(json.dumps(asdict(spec), indent=2))

    problems = check(recorded, spec)
    if status:
        problems.append(f"Audio dropouts ({status}): close other programs and record again.")
    for problem in problems:
        print("WARNING:", problem)
    print(f"Saved to {folder}")


if __name__ == "__main__":
    main()
