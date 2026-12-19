# Measuring Room Impulse Responses with an Exponential Sine Sweep

*A small Python toolkit for measuring a room's acoustics with an ordinary loudspeaker and microphone.*

---

## Abstract

This project measures the acoustic **impulse response** of a room using a consumer loudspeaker, a microphone and a computer sound card. A logarithmic (exponential) sine sweep from 100 Hz to 20 kHz is played into the room and recorded at the same time. The impulse response is then recovered by regularised spectral division (deconvolution). Three descriptors are derived from it: (i) the delays, strengths and extra path lengths of the strongest early reflections; (ii) the broadband reverberation time, estimated as T20 from Schroeder's backward-integrated energy decay curve; and (iii) a 1/12-octave-smoothed magnitude response of the whole speaker–room–microphone chain. Two measurements in the same room gave reverberation times of 0.40 s and 0.38 s and a consistent first reflection 1.8 ms after the direct sound, equal to an extra path of about 0.62 m. This document describes the theory behind each step, how the code implements it, the results so far, and the method's limitations compared with ISO 3382.

**Keywords:** room acoustics, impulse response, exponential sine sweep, deconvolution, Schroeder integration, reverberation time, RT60

---

## Statement on the use of AI

AI tools were used in this project, and this statement says how. I believe AI can be a powerful aid to research: it speeds up implementation and leaves more time for understanding the problem. I also believe that its use should be stated openly.

- **Human contribution.** The research question, the choice of method and the underlying theory were researched and decided by the author. This covers the exponential sine sweep, deconvolution, Schroeder integration and the T20 reverberation estimate. The author also designed and carried out the measurements and is responsible for how the results are interpreted.
- **AI contribution.** Parts of the code were generated with an AI coding assistant, based on the author's specification. The author reviewed and tested that code. A first draft of the technical documentation was also produced with AI assistance and then revised by the author.
- **Verification.** Every formula, parameter and reference in this document have been checked against the original sources listed in the [References](#references). Any errors that remain are the author's responsibility.

---

## Table of contents

1. [Introduction](#1-introduction)
2. [Background and related work](#2-background-and-related-work)
3. [Theory and method](#3-theory-and-method)
4. [Implementation](#4-implementation)
5. [Usage](#5-usage)
6. [Results](#6-results)
7. [Discussion and limitations](#7-discussion-and-limitations)
8. [Future work](#8-future-work)
9. [Conclusion](#9-conclusion)
10. [References](#references)
11. [Appendix A: Notation](#appendix-a-notation)

---

## 1. Introduction

Sound in a room reaches a listener along many paths: a **direct path** from the source, followed by **early reflections** from nearby surfaces and then a dense, decaying **reverberant tail**. A room's character depends on how strong these paths are and when they arrive. That character is what makes speech clear or muddy, and what makes bass boom.

If the source–room–receiver system is treated as **linear and time-invariant (LTI)**, one function describes it completely: the **impulse response** $h(t)$. This is the signal a microphone would record if the loudspeaker emitted an ideal, infinitely short click [8]. Most standard room-acoustic parameters, including the reverberation time (RT60), are computed from $h(t)$ [7].

A real click (a hand clap or a balloon pop) is a poor test signal. It carries little energy, it is not repeatable, and it is easily buried in background noise. This project instead uses the **exponential sine sweep (ESS)** technique introduced by Farina [1]. The method spreads energy over time so it is easy to recover above the noise, and it separates loudspeaker distortion from the linear response.

### 1.1 Aims

The project aims to:

1. generate a precisely known ESS test signal;
2. play it and record the room response at the same time, checking recording quality automatically;
3. recover $h(t)$ by deconvolution; and
4. derive interpretable descriptors from $h(t)$: early-reflection delays and path lengths, reverberation time, and the frequency response.

### 1.2 Scope

The toolkit is educational and exploratory. It uses one loudspeaker position, one microphone position, a single channel and no hardware loopback, and it reports **broadband** rather than per-octave-band reverberation. Section 7 explains how this differs from a standards-compliant measurement.

---

## 2. Background and related work

### 2.1 Impulse-response measurement techniques

Several excitation signals have been used to measure acoustic impulse responses:

| Technique | Principle | Main drawbacks | Key references |
|---|---|---|---|
| Impulsive sources (pistol, balloon, clap) | Record $h(t)$ directly | Low energy, poor repeatability, poor SNR | [7] |
| Maximum-length sequences (MLS) | Pseudo-random binary noise; circular cross-correlation | Very sensitive to non-linearity and time variance (distortion spreads as spurious peaks) | [12], [11] |
| Linear sine sweep | Frequency rises linearly with time | Distortion products overlap the linear response | [2], [11] |
| **Exponential sine sweep (ESS)** | Frequency rises exponentially; equal time per octave | Long measurements; sensitive to time variance (e.g. air movement) | [1], [2], [11] |

Stan, Embrechts and Archambeau [11] compared these methods experimentally. They found that sweeps give the best signal-to-noise ratio and the most robustness to non-linearity, but need a quiet, time-invariant environment. Müller and Massarani [2] give a thorough account of sweep measurements in practice, including deconvolution by spectral division and loopback referencing. Novák et al. [3] later refined the ESS into the *synchronised* swept sine, which also keeps the phase of the harmonic distortion products.

### 2.2 Reverberation time

**Reverberation time (RT60)** is the time it takes the sound energy in a room to fall by 60 dB after the source stops. Sabine [9] gave the first empirical prediction formula:

```math
T_{60} \approx \frac{24 \ln(10)}{c}\,\frac{V}{S\,\bar\alpha} \approx 0.161\,\frac{V}{S\,\bar\alpha}
```

where $V$ is the room volume, $S$ the total surface area and $\bar\alpha$ the mean absorption coefficient. Eyring [10] corrected this for more absorptive ("dead") rooms by replacing $\bar\alpha$ with $-\ln(1-\bar\alpha)$.

Schroeder [4] showed that the ensemble-averaged decay of a room after an interrupted noise source can be computed from a **single** impulse response by integrating it backwards. This method is now part of ISO 3382 [7]. Because real measurements rarely give a clean 60 dB of decay above the noise, ISO 3382 estimates RT60 by extrapolation from a shorter range: **T20** (fitted from −5 to −25 dB) or **T30** (−5 to −35 dB). Lundeby et al. [5] studied how background noise biases this estimate and proposed an iterative way to choose the truncation point.

### 2.3 Related material in this repository

`math-primer.html` is a self-contained tutorial that builds the mathematics used here step by step: logarithms, decibels, sampling, convolution, the Fourier transform, deconvolution, Schroeder integration, and room modes. This README is the formal companion to it. Where the code departs from the primer, Section 7.3 says so.

---

## 3. Theory and method

### 3.1 Signal model

Let $x[n]$ be the played signal and $y[n]$ the recording, both sampled at $f_s$ = 48 kHz. Under the LTI assumption, with additive background noise $w[n]$:

```math
y[n] = (x * h)[n] + w[n] = \sum_{k} x[k]\,h[n-k] + w[n]
```

By the convolution theorem, this becomes multiplication in the frequency domain [21]:

```math
Y(f) = X(f)\,H(f) + W(f)
```

The measured $h$ is the response of the **entire chain**: DAC, amplifier, loudspeaker, room, microphone, ADC, plus any buffering delay in the sound card. The room cannot be separated from the transducers without further reference measurements (Section 7.2).

### 3.2 The exponential sine sweep

`signal_generator.py` builds the sweep from Farina's formulation [1]. For a sweep from $f_1$ to $f_2$ lasting $T$ seconds, let $L = \ln(f_2/f_1)$. Then

```math
x(t) = A \sin\!\left( \frac{2\pi f_1 T}{L}\left(e^{tL/T} - 1\right) \right), \qquad 0 \le t < T .
```

**Instantaneous frequency.** Differentiating the phase $\varphi(t)$ gives

```math
f_{\text{inst}}(t) = \frac{1}{2\pi}\frac{d\varphi}{dt} = f_1\, e^{tL/T} = f_1 \left(\frac{f_2}{f_1}\right)^{t/T},
```

so frequency rises exponentially and every octave takes the same time, $T \ln 2 / L$. With the measurement defaults ($f_1$ = 100 Hz, $f_2$ = 20 kHz, $T$ = 10 s), the sweep covers $\log_2 200 \approx 7.6$ octaves at about 1.31 s per octave. Equal time per octave means equal energy per octave. The sweep's magnitude spectrum is therefore "pink": it falls by 3 dB per octave, $|X(f)| \propto f^{-1/2}$ [1], [2].

**Numerical detail.** The code computes $e^{u}-1$ with `numpy.expm1`, which stays accurate when $u$ is small near $t = 0$.

**Fades.** Starting or stopping a sine abruptly produces a broadband click. The sweep is therefore multiplied by a window that equals 1 in the middle and has half-Hann (raised-cosine) ramps of 50 ms at each end [13]:

```math
w_{\text{in}}[n] = \tfrac12\left(1 - \cos\frac{\pi n}{N_{\text{in}}}\right),\quad
w_{\text{out}}[n] = \tfrac12\left(1 + \cos\frac{\pi n}{N_{\text{out}}}\right).
```

**Level.** The peak amplitude defaults to $A$ = 0.5, which is −6 dBFS and leaves headroom against clipping. The signal is stored as 32-bit floating-point WAV, so no quantisation noise is added.

**Padding.** For a measurement, the sweep is preceded by 1 s of silence, used to estimate the background noise, and followed by 2 s of silence, which catches the reverberant tail. That silence must be longer than the room's RT60.

**Validation.** `SweepSpec.validate()` enforces $0 < f_1 < f_2 < f_s/2$ (the Nyquist limit [21]), a positive duration, $0 < A \le 1$, non-negative fades and silences, and fades shorter than the sweep.

#### 3.2.1 Separating harmonic distortion

A loudspeaker driven hard is mildly non-linear. While playing frequency $f$, it also emits harmonics at $2f, 3f, \dots$. In an exponential sweep, the instantaneous frequency reaches $k\cdot f$ exactly

```math
\Delta t_k = \frac{T \ln k}{L}
```

seconds after it passes $f$. After deconvolution, the $k$-th-order distortion product therefore appears as a separate copy of the response, $\Delta t_k$ seconds **before** the linear impulse response [1]. With this project's defaults:

| Harmonic order $k$ | $\Delta t_k$ (100 Hz → 20 kHz, $T$ = 10 s) |
|---|---|
| 2 | 1.31 s |
| 3 | 2.07 s |
| 4 | 2.62 s |

As long as the room's response dies away within about 1.3 s, the distortion products never overlap the linear $h$. The analysis keeps only the region from 5 ms before the direct sound onward (Section 3.4), so they are discarded.

### 3.3 Recording and quality checks

`record.py` plays and records with a single full-duplex call (`sounddevice.playrec`). Playback and capture therefore share one sample clock, and the recording has exactly the same length as the played signal. It then computes three levels in dBFS, using $L = 20\log_{10}(a)$ with a floor of $10^{-9}$ to avoid $\log 0$:

- **peak:** $\max_n |y[n]|$;
- **noise RMS:** $\sqrt{\tfrac{1}{N}\sum y^2}$ over the 1 s pre-silence;
- **signal RMS:** the same measure over the sweep interval.

From these it reports an approximate signal-to-noise ratio, $\text{SNR} = L_{\text{signal}} - L_{\text{noise}}$. The recording is flagged if any of the following holds:

| Condition | Threshold | Meaning |
|---|---|---|
| Clipping | peak ≥ 0.99 (≈ −0.1 dBFS) | Input or output gain too high |
| Too quiet | peak < 0.01 (−40 dBFS) | Wrong or muted input, or volume too low |
| Low SNR | SNR < 20 dB | Sweep barely above room noise |
| Dropouts | `sounddevice` reports a status flag | Buffer under- or overrun |

The sweep spreads its energy over 10 s, so deconvolution adds a processing gain on top of this raw SNR, roughly proportional to the sweep length [1], [2]. The 20 dB threshold is therefore conservative for the final $h$.

### 3.4 Deconvolution

`analyze.py` recovers $H(f) = Y(f)/X(f)$. Dividing directly is unstable wherever $|X(f)|$ is close to zero, outside the band the sweep covered. The code therefore uses a **regularised** (Tikhonov-type) inverse, as is common for inverse filtering in audio [6]:

```math
\hat H(f) = \frac{Y(f)\,X^*(f)}{|X(f)|^2 + \varepsilon}, \qquad \varepsilon = 10^{-6}\,\max_f |X(f)|^2 .
```

Where $|X|^2 \gg \varepsilon$, this equals $Y/X$. Where the sweep had no energy, the estimate is driven smoothly towards zero instead of blowing up. The constant $\varepsilon$ sits 60 dB below the strongest spectral bin.

**Avoiding circular wrap-around.** The discrete Fourier transform performs *circular* convolution. To make that equal to linear convolution, both signals are zero-padded to

```math
N_{\text{FFT}} = 2^{\lceil \log_2(N_x + N_y) \rceil}.
```

For a 13 s measurement at 48 kHz this is $N_x + N_y$ = 1,248,000 samples, rounded up to $2^{21}$ = 2,097,152 (43.7 s). The transforms use the FFT [14] via `numpy.fft.rfft` and `irfft`.

**Band limiting.** $\hat H$ is multiplied by a window that is flat from $1.25 f_1$ to $0.9 f_2$ (125 Hz to 18 kHz here) and falls to zero over raised-cosine tapers down to $f_1$ and up to $f_2$. This removes out-of-band noise amplification and avoids the ringing a hard spectral cut-off would cause.

**Time alignment.** After the inverse FFT, the anti-causal parts of the result appear at the *end* of the circular buffer. These include the harmonic distortion copies (Section 3.2.1) and any ringing from the zero-phase band window. The code rotates $h$ forward by $f_s$ samples (1 s), so that one second of "negative time" sits in front of the direct sound. The **direct sound** is taken to be the sample with the largest $|h|$:

```math
n_0 = \arg\max_n |h[n]|.
```

All later times are measured from $n_0$. This makes them independent of the sound card's unknown input/output latency (Section 7.2).

### 3.5 Early reflections

A reflection that arrives $\Delta t$ after the direct sound travelled further, by

```math
\Delta d = c\,\Delta t, \qquad c = 343\ \text{m/s (air at 20 °C)}.
```

The speed of sound depends on temperature, approximately $c \approx 331.3 + 0.606\,\theta$ m/s for $\theta$ in °C [15]. At 1 ms resolution, a 5 °C error changes $\Delta d$ by under 1 %.

`find_arrivals()` looks at the 30 ms after the direct sound, normalised so that $|h[n_0]| = 1$. It uses greedy peak-picking:

1. Zero the first 1 ms, which belongs to the direct sound itself.
2. Repeat up to five times: take the largest remaining $|h|$. Stop if it is below 0.1 (−20 dB). Otherwise record it as $(\Delta t,\ 20\log_{10}|h|)$ and zero ±1 ms around it, so the same arrival is not counted twice.

The result is the set of the strongest discrete arrivals, with their delay, relative level in dB and extra path length.

### 3.6 Reverberation time

`reverb_time()` follows Schroeder's backward-integration method [4] and the T20 procedure of ISO 3382 [7].

**Noise floor.** The mean background energy $\bar w^2$ is estimated from $h$ between 0.5 s and 0.1 s *before* the direct sound. This region contains noise only. The 2nd-harmonic copy lies 1.31 s earlier still, so it does not fall inside the window.

**Truncation.** The squared response $h^2$ is examined in 10 ms blocks from the direct sound onward, up to at most 1.5 s. Integration stops at the first block whose mean energy is below $2\bar w^2$, i.e. within 3 dB of the noise floor. This is a simplified version of the truncation-point problem that Lundeby et al. [5] addressed. Without truncation, accumulated noise flattens the end of the decay curve.

**Energy decay curve.** For the truncated $h$:

```math
E(t) = \int_t^{t_{\text{end}}} h^2(\tau)\,d\tau
\quad\Longrightarrow\quad
\text{EDC}(t) = 10\log_{10}\frac{E(t)}{E(0)}\ \text{dB},
```

which the code computes as a reversed cumulative sum.

**Reliability checks.** No RT60 is reported unless all of the following hold:

- the peak-to-noise ratio (maximum of $h^2$ in the first 10 ms over $\bar w^2$) is at least 35 dB, which ISO 3382 requires for T20 [7];
- the EDC actually reaches −25 dB; and
- at least 10 samples lie inside the fitting range.

**T20 fit.** A least-squares line $\text{EDC}(t) \approx a + b\,t$ is fitted to all points with −25 dB ≤ EDC ≤ −5 dB. The slope $b$ is in dB/s, and the result is extrapolated to a 60 dB decay:

```math
T_{60} = -\frac{60}{b}.
```

The value is **broadband**: it is computed over the full 125 Hz to 18 kHz band rather than per octave band.

### 3.7 Frequency response

`response()` takes a 505 ms window of $h$ (5 ms before to 500 ms after the direct sound) and computes its power spectrum with a zero-padded FFT of $2^{17}$ points (0.37 Hz bin spacing). A raw spectrum this fine is too detailed to read, so it is averaged over **1/12-octave** bands [16]. For 300 logarithmically spaced centre frequencies $f_c$ between $1.25 f_1$ and $0.9 f_2$:

```math
P_{\text{smooth}}(f_c) = \operatorname{mean}\left\{ |H(f)|^2 : f_c\,2^{-1/24} \le f \le f_c\,2^{1/24} \right\},
```

converted to dB and shifted so that the median level is 0 dB. The curve therefore shows *relative* colouration: which frequencies the loudspeaker, room and microphone together boost or attenuate. It is not an absolute sensitivity.

---

## 4. Implementation

### 4.1 Pipeline

```mermaid
flowchart LR
    A["signal_generator.py<br/>ESS x[n]"] --> B["record.py<br/>play + record"]
    B -->|"played.wav<br/>recorded.wav<br/>settings.json"| C["analyze.py<br/>deconvolve to h[n]"]
    C --> D["Early reflections<br/>(delay, dB, Δd)"]
    C --> E["Schroeder EDC<br/>T20 → RT60"]
    C --> F["1/12-octave<br/>frequency response"]
    C -->|"h.wav, plots.png"| G[("recordings/&lt;timestamp&gt;/")]
```

`measure.sh` runs the whole chain. It calls `record.py`, passing any options on to it, then runs `analyze.py` on the newest recording with the non-interactive `Agg` Matplotlib backend, and finally opens `plots.png` with `xdg-open` if that command is available.

### 4.2 Modules

| File | Role | Key functions |
|---|---|---|
| `signal_generator.py` | Step 1: test-signal synthesis; can also be run standalone to write `sweep.wav` | `SweepSpec` (frozen dataclass + validation), `generate_sweep`, `_fade_window`, `save_wav` |
| `record.py` | Step 2: simultaneous playback and capture; level and SNR checks; saves a timestamped folder | `check`, `parse_device`, `to_db` |
| `analyze.py` | Step 3: deconvolution and derived metrics; writes `h.wav` and `plots.png` | `deconvolve`, `band_window`, `find_arrivals`, `reverb_time`, `response` |
| `measure.sh` | Runs steps 2 and 3 in one go | — |
| `math-primer.html` | Tutorial on the underlying mathematics | — |

### 4.3 Default measurement parameters

| Parameter | Value | Set in |
|---|---|---|
| Sweep band $f_1$ → $f_2$ | 100 Hz → 20 kHz (the generator's standalone default is 20 Hz) | `record.py` |
| Sweep duration $T$ | 10 s | `record.py` |
| Sample rate $f_s$ | 48 kHz | `record.py` |
| Peak amplitude $A$ | 0.5 (−6 dBFS) | `record.py` |
| Fade in / out | 50 ms each | `SweepSpec` |
| Pre- / post-silence | 1 s / 2 s | `record.py` |
| Regularisation $\varepsilon$ | $10^{-6}\max\lvert X\rvert^2$ (−60 dB) | `analyze.py` |
| Reflection search window | 30 ms, threshold −20 dB, 1 ms exclusion, max 5 | `analyze.py` |
| EDC fit range | −5 to −25 dB (T20), dynamic range ≥ 35 dB | `analyze.py` |
| Spectral smoothing | 1/12 octave, 300 points | `analyze.py` |
| Speed of sound $c$ | 343 m/s | `analyze.py` |

The 100 Hz lower limit is deliberate: small loudspeakers radiate almost nothing below about 100 Hz, and sweeping there would only add noise to the deconvolution.

### 4.4 Output files

Each measurement creates `recordings/YYYYMMDD_HHMMSS/` containing:

- `played.wav`: the exact excitation (32-bit float);
- `recorded.wav`: the microphone signal, the same length (32-bit float);
- `settings.json`: the `SweepSpec` used, needed for the analysis;
- `h.wav`: the impulse response from −5 ms to +1 s, normalised so the direct sound is 1;
- `plots.png`: the early part of $h$, the Schroeder curve and the smoothed frequency response.

### 4.5 Dependencies

Python 3.12 with NumPy [17], SciPy [18] (WAV input/output), Matplotlib [19] and python-sounddevice [20], a binding to the PortAudio library. These versions were used during development: NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, sounddevice 0.5.6.

---

## 5. Usage

```bash
# install the dependencies
python -m venv .venv && source .venv/bin/activate
pip install numpy scipy matplotlib sounddevice

# list audio devices, then measure (input,output device numbers from --list)
python record.py --list
python record.py --device 4,5

# analyse the newest recording, or a specific folder
python analyze.py
python analyze.py recordings/20261216_200015

# or run record + analyse in one step
./measure.sh --device 4,5

# generate a stand-alone sweep file and plot its spectrogram
python signal_generator.py -d 8 -o my_sweep.wav --plot
```

`measure.sh` expects the virtual environment one directory up, at `../.venv`. Edit the `python=` line in the script if yours is somewhere else.

**Good practice.** Keep the room quiet. Set a moderate volume, so the loudest sample is well below 0 dBFS but the SNR is above 20 dB. Do not move the speaker or the microphone during the sweep. Run at least two measurements per position to check repeatability.

---

## 6. Results

Two measurements were taken in the same room on 16 December 2026, with the default parameters in Section 4.3. The room's geometry, the speaker and microphone positions and the hardware were not recorded.

### 6.1 Early reflections and reverberation time

| Measurement | Arrival 1 | Arrival 2 | Arrival 3 | Arrival 4 | Arrival 5 | RT60 (T20) |
|---|---|---|---|---|---|---|
| `20261216_191708` | 1.8 ms, −6.9 dB, 0.61 m | 2.8 ms, −19.1 dB, 0.96 m | 4.5 ms, −18.0 dB, 1.54 m | 13.0 ms, −19.2 dB, 4.46 m | 15.7 ms, −16.0 dB, 5.37 m | **0.40 s** |
| `20261216_200015` | 1.8 ms, −4.1 dB, 0.63 m | 3.1 ms, −15.5 dB, 1.05 m | 4.4 ms, −19.3 dB, 1.49 m | 10.5 ms, −18.2 dB, 3.59 m | 15.9 ms, −18.7 dB, 5.46 m | **0.38 s** |

Each arrival is listed as delay after the direct sound, level relative to the direct sound, and extra path length $\Delta d$.

### 6.2 Example analysis output

![Impulse response, Schroeder curve and frequency response for measurement 20261216_200015](docs/plots.png)

*Figure 1. Measurement `20261216_200015`. Top: the first 30 ms of $h$, normalised to the direct sound. Middle: the Schroeder energy decay curve. Bottom: the 1/12-octave-smoothed magnitude response of the speaker–room–microphone chain.*

### 6.3 Interpretation

- **Repeatability.** The two reverberation times differ by 0.02 s (about 5 %), and the strongest early reflection appears at 1.8 ms in both runs. The arrivals near 1.0 m, 1.5 m and 5.4 m also repeat to within about 0.1 m. The arrival near 13 ms in the first run versus 10.5 ms in the second suggests that something changed between the runs, such as a small movement of the setup.
- **Strong reflection at 1.8 ms.** The extra path of about 0.62 m, at only 4–7 dB below the direct sound, points to a large reflecting surface close to the speaker and microphone, for example a desk the equipment stands on. Without the setup geometry this cannot be confirmed.
- **Reverberation.** An RT60 of about 0.39 s is typical of a furnished domestic room. Furnished living rooms commonly measure between roughly 0.3 and 0.6 s.
- **Decay shape.** The Schroeder curve drops quickly by about 7 dB within the first few milliseconds, where the direct sound and the desk reflection dominate. After that it decays roughly linearly at about −150 dB/s, which is consistent with the reported T20. The sudden plunge at the end of the curve (around 0.27 s in Figure 1) is caused by truncating at the noise floor, not by the room. It falls outside the fitting range.
- **Frequency response.** The response rises steeply from 125 Hz to a broad maximum around 0.8–1.5 kHz, with a deep notch near 140 Hz. Above about 2 kHz it is irregular and falls gently. The low-frequency roll-off is typical of a small loudspeaker. The irregular peaks and dips are consistent with comb filtering from strong early reflections like the one at 1.8 ms [8]. This curve describes the whole measurement chain and cannot be attributed to the room alone.

---

## 7. Discussion and limitations

### 7.1 Departures from ISO 3382

| Aspect | ISO 3382 [7] | This project |
|---|---|---|
| Frequency resolution of RT | Octave bands (125 Hz – 4 kHz) or third-octave bands | Broadband only |
| Positions | Several source and receiver positions, averaged | One source and one receiver per run |
| Noise handling | Truncation and compensation for the missing tail (e.g. Lundeby [5]) | Simple threshold truncation at 3 dB above noise, no compensation |
| Source | Omnidirectional (dodecahedron) loudspeaker | Any consumer speaker; directional, especially at high frequencies |

A broadband RT60 is dominated by the frequencies where the measured energy is largest (here around 1 kHz). It can hide the longer bass reverberation that is typical of small rooms. Truncating without compensation slightly underestimates the tail energy, which tends to bias the end of the EDC downwards [5]. With the 35 dB dynamic-range requirement and a −5 to −25 dB fit range, the effect on T20 is expected to be small.

### 7.2 System effects

- **Transducer colouration.** $h$ includes the frequency and phase responses of the loudspeaker and microphone. A loopback reference channel [2], or a calibrated measurement microphone and a separate anechoic loudspeaker measurement, would be needed to isolate the room.
- **Latency.** The sound card's round-trip delay is unknown. All times are therefore measured relative to the direct-sound peak, and absolute source–receiver distance cannot be measured.
- **Direct-sound detection.** Taking $\arg\max|h|$ as the direct sound assumes that no reflection is stronger than the direct path. Close to a hard surface, a reflection that arrives in phase could break this assumption.
- **Peak picking.** The non-minimum-phase response of the loudspeaker produces oscillations around each arrival. These are visible as pre-ringing just before 0 ms in Figure 1. Some of the "arrivals" found in the first few milliseconds may be this ringing rather than separate reflections. The 1 ms exclusion zone reduces this only partly.
- **Time variance.** The ESS assumes the system does not change during the 10 s sweep. Moving air, temperature drift or people moving in the room break that assumption and smear $h$ [11].
- **Clock and sample rate.** `playrec` uses one device clock when input and output are on the same device. With separate input and output devices, clock drift can distort the deconvolution.

### 7.3 Differences between the code and the primer

`math-primer.html` describes deconvolution with Farina's time-reversed, amplitude-compensated **inverse filter** [1]. `analyze.py` uses **regularised spectral division** instead. The two are mathematically equivalent inside the swept band, and both place the harmonic distortion at negative time. Spectral division avoids building the inverse filter explicitly, and its regularisation handles the band edges. The primer's parameter table also lists the generator's standalone defaults (20 Hz, 0 s post-silence), whereas the measurement script uses 100 Hz and 2 s.

---

## 8. Future work

1. **Octave-band RT60.** Filter $h$ with IEC 61260 octave-band filters before Schroeder integration, and report T20 and T30 per band.
2. **Better noise handling.** Implement Lundeby's iterative truncation and tail compensation [5].
3. **More ISO 3382 parameters.** Add early decay time (EDT), clarity ($C_{50}$, $C_{80}$), definition ($D_{50}$) and centre time ($T_s$) [7], all of which can be computed from $h$.
4. **Loopback referencing.** Record a second channel wired from output to input, to remove latency and sound-card colouration [2].
5. **Distortion analysis.** Window out the harmonic copies at $-\Delta t_k$ instead of discarding them, possibly with the synchronised swept-sine method [3].
6. **Model comparison.** Compare measured low-frequency peaks with predicted axial, tangential and oblique room modes, $f = \tfrac{c}{2}\sqrt{(n_x/L_x)^2 + (n_y/L_y)^2 + (n_z/L_z)^2}$, below the Schroeder frequency $f_S \approx 2000\sqrt{T_{60}/V}$ [8]. Also compare measured RT60 with Sabine and Eyring predictions [9], [10].
7. **Metadata.** Save the room dimensions, positions, hardware and temperature in `settings.json`.

---

## 9. Conclusion

The toolkit implements the full exponential-sine-sweep measurement chain in about 400 lines of Python: synthesis, simultaneous playback and capture, regularised deconvolution, and the derivation of early reflections, broadband T20 reverberation time and a smoothed frequency response. Two repeated measurements in a domestic room gave consistent results: RT60 of 0.38–0.40 s and a dominant reflection 1.8 ms (about 0.62 m extra path) after the direct sound. Its main limitations are the broadband RT estimate, the single measurement position and the absence of a reference channel. Section 8 lists concrete steps towards an ISO 3382-compliant measurement.

---

## References

[1] A. Farina, "Simultaneous measurement of impulse response and distortion with a swept-sine technique," presented at the *108th Audio Engineering Society Convention*, Paris, France, Feb. 2000, Preprint 5093.

[2] S. Müller and P. Massarani, "Transfer-function measurement with sweeps," *Journal of the Audio Engineering Society*, vol. 49, no. 6, pp. 443–471, 2001.

[3] A. Novák, P. Lotton, and L. Simon, "Synchronized swept-sine: Theory, application, and implementation," *Journal of the Audio Engineering Society*, vol. 63, no. 10, pp. 786–798, 2015.

[4] M. R. Schroeder, "New method of measuring reverberation time," *The Journal of the Acoustical Society of America*, vol. 37, no. 3, pp. 409–412, 1965.

[5] A. Lundeby, T. E. Vigran, H. Bietz, and M. Vorländer, "Uncertainties of measurements in room acoustics," *Acustica*, vol. 81, no. 4, pp. 344–355, 1995.

[6] O. Kirkeby, P. A. Nelson, H. Hamada, and F. Orduna-Bustamante, "Fast deconvolution of multichannel systems using regularization," *IEEE Transactions on Speech and Audio Processing*, vol. 6, no. 2, pp. 189–194, 1998.

[7] ISO 3382-1:2009, *Acoustics — Measurement of room acoustic parameters — Part 1: Performance spaces*; and ISO 3382-2:2008, *Part 2: Reverberation time in ordinary rooms*. Geneva: International Organization for Standardization.

[8] H. Kuttruff, *Room Acoustics*, 6th ed. Boca Raton, FL: CRC Press, 2016.

[9] W. C. Sabine, *Collected Papers on Acoustics*. Cambridge, MA: Harvard University Press, 1922.

[10] C. F. Eyring, "Reverberation time in 'dead' rooms," *The Journal of the Acoustical Society of America*, vol. 1, no. 2A, pp. 217–241, 1930.

[11] G.-B. Stan, J.-J. Embrechts, and D. Archambeau, "Comparison of different impulse response measurement techniques," *Journal of the Audio Engineering Society*, vol. 50, no. 4, pp. 249–262, 2002.

[12] D. D. Rife and J. Vanderkooy, "Transfer-function measurement with maximum-length sequences," *Journal of the Audio Engineering Society*, vol. 37, no. 6, pp. 419–444, 1989.

[13] F. J. Harris, "On the use of windows for harmonic analysis with the discrete Fourier transform," *Proceedings of the IEEE*, vol. 66, no. 1, pp. 51–83, 1978.

[14] J. W. Cooley and J. W. Tukey, "An algorithm for the machine calculation of complex Fourier series," *Mathematics of Computation*, vol. 19, no. 90, pp. 297–301, 1965.

[15] L. E. Kinsler, A. R. Frey, A. B. Coppens, and J. V. Sanders, *Fundamentals of Acoustics*, 4th ed. New York: Wiley, 2000.

[16] P. D. Hatziantoniou and J. N. Mourjopoulos, "Generalized fractional-octave smoothing of audio and acoustic responses," *Journal of the Audio Engineering Society*, vol. 48, no. 4, pp. 259–280, 2000.

[17] C. R. Harris *et al.*, "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020.

[18] P. Virtanen *et al.*, "SciPy 1.0: Fundamental algorithms for scientific computing in Python," *Nature Methods*, vol. 17, pp. 261–272, 2020.

[19] J. D. Hunter, "Matplotlib: A 2D graphics environment," *Computing in Science & Engineering*, vol. 9, no. 3, pp. 90–95, 2007.

[20] M. Geier, *python-sounddevice: Play and record sound with Python* (software). Available: https://github.com/spatialaudio/python-sounddevice

[21] A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed. Upper Saddle River, NJ: Pearson, 2010.

---

## Appendix A: Notation

| Symbol | Meaning | Unit |
|---|---|---|
| $x[n]$, $y[n]$, $h[n]$ | Played signal, recording, impulse response | — |
| $X, Y, H$ | Their discrete Fourier transforms | — |
| $f_s$ | Sample rate | Hz |
| $f_1, f_2$ | Sweep start and end frequency | Hz |
| $T$ | Sweep duration | s |
| $L$ | $\ln(f_2/f_1)$, logarithmic sweep span | — |
| $A$ | Peak amplitude (1 = full scale) | — |
| $\varepsilon$ | Regularisation constant | — |
| $n_0$ | Sample index of the direct sound | — |
| $\Delta t,\ \Delta d$ | Reflection delay and extra path length | s, m |
| $c$ | Speed of sound | m/s |
| $\Delta t_k$ | Time advance of the $k$-th harmonic copy | s |
| $E(t)$, EDC | Schroeder backward-integrated energy, in dB | —, dB |
| $T_{20}$, RT60 | Reverberation time from the −5 to −25 dB fit | s |
| $V, S, \bar\alpha$ | Room volume, surface area, mean absorption | m³, m², — |
