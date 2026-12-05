import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import signal

OUT_RATE = 16000


def load_iq(path, fmt, count=None):
    dtype = {"cs8": np.int8, "cu8": np.uint8, "cs16": np.int16}[fmt]
    raw = np.fromfile(path, dtype=dtype, count=-1 if count is None else count * 2).astype(np.float32)
    if fmt == "cu8":
        raw -= 127.5
    raw /= {"cs8": 128.0, "cu8": 128.0, "cs16": 32768.0}[fmt]
    return raw[0::2] + 1j * raw[1::2]


def strongest_offset(iq, rate):
    n = 1 << 16
    segs = iq[: len(iq) // n * n].reshape(-1, n)
    spec = np.mean(np.abs(np.fft.fftshift(np.fft.fft(segs * np.hanning(n), axis=1), axes=1)) ** 2, axis=0)
    freqs = np.fft.fftshift(np.fft.fftfreq(n, 1 / rate))
    smooth = np.convolve(spec, np.ones(64) / 64, mode="same")
    margin = int(n * 0.03)
    smooth[:margin] = 0
    smooth[-margin:] = 0
    smooth[abs(freqs) < rate * 0.004] = 0
    return freqs[int(np.argmax(smooth))]


def channel(iq, rate, offset, bandwidth):
    t = np.arange(len(iq)) / rate
    x = iq * np.exp(-2j * np.pi * offset * t).astype(np.complex64)
    decim = max(1, int(rate // (bandwidth * 2)))
    x = signal.decimate(x, decim, ftype="fir", zero_phase=False) if decim > 1 else x
    return x, rate / decim


def demodulate(x, rate, mode):
    if mode == "am":
        a = np.abs(x)
        a = a - signal.lfilter(*signal.butter(1, 30 / (rate / 2), "low"), a)
        out = a
    else:
        d = np.angle(x[1:] * np.conj(x[:-1]))
        out = d * rate / (2 * np.pi * 2500)
        out = signal.lfilter([1, -1], [1, -0.7], out) * 0 + out
    out = signal.resample_poly(out, OUT_RATE, int(round(rate)))
    sos = signal.butter(4, [300, 3400], "bandpass", fs=OUT_RATE, output="sos")
    return signal.sosfilt(sos, out).astype(np.float32)


def segments(audio, min_s, max_s):
    frame = OUT_RATE // 50
    n = len(audio) // frame
    rms = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1))
    floor = np.percentile(rms, 20)
    peak = np.percentile(rms, 95)
    gate = floor + 0.25 * (peak - floor)
    active = rms > gate
    out, start, quiet = [], None, 0
    for i, a in enumerate(active):
        if a:
            if start is None:
                start = i
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet > 40:
                out.append((start, i - quiet))
                start = None
    if start is not None:
        out.append((start, n))
    clips = []
    for s, e in out:
        if (e - s) / 50 < min_s:
            continue
        s = max(0, s - 10)
        e = min(n, e + 10)
        while (e - s) / 50 > max_s:
            clips.append((s * frame, (s + max_s * 50) * frame))
            s += max_s * 50
        if (e - s) / 50 >= min_s:
            clips.append((s * frame, e * frame))
    return clips


def write_wav(path, audio):
    peak = float(np.max(np.abs(audio))) or 1.0
    pcm = (audio / peak * 0.8 * 32767).astype(np.int16)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(OUT_RATE), "-ac", "1", "-i", "-", str(path)], input=pcm.tobytes(), check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--source", action="append", required=True, help="path,format,rate,mode")
    p.add_argument("--max-iq-seconds", type=float, default=20)
    p.add_argument("--min", type=int, default=2)
    p.add_argument("--max", type=int, default=15)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for spec in a.source:
        path, fmt, rate, mode = spec.split(",")
        if fmt == "wav":
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(OUT_RATE), "-"], check=True, capture_output=True).stdout
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            sos = signal.butter(4, [300, 3400], "bandpass", fs=OUT_RATE, output="sos")
            audio = signal.sosfilt(sos, audio).astype(np.float32)
            offset = 0.0
        else:
            rate = float(rate)
            iq = load_iq(path, fmt, int(rate * a.max_iq_seconds))
            offset = strongest_offset(iq, rate)
            x, r = channel(iq, rate, offset, 12500 if mode == "nfm" else 10000)
            audio = demodulate(x, r, mode)
        for k, (s, e) in enumerate(segments(audio, a.min, a.max)):
            name = f"{Path(path).stem[:40]}_{k:02d}.wav"
            write_wav(out / name, audio[s:e])
            index.append({"file": name, "seconds": round((e - s) / OUT_RATE, 2), "offset_hz": round(float(offset))})
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(len(index), "clips", round(sum(i["seconds"] for i in index), 1), "s")


if __name__ == "__main__":
    sys.exit(main())
