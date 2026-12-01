import argparse
import io
import json
import re
import subprocess
import sys
import time
import urllib.request
import uuid
import wave
from pathlib import Path


def normalise(text):
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()


def edits(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(hyp)]


def librispeech(root, count):
    out = []
    for trans in Path(root).glob("*/*/*.trans.txt"):
        for line in trans.read_text().splitlines():
            uid, text = line.split(" ", 1)
            out.append((uid, text, trans.parent / f"{uid}.flac"))
    out.sort(key=lambda u: tuple(int(x) for x in u[0].split("-")))
    return out[:count]


def to_wav(flac):
    return subprocess.run(["ffmpeg", "-v", "error", "-i", str(flac), "-f", "wav", "-ac", "1", "-ar", "16000", "-"], check=True, capture_output=True).stdout


def seconds(wav):
    rate = int.from_bytes(wav[24:28], "little")
    return (len(wav) - 44) / 2 / rate


def transcribe(base, wav, model):
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in (("model", model), ("response_format", "json")):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + wav + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(base + "/v1/audio/transcriptions", b"".join(parts), {"content-type": f"multipart/form-data; boundary={boundary}"})
    return json.load(urllib.request.urlopen(req, timeout=3600))["text"]


def speak(base, text, model):
    req = urllib.request.Request(base + "/v1/audio/speech", json.dumps({"input": text, "model": model}).encode(), {"content-type": "application/json"})
    return urllib.request.urlopen(req, timeout=3600).read()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--server", default="http://127.0.0.1:8080")
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--model", default="whisper-1")
    p.add_argument("--tts", default="")
    a = p.parse_args()
    rows = librispeech(a.root, a.count)
    wavs = [to_wav(r[2]) for r in rows]
    transcribe(a.server, wavs[0], a.model)
    errs = words = 0
    audio = wall = 0.0
    for (uid, ref, _), wav in zip(rows, wavs):
        t = time.time()
        hyp = transcribe(a.server, wav, a.model)
        wall += time.time() - t
        audio += seconds(wav)
        r = normalise(ref)
        errs += edits(r, normalise(hyp))
        words += len(r)
    print(json.dumps({"stt_clips": len(rows), "audio_s": round(audio, 1), "wall_s": round(wall, 1), "rtf": round(wall / audio, 3), "wer": round(100 * errs / words, 2)}))
    if a.tts:
        errs = words = 0
        audio = wall = 0.0
        for _, ref, _ in rows:
            ref = ref.lower()
            t = time.time()
            wav = speak(a.server, ref, a.tts)
            wall += time.time() - t
            audio += seconds(wav)
            r = normalise(ref)
            errs += edits(r, normalise(transcribe(a.server, wav, a.model)))
            words += len(r)
        print(json.dumps({"tts_sentences": len(rows), "audio_s": round(audio, 1), "wall_s": round(wall, 1), "rtf": round(wall / audio, 3), "wer": round(100 * errs / words, 2)}))


if __name__ == "__main__":
    sys.exit(main())
