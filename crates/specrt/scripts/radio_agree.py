import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
import uuid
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


def transcribe(base, wav, model):
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in (("model", model), ("response_format", "json")):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + wav + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(base + "/v1/audio/transcriptions", b"".join(parts), {"content-type": f"multipart/form-data; boundary={boundary}"})
    return json.load(urllib.request.urlopen(req, timeout=7200))["text"]


def seconds(wav):
    return (len(wav) - 44) / 2 / int.from_bytes(wav[24:28], "little")


def run_engine(args):
    out = {"model": args.model, "clips": {}}
    files = sorted(Path(args.dir).glob("*.wav"))
    transcribe(args.server, files[0].read_bytes(), args.model)
    audio = wall = 0.0
    for f in files:
        wav = f.read_bytes()
        t = time.time()
        text = transcribe(args.server, wav, args.model)
        wall += time.time() - t
        audio += seconds(wav)
        out["clips"][f.name] = text
    out.update(audio_s=round(audio, 1), wall_s=round(wall, 1), rtf=round(wall / audio, 3))
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "clips"}))


def run_candle(args):
    out = {"model": args.model, "clips": {}}
    audio = wall = 0.0
    for f in sorted(Path(args.dir).glob("*.wav")):
        t = time.time()
        r = subprocess.run([args.bin, str(f), args.model, "cpu"], capture_output=True, text=True, check=True).stdout
        wall += (time.time() - t) / 2
        audio += seconds(f.read_bytes())
        out["clips"][f.name] = r.strip().splitlines()[-1] if r.strip() else ""
    out.update(audio_s=round(audio, 1), wall_s=round(wall, 1), rtf=round(wall / audio, 3))
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "clips"}))


def compare(args):
    ref = json.loads(Path(args.reference).read_text())
    for p in args.files:
        got = json.loads(Path(p).read_text())
        errs = words = 0
        for name, text in ref["clips"].items():
            if name not in got["clips"]:
                continue
            r = normalise(text)
            errs += edits(r, normalise(got["clips"].get(name, "")))
            words += len(r)
        print(json.dumps({"model": got["model"], "rtf": got["rtf"], "agreement_wer_vs_reference": round(100 * errs / max(words, 1), 2), "reference_words": words}))


def tts(args):
    sentences = [s for s in Path(args.sentences).read_text().splitlines() if s.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    audio = wall = 0.0
    for i, s in enumerate(sentences):
        req = urllib.request.Request(args.server + "/v1/audio/speech", json.dumps({"input": s, "model": args.model}).encode(), {"content-type": "application/json"})
        t = time.time()
        wav = urllib.request.urlopen(req, timeout=7200).read()
        wall += time.time() - t
        audio += seconds(wav)
        (out / f"{i:02d}.wav").write_bytes(wav)
    print(json.dumps({"model": args.model, "audio_s": round(audio, 1), "wall_s": round(wall, 1), "rtf": round(wall / audio, 3)}))


def score(args):
    sentences = [s for s in Path(args.sentences).read_text().splitlines() if s.strip()]
    errs = words = 0
    for i, s in enumerate(sentences):
        wav = Path(args.dir, f"{i:02d}.wav").read_bytes()
        r = normalise(s)
        errs += edits(r, normalise(transcribe(args.server, wav, args.model)))
        words += len(r)
    print(json.dumps({"dir": args.dir, "wer": round(100 * errs / words, 2), "words": words}))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tts")
    t.add_argument("sentences")
    t.add_argument("--server", required=True)
    t.add_argument("--model", required=True)
    t.add_argument("--out", required=True)
    t.set_defaults(fn=tts)
    s = sub.add_parser("score")
    s.add_argument("sentences")
    s.add_argument("dir")
    s.add_argument("--server", required=True)
    s.add_argument("--model", required=True)
    s.set_defaults(fn=score)
    e = sub.add_parser("engine")
    e.add_argument("dir")
    e.add_argument("--server", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--out", required=True)
    e.set_defaults(fn=run_engine)
    c = sub.add_parser("candle")
    c.add_argument("dir")
    c.add_argument("--bin", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=run_candle)
    k = sub.add_parser("compare")
    k.add_argument("reference")
    k.add_argument("files", nargs="+")
    k.set_defaults(fn=compare)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
