import argparse
import json
import re
import time
import urllib.request
import uuid
import wave
from pathlib import Path

NORMALISE = re.compile(r"[^0-9a-z\u00c0-\uffff' ]", re.IGNORECASE)


def normalise(text):
    return NORMALISE.sub(" ", text.lower()).split()


def edits(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, x in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(hyp, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
            prev, d[j] = d[j], cur
    return d[len(hyp)]


def read_wav(path):
    with wave.open(str(path)) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1, f"{path}: PCM16 mono expected"
        return w.getframerate(), w.readframes(w.getnframes())


def transcribe(base, wav_bytes, model, language=None):
    boundary = uuid.uuid4().hex
    parts = []
    fields = [("model", model), ("response_format", "json")]
    if language:
        fields.append(("language", language))
    for name, value in fields:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + wav_bytes + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(base + "/v1/audio/transcriptions", b"".join(parts), {"content-type": f"multipart/form-data; boundary={boundary}"})
    return json.load(urllib.request.urlopen(req, timeout=3600))["text"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("--server", default="http://127.0.0.1:8080")
    p.add_argument("--tinyasr", default="en-ru-uk")
    p.add_argument("--whisper", default="whisper-1")
    a = p.parse_args()
    rows = [json.loads(line) for line in Path(a.manifest).read_text().splitlines() if line.strip()]
    runs = {"tinyasr": a.tinyasr, "whisper": a.whisper}
    totals = {name: {"errs": 0, "words": 0, "audio": 0.0, "wall": 0.0, "clips": 0} for name in runs}
    table = []
    for row in rows:
        rate, pcm = read_wav(row["wav"])
        wav_bytes = Path(row["wav"]).read_bytes()
        entry = {"id": row["id"], "language": row["language"], "audio_s": round(len(pcm) / 2 / rate, 2)}
        for name, model in runs.items():
            started = time.time()
            hyp = transcribe(a.server, wav_bytes, model, row["language"])
            wall = time.time() - started
            t = totals[name]
            t["errs"] += edits(normalise(row["text"]), normalise(hyp))
            t["words"] += len(normalise(row["text"]))
            t["audio"] += len(pcm) / 2 / rate
            t["wall"] += wall
            t["clips"] += 1
            entry[name] = {"text": hyp, "wall_s": round(wall, 3)}
        table.append(entry)
    for name, t in totals.items():
        print(f"{name}: wer {100 * t['errs'] / max(1, t['words']):.2f}% ({t['errs']} word edits / {t['words']} words) rtf {t['wall'] / max(t['audio'], 1e-9):.3f} wall {t['wall']:.1f}s audio {t['audio']:.1f}s clips {t['clips']}")
    print(json.dumps(table, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
