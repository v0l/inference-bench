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
    p.add_argument("--tinyasr", default="en-ru-uk", help="TinyASR model id, or language=model pairs joined by commas")
    p.add_argument("--whisper", default="whisper-1")
    a = p.parse_args()
    rows = [json.loads(line) for line in Path(a.manifest).read_text().splitlines() if line.strip()]
    tinyasr = {}
    for pair in a.tinyasr.split(","):
        lang, _, model = pair.partition("=")
        tinyasr[lang.strip()] = model.strip() or lang.strip()
    def pick(mapping, language, fallback):
        return mapping.get(language, fallback)
    def model_for(name, language):
        return pick(tinyasr, language, a.tinyasr) if name == "tinyasr" else a.whisper
    runs = ["tinyasr", "whisper"]
    totals = {name: {"errs": 0, "words": 0, "audio": 0.0, "wall": 0.0, "clips": 0} for name in runs}
    per_lang = {name: {} for name in runs}
    table = []
    for row in rows:
        rate, pcm = read_wav(row["wav"])
        wav_bytes = Path(row["wav"]).read_bytes()
        entry = {"id": row["id"], "language": row["language"], "audio_s": round(len(pcm) / 2 / rate, 2)}
        for name in runs:
            started = time.time()
            hyp = transcribe(a.server, wav_bytes, model_for(name, row["language"]), row["language"])
            wall = time.time() - started
            for pool in (totals[name], per_lang[name].setdefault(row["language"], {"errs": 0, "words": 0, "audio": 0.0, "wall": 0.0, "clips": 0})):
                pool["errs"] += edits(normalise(row["text"]), normalise(hyp))
                pool["words"] += len(normalise(row["text"]))
                pool["audio"] += len(pcm) / 2 / rate
                pool["wall"] += wall
                pool["clips"] += 1
            entry[name] = {"text": hyp, "wall_s": round(wall, 3)}
        table.append(entry)
    for name in runs:
        for language, t in sorted(per_lang[name].items()):
            print(f"{name} {language}: wer {100 * t['errs'] / max(1, t['words']):.2f}% ({t['errs']} word edits / {t['words']} words) rtf {t['wall'] / max(t['audio'], 1e-9):.3f} wall {t['wall']:.1f}s audio {t['audio']:.1f}s clips {t['clips']}")
    for name, t in totals.items():
        print(f"{name}: wer {100 * t['errs'] / max(1, t['words']):.2f}% ({t['errs']} word edits / {t['words']} words) rtf {t['wall'] / max(t['audio'], 1e-9):.3f} wall {t['wall']:.1f}s audio {t['audio']:.1f}s clips {t['clips']}")
    print(json.dumps(table, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
