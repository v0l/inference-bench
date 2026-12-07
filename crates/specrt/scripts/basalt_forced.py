import json
import subprocess
import sys
import time
from pathlib import Path


def main(binary, model, records_path, out_path, extra):
    records = json.load(open(records_path))["records"]
    tmp = Path(out_path).with_suffix(".tsv")
    if tmp.exists():
        tmp.unlink()
    args = [binary, "--serve", "--model", model, "--gpu", "0", "--max-context", "512", "--ppl-out", str(tmp), *extra]
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(str(tmp) + ".err", "w"), text=True, bufsize=1)
    for line in proc.stdout:
        if line.startswith("READY"):
            break
    rows = []
    seen = 0
    for r in records:
        seq = r["prompt"] + r["greedy"]
        proc.stdin.write(f"GEN 1 temperature=0 score={len(r['prompt']) - 1} score_top=20 {','.join(map(str, seq))}\n")
        proc.stdin.flush()
        for line in proc.stdout:
            if line.startswith("DONE") or line.startswith("ERR"):
                print(line.strip(), flush=True)
                break
        steps = []
        for _ in range(300):
            lines = tmp.read_text().splitlines() if tmp.exists() else []
            if len(lines) - seen >= len(r["greedy"]):
                break
            time.sleep(0.1)
        new_lines = lines[seen:]
        seen = len(lines)
        for line in new_lines:
            p = line.split("\t")
            if len(p) < 4:
                continue
            alts = [(int(a.split(":")[0]), float(a.split(":")[1])) for a in p[4:] if ":" in a]
            steps.append({"pos": int(p[0]), "target": int(p[1]), "target_lp": float(p[2]), "argmax": alts[0][0] if alts else None, "argmax_lp": alts[0][1] if alts else None})
        rows.append({"prompt_len": len(r["prompt"]), "steps": steps})
        print(len(rows), len(steps), flush=True)
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=120)
    json.dump({"rows": rows}, open(out_path, "w"))


main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
