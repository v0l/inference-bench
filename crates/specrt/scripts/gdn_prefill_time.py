import sqlite3
import sys
from collections import defaultdict

LAYERS = 48
FIRST = ("gdn_conv_prefill", "delta_conv")
LAST = ("lin_out_",)


def main(path, rows_per_chunk, chunks):
    con = sqlite3.connect(path)
    rows = con.execute(
        "select s.value, k.gridY, k.start, k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName order by k.start"
    ).fetchall()
    starts = [r for r in rows if r[0].startswith(FIRST) and r[1] == rows_per_chunk]
    windows = []
    for i in range(0, len(starts) - LAYERS + 1, LAYERS):
        a, b = starts[i][2], starts[i + LAYERS - 1][2]
        end = next((r[3] for r in rows if r[2] > b and r[0].startswith(LAST)), b)
        windows.append((a, end))
    prompts = max(1, len(windows) // chunks)
    print(f"{len(windows)} chunk passes of {rows_per_chunk} rows, {prompts} prompts of {chunks} chunks")
    per = defaultdict(float)
    for a, end in windows:
        for name, _, s, e in rows:
            if a <= s <= end and (name.startswith(("gdn_", "delta_", "quant_rows")) or name.startswith(LAST)):
                per[name] += (e - s) / 1e6
    total = 0.0
    for name, ms in sorted(per.items(), key=lambda x: -x[1]):
        total += ms / prompts
        print(f"{ms / prompts:9.2f} ms  {name}")
    print(f"delta-net kernels through lin_out busy per prompt {total:.2f} ms")


main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2048, int(sys.argv[3]) if len(sys.argv) > 3 else 2)
