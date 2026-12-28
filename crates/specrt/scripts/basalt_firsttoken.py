import argparse
import json
import urllib.request

STRUCT = (
    'Output a JSON array of 200 objects, no prose, no fence. Keys in order: "id" (1..200), "name" ("item_"+id), '
    '"category" (cycle alpha,beta,gamma,delta), "value" (id*7), "active" (true if id even), "tags" (["t1","t2"]). '
    "Start with [ end with ]."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--depths", default="")
    ap.add_argument("--max-tokens", type=int, default=4)
    a = ap.parse_args()
    body = {
        "model": a.model,
        "messages": [{"role": "user", "content": STRUCT}],
        "max_tokens": a.max_tokens,
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": 5,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    content = d["choices"][0]["logprobs"]["content"]
    rows = [{"token": c["token"], "logprob": c["logprob"], "top": [(t["token"], t["logprob"]) for t in c["top_logprobs"]]} for c in content]
    json.dump({"label": a.label, "rows": rows}, open(a.out, "w"), indent=1)
    for i, row in enumerate(rows):
        print(a.label, "token", i, repr(row["token"]), [(t, round(lp, 4)) for t, lp in row["top"]], flush=True)


main()
