"""LLM baseline: rewrite every parallel dev/test mixed and Romanised query in Bangla script.
The model sees only the query, never a passage or the original Bangla question. Resumable. Run from repo root."""
import csv, json, os
from pathlib import Path
import time, urllib.request, urllib.error
MODEL = "openai/gpt-oss-120b"
PROMPT = ("Rewrite each search query below entirely in Bangla script. Each is written in Romanised Bangla or in mixed "
          "Bangla and English. Keep the meaning; add nothing and do not answer it. Write English words and names in "
          "their usual Bangla spelling. Treat every query on its own. Return ONLY a JSON object that maps each query number "
          "to its rewritten query.\n\nQueries:\n")
key = os.environ.get("GROQ_API_KEY") or next(l.split("=", 1)[1].strip().strip("\"'") for l in open(".env") if l.startswith("GROQ_API_KEY="))
H = {"Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": "bench-gen/1.0"}
out = Path("corpus_md_build/data/rewrite_llm.jsonl")
done = {json.loads(l)["query_id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
todo = [r for r in csv.DictReader(open("submission/queries.csv", encoding="utf-8"))
        if r["query_id"][0] == "P" and r["split"] in ("dev", "test") and r["script"] != "bangla" and r["query_id"] not in done]

# native-speaker queries (data/review/human_queries_<n>.csv), ids as in 37_eval_all.py
for f in sorted(Path("corpus_md_build/data/review").glob("human_queries_[0-9]*.csv")):
    w = f.stem.rsplit("_", 1)[1]
    for r in csv.DictReader(open(f, encoding="utf-8-sig")):
        for col, form in (("your_romanised_version", "r"), ("your_mixed_version", "m")):
            hid = f"{r['question_id']}_{form}~h{w}"
            if (r[col] or "").strip() and hid not in done:
                todo.append({"query_id": hid, "query": r[col].strip()})

BATCH = 30      # the free tier limits requests per day, so queries are sent in groups

def ask(rows):
    text = PROMPT + "\n".join(f"{i}. {r['query']}" for i, r in enumerate(rows, 1))
    body = json.dumps({"model": MODEL, "reasoning_effort": "low", "max_completion_tokens": 4000, "temperature": 0,
                       "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": text}]}).encode()
    for t in range(6):
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request(
                "https://api.groq.com/openai/v1/chat/completions", data=body, headers=H), timeout=120))
            return json.loads(d["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as e:
            if e.code not in (400, 429) and e.code < 500:
                raise
            wait = float(e.headers.get("retry-after") or 10 * (t + 1))
            if wait > 600:
                raise SystemExit(f"daily limit reached; run again in {wait:.0f} s")
            time.sleep(wait)
        except (json.JSONDecodeError, KeyError, urllib.error.URLError, TimeoutError):
            time.sleep(10)
    return {}

n = 0
with open(out, "a", encoding="utf-8") as f:
    for s in range(0, len(todo), BATCH):
        rows = todo[s:s + BATCH]
        got = ask(rows)
        for i, r in enumerate(rows, 1):
            text = str(got.get(str(i), "")).strip()
            if text:
                f.write(json.dumps({"query_id": r["query_id"], "rewrite": text, "model": MODEL, "batch": BATCH}, ensure_ascii=False) + "\n"); n += 1
        f.flush()
        print(n, "/", len(todo), flush=True)
        time.sleep(15)      # stay under the per-minute token limit
print("rewritten now", n)
