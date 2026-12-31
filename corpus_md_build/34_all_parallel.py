"""Secondary analysis: normaliser on all 1,147 parallel questions (train+dev+test).
The normaliser and w = 0.7 have no fitted setting. Run from the repository root."""
import sys, json
sys.argv = ["x", ".", "corpus_md_build/data/release_eval/release_eval.json"]
src = open("corpus_md_build/29_eval_release.py", encoding="utf-8").read()
exec(src[:src.index("# ---------- fusion weights")])
qs = [q for q in queries if part(q) == "P"]
res = {}
for q, d in batches(qs):
    g, od, L = prepare(q, d, [3])
    res[q["query_id"]] = (q["script"], {"bm25": full_rank(L["raw"]["b"], g), "bm25_norm": full_rank(L["K3"]["b"], g),
                          "dense": rank_of(d, g), "convex0.7": convex_rank(L["raw"], 0.7), "convex0.7_norm": convex_rank(L["K3"], 0.7)})
rng = np.random.default_rng(42)
nd = lambda r: metrics(r)["nDCG@10"]
out = {}
for sc in ("bangla", "mixed", "romanized"):
    rows = [r for s, r in res.values() if s == sc]
    out[sc] = {"n": len(rows), **{k: float(np.mean([nd(r[k]) for r in rows])) for k in rows[0]}}
    for a, b in (("bm25_norm", "bm25"), ("convex0.7_norm", "convex0.7"), ("convex0.7_norm", "dense")):
        x = np.array([nd(r[a]) - nd(r[b]) for r in rows])
        m = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        out[sc][f"{a}-{b}"] = [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
json.dump(out, open("corpus_md_build/data/release_eval/all_parallel.json", "w"), indent=1)
print(json.dumps(out, indent=1))
