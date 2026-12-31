"""One run that produces every result in paper/acl_long.tex.

Every setting (dense weight w, expansion size K, character n-gram length) is chosen on the development
split only. Data loading, the normaliser, the E5 alignment check and the metric code are taken from
29_eval_release.py. Run from the repository root:  python corpus_md_build/37_eval_all.py
Needs emb_{bge,banglish}_released.npy (35_encode_dense.py) and rewrite_llm.jsonl (36_llm_rewrite.py).
Human-written queries (data/review/human_queries_<n>.csv), if present, are scored with the frozen settings.
"""
import os, sys, json
sys.argv = ["x", ".", "corpus_md_build/data/release_eval_v2/unused.json"]
exec(open("corpus_md_build/29_eval_release.py", encoding="utf-8").read().split("# ---------- fusion weights")[0])
from bm25s.tokenization import Tokenized

OUTD = B / "release_eval_v2"
FORMS = ("bangla", "mixed", "romanized")
KS = (1, 3, 5)
MODELS = ("e5", "bge", "banglish")
HF = {"bge": ("BAAI/bge-m3", ""), "banglish": ("kazalbrur/bangla-embed-e5-small-banglish", "query: ")}
DEV = [q for q in queries if q["split"] == "dev"]
TEST = [q for q in queries if q["split"] == "test"]
EV = DEV + TEST
nd = lambda r: metrics(r)["nDCG@10"]

rw = {}
for l in open(B / "rewrite_llm.jsonl", encoding="utf-8"):
    r = json.loads(l)
    rw[r["query_id"]] = r["rewrite"]
need_rw = [q["query_id"] for q in EV if part(q) == "P" and q["script"] != "bangla"]
missing = [i for i in need_rw if i not in rw]
assert not missing, f"{len(missing)} rewrites missing; run 36_llm_rewrite.py"

# Bangla parallel queries are never rewritten
REW = [{"query_id": q["query_id"] + "~rw", "query": rw.get(q["query_id"], q["query"])} for q in EV if part(q) == "P"]

# ---------- reviewed Romanised queries of part G, before and after human correction ----------
relq = {q["query_id"]: q for q in queries}
REV = []
for l in open(B / "queries.jsonl", encoding="utf-8"):
    q = json.loads(l)
    m = q["metadata"]
    if q["_id"] in relq and m["script"] == "romanized" and "human_reviewed" in m["source"]:
        REV.append((q["_id"], m.get("text_original", q["text"]), relq[q["_id"]]["query"]))
REVQ = [{"query_id": f"{i}~{v}", "query": t[c]} for v, c in (("original", 1), ("released", 2)) for t in REV for i in [t[0]]]

# ---------- human-written queries ----------
hdir = Path(os.environ.get("HUMAN_DIR", B / "review"))
HUM, hum_meta = [], {}
for f in sorted(hdir.glob("human_queries_[0-9]*.csv")):
    w = f.stem.rsplit("_", 1)[1]
    for r in csv.DictReader(open(f, encoding="utf-8-sig")):
        for col, form in (("your_romanised_version", "romanized"), ("your_mixed_version", "mixed")):
            text = (r[col] or "").strip()
            if not text:
                continue
            qid = f"{r['question_id']}_{form[0]}"
            assert qid in relq and relq[qid]["split"] == "test", qid
            hid = f"{qid}~h{w}"
            HUM.append({"query_id": hid, "query": text})
            hum_meta[hid] = dict(writer=w, form=form, base=qid, latin=bool(re.search(r"[A-Za-z]", text)),
                                 bangla=bool(re.search(r"[ঀ-৿]", text)))
print("human-written queries:", len(HUM), flush=True)

HREW = []
for q in HUM:
    assert q["query_id"] in rw, f"{q['query_id']} not rewritten; run 36_llm_rewrite.py"
    HREW.append({"query_id": q["query_id"] + "~rw", "query": rw[q["query_id"]]})

for q in REW + REVQ + HUM + HREW:
    gold[q["query_id"]] = gold[q["query_id"].split("~")[0]]
EXTRA = REW + REVQ + HUM + HREW
ALLQ = EV + EXTRA


# ---------- character n-gram BM25 ----------
def grams(t, n):
    out = []
    for w in tok(t):
        w = f" {w} "
        out += [w[i:i + n] for i in range(max(1, len(w) - n + 1))]
    return out


char = {}
for n in (3, 4, 5):
    vocab = {}
    cid = [[vocab.setdefault(g, len(vocab)) for g in grams(t, n)] for t in texts]
    cr = bm25s.BM25()
    cr.index(Tokenized(ids=cid, vocab=vocab), show_progress=False)
    del cid
    for q in EV + HUM:
        terms = [g for g in grams(q["query"], n) if g in vocab]
        r = None
        if terms:
            docs, sc = cr.retrieve([terms], k=N, show_progress=False, sorted=False)
            s = np.zeros(N, dtype="float32")
            s[docs[0]] = sc[0]
            r = full_rank(s, gold[q["query_id"]])
        char.setdefault(q["query_id"], {})[n] = r
    del cr, vocab
    print("char", n, "done", flush=True)

# ---------- dense models and fusion grid ----------
ranks = {q["query_id"]: {} for q in ALLQ}
grid = {m: {} for m in MODELS}
pool = {}
for name in MODELS:
    if name == "e5":
        M, pre, enc = P, "query: ", model
    else:
        hf, pre = HF[name]
        M = torch.from_numpy(np.load(B / f"emb_{name}_released.npy").astype("float32"))
        assert M.shape[0] == N
        enc = SentenceTransformer(hf, device=device)
        enc.max_seq_length = min(enc.max_seq_length or 512, 512)
        # alignment check against the stored passage rows
        e = enc.encode([("passage: " if name == "banglish" else "") + texts[i] for i in pick], normalize_embeddings=True,
                       convert_to_tensor=True).cpu().float()
        assert float((e * M[pick]).sum(1).min()) > 0.99, name
    Q = enc.encode([pre + q["query"] for q in ALLQ], batch_size=32, normalize_embeddings=True,
                   convert_to_tensor=True).cpu().float()
    for s in range(0, len(ALLQ), 256):
        D = (Q[s:s + 256] @ M.T).numpy()
        for q, d in zip(ALLQ[s:s + 256], D):
            qid = q["query_id"]
            g, od, L = prepare(q, d, KS)
            L = {0: L["raw"], **{K: L[f"K{K}"] for K in KS}}
            r = ranks[qid]
            r[f"dense:{name}"] = rank_of(d, g)
            for K, lane in L.items():
                r[f"rrf:{name}:{K}"] = rrf_rank(lane, d, od, g)
                if name == "e5":
                    r[f"bm25:{K}"] = full_rank(lane["b"], g)
            grid[name][qid] = {(K, w): convex_rank(lane, w) for K, lane in L.items() for w in W_GRID}
        print(name, min(s + 256, len(ALLQ)), "/", len(ALLQ), flush=True)

# ---------- settings chosen on the development split ----------
def pick_best(ids_, rank, options):
    scores = {o: float(np.mean([nd(rank(i, o)) for i in ids_])) for o in options}
    return max(options, key=lambda o: scores[o]), scores       # ties: the first (smallest) option


NORM = [(K, w) for K in KS for w in W_GRID]
RAW = [(0, w) for w in W_GRID]
chosen, curves = {}, {}
for pt in "PG":
    D = [q["query_id"] for q in DEV if part(q) == pt]
    c = chosen[pt] = {}
    c["char_n"], _ = pick_best(D, lambda i, n: char[i][n], (3, 4, 5))
    c["bm25_K"], _ = pick_best(D, lambda i, K: ranks[i][f"bm25:{K}"], KS)
    for m in MODELS:
        g = lambda i, o, m=m: grid[m][i][o]
        c[f"hyb:{m}"], _ = pick_best(D, g, RAW)
        c[f"hybn:{m}"], sc = pick_best(D, g, NORM)
        c[f"rrf_K:{m}"], _ = pick_best(D, lambda i, K, m=m: ranks[i][f"rrf:{m}:{K}"], KS)
        for f in FORMS:
            Df = [i for i in D if relq[i]["script"] == f]
            c[f"form:{m}:{f}"], _ = pick_best(Df, g, NORM)
    best_K = c["hybn:e5"][0]
    curves[pt] = {f: {str(w): float(np.mean([nd(grid["e5"][i][(best_K, w)]) for i in D
                                            if f == "all" or relq[i]["script"] == f])) for w in W_GRID}
                  for f in FORMS + ("all",)}
    if pt == "P":
        D2 = [i + "~rw" for i in D]
        for m in MODELS:
            c[f"rw_hyb:{m}"], _ = pick_best(D2, lambda i, o, m=m: grid[m][i][o], RAW)
    print("chosen", pt, c, flush=True)


# ---------- final system ranks ----------
def final(qid, pt, form):
    c, r = chosen[pt], ranks[qid]
    out = {"bm25": r["bm25:0"], "bm25n": r[f"bm25:{c['bm25_K']}"], **{f"bm25n_K{K}": r[f"bm25:{K}"] for K in KS}}
    for m in MODELS:
        out[f"dense:{m}"] = r[f"dense:{m}"]
        out[f"rrf:{m}"] = r[f"rrf:{m}:0"]
        out[f"rrfn:{m}"] = r[f"rrf:{m}:{c[f'rrf_K:{m}']}"]
        out[f"hyb:{m}"] = grid[m][qid][c[f"hyb:{m}"]]
        out[f"hybn:{m}"] = grid[m][qid][c[f"hybn:{m}"]]
        out[f"perform:{m}"] = grid[m][qid][c[f"form:{m}:{form}"]]
    return out


per = {}
for q in EV:
    qid, pt = q["query_id"], part(q)
    r = final(qid, pt, q["script"])
    r["char"] = char[qid][chosen[pt]["char_n"]]
    if pt == "P":
        x = ranks[qid + "~rw"]
        r["rw_bm25"] = x["bm25:0"]
        for m in MODELS:
            r[f"rw_dense:{m}"] = x[f"dense:{m}"]
            r[f"rw_hyb:{m}"] = grid[m][qid + "~rw"][chosen["P"][f"rw_hyb:{m}"]]
    qt = set(tok(q["query"]))
    per[qid] = dict(part=pt, split=q["split"], script=q["script"], domain=q["domain"], nw=len(q["query"].split()),
                    gold=ids[gold[qid]], overlap=len(qt & set(toks[gold[qid]])) / max(1, len(qt)), ranks=r)

reviewed = {v: {i: final(f"{i}~{v}", "G", "romanized") for i, _, _ in REV} for v in ("original", "released")}
human = {}
for h in HUM:
    hid = h["query_id"]
    m = hum_meta[hid]
    r = final(hid, "P", m["form"])
    r["char"] = char[hid][chosen["P"]["char_n"]]
    x = ranks[hid + "~rw"]
    r["rw_bm25"] = x["bm25:0"]
    for k in MODELS:
        r[f"rw_dense:{k}"] = x[f"dense:{k}"]
        r[f"rw_hyb:{k}"] = grid[k][hid + "~rw"][chosen["P"][f"rw_hyb:{k}"]]
    human[hid] = dict(**m, ranks=r)

gen_of = {}
for fn, default in (("parallel_cache.jsonl", "haiku"), ("parallel_cache_groq.jsonl", "gptoss")):
    for l in open(B / fn, encoding="utf-8"):
        gen_of.setdefault(json.loads(l)["doc_id"], default)
for x in per.values():
    if x["part"] == "P":
        x["generator"] = gen_of[x["gold"]]

OUTD.mkdir(exist_ok=True)
json.dump(dict(n_corpus=N, chosen=chosen, curves=curves, per=per, reviewed=reviewed,
               reviewed_changed=sum(a != b for _, a, b in REV), human=human),
          open(OUTD / "results.json", "w"), ensure_ascii=False)
print("written", OUTD / "results.json")
