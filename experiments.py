"""Reproduce all experiments of the thesis.  Usage: python experiments.py [out_dir]
Corpus A: Python standard library packages. Corpus B: SciPy sub-packages (domain = sub-package).
Everything is deterministic given the seeds below."""
import json, os, sys, sysconfig, time, random
import numpy as np
import scaas as S

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
os.makedirs(OUT, exist_ok=True)
CAP = 60          # max components per domain
SEED = 2026
REPEATS = 3
FOLDS = 5
FUZZY_M = 1.5  # fuzzifier used for the fusion features, fixed before the classification runs
DBN_KW = dict(epochs=100, lr=0.1, top_epochs=600, top_lr=1.0)  # fixed a priori for every DBN variant
MIN_PER_DOMAIN = 8

def collect(root, domains, cap=CAP):
    rng = random.Random(SEED); comps = []
    for dom in domains:
        files = []
        for dp, dn, fn in os.walk(os.path.join(root, dom)):
            dn[:] = [d for d in dn if d not in ("tests", "test", "__pycache__")]
            files += [os.path.join(dp, f) for f in fn if f.endswith(".py")]
        files.sort(); rng.shuffle(files)
        got = 0
        for f in files:
            src = open(f, encoding="utf-8", errors="ignore").read()
            ids, doc = S.extract_identifiers(src)
            if ids is None or len(set(ids)) < 15: continue
            comps.append(dict(domain=dom, path=os.path.relpath(f, root), ids=ids, doc=doc, loc=src.count("\n") + 1))
            got += 1
            if got >= cap: break
    return comps

def corpora():
    import scipy
    std = sysconfig.get_paths()["stdlib"]
    A = ["asyncio", "email", "multiprocessing", "xml", "importlib", "unittest", "distutils", "lib2to3",
         "wsgiref", "urllib", "json", "http", "curses", "ctypes", "concurrent"]
    B = ["fft", "integrate", "interpolate", "io", "linalg", "ndimage", "optimize", "signal", "sparse", "spatial", "special", "stats"]
    out = {"stdlib": collect(std, A), "scipy": collect(os.path.dirname(scipy.__file__), B)}
    for k in out:  # keep only domains with at least MIN_PER_DOMAIN usable components
        cnt = {}
        for c in out[k]: cnt[c["domain"]] = cnt.get(c["domain"], 0) + 1
        out[k] = [c for c in out[k] if cnt[c["domain"]] >= MIN_PER_DOMAIN]
    return out

def prep(comps, split=True):
    doms = sorted({c["domain"] for c in comps}); y = np.array([doms.index(c["domain"]) for c in comps])
    mask = {c["domain"] for c in comps}
    tok = S.tokens_split if split else S.tokens_raw
    docs = [tok(c["ids"], mask) for c in comps]
    return doms, y, docs

def mean_sd(v): return [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0]

# ---------------------------------------------------------------- E1 classification
def fold_features(docs, y, tr, te, k, seed):
    vocab = S.build_vocab([docs[i] for i in tr])
    Xtr, Xte = S.count_matrix([docs[i] for i in tr], vocab), S.count_matrix([docs[i] for i in te], vocab)
    idf = S.tfidf_fit(Xtr); Ttr, Tte = S.tfidf_apply(Xtr, idf), S.tfidf_apply(Xte, idf)
    return vocab, Xtr, Xte, Ttr, Tte

def run_classification(name, comps):
    out = {}
    for split in (True, False):
        doms, y, docs = prep(comps, split); k = len(doms)
        res = {m: {"acc": [], "f1": []} for m in
               ["majority", "tfidf_centroid", "naive_bayes", "dbn_tokens", "dbn_fusion", "dbn_fusion_tokens", "dbn_tokens_skip", "dbn_fusion_skip", "dbn_fusion_tokens_skip"]}
        if not split: res = {m: res[m] for m in ["naive_bayes"]}
        for rep in range(REPEATS):
            folds = S.stratified_folds(y, FOLDS, SEED + rep)
            for f in range(FOLDS):
                te = folds[f]; tr = np.concatenate([folds[g] for g in range(FOLDS) if g != f])
                vocab, Xtr, Xte, Ttr, Tte = fold_features(docs, y, tr, te, k, rep)
                ytr, yte = y[tr], y[te]
                def rec(m, p):
                    res[m]["acc"].append(S.accuracy(yte, p)); res[m]["f1"].append(S.macro_f1(yte, p, k))
                nb = S.NaiveBayes().fit(Xtr, ytr, k); rec("naive_bayes", nb.predict(Xte))
                if not split: continue
                rec("majority", np.full(len(te), np.bincount(ytr).argmax()))
                cent = np.vstack([Ttr[ytr == c].mean(0) for c in range(k)]); rec("tfidf_centroid", (Tte @ cent.T).argmax(1))
                # DBN on binarised tokens
                top = np.argsort(-(Xtr > 0).sum(0))[:1000]
                Btr, Bte = (Xtr[:, top] > 0).astype(float), (Xte[:, top] > 0).astype(float)
                rec("dbn_tokens", S.DBN([128, 64], k, seed=rep, **DBN_KW).fit(Btr, ytr).predict(Bte))
                rec("dbn_tokens_skip", S.DBN([128, 64], k, seed=rep, skip=True, **DBN_KW).fit(Btr, ytr).predict(Bte))
                # fusion features: out-of-fold NB posteriors + fuzzy k-means memberships (train fold only)
                post_tr = np.zeros((len(tr), k)); inner = S.stratified_folds(ytr, 5, 100 + rep)
                for g in range(5):
                    itr = np.concatenate([inner[h] for h in range(5) if h != g])
                    post_tr[inner[g]] = S.NaiveBayes().fit(Xtr[itr], ytr[itr], k).posterior(Xtr[inner[g]])
                post_te = nb.posterior(Xte)
                U, s, Vt = np.linalg.svd(Ttr, full_matrices=False); Vk = Vt[:50].T
                Ztr, Zte = Ttr @ Vk, Tte @ Vk
                Ztr /= np.maximum(np.linalg.norm(Ztr, axis=1, keepdims=True), 1e-12)
                Zte /= np.maximum(np.linalg.norm(Zte, axis=1, keepdims=True), 1e-12)
                C, Utr = S.fuzzy_kmeans(Ztr, k, FUZZY_M, seed=rep, init="kpp"); Ute = S.fuzzy_membership(Zte, C, FUZZY_M)
                Ftr, Fte = np.hstack([post_tr, Utr]), np.hstack([post_te, Ute])
                rec("dbn_fusion", S.DBN([48, 24], k, seed=rep, **DBN_KW).fit(Ftr, ytr).predict(Fte))
                rec("dbn_fusion_skip", S.DBN([48, 24], k, seed=rep, skip=True, **DBN_KW).fit(Ftr, ytr).predict(Fte))
                rec("dbn_fusion_tokens", S.DBN([128, 64], k, seed=rep, **DBN_KW).fit(np.hstack([Btr, Ftr]), ytr).predict(np.hstack([Bte, Fte])))
                rec("dbn_fusion_tokens_skip", S.DBN([128, 64], k, seed=rep, skip=True, **DBN_KW).fit(np.hstack([Btr, Ftr]), ytr).predict(np.hstack([Bte, Fte])))
        key = "split" if split else "raw"
        out[key] = {m: {"acc": mean_sd(v["acc"]), "f1": mean_sd(v["f1"]), "n": len(v["acc"])} for m, v in res.items()}
        print(name, "classification", key, json.dumps({m: round(v["acc"][0], 3) for m, v in out[key].items()}), flush=True)
    return out

# ---------------------------------------------------------------- E2 clustering
def run_clustering(name, comps):
    doms, y, docs = prep(comps, True); k = len(doms)
    vocab = S.build_vocab(docs); X = S.count_matrix(docs, vocab); T = S.tfidf_apply(X, S.tfidf_fit(X))
    U, s, Vt = np.linalg.svd(T, full_matrices=False)
    res = {}
    for dim in (20, 50):
        Z = T @ Vt[:dim].T; Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        runs = {"kmeans": []}
        for m in (1.5, 2.0, 3.0): runs[f"fuzzy_randinit_m{m}"] = []
        for m in (1.2, 1.5, 2.0, 3.0): runs[f"fuzzy_kpp_m{m}"] = []
        for seed in range(10):
            runs["kmeans"].append(S.kmeans(Z, k, seed=seed)[1])
            for m in (1.5, 2.0, 3.0):
                runs[f"fuzzy_randinit_m{m}"].append(S.fuzzy_kmeans(Z, k, m, seed=seed)[1].argmax(1))
            for m in (1.2, 1.5, 2.0, 3.0):
                runs[f"fuzzy_kpp_m{m}"].append(S.fuzzy_kmeans(Z, k, m, seed=seed, init="kpp")[1].argmax(1))
        res[f"svd{dim}"] = {key: {"purity": mean_sd([S.purity(y, l) for l in L]), "nmi": mean_sd([S.nmi(y, l) for l in L]),
                                  "ari": mean_sd([S.ari(y, l) for l in L])} for key, L in runs.items()}
    # reference: random labelling
    rng = np.random.default_rng(0)
    rl = [rng.integers(k, size=len(y)) for _ in range(10)]
    res["random"] = {"purity": mean_sd([S.purity(y, l) for l in rl]), "nmi": mean_sd([S.nmi(y, l) for l in rl]),
                     "ari": mean_sd([S.ari(y, l) for l in rl])}
    print(name, "clustering", json.dumps({kk: round(v["nmi"][0], 3) for kk, v in res["svd20"].items()}), flush=True)
    return res

# ---------------------------------------------------------------- E3 retrieval
def run_retrieval(name, comps):
    doms, y, docs = prep(comps, True); k = len(doms); n = len(docs)
    vocab = S.build_vocab(docs); X = S.count_matrix(docs, vocab); idf = S.tfidf_fit(X); T = S.tfidf_apply(X, idf)
    U, s, Vt = np.linalg.svd(T, full_matrices=False); L = T @ Vt[:50].T
    Ln = L / np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-12)
    mask = set(doms)
    cnt = np.vstack([X[y == c].sum(0) for c in range(k)]); prior = np.bincount(y, minlength=k)
    qs = []
    for i, c in enumerate(comps):
        if c["doc"]:
            para = c["doc"].strip().split("\n\n")[0]
            q = S.text_tokens(para, mask)
            qv = S.count_matrix([q], vocab)[0]
            if qv.sum() >= 3: qs.append((i, qv))
    methods = ["tf", "tfidf", "lsi", "scaas_domain_filter"]
    R = {m: {"p5": [], "p10": [], "mrr": [], "hit10": []} for m in methods}; dom_ok = []
    for i, qv in qs:
        qt = S.tfidf_apply(qv[None], idf)[0]
        sc = {"tf": X @ qv, "tfidf": T @ qt}
        ql = qt @ Vt[:50].T; ql /= max(np.linalg.norm(ql), 1e-12); sc["lsi"] = Ln @ ql
        # leave-one-out domain classification of the query (the target component is removed from the NB model)
        cn = cnt.copy(); cn[y[i]] -= X[i]; pr = prior.astype(float).copy(); pr[y[i]] -= 1
        ll = np.log((cn + 1) / (cn.sum(1, keepdims=True) + X.shape[1]))
        pd = int((qv @ ll.T + np.log(pr / pr.sum())).argmax()); dom_ok.append(pd == y[i])
        sc["scaas_domain_filter"] = sc["tfidf"] + (y == pd) * 10.0
        for m in methods:
            order = np.argsort(-sc[m], kind="stable"); rel = (y[order] == y[i])
            rank = int(np.where(order == i)[0][0]) + 1
            R[m]["p5"].append(rel[:5].mean()); R[m]["p10"].append(rel[:10].mean())
            R[m]["mrr"].append(1.0 / rank); R[m]["hit10"].append(float(rank <= 10))
    res = {m: {kk: float(np.mean(v)) for kk, v in d.items()} for m, d in R.items()}
    res["n_queries"] = len(qs); res["query_domain_accuracy"] = float(np.mean(dom_ok))
    print(name, "retrieval", json.dumps({m: round(res[m]["mrr"], 3) for m in methods}), len(qs), flush=True)
    return res

if __name__ == "__main__":
    t0 = time.time(); C = corpora(); results = {"settings": dict(cap=CAP, seed=SEED, repeats=REPEATS, folds=FOLDS), "corpora": {}}
    for name, comps in C.items():
        doms, y, docs = prep(comps)
        lens = [len(d) for d in docs]
        results["corpora"][name] = {"n": len(comps), "domains": {d: int((y == i).sum()) for i, d in enumerate(doms)},
                                    "median_tokens": float(np.median(lens)), "loc_total": int(sum(c["loc"] for c in comps)),
                                    "vocab": len(S.build_vocab(docs))}
        t = time.time(); results["corpora"][name]["clustering"] = run_clustering(name, comps)
        results["corpora"][name]["retrieval"] = run_retrieval(name, comps)
        results["corpora"][name]["classification"] = run_classification(name, comps)
        results["corpora"][name]["seconds"] = time.time() - t
    results["python"] = sys.version.split()[0]; results["numpy"] = np.__version__; results["total_seconds"] = time.time() - t0
    json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print("done", results["total_seconds"])
