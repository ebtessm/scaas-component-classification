"""Extended experiments for the expanded thesis: new corpora (pandas, scikit-learn),
per-fold raw values with statistical tests, ablation studies, timing, convergence.
Run from the directory containing experiments.py/scaas.py:  python experiments2.py out_dir"""
import json, os, sys, sysconfig, time, random
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "")
import scaas as S
import experiments as E

OUT = sys.argv[1] if len(sys.argv) > 1 else "results2"
os.makedirs(OUT, exist_ok=True)
SEED, REPEATS, FOLDS = E.SEED, E.REPEATS, E.FOLDS
log = lambda *a: print(*a, flush=True)

def collect2(root, dom_map, cap=E.CAP, seed=SEED):
    """dom_map: relative dir -> short label."""
    rng = random.Random(seed); comps = []
    for rel, label in sorted(dom_map.items()):
        files = []
        for dp, dn, fn in os.walk(os.path.join(root, rel)):
            dn[:] = [d for d in dn if d not in ("tests", "test", "__pycache__", "_build_utils")]
            files += [os.path.join(dp, f) for f in fn if f.endswith(".py")]
        files.sort(); rng.shuffle(files); got = 0
        for f in files:
            src = open(f, encoding="utf-8", errors="ignore").read()
            ids, doc = S.extract_identifiers(src)
            if ids is None or len(set(ids)) < 15: continue
            comps.append(dict(domain=label, path=os.path.relpath(f, root), ids=ids, doc=doc, loc=src.count("\n") + 1))
            got += 1
            if got >= cap: break
    return comps

def new_corpora():
    import pandas, sklearn
    pd_root = os.path.dirname(pandas.__file__)
    C = collect2(pd_root, {f"core/{d}": d for d in
        ["reshape", "array_algos", "groupby", "window", "arrays", "ops", "indexes", "computation", "internals", "dtypes"]} |
        {f"io/{d}": d for d in ["excel", "formats"]})
    sk_root = os.path.dirname(sklearn.__file__)
    D = collect2(sk_root, {d: d for d in
        ["cluster", "datasets", "decomposition", "ensemble", "feature_selection", "linear_model", "metrics", "neighbors", "preprocessing"]})
    out = {"pandas": C, "sklearn": D}
    for k in out:
        cnt = {}
        for c in out[k]: cnt[c["domain"]] = cnt.get(c["domain"], 0) + 1
        out[k] = [c for c in out[k] if cnt[c["domain"]] >= E.MIN_PER_DOMAIN]
    return out

# ---------- classification with raw per-fold values and stage timing ----------
def run_classification_raw(name, comps):
    timing = {"features": 0.0, "nb": 0.0, "dbn_tokens": 0.0, "fusion_build": 0.0, "dbn_fusion": 0.0}
    out = {}
    for split in (True, False):
        doms, y, docs = E.prep(comps, split); k = len(doms)
        res = {m: {"acc": [], "f1": []} for m in
               ["majority", "tfidf_centroid", "naive_bayes", "dbn_tokens", "dbn_fusion", "dbn_fusion_tokens", "dbn_tokens_skip", "dbn_fusion_skip", "dbn_fusion_tokens_skip"]}
        if not split: res = {m: res[m] for m in ["naive_bayes"]}
        for rep in range(REPEATS):
            folds = S.stratified_folds(y, FOLDS, SEED + rep)
            for f in range(FOLDS):
                te = folds[f]; tr = np.concatenate([folds[g] for g in range(FOLDS) if g != f])
                t0 = time.time()
                vocab, Xtr, Xte, Ttr, Tte = E.fold_features(docs, y, tr, te, k, rep)
                timing["features"] += time.time() - t0
                ytr, yte = y[tr], y[te]
                def rec(m, p):
                    res[m]["acc"].append(S.accuracy(yte, p)); res[m]["f1"].append(S.macro_f1(yte, p, k))
                t0 = time.time()
                nb = S.NaiveBayes().fit(Xtr, ytr, k); rec("naive_bayes", nb.predict(Xte))
                timing["nb"] += time.time() - t0
                if not split: continue
                rec("majority", np.full(len(te), np.bincount(ytr).argmax()))
                cent = np.vstack([Ttr[ytr == c].mean(0) for c in range(k)]); rec("tfidf_centroid", (Tte @ cent.T).argmax(1))
                top = np.argsort(-(Xtr > 0).sum(0))[:1000]
                Btr, Bte = (Xtr[:, top] > 0).astype(float), (Xte[:, top] > 0).astype(float)
                t0 = time.time()
                rec("dbn_tokens", S.DBN([128, 64], k, seed=rep, **E.DBN_KW).fit(Btr, ytr).predict(Bte))
                rec("dbn_tokens_skip", S.DBN([128, 64], k, seed=rep, skip=True, **E.DBN_KW).fit(Btr, ytr).predict(Bte))
                timing["dbn_tokens"] += time.time() - t0
                t0 = time.time()
                post_tr = np.zeros((len(tr), k)); inner = S.stratified_folds(ytr, 5, 100 + rep)
                for g in range(5):
                    itr = np.concatenate([inner[h] for h in range(5) if h != g])
                    post_tr[inner[g]] = S.NaiveBayes().fit(Xtr[itr], ytr[itr], k).posterior(Xtr[inner[g]])
                post_te = nb.posterior(Xte)
                U_, s, Vt = np.linalg.svd(Ttr, full_matrices=False); Vk = Vt[:50].T
                Ztr, Zte = Ttr @ Vk, Tte @ Vk
                Ztr /= np.maximum(np.linalg.norm(Ztr, axis=1, keepdims=True), 1e-12)
                Zte /= np.maximum(np.linalg.norm(Zte, axis=1, keepdims=True), 1e-12)
                C, Utr = S.fuzzy_kmeans(Ztr, k, E.FUZZY_M, seed=rep, init="kpp"); Ute = S.fuzzy_membership(Zte, C, E.FUZZY_M)
                Ftr, Fte = np.hstack([post_tr, Utr]), np.hstack([post_te, Ute])
                timing["fusion_build"] += time.time() - t0
                t0 = time.time()
                rec("dbn_fusion", S.DBN([48, 24], k, seed=rep, **E.DBN_KW).fit(Ftr, ytr).predict(Fte))
                rec("dbn_fusion_skip", S.DBN([48, 24], k, seed=rep, skip=True, **E.DBN_KW).fit(Ftr, ytr).predict(Fte))
                rec("dbn_fusion_tokens", S.DBN([128, 64], k, seed=rep, **E.DBN_KW).fit(np.hstack([Btr, Ftr]), ytr).predict(np.hstack([Bte, Fte])))
                rec("dbn_fusion_tokens_skip", S.DBN([128, 64], k, seed=rep, skip=True, **E.DBN_KW).fit(np.hstack([Btr, Ftr]), ytr).predict(np.hstack([Bte, Fte])))
                timing["dbn_fusion"] += time.time() - t0
        key = "split" if split else "raw"
        out[key] = {m: {"acc_raw": [round(v, 4) for v in r["acc"]], "f1_raw": [round(v, 4) for v in r["f1"]],
                        "acc": E.mean_sd(r["acc"]), "f1": E.mean_sd(r["f1"])} for m, r in res.items()}
        log(name, "cls-raw", key, json.dumps({m: round(v["acc"][0], 3) for m, v in out[key].items()}))
    out["timing_seconds"] = {kk: round(v, 2) for kk, v in timing.items()}
    return out

# ---------- ablation helpers ----------
def nb_cv_acc(comps, min_df=3, max_terms=4000, reps=1):
    doms, y, docs = E.prep(comps, True); k = len(doms); accs = []
    for rep in range(reps):
        folds = S.stratified_folds(y, FOLDS, SEED + rep)
        for f in range(FOLDS):
            te = folds[f]; tr = np.concatenate([folds[g] for g in range(FOLDS) if g != f])
            vocab = S.build_vocab([docs[i] for i in tr], min_df=min_df, max_terms=max_terms)
            Xtr = S.count_matrix([docs[i] for i in tr], vocab); Xte = S.count_matrix([docs[i] for i in te], vocab)
            accs.append(S.accuracy(y[te], S.NaiveBayes().fit(Xtr, y[tr], k).predict(Xte)))
    return E.mean_sd(accs), len(vocab)

def dbn_tokens_cfg(comps, layers, epochs, lr, reps=REPEATS):
    doms, y, docs = E.prep(comps, True); k = len(doms); accs = []
    for rep in range(reps):
        folds = S.stratified_folds(y, FOLDS, SEED + rep)
        for f in range(FOLDS):
            te = folds[f]; tr = np.concatenate([folds[g] for g in range(FOLDS) if g != f])
            vocab, Xtr, Xte, Ttr, Tte = E.fold_features(docs, y, tr, te, k, rep)
            top = np.argsort(-(Xtr > 0).sum(0))[:1000]
            Btr, Bte = (Xtr[:, top] > 0).astype(float), (Xte[:, top] > 0).astype(float)
            kw = dict(E.DBN_KW); kw.update(epochs=epochs, lr=lr)
            accs.append(S.accuracy(y[te], S.DBN(layers, k, seed=rep, **kw).fit(Btr, y[tr]).predict(Bte)))
    return E.mean_sd(accs)

def svd_dim_sweep(comps, dims=(10, 20, 50, 100, 200)):
    doms, y, docs = E.prep(comps, True); k = len(doms)
    vocab = S.build_vocab(docs); X = S.count_matrix(docs, vocab); T = S.tfidf_apply(X, S.tfidf_fit(X))
    U_, s, Vt = np.linalg.svd(T, full_matrices=False)
    res = {}
    for dim in dims:
        Z = T @ Vt[:dim].T; Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        km, fz = [], []
        for seed in range(10):
            km.append(S.kmeans(Z, k, seed=seed)[1])
            fz.append(S.fuzzy_kmeans(Z, k, 1.5, seed=seed, init="kpp")[1].argmax(1))
        res[f"svd{dim}"] = {
            "kmeans": {"purity": E.mean_sd([S.purity(y, l) for l in km]), "nmi": E.mean_sd([S.nmi(y, l) for l in km])},
            "fuzzy_kpp_m1.5": {"purity": E.mean_sd([S.purity(y, l) for l in fz]), "nmi": E.mean_sd([S.nmi(y, l) for l in fz])}}
    return res

def retrieval_weight_sweep(comps, weights=(0, 2, 5, 10, 20, 50)):
    doms, y, docs = E.prep(comps, True); k = len(doms)
    vocab = S.build_vocab(docs); X = S.count_matrix(docs, vocab); idf = S.tfidf_fit(X); T = S.tfidf_apply(X, idf)
    mask = set(doms)
    cnt = np.vstack([X[y == c].sum(0) for c in range(k)]); prior = np.bincount(y, minlength=k)
    qs = []
    for i, c in enumerate(comps):
        if c["doc"]:
            q = S.text_tokens(c["doc"].strip().split("\n\n")[0], mask)
            qv = S.count_matrix([q], vocab)[0]
            if qv.sum() >= 3: qs.append((i, qv))
    res = {f"w{w}": {"p10": [], "mrr": []} for w in weights}
    for i, qv in qs:
        qt = S.tfidf_apply(qv[None], idf)[0]
        base = T @ qt
        cn = cnt.copy(); cn[y[i]] -= X[i]; pr = prior.astype(float).copy(); pr[y[i]] -= 1
        ll = np.log((cn + 1) / (cn.sum(1, keepdims=True) + X.shape[1]))
        pd = int((qv @ ll.T + np.log(pr / pr.sum())).argmax())
        for w in weights:
            sc = base + (y == pd) * float(w)
            order = np.argsort(-sc, kind="stable")
            rank = int(np.where(order == i)[0][0]) + 1
            res[f"w{w}"]["p10"].append((y[order[:10]] == y[i]).mean()); res[f"w{w}"]["mrr"].append(1.0 / rank)
    return {w: {kk: float(np.mean(v)) for kk, v in d.items()} for w, d in res.items()} | {"n_queries": len(qs)}

def fusion_cluster_count(comps):
    doms, y, docs = E.prep(comps, True); k = len(doms); out = {}
    for cmul in (1, 2):
        c = k * cmul; accs = []
        for rep in range(REPEATS):
            folds = S.stratified_folds(y, FOLDS, SEED + rep)
            for f in range(FOLDS):
                te = folds[f]; tr = np.concatenate([folds[g] for g in range(FOLDS) if g != f])
                vocab, Xtr, Xte, Ttr, Tte = E.fold_features(docs, y, tr, te, k, rep); ytr = y[tr]
                nb = S.NaiveBayes().fit(Xtr, ytr, k)
                post_tr = np.zeros((len(tr), k)); inner = S.stratified_folds(ytr, 5, 100 + rep)
                for g in range(5):
                    itr = np.concatenate([inner[h] for h in range(5) if h != g])
                    post_tr[inner[g]] = S.NaiveBayes().fit(Xtr[itr], ytr[itr], k).posterior(Xtr[inner[g]])
                post_te = nb.posterior(Xte)
                U_, s, Vt = np.linalg.svd(Ttr, full_matrices=False); Vk = Vt[:50].T
                Ztr, Zte = Ttr @ Vk, Tte @ Vk
                Ztr /= np.maximum(np.linalg.norm(Ztr, axis=1, keepdims=True), 1e-12)
                Zte /= np.maximum(np.linalg.norm(Zte, axis=1, keepdims=True), 1e-12)
                C, Utr = S.fuzzy_kmeans(Ztr, c, E.FUZZY_M, seed=rep, init="kpp"); Ute = S.fuzzy_membership(Zte, C, E.FUZZY_M)
                Ftr, Fte = np.hstack([post_tr, Utr]), np.hstack([post_te, Ute])
                accs.append(S.accuracy(y[te], S.DBN([48, 24], k, seed=rep, skip=True, **E.DBN_KW).fit(Ftr, ytr).predict(Fte)))
        out[f"c_{cmul}k"] = E.mean_sd(accs)
    return out

def convergence_curve(comps):
    doms, y, docs = E.prep(comps, True)
    vocab = S.build_vocab(docs); X = S.count_matrix(docs, vocab)
    top = np.argsort(-(X > 0).sum(0))[:1000]; B = (X[:, top] > 0).astype(float)
    rng = np.random.default_rng(0); r = S.RBM(B.shape[1], 128, rng); curve = []
    for ep in range(300):
        idx = rng.permutation(len(B))
        for s_ in range(0, len(B), 32): r.update(B[idx[s_:s_ + 32]], 0.1)
        if (ep + 1) % 5 == 0:
            q = r.hidden(B); p2 = S.sigm(q @ r.W.T + r.b)
            curve.append([ep + 1, float(((B - p2) ** 2).mean())])
    return curve

if __name__ == "__main__":
    from scipy import stats as st
    t_all = time.time(); R = {"seed": SEED, "repeats": REPEATS, "folds": FOLDS}
    base = E.corpora(); new = new_corpora()
    allc = dict(base); allc.update(new)
    R["corpus_info"] = {}
    for name, comps in allc.items():
        doms, y, docs = E.prep(comps)
        R["corpus_info"][name] = {"n": len(comps), "k": len(doms),
            "domains": {d: int((y == i).sum()) for i, d in enumerate(doms)},
            "loc_total": int(sum(c["loc"] for c in comps)), "vocab": len(S.build_vocab(docs))}
    log("corpora:", json.dumps({k: (v["n"], v["k"]) for k, v in R["corpus_info"].items()}))
    # Part 1: classification with raw values on all four corpora
    R["classification_raw"] = {}
    for name, comps in allc.items():
        t = time.time(); R["classification_raw"][name] = run_classification_raw(name, comps)
        log(name, "cls done", round(time.time() - t, 1), "s")
    # Part 2: clustering + retrieval for the two new corpora
    R["new_corpora"] = {}
    for name, comps in new.items():
        t = time.time()
        R["new_corpora"][name] = {"clustering": E.run_clustering(name, comps), "retrieval": E.run_retrieval(name, comps)}
        log(name, "clu+ret done", round(time.time() - t, 1), "s")
    # Part 3: ablations
    R["ablations"] = {}
    for name in ("stdlib", "scipy"):
        comps = allc[name]; t = time.time()
        # vocab sweep
        vs = {}
        for mdf in (1, 2, 3, 5):
            for mt in (500, 1000, 2000, 4000):
                acc, nv = nb_cv_acc(comps, mdf, mt); vs[f"min_df{mdf}_max{mt}"] = {"acc": acc, "vocab": nv}
        # learning curve
        lc = {}
        for cap in (10, 20, 40, 60):
            if name == "stdlib":
                comps_cap = E.collect(sysconfig.get_paths()["stdlib"],
                    ["asyncio", "email", "multiprocessing", "xml", "importlib", "unittest", "distutils", "lib2to3",
                     "wsgiref", "urllib", "json", "http", "curses", "ctypes", "concurrent"], cap=cap)
            else:
                import scipy
                comps_cap = E.collect(os.path.dirname(scipy.__file__),
                    ["fft", "integrate", "interpolate", "io", "linalg", "ndimage", "optimize", "signal", "sparse", "spatial", "special", "stats"], cap=cap)
            cnt = {}
            for c in comps_cap: cnt[c["domain"]] = cnt.get(c["domain"], 0) + 1
            comps_cap = [c for c in comps_cap if cnt[c["domain"]] >= E.MIN_PER_DOMAIN]
            acc, _ = nb_cv_acc(comps_cap, reps=REPEATS); lc[f"cap{cap}"] = {"acc": acc, "n": len(comps_cap)}
        # DBN sweep
        ds = {}
        for tag, layers, ep, lr in [("h64_e100_lr0.1", [64], 100, 0.1), ("h128-64_e100_lr0.1", [128, 64], 100, 0.1),
                                    ("h256-128_e100_lr0.1", [256, 128], 100, 0.1), ("h128-64_e300_lr0.1", [128, 64], 300, 0.1),
                                    ("h128-64_e100_lr0.01", [128, 64], 100, 0.01), ("h128-64_e100_lr0.5", [128, 64], 100, 0.5),
                                    ("h128-64_e100_lr1.0", [128, 64], 100, 1.0)]:
            ds[tag] = dbn_tokens_cfg(comps, layers, ep, lr)
        R["ablations"][name] = {"vocab_sweep": vs, "learning_curve": lc, "dbn_sweep": ds,
                                "fusion_cluster_count": fusion_cluster_count(comps)}
        log(name, "ablations core done", round(time.time() - t, 1), "s")
    R["svd_dim_sweep"] = {name: svd_dim_sweep(comps) for name, comps in allc.items()}
    log("svd sweep done")
    R["retrieval_weight_sweep"] = {name: retrieval_weight_sweep(comps) for name, comps in allc.items()}
    log("retrieval sweep done")
    R["convergence"] = {"stdlib_rbm_recon": convergence_curve(allc["stdlib"])}
    log("convergence done")
    # Part 4: Wilcoxon signed-rank tests on per-fold accuracies (split features)
    pairs = [("naive_bayes", "tfidf_centroid"), ("naive_bayes", "dbn_tokens"), ("naive_bayes", "dbn_tokens_skip"),
             ("dbn_fusion", "dbn_fusion_skip"), ("naive_bayes", "dbn_fusion_tokens_skip")]
    W = {}
    for name in allc:
        raw = R["classification_raw"][name]["split"]; W[name] = {}
        for a, b in pairs:
            xa, xb = np.array(raw[a]["acc_raw"]), np.array(raw[b]["acc_raw"])
            d = xa - xb
            if np.all(d == 0): W[name][f"{a}_vs_{b}"] = {"stat": None, "p": 1.0, "note": "all differences zero"}
            else:
                w = st.wilcoxon(d)
                W[name][f"{a}_vs_{b}"] = {"stat": float(w.statistic), "p": float(w.pvalue),
                                          "median_diff": float(np.median(d)), "n": int(len(d))}
    R["wilcoxon"] = W
    R["total_seconds"] = time.time() - t_all
    R["sklearn_version"] = __import__("sklearn").__version__; R["pandas_version"] = __import__("pandas").__version__
    json.dump(R, open(os.path.join(OUT, "results2.json"), "w"), indent=1)
    log("ALL DONE", round(R["total_seconds"], 1), "s")
