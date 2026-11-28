"""Offline embedding baseline (paper Table 5): bge-small-en-v1.5 (ONNX, CPU) + multinomial
logistic regression (C=10), evaluated on the same 15 stratified folds as Naive Bayes.
Run from this folder:  python bge_experiment.py results_bge
The model files are downloaded once from Hugging Face (BAAI/bge-small-en-v1.5)."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) )
import scaas as S
import experiments as E
import experiments2 as E2

OUT = sys.argv[1] if len(sys.argv) > 1 else "results_bge"
os.makedirs(OUT, exist_ok=True)
log = lambda *a: print(*a, flush=True)

def load_model():
    from fastembed import TextEmbedding   # ONNX runtime, CPU, BAAI/bge-small-en-v1.5
    return TextEmbedding("BAAI/bge-small-en-v1.5")

def embed(model, texts):
    Z = np.array(list(model.embed(texts, batch_size=16)))
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)

if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression
    from scipy import stats as st
    model = load_model()
    allc = dict(E.corpora()); allc.update(E2.new_corpora())
    R = {"seed": E.SEED, "repeats": E.REPEATS, "folds": E.FOLDS, "model": "BAAI/bge-small-en-v1.5", "corpora": {}}
    for name, comps in allc.items():
        doms, y, docs = E.prep(comps, True); k = len(doms)
        texts = [" ".join(d)[:6000] for d in docs]
        t0 = time.time(); Z = embed(model, texts)
        per_file = (time.time() - t0) / len(texts)
        acc_nb, acc_bge = [], []
        for rep in range(E.REPEATS):
            folds = S.stratified_folds(y, E.FOLDS, E.SEED + rep)
            for f in range(E.FOLDS):
                te = folds[f]; tr = np.concatenate([folds[g] for g in range(E.FOLDS) if g != f])
                vocab, Xtr, Xte, Ttr, Tte = E.fold_features(docs, y, tr, te, k, rep)
                nb = S.NaiveBayes().fit(Xtr, y[tr], k); acc_nb.append(S.accuracy(y[te], nb.predict(Xte)))
                lr = LogisticRegression(C=10, max_iter=2000).fit(Z[tr], y[tr])
                acc_bge.append(S.accuracy(y[te], lr.predict(Z[te])))
        d = np.array(acc_nb) - np.array(acc_bge)
        p = float(st.wilcoxon(acc_bge, acc_nb).pvalue) if np.any(d != 0) else 1.0
        # Paper convention (Table 5): NB per-fold accuracies as stored in results2.json (rounded to 4 decimals), bge unrounded.
        p_paper = float(st.wilcoxon(acc_bge, [round(a, 4) for a in acc_nb]).pvalue)
        R["corpora"][name] = {"n": len(comps), "nb": E.mean_sd(acc_nb), "bge_lr": E.mean_sd(acc_bge), "wilcoxon_p": p, "wilcoxon_p_paper_convention": p_paper,
                              "seconds_per_file": per_file, "acc_nb_raw": acc_nb, "acc_bge_raw": acc_bge}
        log(name, "NB %.3f±%.3f  bge %.3f±%.3f  p=%.3g (paper convention %.3g)  %.2fs/file" % (*E.mean_sd(acc_nb), *E.mean_sd(acc_bge), p, p_paper, per_file))
    json.dump(R, open(os.path.join(OUT, "results_bge.json"), "w"), indent=1)
    log("DONE")
