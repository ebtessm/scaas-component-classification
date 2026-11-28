"""Per-domain NB metrics and average confusion matrices (cheap, NB only)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "")
import scaas as S, experiments as E, experiments2 as X

out = {}
allc = dict(E.corpora()); allc.update(X.new_corpora())
for name, comps in allc.items():
    doms, y, docs = E.prep(comps, True); k = len(doms)
    per_dom = {d: {"tp":0,"fp":0,"fn":0,"support":0} for d in doms}
    conf = np.zeros((k,k))
    for rep in range(E.REPEATS):
        folds = S.stratified_folds(y, E.FOLDS, E.SEED+rep)
        for f in range(E.FOLDS):
            te = folds[f]; tr = np.concatenate([folds[g] for g in range(E.FOLDS) if g != f])
            vocab, Xtr, Xte, Ttr, Tte = E.fold_features(docs, y, tr, te, k, rep)
            p = S.NaiveBayes().fit(Xtr, y[tr], k).predict(Xte)
            for a,b in zip(y[te], p): conf[a,b]+=1
            for c in range(k):
                d = doms[c]
                per_dom[d]["tp"] += int(((p==c)&(y[te]==c)).sum())
                per_dom[d]["fp"] += int(((p==c)&(y[te]!=c)).sum())
                per_dom[d]["fn"] += int(((p!=c)&(y[te]==c)).sum())
                per_dom[d]["support"] += int((y[te]==c).sum())
    rows = {}
    for d, v in per_dom.items():
        prec = v["tp"]/max(v["tp"]+v["fp"],1); rec = v["tp"]/max(v["tp"]+v["fn"],1)
        f1 = 0 if prec+rec==0 else 2*prec*rec/(prec+rec)
        rows[d] = {"precision": round(prec,3), "recall": round(rec,3), "f1": round(f1,3),
                   "support_per_fold_avg": round(v["support"]/(E.REPEATS*E.FOLDS),1)}
    out[name] = {"domains": rows, "confusion": (conf/(E.REPEATS*E.FOLDS)).round(2).tolist(), "dom_order": doms}
    print(name, "done", flush=True)
json.dump(out, open("results2/nb_extra.json","w"), indent=1)
print("EXTRA DONE")
