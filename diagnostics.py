"""Diagnostics reported in Section 5.5: sharpness of fuzzy memberships and activity of the plain fusion DBN."""
import json, numpy as np, experiments as E, scaas as S
out = {}
for name, comps in E.corpora().items():
    doms, y, docs = E.prep(comps); k = len(doms)
    vocab = S.build_vocab(docs); X = S.count_matrix(docs, vocab); T = S.tfidf_apply(X, S.tfidf_fit(X))
    U_, s, Vt = np.linalg.svd(T, full_matrices=False); d = {}
    for dim in (20, 50):
        Z = T @ Vt[:dim].T; Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        for init in ("random", "kpp"):
            for m in (1.2, 1.5, 2.0, 3.0):
                _, U = S.fuzzy_kmeans(Z, k, m, seed=0, init=init)
                d[f"svd{dim}_{init}_m{m}"] = {"mean_max_membership": float(U.max(1).mean()), "uniform_value": 1.0 / k}
    # plain DBN on fused features, one fold: spread of the hidden activations
    folds = S.stratified_folds(y, 5, E.SEED); te = folds[0]; tr = np.concatenate(folds[1:])
    vocab, Xtr, Xte, Ttr, Tte = E.fold_features(docs, y, tr, te, k, 0); ytr = y[tr]
    post = np.zeros((len(tr), k)); inner = S.stratified_folds(ytr, 5, 100)
    for g in range(5):
        itr = np.concatenate([inner[h] for h in range(5) if h != g])
        post[inner[g]] = S.NaiveBayes().fit(Xtr[itr], ytr[itr], k).posterior(Xtr[inner[g]])
    m = S.DBN([48, 24], k, seed=0, **E.DBN_KW).fit(post, ytr)
    H = m.rbms[0].hidden(post)
    d["plain_fusion_dbn_first_layer_hidden"] = {"mean": float(H.mean()), "std_over_components": float(H.std(0).mean()),
        "train_acc": S.accuracy(ytr, m.predict(post)), "oof_posterior_argmax_acc": float((post.argmax(1) == ytr).mean())}
    out[name] = d
json.dump(out, open("results/diagnostics.json", "w"), indent=1); print(json.dumps(out, indent=1))
