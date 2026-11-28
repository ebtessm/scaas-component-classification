![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24636434.svg)

DOI: [10.5281/zenodo.24636434](https://doi.org/10.5281/zenodo.24636434)

# SCaaS component organization and retrieval: experiment code

Code for the empirical study "AI-Assisted/Lightweight Offline Organization and Retrieval of Reusable Software Components" (Ebtessam Desouky). Everything runs on one CPU core with no network, except the one-time download of the bge-small-en-v1.5 model for the optional embedding baseline.

## What is here
| File | Purpose |
|---|---|
| `scaas.py` | Identifier tokenizer (sub-word splitting), TF-IDF, Naive Bayes, fuzzy k-means, RBM / deep belief network (DBN), metrics |
| `experiments.py` | Corpora A (Python stdlib) and B (SciPy): 5-fold x 3 cross-validation, clustering, retrieval |
| `experiments2.py` | All four corpora (adds C = pandas, D = scikit-learn): per-fold values, ablations, Wilcoxon tests, sweeps |
| `nb_extra.py` | Per-domain Naive Bayes metrics and confusion matrices |
| `diagnostics.py` | Fuzzy-membership sharpness and fusion-DBN diagnostics |
| `bge_experiment.py` | Offline embedding baseline (Table 5): bge-small-en-v1.5 + logistic regression |
| `results/`, `results2/`, `results_bge/` | Output of the runs described below |

## Corpora

`corpora/` holds the 707 component files used in every experiment: unmodified copies of Python 3.10.12 standard-library modules, SciPy 1.15.3, pandas 2.3.3 and scikit-learn 1.7.2, with a manifest of SHA-256 hashes and the upstream license file for each library. See `corpora/README.md` for the sampling rules and the file counts per domain.

```
python corpora/verify_corpora.py     # check all 707 files against corpora/MANIFEST.csv
```

## Environment used for the reported numbers
Python 3.10.12, numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, SciPy 1.15.3 (the paper does not state the SciPy version; corpus sizes match the paper with 1.15.3). The corpora are built from the installed library source (Python standard library, SciPy, pandas, scikit-learn), so other versions can change the file sets and therefore the numbers. Test directories are excluded; the package is the domain label.

## Run
```
pip install -r requirements.txt
python experiments.py results            # corpora A and B (about 4 min)
python experiments2.py results2          # all four corpora, ablations, tests (about 8 to 13 min)
python nb_extra.py                       # per-domain metrics, confusion matrices
python diagnostics.py                    # diagnostics
python bge_experiment.py results_bge     # embedding baseline (downloads the model once)
```
Fixed seeds are set in the code; results are deterministic for a given environment.

## Reproduction check
Re-running `experiments.py` and `experiments2.py` in the environment above reproduced all saved numbers from the original run (2,224 values in `results2.json` and 374 in `results.json`; only wall-clock times differ). The bge baseline reproduces the mean accuracies in Table 5. The Wilcoxon p-values in `results_bge.json` are given with unrounded per-fold values (`wilcoxon_p`, used in the paper: 0.0015, 0.0039, 0.177, 0.059) and, for reference, with an older convention that rounded the Naive Bayes per-fold accuracies to 4 decimals (`wilcoxon_p_paper_convention`). Both give the same conclusion at 0.05: significant on A and B, not significant on C and D.

## Limits
The DBN hyper-parameters were chosen on one fold of corpus A that is part of the evaluation (stated in the paper). Folds overlap across repetitions, so fold results are not independent.

## License
MIT for the code in this repository, see `LICENSE`. The files under `corpora/` keep their own upstream licenses; see `corpora/README.md`.
