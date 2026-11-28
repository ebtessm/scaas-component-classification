# Evaluation corpora

The 707 Python files used as components in the experiments. Each file is an unmodified copy of a source file from one of four open-source libraries.

| Directory | Library | Version | Files | Domains |
|---|---|---|---|---|
| `python-stdlib-3.10.12` | CPython standard library | 3.10.12 | 222 | 8 |
| `scipy-1.15.3` | SciPy | 1.15.3 | 283 | 12 |
| `pandas-2.3.3` | pandas | 2.3.3 | 111 | 10 |
| `scikit-learn-1.7.2` | scikit-learn | 1.7.2 | 91 | 7 |

A component is one `.py` file. The domain label is the package or sub-package that the file belongs to.

## How the files were sampled

The lists come from `collect()` in `experiments.py` and `collect2()` in `experiments2.py`:

1. Walk each domain directory, skipping `tests`, `test`, `__pycache__` and `_build_utils`.
2. Sort the `.py` files, then shuffle them with `random.Random(2026)`.
3. Keep a file only if the identifier extractor returns at least 15 distinct identifiers.
4. Stop at 60 files per domain, then drop any domain left with fewer than 8 files.

One shuffle generator runs across all domains, in the order the code lists them, so the sample depends on the exact file set of each library version. Install the versions pinned in `requirements.txt` and run the collection code to rebuild the same list.

## Files per domain

**python-stdlib-3.10.12** (222 files)

| Domain | Files |
|---|---|
| asyncio | 29 |
| email | 21 |
| multiprocessing | 22 |
| xml | 17 |
| importlib | 16 |
| unittest | 12 |
| distutils | 47 |
| lib2to3 | 58 |

**scipy-1.15.3** (283 files)

| Domain | Files |
|---|---|
| fft | 11 |
| integrate | 20 |
| interpolate | 15 |
| io | 14 |
| linalg | 24 |
| ndimage | 9 |
| optimize | 60 |
| signal | 17 |
| sparse | 38 |
| spatial | 8 |
| special | 24 |
| stats | 43 |

**pandas-2.3.3** (111 files)

| Domain | Files |
|---|---|
| array_algos | 8 |
| arrays | 26 |
| computation | 10 |
| dtypes | 9 |
| groupby | 8 |
| indexes | 13 |
| internals | 8 |
| reshape | 8 |
| excel | 9 |
| formats | 12 |

**scikit-learn-1.7.2** (91 files)

| Domain | Files |
|---|---|
| cluster | 12 |
| datasets | 13 |
| decomposition | 11 |
| ensemble | 13 |
| linear_model | 18 |
| metrics | 15 |
| neighbors | 9 |

## Licenses

These files are not covered by the MIT license of this repository. Each corpus directory carries the upstream license file.

| Corpus | License | License file |
|---|---|---|
| CPython standard library 3.10.12 | PSF License Agreement | `LICENSE.txt` |
| SciPy 1.15.3 | BSD 3-Clause | `LICENSE.txt` |
| pandas 2.3.3 | BSD 3-Clause | `LICENSE` |
| scikit-learn 1.7.2 | BSD 3-Clause | `COPYING` |

All four licenses allow redistribution of source code as long as the copyright notice and the license text stay with it. The files are byte-for-byte copies, so the headers inside them are unchanged. Some of those headers carry third-party copyright lines, for example R. Oudkerk in `multiprocessing`, Peter J. Verveer in `scipy.ndimage` and Fredrik Lundh in `xml.etree`.

## Check the copies

```
python corpora/verify_corpora.py
```

`MANIFEST.csv` lists every file with its corpus, domain, line count and SHA-256. The script compares each file with its hash and exits non-zero if anything differs.
