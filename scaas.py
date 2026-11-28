"""SCaaS pipeline: tokenization -> Naive Bayes -> fuzzy k-means -> RBM/DBN.
Pure numpy implementation of the four algorithm steps in the author's algorithm files.
"""
import ast, keyword, os, re
import numpy as np

STOP = set(keyword.kwlist) | {"self", "cls", "args", "kwargs", "none", "true", "false", "the", "of", "and",
        "to", "a", "in", "is", "for", "be", "that", "this", "with", "as", "on", "or", "it", "by", "are", "from",
        "an", "if", "not", "can", "which", "will", "use", "used", "using", "see", "returns", "return"}

# ---------------- Step 1: tokenization ----------------
_camel = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")

def split_identifier(name):
    """Split by special characters (_ and others), camelCase/PascalCase boundaries and digits."""
    out = []
    for part in re.split(r"[^A-Za-z0-9]+", name):
        out += [t.lower() for t in _camel.findall(part)]
    return out

def extract_identifiers(src):
    """Parse a source file and return the identifiers of its class objects
    (classes, functions, arguments, variables, attributes) and its module docstring."""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return None, None
    ids = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            ids.append(n.name)
            if not isinstance(n, ast.ClassDef):
                a = n.args
                ids += [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
        elif isinstance(n, ast.Name):
            ids.append(n.id)
        elif isinstance(n, ast.Attribute):
            ids.append(n.attr)
    return ids, ast.get_docstring(tree)

def tokens_split(ids, mask=()):
    t = [x for i in ids for x in split_identifier(i)]
    return [x for x in t if len(x) > 1 and x not in STOP and x not in mask and not x.isdigit()]

def tokens_raw(ids, mask=()):
    return [i.lower() for i in ids if len(i) > 1 and i.lower() not in STOP and i.lower() not in mask]

def text_tokens(text, mask=()):
    return [x for x in tokens_split(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text), mask)]

# ---------------- corpus helpers ----------------
def build_vocab(docs, min_df=3, max_terms=4000):
    df = {}
    for d in docs:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    terms = [t for t, c in sorted(df.items(), key=lambda x: (-x[1], x[0])) if c >= min_df][:max_terms]
    return {t: i for i, t in enumerate(terms)}

def count_matrix(docs, vocab):
    X = np.zeros((len(docs), len(vocab)))
    for i, d in enumerate(docs):
        for t in d:
            j = vocab.get(t)
            if j is not None:
                X[i, j] += 1
    return X

def tfidf_fit(X):
    df = (X > 0).sum(0)
    return np.log((1 + X.shape[0]) / (1 + df)) + 1.0

def tfidf_apply(X, idf):
    T = np.log1p(X) * idf
    n = np.linalg.norm(T, axis=1, keepdims=True)
    return T / np.maximum(n, 1e-12)

# ---------------- Step 2: Naive Bayes (multinomial, Laplace smoothing) ----------------
class NaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
    def fit(self, X, y, k):
        self.k = k
        cnt = np.vstack([X[y == c].sum(0) for c in range(k)])
        self.logprior = np.log(np.bincount(y, minlength=k) / len(y))
        self.loglik = np.log((cnt + self.alpha) / (cnt.sum(1, keepdims=True) + self.alpha * X.shape[1]))
        return self
    def log_joint(self, X):
        return X @ self.loglik.T + self.logprior
    def predict(self, X):
        return self.log_joint(X).argmax(1)
    def posterior(self, X, scale=50.0):
        """Length-normalised, tempered posterior so that the network input is not saturated."""
        L = self.log_joint(X) - self.logprior
        L = L / np.maximum(X.sum(1, keepdims=True), 1) * scale + self.logprior
        L -= L.max(1, keepdims=True)
        P = np.exp(L)
        return P / P.sum(1, keepdims=True)

# ---------------- Step 3: fuzzy k-means (fuzzy c-means) and hard k-means ----------------
def kmeanspp_centres(X, k, rng):
    C = X[[rng.integers(len(X))]]
    for _ in range(1, k):
        d = ((X[:, None, :] - C[None]) ** 2).sum(2).min(1)
        C = np.vstack([C, X[rng.choice(len(X), p=d / d.sum())]])
    return C

def fuzzy_kmeans(X, k, m=2.0, iters=150, tol=1e-5, seed=0, init="random"):
    """init='random': random degree matrix T (as in the author's algorithm).
    init='kpp': initial centres chosen by k-means++ seeding, then memberships computed from them."""
    rng = np.random.default_rng(seed)
    if init == "kpp":
        U = fuzzy_membership(X, kmeanspp_centres(X, k, rng), m)
    else:
        U = rng.random((X.shape[0], k)); U /= U.sum(1, keepdims=True)  # random degree matrix
    for _ in range(iters):
        W = U ** m
        C = (W.T @ X) / W.sum(0)[:, None]
        U_new = fuzzy_membership(X, C, m)
        if np.abs(U_new - U).max() < tol:
            U = U_new; break
        U = U_new
    return C, U

def fuzzy_membership(X, C, m=2.0):
    d = np.sqrt(((X[:, None, :] - C[None]) ** 2).sum(2)) + 1e-12
    inv = d ** (-2.0 / (m - 1))
    return inv / inv.sum(1, keepdims=True)

def kmeans(X, k, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    C = X[[rng.integers(len(X))]]
    for _ in range(1, k):  # k-means++ seeding
        d = ((X[:, None, :] - C[None]) ** 2).sum(2).min(1)
        C = np.vstack([C, X[rng.choice(len(X), p=d / d.sum())]])
    for _ in range(iters):
        lab = ((X[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
        C2 = np.vstack([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(C, C2): break
        C = C2
    return C, lab

# ---------------- Step 4: RBM (CD-1) and Deep Belief Network ----------------
def sigm(x):
    return 1.0 / (1.0 + np.exp(-x))

class RBM:
    def __init__(self, nv, nh, rng):
        self.W = rng.normal(0, 0.01, (nv, nh)); self.b = np.zeros(nv); self.c = np.zeros(nh); self.rng = rng
    def hidden(self, x):
        return sigm(x @ self.W + self.c)
    def update(self, x1, lr):
        """One contrastive-divergence (CD-1) update, as RBMUpdation in the algorithm file."""
        q1 = self.hidden(x1)
        h1 = (self.rng.random(q1.shape) < q1).astype(float)
        p2 = sigm(h1 @ self.W.T + self.b)
        x2 = (self.rng.random(p2.shape) < p2).astype(float)
        q2 = self.hidden(x2)
        n = len(x1)
        self.W += lr * (x1.T @ q1 - x2.T @ q2) / n
        self.b += lr * (x1 - x2).mean(0)
        self.c += lr * (q1 - q2).mean(0)

class DBN:
    """Greedy layer-wise RBM pre-training (TrainDBN) plus a softmax output layer (the neural network classifier)."""
    def __init__(self, layers, k, epochs=40, lr=0.05, top_epochs=300, top_lr=0.5, seed=0, batch=32, skip=False):
        self.skip = skip
        self.layers, self.k, self.epochs, self.lr = layers, k, epochs, lr
        self.top_epochs, self.top_lr, self.seed, self.batch = top_epochs, top_lr, seed, batch
    def _up(self, X):
        h = X
        for r in self.rbms:
            h = r.hidden(h)
        return np.hstack([X, h]) if self.skip else h
    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.rbms = []; h = X
        for nh in self.layers:
            r = RBM(h.shape[1], nh, rng)
            for _ in range(self.epochs):
                idx = rng.permutation(len(h))
                for s in range(0, len(h), self.batch):
                    r.update(h[idx[s:s + self.batch]], self.lr)
            self.rbms.append(r); h = r.hidden(h)
        h = self._up(X)
        Y = np.eye(self.k)[y]
        self.V = np.zeros((h.shape[1], self.k)); self.a = np.zeros(self.k)
        for _ in range(self.top_epochs):
            Z = h @ self.V + self.a; Z -= Z.max(1, keepdims=True)
            P = np.exp(Z); P /= P.sum(1, keepdims=True)
            G = (P - Y) / len(h)
            self.V -= self.top_lr * (h.T @ G + 1e-4 * self.V); self.a -= self.top_lr * G.sum(0)
        return self
    def predict(self, X):
        return (self._up(X) @ self.V + self.a).argmax(1)

# ---------------- metrics ----------------
def accuracy(y, p): return float((y == p).mean())

def macro_f1(y, p, k):
    f = []
    for c in range(k):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))

def contingency(y, lab):
    ky, kl = y.max() + 1, lab.max() + 1
    M = np.zeros((ky, kl))
    for a, b in zip(y, lab): M[a, b] += 1
    return M

def purity(y, lab): return float(contingency(y, lab).max(0).sum() / len(y))

def nmi(y, lab):
    M = contingency(y, lab); n = M.sum(); pij = M / n
    pi, pj = pij.sum(1), pij.sum(0)
    nz = pij > 0
    mi = (pij[nz] * np.log(pij[nz] / (pi[:, None] * pj[None])[nz])).sum()
    hi = -(pi[pi > 0] * np.log(pi[pi > 0])).sum(); hj = -(pj[pj > 0] * np.log(pj[pj > 0])).sum()
    return float(mi / ((hi + hj) / 2)) if hi + hj > 0 else 0.0

def ari(y, lab):
    M = contingency(y, lab); n = M.sum()
    c2 = lambda x: x * (x - 1) / 2
    s = c2(M).sum(); a = c2(M.sum(1)).sum(); b = c2(M.sum(0)).sum(); e = a * b / c2(n)
    return float((s - e) / ((a + b) / 2 - e))

def stratified_folds(y, n_splits, seed):
    rng = np.random.default_rng(seed); folds = [[] for _ in range(n_splits)]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        for i, j in enumerate(idx): folds[i % n_splits].append(j)
    return [np.array(sorted(f)) for f in folds]
