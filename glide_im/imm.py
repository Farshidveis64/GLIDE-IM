"""IMM (Tang, Shi and Xiao, SIGMOD 2015) for the small training graphs, used as the solver teacher of the training
ablation (scripts/train.py --teacher imm). RR sets as in the official code: IC with in-edge probability 1/d(v)
(weighted cascade, the training IC), LT with one uniformly chosen in-neighbour per node (live-edge form of LT with
uniform in-weights and thresholds U[0, 1]; the training LT draws thresholds from U[0.3, 0.6], so there the solver
optimizes a different, submodular objective). Sampling phase with eps = 0.1 and l = 1, greedy coverage; returns the
seeds in greedy order. Needs numba (pip install numba)."""
import math

import numpy as np

try:
    from numba import njit
except ImportError as exc:                       # pragma: no cover
    raise ImportError('the IMM teacher needs numba: pip install numba') from exc


@njit(cache=True)
def _gen_rr(indptr, idx, pin, model, num, seed, flat, offs, cnt, L):
    """Append up to num RR sets; stops early (ok=False) when flat or offs is full. Returns (cnt, L, ok)."""
    np.random.seed(seed)
    n = len(indptr) - 1
    visited = np.zeros(n, np.int64); mark = 0
    queue = np.empty(n, np.int64)
    for t in range(num):
        if cnt + 1 >= len(offs):
            return cnt, L, False
        mark += 1
        v0 = np.random.randint(n)
        qt = 0
        if model == 0:
            qh = 0; queue[qt] = v0; qt += 1; visited[v0] = mark
            while qh < qt:
                v = queue[qh]; qh += 1
                for e in range(indptr[v], indptr[v + 1]):
                    u = idx[e]
                    if visited[u] != mark and np.random.random() <= pin[e]:
                        visited[u] = mark; queue[qt] = u; qt += 1
        else:
            v = v0; visited[v] = mark; queue[qt] = v; qt += 1
            while True:
                d = indptr[v + 1] - indptr[v]
                if d == 0:
                    break
                u = idx[indptr[v] + np.random.randint(d)]
                if visited[u] == mark:
                    break
                visited[u] = mark; queue[qt] = u; qt += 1; v = u
        if L + qt > len(flat):
            return cnt, L, False
        for a in range(qt):
            flat[L + a] = queue[a]
        L += qt
        cnt += 1
        offs[cnt] = L
    return cnt, L, True


@njit(cache=True)
def _greedy_cover(n, flat, offs, cnt, k):
    deg = np.zeros(n, np.int64)
    for i in range(offs[cnt]):
        deg[flat[i]] += 1
    ptr = np.zeros(n + 1, np.int64)
    for v in range(n):
        ptr[v + 1] = ptr[v] + deg[v]
    fill = ptr[:-1].copy(); inv = np.empty(offs[cnt], np.int64)
    for s in range(cnt):
        for i in range(offs[s], offs[s + 1]):
            v = flat[i]; inv[fill[v]] = s; fill[v] += 1
    covered = np.zeros(cnt, np.bool_); chosen = np.zeros(n, np.bool_); S = np.empty(k, np.int64); cov = 0
    for j in range(k):
        best = -1; bv = -1
        for v in range(n):
            if not chosen[v] and deg[v] > best:
                best = deg[v]; bv = v
        S[j] = bv; chosen[bv] = True; cov += deg[bv]
        for a in range(ptr[bv], ptr[bv + 1]):
            s = inv[a]
            if not covered[s]:
                covered[s] = True
                for i in range(offs[s], offs[s + 1]):
                    deg[flat[i]] -= 1
    return S, cov


class _Store:
    def __init__(self, n):
        self.flat = np.empty(max(1 << 16, 64 * n), np.int64)
        self.offs = np.zeros(1 << 14, np.int64)
        self.cnt = 0; self.L = 0

    def extend(self, indptr, idx, pin, model, num, seed):
        target = self.cnt + num
        while self.cnt < target:
            cnt, L, ok = _gen_rr(indptr, idx, pin, model, target - self.cnt, seed, self.flat, self.offs, self.cnt, self.L)
            self.cnt, self.L = cnt, L
            seed += 1
            if not ok:
                if self.L + len(indptr) > len(self.flat) - 1:
                    self.flat = np.concatenate([self.flat, np.empty(len(self.flat), np.int64)])
                if self.cnt + 2 >= len(self.offs):
                    self.offs = np.concatenate([self.offs, np.zeros(len(self.offs), np.int64)])
        return seed


def _logcnk(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def imm(indptr, idx, pin, model, k, seed, eps=0.1, ell=1.0):
    """IMM on a graph in CSR form (rows = nodes, entries = in-neighbours). model 0: IC, 1: LT. Seeds in greedy order."""
    n = len(indptr) - 1
    if k >= n:
        return list(range(n))
    ell = ell * (1 + math.log(2) / math.log(n)); epsp = math.sqrt(2) * eps
    lc = _logcnk(n, k)
    lam_p = (2 + 2 / 3 * epsp) * (lc + ell * math.log(n) + math.log(max(math.log2(n), 1.0))) * n / epsp ** 2
    alpha = math.sqrt(ell * math.log(n) + math.log(2))
    beta = math.sqrt((1 - 1 / math.e) * (lc + ell * math.log(n) + math.log(2)))
    lam_s = 2 * n * ((1 - 1 / math.e) * alpha + beta) ** 2 / eps ** 2
    st = _Store(n); sd = seed; LB = 1.0
    for i in range(1, max(2, int(math.log2(n)))):
        x = n / 2 ** i; th = int(math.ceil(lam_p / x))
        if th > st.cnt:
            sd = st.extend(indptr, idx, pin, model, th - st.cnt, sd + 1)
        S, cov = _greedy_cover(n, st.flat, st.offs, st.cnt, k)
        if n * cov / st.cnt >= (1 + epsp) * x:
            LB = n * cov / st.cnt / (1 + epsp)
            break
    th = int(math.ceil(lam_s / LB))
    if th > st.cnt:
        sd = st.extend(indptr, idx, pin, model, th - st.cnt, sd + 1)
    S, cov = _greedy_cover(n, st.flat, st.offs, st.cnt, k)
    return [int(v) for v in S]


def imm_on_graph(g, model, k, seed):
    """IMM seeds (greedy order) on a glide_im.diffusion.Graph g (symmetric adjacency) for model 'IC' or 'LT'."""
    A = g.A.tocsr()
    indptr = A.indptr.astype(np.int64); idx = A.indices.astype(np.int64)
    d = np.diff(indptr).astype(float)
    pin = 1.0 / np.maximum(np.repeat(d, np.diff(indptr)), 1)     # in-edge u -> v (row v): 1 / d(v)
    return imm(indptr, idx, pin, 0 if model == 'IC' else 1, int(k), int(seed))
