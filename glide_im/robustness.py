"""Protocol of the robustness experiment: seeds are chosen on an observed graph G_obs (edges of the true graph hidden
with rate q-, spurious edges added with rate q+) and scored on the true graph G with the evaluator of HIM's IC and LT
protocols (IC: one probability 1/deg(e[1]) per stored edge, both directions; LT: unweighted fraction of active
neighbours >= a threshold drawn from U[0.5, 0.9] per simulation). Includes degree discount, top degree and IMM
(eps = 0.5, l = 1) on G_obs as reference methods. Needs numba (pip install numba)."""
import heapq
import math

import numpy as np

try:
    from numba import njit
except ImportError as exc:                       # pragma: no cover
    raise ImportError('the robustness experiment needs numba: pip install numba') from exc

SETTINGS = [(0.0, 0.0), (0.1, 0.0), (0.2, 0.0), (0.3, 0.0), (0.0, 0.1), (0.2, 0.1)]   # (q-, q+)


def csr_from_edges(n, E, p=None):
    """Symmetric CSR (indptr, indices, per-entry probabilities) of an undirected edge list."""
    if len(E) == 0:
        return np.zeros(n + 1, np.int64), np.zeros(0, np.int64), np.zeros(0)
    u = np.concatenate([E[:, 0], E[:, 1]]); v = np.concatenate([E[:, 1], E[:, 0]])
    pp = np.concatenate([p, p]) if p is not None else np.ones(len(u))
    o = np.lexsort((v, u)); u, v, pp = u[o], v[o], pp[o]
    indptr = np.zeros(n + 1, np.int64); np.add.at(indptr, u + 1, 1); indptr = np.cumsum(indptr)
    return indptr, v.astype(np.int64), pp


@njit(cache=True)
def sim_ic(indptr, idx, pr, seeds, R, seed):
    np.random.seed(seed); n = len(indptr) - 1; out = np.empty(R)
    act = np.zeros(n, np.int32); stamp = 0
    front = np.empty(n, np.int64); nxt = np.empty(n, np.int64)
    for r in range(R):
        stamp += 1; nf = 0; tot = 0
        for s in seeds:
            if act[s] != stamp: act[s] = stamp; front[nf] = s; nf += 1; tot += 1
        while nf > 0:
            nn = 0
            for a in range(nf):
                u = front[a]
                for e in range(indptr[u], indptr[u + 1]):
                    v = idx[e]
                    if act[v] != stamp and np.random.random() <= pr[e]:
                        act[v] = stamp; nxt[nn] = v; nn += 1; tot += 1
            for a in range(nn): front[a] = nxt[a]
            nf = nn
        out[r] = tot
    return out


@njit(cache=True)
def sim_lt(indptr, idx, seeds, R, seed, lo, hi):
    np.random.seed(seed); n = len(indptr) - 1; out = np.empty(R)
    deg = np.empty(n)
    for i in range(n): deg[i] = indptr[i + 1] - indptr[i]
    for r in range(R):
        th = lo + (hi - lo) * np.random.random(n)
        act = np.zeros(n, np.bool_)
        for s in seeds: act[s] = True
        while True:
            new = np.zeros(n, np.bool_); changed = False
            for v in range(n):
                if act[v] or deg[v] == 0: continue
                c = 0
                for e in range(indptr[v], indptr[v + 1]):
                    if act[idx[e]]: c += 1
                if c / deg[v] >= th[v]: new[v] = True; changed = True
            if not changed: break
            for v in range(n):
                if new[v]: act[v] = True
        out[r] = act.sum()
    return out


@njit(cache=True)
def _gen_rr(indptr, idx, pin, model, num, seed, flat, offs, start_count, start_len):
    """Append num RR sets; returns the new (count, length). model 0: IC (pin = probability of the in-edge),
    1: LT (one uniformly chosen in-neighbour)."""
    np.random.seed(seed); n = len(indptr) - 1
    visited = np.zeros(n, np.int64); mark = 0
    queue = np.empty(n, np.int64)
    cnt = start_count; L = start_len
    for t in range(num):
        mark += 1; v0 = np.random.randint(n)
        if model == 0:
            qh = 0; qt = 0; queue[qt] = v0; qt += 1; visited[v0] = mark
            while qh < qt:
                v = queue[qh]; qh += 1
                for e in range(indptr[v], indptr[v + 1]):
                    u = idx[e]
                    if visited[u] != mark and np.random.random() <= pin[e]:
                        visited[u] = mark; queue[qt] = u; qt += 1
            for a in range(qt): flat[L + a] = queue[a]
            L += qt
        else:
            v = v0; visited[v] = mark; qt = 0; queue[qt] = v; qt += 1
            while True:
                d = indptr[v + 1] - indptr[v]
                if d == 0: break
                u = idx[indptr[v] + np.random.randint(d)]
                if visited[u] == mark: break
                visited[u] = mark; queue[qt] = u; qt += 1; v = u
            for a in range(qt): flat[L + a] = queue[a]
            L += qt
        cnt += 1; offs[cnt] = L
    return cnt, L


@njit(cache=True)
def _greedy_cover(n, flat, offs, cnt, k):
    deg = np.zeros(n, np.int64)
    for i in range(offs[cnt]): deg[flat[i]] += 1
    ptr = np.zeros(n + 1, np.int64)
    for v in range(n): ptr[v + 1] = ptr[v] + deg[v]
    fill = ptr[:-1].copy(); inv = np.empty(offs[cnt], np.int64)
    for s in range(cnt):
        for i in range(offs[s], offs[s + 1]):
            v = flat[i]; inv[fill[v]] = s; fill[v] += 1
    covered = np.zeros(cnt, np.bool_); chosen = np.zeros(n, np.bool_); S = np.empty(k, np.int64); cov = 0
    for j in range(k):
        best = -1; bv = -1
        for v in range(n):
            if not chosen[v] and deg[v] > best: best = deg[v]; bv = v
        S[j] = bv; chosen[bv] = True; cov += deg[bv]
        for a in range(ptr[bv], ptr[bv + 1]):
            s = inv[a]
            if not covered[s]:
                covered[s] = True
                for i in range(offs[s], offs[s + 1]): deg[flat[i]] -= 1
    return S, cov


def _logcnk(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def imm(indptr, idx, pin, model, k, seed, eps=0.5, ell=1.0):
    """IMM (Tang, Shi and Xiao, SIGMOD 2015) on a CSR graph; model 0: IC, 1: LT. Returns (seeds, number of RR sets)."""
    n = len(indptr) - 1; ell = ell * (1 + math.log(2) / math.log(n)); epsp = math.sqrt(2) * eps
    lc = _logcnk(n, k)
    lam_p = (2 + 2 / 3 * epsp) * (lc + ell * math.log(n) + math.log(math.log2(n))) * n / epsp ** 2
    alpha = math.sqrt(ell * math.log(n) + math.log(2)); beta = math.sqrt((1 - 1 / math.e) * (lc + ell * math.log(n) + math.log(2)))
    lam_s = 2 * n * ((1 - 1 / math.e) * alpha + beta) ** 2 / eps ** 2
    cap = 60_000_000
    flat = np.empty(cap, np.int64); offs = np.zeros(4_000_000, np.int64); cnt = 0; L = 0; LB = 1.0; sd = seed
    for i in range(1, int(math.log2(n))):
        x = n / 2 ** i; th = int(math.ceil(lam_p / x))
        if th > cnt:
            sd += 1; cnt, L = _gen_rr(indptr, idx, pin, model, th - cnt, sd, flat, offs, cnt, L)
        S, cov = _greedy_cover(n, flat, offs, cnt, k)
        if n * cov / cnt >= (1 + epsp) * x:
            LB = n * cov / cnt / (1 + epsp); break
    th = int(math.ceil(lam_s / LB))
    if th > cnt:
        sd += 1; cnt, L = _gen_rr(indptr, idx, pin, model, th - cnt, sd, flat, offs, cnt, L)
    S, cov = _greedy_cover(n, flat, offs, cnt, k)
    return [int(v) for v in S], cnt


def degree_discount(indptr, idx, k):
    """Degree discount (Chen et al., KDD 2009) with p = 1/d(v) on a CSR graph."""
    n = len(indptr) - 1; d = np.diff(indptr).astype(float); dd = d.copy(); t = np.zeros(n); sel = np.zeros(n, bool); S = []
    h = [(-dd[v], v) for v in range(n)]; heapq.heapify(h)
    while len(S) < k:
        negv, u = heapq.heappop(h)
        if sel[u] or -negv != dd[u]: continue
        S.append(int(u)); sel[u] = True
        for e in range(indptr[u], indptr[u + 1]):
            v = idx[e]
            if sel[v]: continue
            t[v] += 1; p = 1.0 / max(d[v], 1)
            dd[v] = d[v] - 2 * t[v] - (d[v] - t[v]) * t[v] * p; heapq.heappush(h, (-dd[v], v))
    return S


def top_degree(indptr, k):
    d = np.diff(indptr); n = len(d)
    return [int(v) for v in np.lexsort((np.arange(n), -d))[:k]]


def observe_edges(E, n, qm, qp, rng):
    """G_obs: every edge of E hidden with probability qm, then qp * |E| spurious edges proposed, alternately random
    pairs and closed wedges (triadic closure), duplicates and self-loops skipped."""
    keep = rng.random(len(E)) >= qm; H = [tuple(e) for e in E[keep]]
    S = set((min(a, b), max(a, b)) for a, b in H)
    nb = [[] for _ in range(n)]
    for a, b in H: nb[a].append(b); nb[b].append(a)
    add = int(qp * len(E))
    for i in range(add):
        if i % 2 == 0:
            u, v = int(rng.integers(n)), int(rng.integers(n))
        else:
            u = int(rng.integers(n))
            if len(nb[u]) < 2: continue
            u, v = rng.choice(nb[u], 2, replace=False); u, v = int(u), int(v)
        if u != v and (min(u, v), max(u, v)) not in S:
            S.add((min(u, v), max(u, v))); nb[u].append(v); nb[v].append(u)
    return np.array(sorted(S), np.int64).reshape(-1, 2)
