"""Degree heuristics used as references and in the validation score."""
import heapq

import numpy as np


def degree_seeds(G, k):
    return [v for v, _ in sorted(G.degree(), key=lambda x: -x[1])[:k]]


def degree_discount_fast(G, k):
    """Degree discount (Chen et al., KDD 2009) with a lazy heap."""
    n = G.number_of_nodes(); d = np.array([G.degree(v) for v in range(n)], float)
    dd = d.copy(); t = np.zeros(n); inS = np.zeros(n, bool); S = []
    h = [(-dd[v], v) for v in range(n)]; heapq.heapify(h)
    while len(S) < k:
        negv, u = heapq.heappop(h)
        if inS[u] or -negv != dd[u]: continue
        S.append(u); inS[u] = True
        for v in G.neighbors(u):
            if inS[v]: continue
            t[v] += 1; p = 1.0 / max(d[v], 1)
            dd[v] = d[v] - 2 * t[v] - (d[v] - t[v]) * t[v] * p
            heapq.heappush(h, (-dd[v], v))
    return S


def degree_discount_csr(A, k):
    """Degree discount on a CSR adjacency (large graphs)."""
    d = np.diff(A.indptr).astype(float); dd = d.copy(); t = np.zeros(len(d)); inS = np.zeros(len(d), bool); S = []
    h = [(-dd[v], v) for v in range(len(d))]; heapq.heapify(h)
    while len(S) < k:
        negv, u = heapq.heappop(h)
        if inS[u] or -negv != dd[u]: continue
        S.append(u); inS[u] = True
        for v in A.indices[A.indptr[u]:A.indptr[u + 1]]:
            if inS[v]: continue
            t[v] += 1; p = 1.0 / max(d[v], 1); dd[v] = d[v] - 2 * t[v] - (d[v] - t[v]) * t[v] * p; heapq.heappush(h, (-dd[v], v))
    return S


def degree_discount_p(G, k, p=None):
    """Degree discount with one constant propagation probability p (Chen et al., KDD 2009), or p = 1/d(v) per node
    as degree_discount_fast when p is None."""
    n = G.number_of_nodes(); d = np.array([G.degree(v) for v in range(n)], float)
    dd = d.copy(); t = np.zeros(n); inS = np.zeros(n, bool); S = []
    h = [(-dd[v], v) for v in range(n)]; heapq.heapify(h)
    while len(S) < k:
        negv, u = heapq.heappop(h)
        if inS[u] or -negv != dd[u]: continue
        S.append(u); inS[u] = True
        for v in G.neighbors(u):
            if inS[v]: continue
            t[v] += 1; pv = p if p is not None else 1.0 / max(d[v], 1)
            dd[v] = d[v] - 2 * t[v] - (d[v] - t[v]) * t[v] * pv
            heapq.heappush(h, (-dd[v], v))
    return S
