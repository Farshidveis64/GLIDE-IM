"""Evaluator of the published DeepIM / DeepSN / SIMBA values: vectorized re-implementation of the ndlib 5.1 models
driven as in SIMBA's utils.diffusion_evaluation (iteration_bunch(100), i.e. 99 synchronous updates; removed IC nodes
counted as infected). Used for the benchmark of DeepIM and DeepSN (500 runs; 100 on Digg).
IC : ndlib IndependentCascadesModel with edge threshold 1/deg(e[1]) for every edge e of G.edges(), used in both
     directions (undirected graph); each newly active node tries each inactive neighbour once.
LT : ndlib ThresholdModel, thresholds U[0.3,0.6], unweighted fraction of infected neighbours, synchronous.
SIS: ndlib SISModel, beta = lambda = 0.001, tp_rate = 1, 99 synchronous updates, final infected count."""
import numpy as np, scipy.sparse as sp, networkx as nx

class PubGraph:
    def __init__(self, G):
        n = G.number_of_nodes(); self.n = n
        deg = np.array([G.degree(v) for v in range(n)], dtype=np.float64)
        E = np.array(list(G.edges()), dtype=np.int64).reshape(-1, 2)
        p = 1.0 / np.maximum(deg[E[:, 1]], 1)                     # threshold of edge (e0,e1) = 1/deg(e1)
        self.src = np.r_[E[:, 0], E[:, 1]]; self.dst = np.r_[E[:, 1], E[:, 0]]; self.p = np.r_[p, p]
        A = sp.csr_matrix((np.ones(len(self.src), np.float32), (self.src, self.dst)), shape=(n, n))
        self.AT = A.T.tocsr(); self.deg = deg

def ic(g, S, R, rng, T=99):
    out = np.zeros(R)
    for a in range(0, R, max(1, int(4e7 // max(len(g.src), g.n)))):
        b = min(R, a + max(1, int(4e7 // max(len(g.src), g.n)))); r = b - a
        act = np.zeros((r, g.n), bool); act[:, S] = True; fr = act.copy()
        for _ in range(T):
            if not fr.any(): break
            m = fr[:, g.src] & ~act[:, g.dst]
            rows, e = np.nonzero(m)
            hit = rng.random(len(e)) <= g.p[e]
            new = np.zeros((r, g.n), bool); new[rows[hit], g.dst[e[hit]]] = True
            new &= ~act; act |= new; fr = new
        out[a:b] = act.sum(1)
    return out

def lt(g, S, R, rng, T=99):
    out = np.zeros(R); chunk = max(1, int(4e7 // g.n))
    for a in range(0, R, chunk):
        b = min(R, a + chunk); r = b - a
        th = rng.uniform(0.3, 0.6, size=(r, g.n)); act = np.zeros((r, g.n), bool); act[:, S] = True
        for _ in range(T):
            infl = (g.AT @ act.T.astype(np.float32)).T / np.maximum(g.deg, 1)
            new = (~act) & (infl >= th) & (g.deg > 0)
            if not new.any(): break
            act |= new
        out[a:b] = act.sum(1)
    return out

def sis(g, S, R, rng, T=99, beta=0.001, lam=0.001):
    out = np.zeros(R); chunk = max(1, int(4e7 // g.n))
    for a in range(0, R, chunk):
        b = min(R, a + chunk); r = b - a
        I = np.zeros((r, g.n), bool); I[:, S] = True
        for _ in range(T):
            c = (g.AT @ I.T.astype(np.float32)).T; ev = rng.random((r, g.n))
            inf = (~I) & (ev < 1 - (1 - beta) ** c); rec = I & (ev < lam)
            I = (I | inf) & ~rec
        out[a:b] = I.sum(1)
    return out

PSIM = {'IC': ic, 'LT': lt, 'SIS': sis}
