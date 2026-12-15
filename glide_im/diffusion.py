"""Diffusion simulators used for training, activation estimates and evaluation. Vectorized re-implementation of the
models in DeepSN's diffusion_models.py (github.com/Aselahp/DeepSN), which DeepIM and DeepSN use for their results.
IC : weighted cascade p(u,v) = 1/indeg(v), runs until no new activation.
LT : thresholds U[0.3,0.6], in-edge weights normalized to sum 1, synchronous, until no change.
SIS: beta = gamma = 0.001, synchronous, <= 200 iterations, stop after 20 unchanged infected counts."""
import numpy as np
import scipy.sparse as sp


class Graph:
    def __init__(self, A):
        A = sp.csr_matrix(A, dtype=np.float32); A.data[:] = 1.0
        A.setdiag(0); A.eliminate_zeros()
        self.A = A; self.n = A.shape[0]
        self.deg = np.asarray(A.sum(0)).ravel()            # in-degree
        coo = A.tocoo(); self.src, self.dst = coo.row.astype(np.int64), coo.col.astype(np.int64)
        self.p = 1.0 / np.maximum(self.deg[self.dst], 1)
        self.AT = A.T.tocsr()


def _chunks(R, n, E):
    per = max(1, int(4e7 // max(E, n)))
    for a in range(0, R, per):
        yield a, min(R, a + per)


def ic(g, S, R, rng):
    out = np.zeros(R)
    for a, b in _chunks(R, g.n, len(g.src)):
        r = b - a
        act = np.zeros((r, g.n), bool); act[:, S] = True; fr = act.copy()
        while fr.any():
            m = fr[:, g.src] & ~act[:, g.dst]
            rows, eidx = np.nonzero(m)
            hit = rng.random(len(eidx)) <= g.p[eidx]
            new = np.zeros((r, g.n), bool); new[rows[hit], g.dst[eidx[hit]]] = True
            new &= ~act; act |= new; fr = new
        out[a:b] = act.sum(1)
    return out


def lt(g, S, R, rng):
    out = np.zeros(R)
    for a, b in _chunks(R, g.n, g.n):
        r = b - a
        th = rng.uniform(0.3, 0.6, size=(r, g.n))
        act = np.zeros((r, g.n), bool); act[:, S] = True
        while True:
            infl = (g.AT @ act.T.astype(np.float32)).T / np.maximum(g.deg, 1)
            new = (~act) & (infl >= th) & (g.deg > 0)
            if not new.any(): break
            act |= new
        out[a:b] = act.sum(1)
    return out


def sis(g, S, R, rng, beta=0.001, gamma=0.001, kstable=20, T=200):
    out = np.zeros(R)
    for a, b in _chunks(R, g.n, g.n):
        r = b - a
        I = np.zeros((r, g.n), bool); I[:, S] = True
        tot = I.sum(1); stable = np.zeros(r, int); done = np.zeros(r, bool)
        for _ in range(T):
            if done.all(): break
            c = (g.AT @ I.T.astype(np.float32)).T
            ev = rng.random((r, g.n))
            inf = (~I) & (c > 0) & (ev < 1 - (1 - beta) ** c)
            rec = I & (ev < gamma)
            nI = (I | inf) & ~rec
            nt = nI.sum(1)
            same = nt == tot
            stable = np.where(same, stable + 1, 0)
            stop = (~done) & same & (stable >= kstable)
            upd = (~done) & ~stop
            I[upd] = nI[upd]; tot = np.where(upd, nt, tot)
            done |= stop
        out[a:b] = I.sum(1)
    return out


SIM = {'IC': ic, 'LT': lt, 'SIS': sis}


def spread_pct(g, model, S, R=100, rng=None):
    """Mean spread in % of the nodes over R simulations."""
    rng = rng or np.random.default_rng(0)
    return 100.0 * SIM[model](g, np.asarray(S, dtype=np.int64), R, rng).mean() / g.n


def act_estimate(g, model, S, R, rng):
    """Per-node activation frequency from S over R runs (policy input)."""
    S = np.asarray(S, dtype=np.int64)
    if len(S) == 0: return np.zeros(g.n)
    if model == 'IC':
        act = np.zeros((R, g.n), bool); act[:, S] = True; fr = act.copy()
        while fr.any():
            m = fr[:, g.src] & ~act[:, g.dst]; rows, e = np.nonzero(m)
            hit = rng.random(len(e)) <= g.p[e]
            new = np.zeros((R, g.n), bool); new[rows[hit], g.dst[e[hit]]] = True
            new &= ~act; act |= new; fr = new
        return act.mean(0)
    if model == 'LT':
        th = rng.uniform(0.3, 0.6, size=(R, g.n)); act = np.zeros((R, g.n), bool); act[:, S] = True
        while True:
            infl = (g.AT @ act.T.astype(np.float32)).T / np.maximum(g.deg, 1)
            new = (~act) & (infl >= th) & (g.deg > 0)
            if not new.any(): break
            act |= new
        return act.mean(0)
    I = np.zeros((R, g.n), bool); I[:, S] = True; tot = I.sum(1); st = np.zeros(R, int); done = np.zeros(R, bool)
    for _ in range(200):
        if done.all(): break
        c = (g.AT @ I.T.astype(np.float32)).T; ev = rng.random((R, g.n))
        nI = (I | ((~I) & (c > 0) & (ev < 1 - 0.999 ** c))) & ~(I & (ev < 0.001)); nt = nI.sum(1)
        same = nt == tot; st = np.where(same, st + 1, 0); stop = (~done) & same & (st >= 20); upd = (~done) & ~stop
        I[upd] = nI[upd]; tot = np.where(upd, nt, tot); done |= stop
    return I.mean(0)
