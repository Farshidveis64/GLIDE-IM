"""Vectorized re-implementation of the diffusion protocols of HIM (Qiao et al., TKDE 2026) as released at
github.com/PlaymakerQ/HIM (revision 24e9777, modules/diffusion/*.py), used to score the protocols of HIM.

P1  IC : 'IC' uses p(u->v) = 1/d(v) (the definition of HIM's paper; the released code ships only WIC and WLT);
         'ICcode' instantiates IC as the released code would (one probability 1/deg(e[1]) per stored edge e, used in
         both directions), which scripts/evaluate_him_protocol.py scores. Synchronous; every active node tries each
         inactive neighbour once, then is removed.
P2  LT : node thresholds ~ U[0.5, 0.9] drawn afresh for every simulation (as the released WLT code does), unweighted
         fraction of active neighbours >= threshold (ThresholdModel.iteration), synchronous.
P3  WIC: fixed edge probabilities loaded from configs/diffusion/<ds>_WIC_random_probs.pkl (true_probs), symmetric
         lookup (u,v) then (v,u) as IndependentCascadesModel.iteration does.
P4  WLT: fixed in-weights per target from configs/diffusion/<ds>_WLT_random_probs.pkl (true_probs['edge'], keyed (v,u)
         for neighbour v of u and summing to 1 per u), node thresholds ~ U[node_low, node_high] per simulation
         (DiffusionTools.prob_pair[ds][2]: (0.5,0.9) for the four regular networks), weighted sum >= threshold.
All models run at most 100 synchronous steps (num_bunch=100) and stop early when nothing changes. The spread is the
number of nodes ever activated (statuses 1 or 2), as DiffusionTools.spread_evaluation counts.
Validated against the released Python models of HIM. HIM's graph and parameter files are pickles; they are read with
the whitelist unpickler of glide_im.safe_pickle."""
import os
import pickle

import numpy as np
import scipy.sparse as sp

from . import safe_pickle

# root of a clone of github.com/PlaymakerQ/HIM (revision 24e9777); set with set_him_root() or the HIM_ROOT variable
HIM_ROOT = os.environ.get('HIM_ROOT', 'third_party/HIM')


def set_him_root(path):
    global HIM_ROOT
    HIM_ROOT = path
NODE_RANGE = {'default': (0.5, 0.9), 'cora_ml': (0.5, 0.9), 'power_grid': (0.5, 0.9), 'github': (0.5, 0.9), 'youtube': (0.7, 0.9)}
STEPS = 100

class HGraph:
    """Undirected graph with per-directed-edge probabilities (IC/WIC) or weights (WLT)."""
    def __init__(self, G):
        import networkx as nx
        self.n = G.number_of_nodes()
        A = nx.to_scipy_sparse_array(G, nodelist=range(self.n), format='csr', dtype=np.float32)
        A = sp.csr_matrix(A); A.data[:] = 1.0
        self.A = A                                      # keeps self-loops if the stored graph has them (facebook: 23)
        self.deg = np.asarray(A.sum(1)).ravel()         # len(list(G.neighbors(u))) in the released code
        coo = A.tocoo(); self.src, self.dst = coo.row.astype(np.int64), coo.col.astype(np.int64)
        self.p = None; self.w = None; self.AT = A.T.tocsr()

    def set_ic(self):
        self.p = 1.0 / np.maximum(self.deg[self.dst], 1)

    def set_ic_code(self, G):
        """IC as the released code would instantiate it (generate_diffusion_probability(G,'IC','degree') + the symmetric
        (u,v)/(v,u) lookup of IndependentCascadesModel): one probability per stored undirected edge, 1/deg(edge[1]) with
        edge[1] the second endpoint in G.edges() order, used in both directions."""
        probs = {e: 1.0 / max(G.degree(e[1]), 1) for e in G.edges()}
        self.set_wic(probs)

    def set_wic(self, probs):
        p = np.zeros(len(self.src), np.float32)
        for i, (u, v) in enumerate(zip(self.src.tolist(), self.dst.tolist())):
            if (u, v) in probs: p[i] = probs[(u, v)]
            elif (v, u) in probs: p[i] = probs[(v, u)]
            else: p[i] = 1.0 / self.deg[u]            # code default: 1/len(neighbors(u))
        self.p = p

    def set_wlt(self, edge_w):
        # edge_w[(v, u)] = weight of neighbour v on target u; stored as a matrix W[u, v]
        rows, cols, vals = [], [], []
        for (v, u), w in edge_w.items(): rows.append(u); cols.append(v); vals.append(w)
        self.W = sp.csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=(self.n, self.n))

def _chunks(R, n, E):
    per = max(1, int(3e7 // max(E, n)))
    for a in range(0, R, per): yield a, min(R, a + per)

def ic_like(g, S, R, rng, trunc=False):
    """trunc=True reproduces the early stop of the released DiffusionModel.iteration_bunch, which ends an IC cascade as soon
    as two consecutive steps activate the same number of nodes (it compares the count of nodes in state 'Infected', which
    under IC is the number of *newly* activated nodes, not the cumulative count). HIM's published IC and WIC values were
    computed with this early stop; scripts/evaluate_him_protocol.py reports the value with it and the value without."""
    out = np.zeros(R)
    for a, b in _chunks(R, g.n, len(g.src)):
        r = b - a
        act = np.zeros((r, g.n), bool); act[:, S] = True; fr = act.copy()
        prev = fr.sum(1); alive = np.ones(r, bool)
        for _ in range(STEPS):
            if not fr.any(): break
            m = fr[:, g.src] & ~act[:, g.dst]
            rows, eidx = np.nonzero(m)
            hit = rng.random(len(eidx)) <= g.p[eidx]
            new = np.zeros((r, g.n), bool); new[rows[hit], g.dst[eidx[hit]]] = True
            new &= ~act
            if trunc:
                cnt = new.sum(1); stop = (cnt == 0) | (cnt == prev); new[stop | ~alive] = False; alive &= ~stop; prev = cnt
            act |= new; fr = new
        out[a:b] = act.sum(1)
    return out

def lt_like(g, S, R, rng, lo=0.5, hi=0.9, weighted=False):
    out = np.zeros(R)
    for a, b in _chunks(R, g.n, g.n):
        r = b - a
        th = rng.uniform(lo, hi, size=(r, g.n))
        act = np.zeros((r, g.n), bool); act[:, S] = True
        for _ in range(STEPS):
            if weighted: infl = (g.W @ act.T.astype(np.float32)).T
            else: infl = (g.AT @ act.T.astype(np.float32)).T / np.maximum(g.deg, 1)
            new = (~act) & (infl >= th) & (g.deg > 0)
            if not new.any(): break
            act |= new
        out[a:b] = act.sum(1)
    return out

def load_probs(ds, model):
    """Hidden WIC / WLT parameters of HIM's release (three consecutive pickles; the second holds the true ones)."""
    f = f'{HIM_ROOT}/configs/diffusion/{ds}_{model}_random_probs.pkl'
    prob_id, true_probs, _ = safe_pickle.load(f, 3)
    return prob_id, true_probs

def load_him_graph(ds):
    """HIM's data/<ds>/<ds>.G; for youtube (not shipped as .G) it is built once from com-youtube.ungraph.txt exactly as
    HIM/data/youtube/process_youtube.py does (node index = order of first appearance in the edge list)."""
    import networkx as nx
    f = f'{HIM_ROOT}/data/{ds}/{ds}.G'
    if not os.path.exists(f) and ds == 'youtube':
        idx, edges = {}, []
        for line in open(f'{HIM_ROOT}/data/youtube/com-youtube.ungraph.txt', encoding='utf-8'):
            line = line.strip()
            if not line or line.startswith('#'): continue
            a, b = line.split('\t')
            for x in (a, b):
                if x not in idx: idx[x] = len(idx)
            edges.append((idx[a], idx[b]))
        G = nx.Graph(); G.add_edges_from(edges); pickle.dump(G, open(f, 'wb'))
    return safe_pickle.load(f)

# Ranges stated by HIM's DiffusionTools.prob_pair: WIC edge probabilities and WLT node thresholds. A policy whose
# activation estimate is told only the range uses them (glide_im.regimes, scripts/evaluate_him_protocol.py).
WIC_RANGE = {'cora_ml': (0.1, 0.2), 'power_grid': (0.1, 0.2), 'github': (0.001, 0.09), 'youtube': (0.0, 0.2)}
WIC_DEFAULT = (0.0, 0.2)


def wic_range(ds):
    return WIC_RANGE.get(ds, WIC_DEFAULT)


def wlt_range(ds):
    return NODE_RANGE.get(ds, NODE_RANGE['default'])


def make_graph(ds, model, G):
    g = HGraph(G)
    if model == 'IC': g.set_ic()
    elif model == 'ICcode': g.set_ic_code(G)
    elif model == 'WIC': _, pr = load_probs(ds, 'WIC'); g.set_wic(pr)
    elif model == 'WLT': _, pr = load_probs(ds, 'WLT'); g.set_wlt(pr['edge'])
    return g

def spread(g, ds, model, S, R, rng, trunc=False):
    S = np.asarray(S, dtype=np.int64)
    if model in ('IC', 'ICcode', 'WIC'): return ic_like(g, S, R, rng, trunc)
    if model == 'LT': return lt_like(g, S, R, rng, 0.5, 0.9, False)
    if model == 'WLT':
        lo, hi = NODE_RANGE.get(ds, NODE_RANGE['default']); return lt_like(g, S, R, rng, lo, hi, True)
    raise ValueError(model)
