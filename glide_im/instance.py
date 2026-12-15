"""Problem instances: a true graph (for scoring) and an observed graph (the only graph the policy sees)."""
import networkx as nx
import numpy as np
import torch
from scipy.sparse.csgraph import connected_components

from .diffusion import Graph, SIM


def edge_index(G):
    E = np.array(list(G.edges()), dtype=np.int64).reshape(-1, 2)
    if len(E) == 0:
        return torch.zeros(2, 0, dtype=torch.long)
    s = np.concatenate([E[:, 0], E[:, 1]]); t = np.concatenate([E[:, 1], E[:, 0]])
    return torch.tensor(np.stack([s, t]), dtype=torch.long)


def comp_info(G):
    n = G.number_of_nodes(); comp = np.zeros(n, dtype=int); share = np.zeros(n)
    for ci, c in enumerate(nx.connected_components(G)):
        for v in c:
            comp[v] = ci; share[v] = len(c) / n
    return comp, share


class Instance:
    """True graph G (scoring), observed graph G_obs (policy inputs and activation estimates) and a diffusion model.
    Nodes must be labelled 0..n-1."""
    def __init__(self, G, Gobs, model, rng, R_true=48, R_obs=8, group=None):
        self.G, self.Gobs, self.model, self.group = G, Gobs, model, group
        self.n = G.number_of_nodes(); self.R_true, self.R_obs = R_true, R_obs
        self.g_true = Graph(nx.to_scipy_sparse_array(G, nodelist=range(self.n), format='csr'))
        self.g_obs = Graph(nx.to_scipy_sparse_array(Gobs, nodelist=range(self.n), format='csr'))
        self.ei = edge_index(Gobs); self.comp, self.share = comp_info(Gobs)
        self.nbrs = [list(Gobs[v]) for v in range(self.n)]
        self.rng = rng; self.crn = int(rng.integers(1 << 30))

    def score(self, S, R=None, fresh=False):
        """Mean spread on the true graph; common random numbers unless fresh."""
        r = np.random.default_rng(self.crn + (7919 if fresh else 0))
        return float(SIM[self.model](self.g_true, np.asarray(S, dtype=np.int64), R or self.R_true, r).mean())


class LeanInstance:
    """Memory-lean deployment instance built from a symmetric CSR adjacency (true graph = observed graph)."""
    def __init__(self, A, model, rng):
        self.n = A.shape[0]; self.model = model; self.rng = rng; self.R_obs = 8
        self.g_true = self.g_obs = Graph(A)
        coo = A.tocoo(); self.ei = torch.tensor(np.stack([coo.row, coo.col]), dtype=torch.long)
        nc, lab = connected_components(A, directed=False); sz = np.bincount(lab)
        self.comp = lab; self.share = sz[lab] / self.n
        self.nbrs = np.split(A.indices, A.indptr[1:-1])
