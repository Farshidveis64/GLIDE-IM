"""Loaders for the networks shipped in data/.

data/benchmark/<name>.npz  symmetric adjacency (scipy.sparse.save_npz) of the benchmark of DeepIM / DeepSN
data/transfer/<name>.npz   {n, edges}: the six transfer networks
data/scale/<name>.npz      {n, edges}: com-DBLP and com-Youtube
A plain edge list (one "u v" pair per line) is also accepted by load_graph."""
import os

import networkx as nx
import numpy as np
import scipy.sparse as sp

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
BENCHMARK = ['jazz', 'netscience', 'cora_ml', 'power_grid', 'synthetic', 'digg']
TRANSFER = ['bio-yeast', 'ca-GrQc', 'celegans-neural', 'email-Eu-core', 'facebook', 'inf-euroroad']
SCALE = ['com-DBLP', 'com-Youtube']
LABEL = {'jazz': 'Jazz', 'netscience': 'Network Science', 'cora_ml': 'Cora-ML', 'power_grid': 'Power Grid',
         'synthetic': 'Synthetic', 'digg': 'Digg', 'bio-yeast': 'bio-yeast', 'ca-GrQc': 'ca-GrQc',
         'celegans-neural': 'C. elegans', 'email-Eu-core': 'email-Eu-core', 'facebook': 'ego-Facebook',
         'inf-euroroad': 'inf-euroroad', 'com-DBLP': 'com-DBLP', 'com-Youtube': 'com-Youtube'}


def path_of(name, root=ROOT):
    for sub in ('benchmark', 'transfer', 'scale'):
        p = os.path.join(root, sub, f'{name}.npz')
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f'{name}: no data/<benchmark|transfer|scale>/{name}.npz (see data/README.md)')


def load_graph(path, return_ids=False):
    """networkx.Graph with nodes 0..n-1 and no self-loops. For a plain edge list the original node ids are relabelled
    0..n-1 in increasing order; with return_ids=True the array of original ids (index = new label) is returned too."""
    ids = None
    if path.endswith('.npz'):
        z = np.load(path, allow_pickle=False)
        if 'edges' in z.files:                                   # {n, edges}
            n = int(z['n']); G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(map(tuple, z['edges']))
        else:                                                    # adjacency matrix
            A = sp.load_npz(path)
            G = nx.from_scipy_sparse_array(A); G.remove_edges_from(nx.selfloop_edges(G))
    else:
        E = np.loadtxt(path, dtype=np.int64, comments=('#', '%')).reshape(-1, 2)
        ids, inv = np.unique(E, return_inverse=True); E = inv.reshape(-1, 2)
        G = nx.Graph(); G.add_nodes_from(range(len(ids))); G.add_edges_from((int(u), int(v)) for u, v in E if u != v)
    if return_ids:
        return G, (ids if ids is not None else np.arange(G.number_of_nodes()))
    return G


def load_csr(path):
    """Symmetric float32 CSR adjacency with unit weights (memory-lean path for large graphs)."""
    z = np.load(path, allow_pickle=False)
    if 'edges' in z.files:
        n = int(z['n']); E = z['edges']
        return sp.coo_matrix((np.ones(2 * len(E), np.float32), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])),
                             shape=(n, n)).tocsr()
    A = sp.csr_matrix(sp.load_npz(path), dtype=np.float32)
    if A.diagonal().any():
        A.setdiag(0); A.eliminate_zeros()
    A.data[:] = 1.0
    return A


def load_dataset(name, root=ROOT):
    return load_graph(path_of(name, root))
