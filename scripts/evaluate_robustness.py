"""Robustness to observation errors: seeds are selected on G_obs (edges hidden with rate q-, spurious edges added with
rate q+) and scored on the true graph. Networks: Cora-ML, Power Grid, Facebook and GitHub from HIM's release (see
evaluate_him_protocol.py for the clone), k = 5 % of the nodes (floor), the six (q-, q+) settings of
glide_im/robustness.py, two draws of G_obs per setting (one for the true graph), spread in % of the nodes with the
evaluator of HIM's IC and LT protocols (1,000 runs, 300 on GitHub, random seed 12345). The share of the spread kept
is the spread of a setting divided by that of (0, 0).

The policy sees G_obs only: its activation estimate simulates G_obs (IC: weighted cascade 1/d_obs(v); LT: fraction of
active neighbours >= U[0.5, 0.9]). --tag selects the checkpoints, e.g. a policy trained without the observation model
(python scripts/train.py --model IC --obs 0 --tag noobs --out checkpoints). Needs numba.

    python scripts/evaluate_robustness.py --models IC,LT --methods glide,degree_discount,degree,imm
    python scripts/evaluate_robustness.py --datasets cora_ml --models IC --methods glide --seeds 0"""
import argparse
import math
import os
import time

import networkx as nx
import numpy as np
import scipy.sparse as sps
import torch
from scipy.sparse.csgraph import connected_components

from _common import CKPT, ROOT, ResumableCSV
from glide_im import diffusion_him as hs
from glide_im import robustness as RB
from glide_im.diffusion import Graph, act_estimate
from glide_im.policy import load_policy, resolve_device
from glide_im.regimes import lt_final
from glide_im.selection import round_rule, select

RUNS = {'github': 300}


class ObsInstance:
    """Deployment instance on an observed edge list (adjacency of G_obs only)."""
    def __init__(self, n, E_obs, model, rng):
        self.n = n; self.model = model; self.rng = rng; self.R_obs = 8
        u = np.concatenate([E_obs[:, 0], E_obs[:, 1]]); v = np.concatenate([E_obs[:, 1], E_obs[:, 0]])
        A = sps.csr_matrix((np.ones(len(u), np.float32), (u, v)), shape=(n, n)); A.sum_duplicates()
        A.setdiag(0); A.eliminate_zeros(); A.data[:] = 1.0
        self.A = A; self.g_obs = Graph(A)
        coo = A.tocoo(); self.ei = torch.tensor(np.stack([coo.row, coo.col]), dtype=torch.long)
        nc, lab = connected_components(A, directed=False); sz = np.bincount(lab)
        self.comp = lab; self.share = sz[lab] / n
        self.nbrs = np.split(A.indices, A.indptr[1:-1])
        if model == 'IC':
            self.estimator = lambda g_obs, m, S, Rr, rng: act_estimate(g_obs, 'IC', S, Rr, rng)
        else:
            self.estimator = lambda g_obs, m, S, Rr, rng: (lt_final(g_obs, np.asarray(S, dtype=np.int64), Rr, rng, 0.5, 0.9)
                                                           .mean(0) if len(S) else np.zeros(g_obs.n))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--datasets', default='cora_ml,power_grid,facebook,github')
    ap.add_argument('--models', default='IC,LT')
    ap.add_argument('--methods', default='glide,degree_discount,degree,imm')
    ap.add_argument('--seeds', default='0,1,2', help='training seeds of the checkpoints')
    ap.add_argument('--tag', default='glide', help='checkpoints <tag>_<model>_s<seed>.pt')
    ap.add_argument('--draws', type=int, default=2)
    ap.add_argument('--runs', type=int, default=None, help='default 1,000 (300 on GitHub)')
    ap.add_argument('--him-root', default=os.environ.get('HIM_ROOT', os.path.join(ROOT, 'third_party', 'HIM')))
    ap.add_argument('--ckpt-dir', default=CKPT)
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'robustness.csv'))
    ap.add_argument('--device', default='auto', help="'auto' (a GPU if PyTorch sees one), 'cuda', 'cuda:1', ...")
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = resolve_device(a.device)
    hs.set_him_root(a.him_root)
    out = ResumableCSV(a.out, ['dataset', 'model', 'q_minus', 'q_plus', 'draw', 'method', 'seed', 'edges_obs', 'spread',
                               'sel_time'], ['dataset', 'model', 'q_minus', 'q_plus', 'draw', 'method', 'seed'])
    methods = a.methods.split(',')
    for ds in a.datasets.split(','):
        G = hs.load_him_graph(ds); G = nx.convert_node_labels_to_integers(G)
        G.remove_edges_from(list(nx.selfloop_edges(G)))
        n = G.number_of_nodes(); k = int(n * 5 * 0.01); R = a.runs or RUNS.get(ds, 1000)
        Eraw = np.array(list(G.edges()), np.int64)                   # stored edge order, as HIM's IC instantiates it
        deg = np.array([G.degree(v) for v in range(n)], float)
        ip_t, ix_t, pr_t = RB.csr_from_edges(n, Eraw, 1.0 / np.maximum(deg[Eraw[:, 1]], 1))
        B, B_in = round_rule(n, k)
        for model in a.models.split(','):
            def score(S):
                Sa = np.array(S, np.int64)
                v = (RB.sim_ic(ip_t, ix_t, pr_t, Sa, R, 12345) if model == 'IC'
                     else RB.sim_lt(ip_t, ix_t, Sa, R, 12345, 0.5, 0.9))
                return round(float(100 * v.mean() / n), 3)
            pols = {}
            if 'glide' in methods:
                for s in [int(x) for x in a.seeds.split(',')]:
                    pols[s] = load_policy(os.path.join(a.ckpt_dir, f'{a.tag}_{model}_s{s}.pt'), device=dev)
            for qm, qp in RB.SETTINGS:
                for dr in range(1 if (qm == 0 and qp == 0) else a.draws):
                    rng = np.random.default_rng(1000 * dr + int(100 * qm) * 10 + int(100 * qp))
                    E = Eraw if (qm == 0 and qp == 0) else RB.observe_edges(Eraw, n, qm, qp, rng)
                    jobs = [('glide', s) for s in pols] + [(m, 0) for m in methods if m != 'glide']
                    for meth, s in jobs:
                        name = a.tag if meth == 'glide' else meth
                        if out.has(ds, model, qm, qp, dr, name, s): continue
                        t0 = time.time()
                        if meth == 'glide':
                            inst = ObsInstance(n, E, model, np.random.default_rng(1000 + s))
                            S = select(pols[s], inst, k, True, B, B_in=B_in)
                        else:
                            ip_o, ix_o, _ = RB.csr_from_edges(n, E)
                            if meth == 'degree_discount':
                                S = RB.degree_discount(ip_o, ix_o, k)
                            elif meth == 'degree':
                                S = RB.top_degree(ip_o, k)
                            elif meth == 'imm':
                                dobs = np.diff(ip_o).astype(float)
                                pin = 1.0 / np.maximum(dobs[np.repeat(np.arange(n), np.diff(ip_o))], 1)
                                S, _ = RB.imm(ip_o, ix_o, pin, 0 if model == 'IC' else 1, k, seed=7 + dr)
                            else:
                                raise ValueError(meth)
                        st = time.time() - t0
                        v = score(S)
                        out.add([ds, model, qm, qp, dr, name, s, int(len(E)), v, round(st, 1)])
                        print(ds, model, f'q-={qm} q+={qp}', f'draw {dr}', name, s, v, f'{st:.0f}s', flush=True)
