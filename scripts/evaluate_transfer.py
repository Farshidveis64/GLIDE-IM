"""Zero-shot transfer to six networks outside every training and development set (bio-yeast, ca-GrQc, C. elegans,
email-Eu-core, ego-Facebook, inf-euroroad) under IC (p = 1/d(v)) and LT (thresholds U[0.3, 0.6]), 100 runs.

    python scripts/evaluate_transfer.py --models IC,LT --seeds 0,1,2 --out results/transfer.csv"""
import argparse
import math
import os
import time

import networkx as nx
import numpy as np
import torch

from _common import ROOT, ResumableCSV, ckpt_path
from glide_im.baselines import degree_discount_fast
from glide_im.data import TRANSFER, load_dataset
from glide_im.diffusion import SIM, Graph
from glide_im.instance import Instance
from glide_im.policy import load_policy, resolve_device
from glide_im.selection import round_rule, select

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--datasets', default=','.join(TRANSFER))
    ap.add_argument('--models', default='IC,LT')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--methods', default='glide,degree,degree_discount')
    ap.add_argument('--fracs', default='0.01,0.05,0.1')
    ap.add_argument('--ckpt-dir', default=os.path.join(ROOT, 'checkpoints'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'transfer.csv'))
    ap.add_argument('--device', default='auto', help="'auto' (a GPU if PyTorch sees one), 'cuda', 'cuda:1', ...")
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = resolve_device(a.device)
    seeds = [int(s) for s in a.seeds.split(',')]
    methods = []
    for m in a.methods.split(','):
        methods += [f'glide_s{s}' for s in seeds] if m == 'glide' else [m]
    out = ResumableCSV(a.out, ['dataset', 'model', 'frac', 'k', 'method', 'spread', 'se', 'sel_time'],
                       ['dataset', 'model', 'frac', 'method'])
    for ds in a.datasets.split(','):
        G = load_dataset(ds); g = Graph(nx.to_scipy_sparse_array(G, nodelist=range(G.number_of_nodes()), format='csr')); n = g.n
        for model in a.models.split(','):
            inst = Instance(G, G, model, np.random.default_rng(11))
            for f in [float(x) for x in a.fracs.split(',')]:
                k = max(1, int(math.ceil(f * n)))
                for meth in methods:
                    if out.has(ds, model, f, meth): continue
                    t = time.time()
                    if meth == 'degree': S = [v for v, _ in sorted(G.degree(), key=lambda x: -x[1])[:k]]
                    elif meth == 'degree_discount': S = degree_discount_fast(G, k)
                    else:
                        s = int(meth.split('_s')[1]); pol = load_policy(ckpt_path(model, s, a.ckpt_dir), device=dev)
                        B, B_in = round_rule(n, k); inst.rng = np.random.default_rng(1000 + s)
                        S = select(pol, inst, k, True, B, B_in=B_in)
                    st = time.time() - t
                    assert len(set(S)) == k
                    v = 100 * SIM[model](g, np.asarray(S, dtype=np.int64), 100, np.random.default_rng(424242)) / n
                    out.add([ds, model, f, k, meth, round(v.mean(), 3), round(v.std() / 10, 3), round(st, 2)])
                    print(ds, model, f, meth, round(v.mean(), 2), f'{st:.1f}s', flush=True)
