"""Benchmark of DeepIM / DeepSN (Jazz, Network Science, Cora-ML, Power Grid, Synthetic, Digg) under IC, LT and SIS at
budgets of 1, 5, 10 and 20% of the nodes.

--evaluator pub    : the evaluator of the published DeepIM / DeepSN / SIMBA values (ndlib-style, 99 steps), 500 runs
                     (100 on Digg); this is the protocol of the benchmark figure.
--evaluator native : the simulator used in training (run to completion), 100 runs; used for the development cells.

    python scripts/evaluate_benchmark.py --models IC,LT,SIS --seeds 0,1,2 --out results/benchmark_pub.csv
Rows are appended; an interrupted run resumes where it stopped."""
import argparse
import math
import os
import time

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch

from _common import ROOT, ResumableCSV, ckpt_path
from glide_im.baselines import degree_discount_csr, degree_discount_fast
from glide_im.data import BENCHMARK, load_dataset
from glide_im.diffusion import SIM, Graph
from glide_im.diffusion_pub import PSIM, PubGraph
from glide_im.encoder import use_chunked_forward
from glide_im.instance import Instance, LeanInstance
from glide_im.policy import load_policy, resolve_device
from glide_im.selection import LARGE, round_rule, select


def glide_seeds(inst, model, k, s, ckpt_dir, n, chunked, device):
    pol = load_policy(ckpt_path(model, s, ckpt_dir), device=device)
    if chunked: use_chunked_forward(pol.enc)
    B, B_in = round_rule(n, k)
    inst.rng = np.random.default_rng(1000 + s)
    return select(pol, inst, k, True, B, B_in=B_in)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--datasets', default=','.join(BENCHMARK))
    ap.add_argument('--models', default='IC,LT,SIS')
    ap.add_argument('--seeds', default='0,1,2', help='training seeds of the GLIDE-IM checkpoints')
    ap.add_argument('--methods', default='glide,degree,degree_discount')
    ap.add_argument('--fracs', default='0.01,0.05,0.1,0.2')
    ap.add_argument('--evaluator', default='pub', choices=['pub', 'native'])
    ap.add_argument('--runs', type=int, default=None, help='default: 500 (pub; 100 on Digg) or 100 (native)')
    ap.add_argument('--ckpt-dir', default=os.path.join(ROOT, 'checkpoints'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'benchmark.csv'))
    ap.add_argument('--device', default='auto', help="'auto' (a GPU if PyTorch sees one), 'cuda', 'cuda:1', ...")
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = resolve_device(a.device)
    seeds = [int(s) for s in a.seeds.split(',')]
    methods = []
    for m in a.methods.split(','):
        methods += [f'glide_s{s}' for s in seeds] if m == 'glide' else [m]
    out = ResumableCSV(a.out, ['dataset', 'model', 'frac', 'k', 'method', 'spread', 'se', 'sel_time', 'evaluator', 'runs'],
                       ['dataset', 'model', 'frac', 'method', 'evaluator'])
    for ds in a.datasets.split(','):
        G = load_dataset(ds); n = G.number_of_nodes()
        runs = a.runs or (500 if a.evaluator == 'pub' and ds != 'digg' else 100)
        if a.evaluator == 'pub': ev = PubGraph(G)
        else: ev = Graph(nx.to_scipy_sparse_array(G, nodelist=range(n), format='csr'))
        lean = a.evaluator == 'pub' and n > LARGE        # memory-lean instance and chunked encoder pass
        for model in a.models.split(','):
            if lean:
                A = sp.csr_matrix(nx.to_scipy_sparse_array(G, nodelist=range(n), format='csr'), dtype=np.float32); A.data[:] = 1.0
                inst = LeanInstance(A, model, np.random.default_rng(11))
            else:
                inst = Instance(G, G, model, np.random.default_rng(11))
            for f in [float(x) for x in a.fracs.split(',')]:
                k = max(1, int(math.ceil(f * n)))
                for meth in methods:
                    if out.has(ds, model, f, meth, a.evaluator): continue
                    t = time.time()
                    if meth == 'degree': S = [v for v, _ in sorted(G.degree(), key=lambda x: -x[1])[:k]]
                    elif meth == 'degree_discount':
                        S = degree_discount_csr(A, k) if lean else degree_discount_fast(G, k)
                    else: S = glide_seeds(inst, model, k, int(meth.split('_s')[1]), a.ckpt_dir, n, lean, dev)
                    st = time.time() - t; S = [int(x) for x in S]
                    assert len(set(S)) == k
                    sim = PSIM if a.evaluator == 'pub' else SIM
                    v = 100 * sim[model](ev, np.asarray(S, dtype=np.int64), runs, np.random.default_rng(424242)) / n
                    out.add([ds, model, f, k, meth, round(float(v.mean()), 3), round(float(v.std() / math.sqrt(runs)), 3),
                             round(st, 2), a.evaluator, runs])
                    print(ds, model, f, meth, round(float(v.mean()), 2), f'{st:.1f}s', flush=True)
