"""Large graphs at absolute budgets: com-DBLP (3.2e5 nodes) and com-Youtube (1.1e6 nodes), k in {50, 100, 200, 500},
at most 50 rounds, memory-lean encoder pass, 100 runs.

    python scripts/evaluate_scale.py --datasets com-DBLP --models IC,LT --seeds 0 --out results/scale.csv"""
import argparse
import math
import os
import time

import numpy as np
import torch

from _common import ROOT, ResumableCSV, ckpt_path
from glide_im.baselines import degree_discount_csr
from glide_im.data import SCALE, load_csr, path_of
from glide_im.diffusion import SIM
from glide_im.encoder import use_chunked_forward
from glide_im.instance import LeanInstance
from glide_im.policy import load_policy, resolve_device
from glide_im.selection import select

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--datasets', default=','.join(SCALE))
    ap.add_argument('--models', default='IC,LT')
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--methods', default='glide,degree,degree_discount')
    ap.add_argument('--ks', default='50,100,200,500')
    ap.add_argument('--ckpt-dir', default=os.path.join(ROOT, 'checkpoints'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'scale.csv'))
    ap.add_argument('--device', default='auto', help="'auto' (a GPU if PyTorch sees one), 'cuda', 'cuda:1', ...")
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = resolve_device(a.device)
    seeds = [int(s) for s in a.seeds.split(',')]
    methods = []
    for m in a.methods.split(','):
        methods += [f'glide_s{s}' for s in seeds] if m == 'glide' else [m]
    out = ResumableCSV(a.out, ['dataset', 'model', 'k', 'method', 'spread', 'se', 'sel_time'], ['dataset', 'model', 'k', 'method'])
    for ds in a.datasets.split(','):
        A = load_csr(path_of(ds)); n = A.shape[0]; deg = np.diff(A.indptr)
        for model in a.models.split(','):
            inst = LeanInstance(A, model, np.random.default_rng(11))
            for k in [int(x) for x in a.ks.split(',')]:
                for meth in methods:
                    if out.has(ds, model, k, meth): continue
                    t = time.time()
                    if meth == 'degree': S = list(np.argsort(-deg, kind='stable')[:k])
                    elif meth == 'degree_discount': S = degree_discount_csr(A, k)
                    else:
                        s = int(meth.split('_s')[1]); pol = load_policy(ckpt_path(model, s, a.ckpt_dir), device=dev); use_chunked_forward(pol.enc)
                        B = max(1, math.ceil(k / 50)); B_in = min(B, 16); inst.rng = np.random.default_rng(1000 + s)
                        S = select(pol, inst, k, True, B, B_in=B_in)
                    st = time.time() - t
                    v = 100 * SIM[model](inst.g_true, np.asarray(S, dtype=np.int64), 100, np.random.default_rng(424242)) / n
                    out.add([ds, model, k, meth, round(float(v.mean()), 4), round(float(v.std() / 10), 4), round(st, 1)])
                    print(ds, model, k, meth, round(float(v.mean()), 3), f'{st:.0f}s', flush=True)
