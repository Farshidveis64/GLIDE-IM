"""Generate a training or validation pool from the structural-mechanism prior.

data/prior/pool_train.pkl (720 graphs) and data/prior/pool_val.pkl (60 graphs; every second one is used for
validation) are the pools of the released checkpoints. The default mode draws new pools of the same design: n_per
graphs per family, each assigned to the (family, rho bin) group of its realized degree-value alignment. It takes about
one second per graph.

    python scripts/build_prior_pool.py --n-per 120 --seed 1 --out my_pool_train.pkl
    python scripts/build_prior_pool.py --n-per 10 --seed 2 --out my_pool_val.pkl

--ablation builds the pools of the training-data ablations and of the graph-size sensitivity, 120 graphs per family,
with the random streams used for the paper:
    noswap    : the family generators alone (no degree-preserving swaps towards a target rho)
    randswap  : as many degree-preserving swaps as the targeted procedure would attempt, but random ones
    size200   : the paper's procedure with 200-299 nodes instead of 60-150
    famgroups : data/prior/pool_train.pkl itself, grouped by family only (6 groups instead of family x rho bin)

    python scripts/build_prior_pool.py --ablation noswap --out pool_noswap.pkl
    python scripts/train.py --model IC --pool pool_noswap.pkl --tag noswap"""
import argparse
import os
import pickle
from collections import Counter

import numpy as np

from _common import ROOT
from glide_im import safe_pickle
from glide_im.prior import FAMILIES, make_ablation_graph, make_prior_graph, rho_bin

ABLATIONS = ('noswap', 'randswap', 'size200')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n-per', type=int, default=120, help='graphs per family')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--ablation', default=None, choices=ABLATIONS + ('famgroups',))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    pool = []
    if a.ablation == 'famgroups':
        src = safe_pickle.load(os.path.join(ROOT, 'data', 'prior', 'pool_train.pkl'))
        pool = [dict(G=p['G'], rho=p['rho'], fam=p['fam'], group=p['fam']) for p in src]
    elif a.ablation:
        for fam in FAMILIES:
            rng = np.random.default_rng(7000 + 100 * ABLATIONS.index(a.ablation) + FAMILIES.index(fam))
            for _ in range(a.n_per):
                G, rho = make_ablation_graph(a.ablation, fam, rng)
                pool.append(dict(G=G, rho=float(rho), fam=fam, group=(fam, rho_bin(rho))))
            print(f'{fam}: {a.n_per} graphs', flush=True)
    else:
        rng = np.random.default_rng(a.seed)
        for fam in FAMILIES:
            for _ in range(a.n_per):
                G, rho = make_prior_graph(fam, rng)
                pool.append(dict(G=G, rho=rho, fam=fam, group=(fam, rho_bin(rho))))
    pickle.dump(pool, open(a.out, 'wb'))
    print(len(pool), 'graphs;', sorted(Counter(str(p['group']) for p in pool).items()))
