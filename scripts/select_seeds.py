"""Zero-shot seed selection on any network with a frozen GLIDE-IM policy.

    python scripts/select_seeds.py --graph data/benchmark/cora_ml.npz --model IC --frac 0.05
    python scripts/select_seeds.py --graph my_edges.txt --model LT --k 100 --seed 1 --out seeds.json
    python scripts/select_seeds.py --graph my_edges.txt --model WIC --p-range 0.01 0.1 --k 50
    python scripts/select_seeds.py --graph my_edges.txt --model WLT --threshold-range 0.5 0.9 --k 50

--model selects the policy and the simulator of its activation estimate:
  IC, LT, SIS : the canonical policies (IC: p = 1/d(v); LT: thresholds U[0.3, 0.6]; SIS: beta = gamma = 0.001)
  WIC         : edge probabilities unknown, only a range is stated (--p-range); policy glide_WICR
  WLT         : in-weights unknown, node thresholds in a stated range (--threshold-range); policy glide_WLTR
--graph accepts the .npz files of data/ or a plain edge list ("u v" per line, any integer ids); the seeds are
reported with the node ids of the input file."""
import argparse
import json
import math
import time

import torch

from _common import ckpt_path
from glide_im.data import load_graph
from glide_im.policy import load_policy, resolve_device
from glide_im.regimes import stated_estimator
from glide_im.selection import select_seeds

POLICY = {'IC': ('glide', 'IC'), 'LT': ('glide', 'LT'), 'SIS': ('glide', 'SIS'),
          'WIC': ('glide', 'WICR'), 'WLT': ('glide', 'WLTR')}
SIMULATOR = {'IC': 'IC', 'LT': 'LT', 'SIS': 'SIS', 'WIC': 'IC', 'WLT': 'LT'}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--graph', required=True)
    ap.add_argument('--model', required=True, choices=list(POLICY))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--k', type=int); g.add_argument('--frac', type=float)
    ap.add_argument('--p-range', type=float, nargs=2, metavar=('LO', 'HI'), help='WIC: stated range of p')
    ap.add_argument('--threshold-range', type=float, nargs=2, metavar=('LO', 'HI'), help='WLT: stated threshold range')
    ap.add_argument('--seed', type=int, default=0, help='training seed of the checkpoint (0, 1, 2)')
    ap.add_argument('--checkpoint', default=None, help='default: the shipped policy of --model and --seed')
    ap.add_argument('--device', default='auto', help="'auto' (a GPU if PyTorch sees one), 'cuda', 'cuda:1', ...")
    ap.add_argument('--out', default=None)
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    if a.model == 'WIC' and not a.p_range:
        ap.error('--model WIC needs --p-range LO HI')
    if a.model == 'WLT' and not a.threshold_range:
        ap.error('--model WLT needs --threshold-range LO HI')
    torch.set_num_threads(a.threads)
    G, ids = load_graph(a.graph, return_ids=True); n = G.number_of_nodes()
    k = a.k if a.k is not None else max(1, int(math.ceil(a.frac * n)))
    tag, regime = POLICY[a.model]
    pol = load_policy(a.checkpoint or ckpt_path(regime, a.seed, tag=tag), device=resolve_device(a.device))
    est = None
    if a.model in ('WIC', 'WLT'):
        est = stated_estimator(a.model, p_range=a.p_range, threshold_range=a.threshold_range)
    t = time.time()
    S = [int(ids[v]) for v in select_seeds(pol, G, SIMULATOR[a.model], k, seed=a.seed, estimator=est)]
    print(f'{len(S)} seeds selected on {n} nodes in {time.time() - t:.1f}s')
    if a.out:
        json.dump(S, open(a.out, 'w')); print('written to', a.out)
    else:
        print(S)
