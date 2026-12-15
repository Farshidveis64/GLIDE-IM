"""Hidden WIC and WLT parameters of HIM's protocols for YouTube.

HIM's release ships these parameter files for Cora-ML, Power Grid, Facebook and GitHub only. For YouTube they are
drawn here with HIM's own generator (modules/diffusion/components.py of the clone) and the settings of
DiffusionTools.prob_pair['youtube']: WIC edge probabilities U[0, 0.2] (random_type 'random'); WLT ('PLT') random
in-weights normalized per node, with the node thresholds U[0.7, 0.9] drawn at simulation time. The random generators
are seeded with 2026. The files are written in HIM's format (prob_id, true_probs, test_probs) to
<HIM>/configs/diffusion/youtube_{WIC,WLT}_random_probs.pkl; existing files are kept.

The graph is built from <HIM>/data/youtube/com-youtube.ungraph.txt as HIM's process_youtube.py builds it. If that file
is missing, download https://snap.stanford.edu/data/bigdata/communities/com-youtube.ungraph.txt.gz and unpack it there.
The generator runs HIM's code, so HIM's requirements must be installed.

    python scripts/make_youtube_params.py --him-root third_party/HIM"""
import argparse
import os
import pickle
import random
import sys

import numpy as np

from _common import ROOT
from glide_im import diffusion_him as hs

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--him-root', default=os.environ.get('HIM_ROOT', os.path.join(ROOT, 'third_party', 'HIM')))
    a = ap.parse_args()
    hs.set_him_root(a.him_root)
    sys.path.insert(0, os.path.abspath(a.him_root))
    from modules.diffusion.components import generate_diffusion_probability
    G = hs.load_him_graph('youtube')
    print('youtube:', G.number_of_nodes(), 'nodes,', G.number_of_edges(), 'edges', flush=True)
    out = os.path.join(a.him_root, 'configs', 'diffusion')
    os.makedirs(out, exist_ok=True)
    for name, diff in (('WIC', 'IC'), ('WLT', 'PLT')):
        f = os.path.join(out, f'youtube_{name}_random_probs.pkl')
        if os.path.exists(f):
            print('exists:', f); continue
        random.seed(2026); np.random.seed(2026)
        pr = generate_diffusion_probability(G, diff, 'random', low_prob=0.0, high_prob=0.2)
        with open(f, 'wb') as fh:
            pickle.dump('youtube_seed2026_generated', fh); pickle.dump(pr, fh); pickle.dump(pr, fh)
        print('written:', f, flush=True)
