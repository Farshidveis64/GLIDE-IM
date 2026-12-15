"""Train a GLIDE-IM policy (or an ablation variant) on the structural-mechanism prior.

    python scripts/train.py --model IC --seed 0                       # canonical IC policy (25,000 spread evaluations)
    python scripts/train.py --model LT --seed 1                       # canonical LT policy (40,000)
    python scripts/train.py --model WICR --seed 0                     # policy matched to HIM's WIC protocol
    python scripts/train.py --model IC --budget 50000 --tag glide50k  # policy matched to HIM's IC protocol
    python scripts/train.py --model IC --variant local                # ablation: without the global relay

--model is a canonical diffusion model (IC, LT, SIS) or a training regime of glide_im/regimes.py (LTH, WICR, WLTR,
ICR, LTR, ICB, LTB). The checkpoint is written to <out>/<tag>_<model>_s<seed>.pt (tag = glide for the full model)."""
import argparse
import os

import torch

from _common import ROOT
from glide_im.policy import resolve_device
from glide_im.regimes import REGIMES
from glide_im.train import main

BUDGET = {'IC': 25000, 'LT': 40000, 'SIS': 40000, 'LTH': 40000, 'WICR': 25000, 'WLTR': 40000,
          'ICR': 50000, 'LTR': 60000, 'ICB': 50000, 'LTB': 60000}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, choices=list(REGIMES))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--budget', type=float, default=None, help='spread evaluations at R=48 (default: see BUDGET)')
    ap.add_argument('--variant', default='full', help='full or a variant of glide_im/variants.py')
    ap.add_argument('--device', default='auto', help="'auto' (a GPU if PyTorch sees one), 'cuda', 'cuda:1', ...")
    ap.add_argument('--out', default=os.path.join(ROOT, 'runs'))
    ap.add_argument('--pool', default=os.path.join(ROOT, 'data', 'prior', 'pool_train.pkl'))
    ap.add_argument('--val-pool', default=os.path.join(ROOT, 'data', 'prior', 'pool_val.pkl'))
    ap.add_argument('--teacher', default='gpi', choices=['gpi', 'sample', 'imm'],
                    help='Gumbel teacher, best of beta sampled sets, or IMM on the true graph (needs numba)')
    ap.add_argument('--m', type=int, default=8, help='Gumbel-top-m candidates per teacher round')
    ap.add_argument('--halving', type=int, default=1, help='sequential halving (1) or 32 runs for every candidate (0)')
    ap.add_argument('--gumbel', type=int, default=1, help='Gumbel noise on the candidate logits')
    ap.add_argument('--b-round', type=int, default=None, help='seeds added per teacher round (default max(B, ceil(k/8)))')
    ap.add_argument('--order', type=int, default=None, help='next-node loss on the teacher order (default 1 for gpi, imm)')
    ap.add_argument('--beta', type=int, default=16, help='sampled sets per instance (teacher=sample)')
    ap.add_argument('--sampler', default='plain', choices=['plain', 'wor'], help='teacher=sample: wor draws distinct sets')
    ap.add_argument('--obs', type=int, default=1, help='observation model on (1) or G_obs = G (0)')
    ap.add_argument('--Bset', default='1248', choices=['1', '1248', '116'], help='training round sizes')
    ap.add_argument('--R', type=int, default=8, help='simulations of the activation estimate')
    ap.add_argument('--ngraphs', type=int, default=None, help='use only this many prior graphs')
    ap.add_argument('--drop', default=None, help='leave one prior family out')
    ap.add_argument('--eta', type=float, default=1e-3, help='entropy bonus')
    ap.add_argument('--maxit', type=int, default=None, help='stop after this many iterations')
    ap.add_argument('--resume', type=int, default=1, help='keep a state file and resume from it after an interruption')
    ap.add_argument('--tag', default=None)
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    budget = a.budget if a.budget is not None else BUDGET[a.model]
    dev = resolve_device(a.device)
    print(f'training {a.variant} {a.model} seed {a.seed}, budget {budget:.0f}, device {dev}', flush=True)
    path = main(a.variant, a.model, a.seed, budget, a.out, a.pool, a.val_pool, device=dev, teacher=a.teacher, m=a.m,
                halving=a.halving, gumbel=a.gumbel, b_round=a.b_round, order=a.order, beta=a.beta, sampler=a.sampler,
                obs=a.obs, Bset=a.Bset, R=a.R, ngraphs=a.ngraphs, drop=a.drop, eta=a.eta, maxit=a.maxit,
                resume=a.resume, tag=a.tag)
    print('checkpoint:', path)
