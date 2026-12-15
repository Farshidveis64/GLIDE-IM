"""GLIDE-IM under the protocols of HIM (Qiao et al., IEEE TKDE 2026) on HIM's graph files, scored as in the paper.

Protocols (--protocols):
  IC   : one probability 1/deg(e[1]) per stored edge e, used in both directions, with the early stop of HIM's released
         code (a cascade ends when two consecutive steps activate equally many nodes)
  LT   : unweighted fraction of active neighbours, thresholds U[0.5, 0.9] in every simulation
  WIC  : the hidden edge probabilities of HIM's release, with the same early stop
  WLT  : the hidden in-weights of HIM's release, thresholds U[0.5, 0.9] (YouTube: U[0.7, 0.9])
  OTV, OLTU, OLTF : regimes outside every training range, without early stop: trivalency IC (p_e from
         {0.1, 0.01, 0.001} per undirected edge, fixed with generator seed 2027, the assignment hidden), LT with
         thresholds U[0, 1], and LT with one fixed threshold 0.5.
Budgets k = floor(n * pct / 100) for pct in 1, 5, 10. Spread in % of the nodes: 100 runs (random stream 424242) and
1,000 runs (stream 777777) up to 50,000 nodes; for IC and WIC the value without the early stop is reported as well.

Methods (--methods; checkpoints in checkpoints/):
  matched       : the policy trained for the protocol: glide50k_IC (IC), glide_WICR (WIC), glide_LTH (LT),
                  glide_WLTR (WLT); these were selected on the development networks Cora-ML and Power Grid
  canonical     : glide_IC (IC, WIC, OTV) or glide_LT (LT, WLT, OLTU, OLTF)
  family        : one policy per family, glide_ICR or glide_LTR
  blind         : the same regimes without stated information, glide_ICB or glide_LTB
  canonical_own : the canonical policies with their own canonical estimate (unseen regimes only)
  WICR, LTH, WLTR : a matched policy under an unseen regime (OTV: WICR; OLTU, OLTF: LTH, WLTR)
  degree_discount, degree : the heuristics (degree discount with p = 0.037 under OTV and 1/d(v) otherwise)
Information given to the activation estimate (8 simulations per round): IC and LT the protocol itself (known
parameters); WIC the midpoint of the range stated by HIM's configuration (canonical: the policy's own p = 1/d(v));
WLT uniform in-weights and the stated threshold range; OTV p = 0.037 on every edge; OLTU and OLTF the regime itself;
blind and canonical_own the canonical rule (IC: p = 1/d(v); LT: unweighted, U[0.3, 0.6]). No policy parameter is
updated and no propagation history is read.

Requires a clone of HIM's repository (github.com/PlaymakerQ/HIM, revision 24e9777), which holds the graphs
(data/<ds>/<ds>.G) and the hidden parameters (configs/diffusion/<ds>_{WIC,WLT}_random_probs.pkl):

    git clone https://github.com/PlaymakerQ/HIM third_party/HIM && git -C third_party/HIM checkout 24e9777
    python scripts/evaluate_him_protocol.py --datasets cora_ml,power_grid,facebook,github --protocols IC,WIC,LT,WLT
    python scripts/evaluate_him_protocol.py --datasets youtube --protocols WIC,WLT
    python scripts/evaluate_him_protocol.py --protocols OTV,OLTU,OLTF --methods canonical,family,degree_discount"""
import argparse
import json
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
from glide_im import regimes
from glide_im.baselines import degree_discount_p
from glide_im.diffusion import Graph, act_estimate
from glide_im.encoder import use_chunked_forward
from glide_im.policy import load_policy, resolve_device
from glide_im.selection import LARGE, round_rule, select

FAMILY = {'IC': 'IC', 'WIC': 'IC', 'OTV': 'IC', 'LT': 'LT', 'WLT': 'LT', 'OLTU': 'LT', 'OLTF': 'LT'}
EVAL_PROTO = {'IC': 'ICcode', 'LT': 'LT', 'WIC': 'WIC', 'WLT': 'WLT'}
TRUNC = {'IC': True, 'LT': False, 'WIC': True, 'WLT': False}
TV_VALUES = (0.1, 0.01, 0.001)
TV_MEAN = sum(TV_VALUES) / 3.0
OOD_LT = {'OLTU': (0.0, 1.0), 'OLTF': (0.5, 0.5)}
MATCHED = {'IC': 'glide50k_IC', 'WIC': 'glide_WICR', 'LT': 'glide_LTH', 'WLT': 'glide_WLTR'}
VALID = {'IC': ('matched', 'canonical', 'family', 'blind'), 'WIC': ('matched', 'canonical', 'family', 'blind'),
         'LT': ('matched', 'canonical', 'family', 'blind'), 'WLT': ('matched', 'canonical', 'family', 'blind'),
         'OTV': ('canonical', 'canonical_own', 'WICR', 'family', 'blind'),
         'OLTU': ('canonical', 'canonical_own', 'LTH', 'WLTR', 'family', 'blind'),
         'OLTF': ('canonical', 'canonical_own', 'LTH', 'WLTR', 'family', 'blind')}
HEURISTICS = ('degree_discount', 'degree')


def checkpoint_stem(method, protocol):
    fam = FAMILY[protocol]
    if method == 'matched': return MATCHED[protocol]
    if method in ('canonical', 'canonical_own'): return f'glide_{fam}'
    if method == 'family': return f'glide_{fam}R'
    if method == 'blind': return f'glide_{fam}B'
    return f'glide_{method}'                                     # WICR, LTH, WLTR


def act_protocol(gH, protocol, S, Rr, rng):
    """Activation frequency under an IC-type protocol (gH.p) or LT with thresholds U[0.5, 0.9] (HIM's machinery)."""
    S = np.asarray(S, dtype=np.int64)
    if len(S) == 0:
        return np.zeros(gH.n)
    if protocol in ('IC', 'ICcode', 'WIC'):
        act = np.zeros((Rr, gH.n), bool); act[:, S] = True; fr = act.copy()
        for _ in range(hs.STEPS):
            if not fr.any():
                break
            m = fr[:, gH.src] & ~act[:, gH.dst]; rows, e = np.nonzero(m)
            hit = rng.random(len(e)) <= gH.p[e]
            new = np.zeros((Rr, gH.n), bool); new[rows[hit], gH.dst[e[hit]]] = True
            new &= ~act; act |= new; fr = new
        return act.mean(0)
    th = rng.uniform(0.5, 0.9, size=(Rr, gH.n)); act = np.zeros((Rr, gH.n), bool); act[:, S] = True
    for _ in range(hs.STEPS):
        infl = (gH.AT @ act.T.astype(np.float32)).T / np.maximum(gH.deg, 1)
        new = (~act) & (infl >= th) & (gH.deg > 0)
        if not new.any():
            break
        act |= new
    return act.mean(0)


def act_lt_known(gH, lo, hi):
    """Activation frequency under an LT regime itself (unweighted, thresholds U[lo, hi]; lo = hi: fixed threshold)."""
    def f(g_obs, m, S, Rr, rng):
        S = np.asarray(S, dtype=np.int64)
        if len(S) == 0:
            return np.zeros(gH.n)
        th = rng.uniform(lo, hi, size=(Rr, gH.n)) if hi > lo else np.full((Rr, gH.n), lo)
        act = np.zeros((Rr, gH.n), bool); act[:, S] = True
        for _ in range(hs.STEPS):
            infl = (gH.AT @ act.T.astype(np.float32)).T / np.maximum(gH.deg, 1)
            new = (~act) & (infl >= th) & (gH.deg > 0)
            if not new.any():
                break
            act |= new
        return act.mean(0)
    return f


def _est_ic(g_obs, m, S, Rr, rng):
    return act_estimate(g_obs, 'IC', S, Rr, rng)


def _est_lt_canonical(g_obs, m, S, Rr, rng):
    return act_estimate(g_obs, 'LT', S, Rr, rng)


def estimator(protocol, method, ds, gH, inst):
    """The activation estimate a method is allowed under a protocol; may store stated information on inst.g_obs."""
    fam = FAMILY[protocol]
    if method in ('canonical_own', 'blind'):
        return _est_ic if fam == 'IC' else _est_lt_canonical
    if protocol in ('IC', 'LT'):                                     # known parameters
        return lambda g_obs, m, S, Rr, rng: act_protocol(gH, EVAL_PROTO[protocol], S, Rr, rng)
    if protocol == 'WIC':
        if method == 'canonical':                                    # the policy's own p = 1/d(v)
            return _est_ic
        lo, hi = hs.wic_range(ds)                                    # stated range only
        inst.g_obs.p = np.full(len(inst.g_obs.src), 0.5 * (lo + hi))
        return _est_ic
    if protocol == 'WLT':                                            # uniform in-weights, stated threshold range
        lo, hi = hs.wlt_range(ds)
        inst.g_obs.th_lo, inst.g_obs.th_hi = lo, hi
        return lambda g_obs, m, S, Rr, rng: regimes.act_estimate(g_obs, 'WLTR', S, Rr, rng)
    if protocol == 'OTV':                                            # stated distribution, hidden assignment
        inst.g_obs.p = np.full(len(inst.g_obs.src), TV_MEAN)
        return _est_ic
    return act_lt_known(gH, *OOD_LT[protocol])


def eval_graph(ds, protocol, G):
    if protocol in EVAL_PROTO:
        return hs.make_graph(ds, EVAL_PROTO[protocol], G)
    g = hs.HGraph(G)
    if protocol == 'OTV':
        canon = np.minimum(g.src, g.dst) * g.n + np.maximum(g.src, g.dst)
        uniq, inv = np.unique(canon, return_inverse=True)
        g.p = np.asarray(TV_VALUES, np.float32)[np.random.default_rng(2027).integers(3, size=len(uniq))][inv]
    return g


def score(gH, ds, protocol, S, R, seed, trunc=None):
    rng = np.random.default_rng(seed); S = np.asarray(S, dtype=np.int64)
    if protocol in EVAL_PROTO:
        return hs.spread(gH, ds, EVAL_PROTO[protocol], S, R, rng, trunc=TRUNC[protocol] if trunc is None else trunc)
    if protocol == 'OTV':
        return hs.ic_like(gH, S, R, rng, trunc=False)
    return hs.lt_like(gH, S, R, rng, *OOD_LT[protocol], False)


class HIMInstance:
    """Deployment instance on a HIM graph (adjacency only; self-loops are not adjacency for the encoder)."""
    def __init__(self, G, policy_model, rng):
        self.n = G.number_of_nodes(); self.model = policy_model; self.rng = rng; self.R_obs = 8
        A = sps.csr_matrix(nx.to_scipy_sparse_array(G, nodelist=range(self.n), format='csr'), dtype=np.float32)
        A.setdiag(0); A.eliminate_zeros(); A.data[:] = 1.0
        self.A = A
        self.g_obs = Graph(A)
        coo = A.tocoo(); self.ei = torch.tensor(np.stack([coo.row, coo.col]), dtype=torch.long)
        nc, lab = connected_components(A, directed=False); sz = np.bincount(lab)
        self.comp = lab; self.share = sz[lab] / self.n
        self.nbrs = np.split(A.indices, A.indptr[1:-1])
        self.estimator = None


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--datasets', default='cora_ml,power_grid,facebook,github')
    ap.add_argument('--protocols', default='IC,WIC,LT,WLT')
    ap.add_argument('--methods', default='matched')
    ap.add_argument('--seeds', default='0,1,2', help='training seeds of the checkpoints')
    ap.add_argument('--pcts', default='1,5,10')
    ap.add_argument('--him-root', default=os.environ.get('HIM_ROOT', os.path.join(ROOT, 'third_party', 'HIM')))
    ap.add_argument('--ckpt-dir', default=CKPT)
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'him_protocol.csv'))
    ap.add_argument('--seed-dir', default=None, help='optional folder for the selected seed sets')
    ap.add_argument('--device', default='auto', help="'auto' (a GPU if PyTorch sees one), 'cuda', 'cuda:1', ...")
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = resolve_device(a.device)
    hs.set_him_root(a.him_root)
    if a.seed_dir:
        os.makedirs(a.seed_dir, exist_ok=True)
    pcts = [int(p) for p in a.pcts.split(',')]
    out = ResumableCSV(a.out, ['dataset', 'protocol', 'method', 'checkpoint', 'seed', 'k_pct', 'k', 'spread100', 'sd100',
                               'spread100_full', 'spread1000', 'sd1000', 'sel_time', 'rounds', 'mean_seed_degree'],
                       ['dataset', 'protocol', 'method', 'seed', 'k_pct'])
    for ds in a.datasets.split(','):
        G = hs.load_him_graph(ds); n = G.number_of_nodes()
        for protocol in a.protocols.split(','):
            gH = eval_graph(ds, protocol, G)              # evaluator graph: self-loops kept, as in HIM
            fam = FAMILY[protocol]
            for method in a.methods.split(','):
                if method not in VALID[protocol] + HEURISTICS:
                    print(f'skip: {method} is not defined under {protocol}', flush=True); continue
                seeds = [0] if method in HEURISTICS else [int(s) for s in a.seeds.split(',')]
                for seed in seeds:
                    if all(out.has(ds, protocol, method, seed, p) for p in pcts): continue
                    inst = HIMInstance(G, fam, np.random.default_rng(1000 + seed))
                    deg = np.asarray(inst.A.sum(1)).ravel()
                    pol = None; ck = ''
                    if method not in HEURISTICS:
                        ck = f'{checkpoint_stem(method, protocol)}_s{seed}.pt'
                        pol = load_policy(os.path.join(a.ckpt_dir, ck), device=dev)
                        if n > LARGE: use_chunked_forward(pol.enc)
                        inst.estimator = estimator(protocol, method, ds, gH, inst)
                    for pct in pcts:
                        if out.has(ds, protocol, method, seed, pct): continue
                        k = int(n * pct * 0.01); t = time.time(); rounds = ''
                        if method == 'degree_discount':
                            S = degree_discount_p(nx.from_scipy_sparse_array(inst.A), k, TV_MEAN if protocol == 'OTV' else None)
                        elif method == 'degree':
                            S = [int(v) for v in np.argsort(-deg, kind='stable')[:k]]
                        else:
                            B, B_in = round_rule(n, k)
                            inst.rng = np.random.default_rng(1000 + seed)
                            S = select(pol, inst, k, True, B, B_in=B_in); rounds = math.ceil(k / B)
                        st = time.time() - t
                        v = 100 * score(gH, ds, protocol, S, 100, 424242) / n
                        vf = 100 * score(gH, ds, protocol, S, 100, 424242, trunc=False) / n if TRUNC.get(protocol) else v
                        v1 = 100 * score(gH, ds, protocol, S, 1000, 777777) / n if n <= 50000 else np.array([np.nan])
                        if a.seed_dir:
                            json.dump([int(x) for x in S], open(os.path.join(a.seed_dir, f'{ds}_{protocol}_{method}_s{seed}_k{pct}.json'), 'w'))
                        out.add([ds, protocol, method, ck, seed, pct, k, round(float(v.mean()), 3), round(float(v.std()), 3),
                                 round(float(vf.mean()), 3), round(float(np.nanmean(v1)), 3), round(float(np.nanstd(v1)), 3),
                                 round(st, 1), rounds, round(float(deg[S].mean()), 2)])
                        print(ds, protocol, method, seed, pct, k, f'{v.mean():.2f}+-{v.std():.2f}', f'{st:.0f}s', flush=True)
