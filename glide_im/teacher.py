"""Teachers that build training labels with the simulator only.

gpi_teacher     : Gumbel policy improvement with sequential halving (the teacher of GLIDE-IM). In every teacher round
                  the accepted policy's Gumbel-top-m nodes are scored by the spread of S + {v} with sequential halving
                  (4, 8, 16 and 32 runs, common random numbers) and the best b are appended, b = max(B, ceil(k/8)), so
                  at most eight rounds per teacher (b_round=1 re-scores after every seed). The label is the order found.
sampled_teacher : best of beta sampled seed sets of the accepted policy (the self-improvement signal of the ablation);
                  sampler='wor' draws distinct sets by Gumbel-top-k in two halves, the second biased towards the nodes
                  of the better sets of the first.
imm_teacher     : the greedy order of IMM on the true graph (the solver teacher of the ablation; needs numba).
Costs are counted in spread evaluations at R = 48 runs."""
import math

import numpy as np
import torch

from .diffusion import SIM
from .prior import degree_seeds

IMM_COST = 238.0 / 48.0   # mean cost of one Gumbel teacher call, charged to every IMM label


def svals(inst, S, R, fresh=False):
    """Spreads of S on the true graph over R runs (common random numbers of the instance unless fresh)."""
    r = np.random.default_rng(inst.crn + (7919 if fresh else 0))
    return SIM[inst.model](inst.g_true, np.asarray(S, dtype=np.int64), R, r)


def gpi_teacher(star, inst, k, B, logits, m=8, halving=True, gumbel=True, b_round=None):
    """Returns (ordered seed set, cost). logits(pol, inst, k, S, B) is the scoring function of the policy."""
    S = []; cost = 0.0; Bt = max(B, int(math.ceil(k / 8))) if b_round is None else int(b_round)
    while len(S) < k:
        b = min(Bt, k - len(S))
        with torch.no_grad():
            lg = logits(star, inst, k, S, Bt).clone()
        if S: lg[S] = -1e9
        g = lg - torch.log(-torch.log(torch.rand(inst.n).clamp(1e-12, 1 - 1e-12))) if gumbel else lg
        cand = [int(v) for v in torch.topk(g, min(inst.n - len(S), max(m, b))).indices]
        sc = {}
        for R in ((4, 8, 16, 32) if halving else (32,)):
            for v in cand: sc[v] = float(svals(inst, S + [v], R).mean())
            cost += len(cand) * R / 48
            keep = max(b, 2 if R < 32 else b)
            cand = sorted(cand, key=lambda v: -sc[v])[:max(keep, len(cand) // 2)]
            if len(cand) <= max(b, 2): break
        S += sorted(cand, key=lambda v: -sc[v])[:b]
    return S, cost


def _sample_distinct(star, inst, k, B, kap, count, select, bias=None, seen=None):
    """count seed sets drawn by Gumbel-top-k, each different from the sets in seen (at most four tries per set)."""
    out = []; seen = set() if seen is None else seen
    for _ in range(count):
        for _t in range(4):
            S = select(star, inst, k, False, B, kap, bias=bias, gumbel=True); f = frozenset(S)
            if f not in seen: break
        seen.add(f); out.append(S)
    return out


def sampled_teacher(star, inst, k, B, select, rng, nb, kap, r_top=3, warm=False, sampler='plain', eta_adv=1.0):
    """Best of nb sampled seed sets (plus the degree seeds during warm-up), re-scored on fresh runs.
    Returns (seed set, random order of it, cost)."""
    if sampler == 'wor':
        seen = set(); h = nb // 2
        cands = _sample_distinct(star, inst, k, B, kap, h, select, seen=seen)
        s1 = [float(svals(inst, S, 48).mean()) for S in cands]
        A = np.zeros(inst.n); C = np.zeros(inst.n); mu = float(np.mean(s1)); sd = float(np.std(s1)) + 1e-9
        for S, v in zip(cands, s1): A[S] += (v - mu) / sd; C[S] += 1
        adv = torch.tensor(np.where(C > 0, A / np.maximum(C, 1), 0.0), dtype=torch.float32) * float(eta_adv)
        c2 = _sample_distinct(star, inst, k, B, kap, nb - h, select, bias=adv, seen=seen)
        s2 = [float(svals(inst, S, 48).mean()) for S in c2]
        cands += c2; sc = s1 + s2; cost = 1.0 * len(cands)
    else:
        cands = [select(star, inst, k, False, B, kap) for _ in range(nb)]
        sc = [float(svals(inst, S, 48).mean()) for S in cands]; cost = 1.0 * len(cands)
    if warm:
        cands.append(degree_seeds(inst.Gobs, k)); sc.append(float(svals(inst, cands[-1], 48).mean())); cost += 1.0
    order_ = list(np.argsort(sc)[::-1])
    top = order_[:r_top]
    re = [(svals(inst, cands[i], 96, fresh=True), i) for i in top]; cost += 2 * len(top)
    vb, ib = max(re, key=lambda x: x[0].mean()); Sb = cands[ib]
    return Sb, [int(x) for x in rng.permutation(Sb)], cost


def imm_teacher(inst, k):
    """IMM (Tang et al., SIGMOD 2015) on the true graph; its greedy order is the label. Returns (seed set, cost)."""
    from .imm import imm_on_graph
    seed = int(inst.rng.integers(1 << 30))
    return imm_on_graph(inst.g_true, inst.model, k, seed), IMM_COST
