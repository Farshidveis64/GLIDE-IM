"""Training regimes beyond the canonical IC, LT and SIS.

A regime fixes, for every training instance, the hidden diffusion parameters (written into the true graph, which the
teacher and the validation simulate) and the stated information that the activation estimate receives (set on the
observed graph). Architecture, teacher, prior pools and observation model are those of the canonical policies.

Policies matched to the protocols of HIM (Qiao et al., IEEE TKDE 2026):
  LTH  : LT with node thresholds U[0.5, 0.9] drawn in every simulation and the unweighted fraction of active
         neighbours. The parameters are known, so the estimate uses the same model.
  WICR : WIC with hidden edge probabilities. Each instance draws a stated range [lo, hi] (lo ~ U[0, 0.1],
         hi = lo + U[0.05, 0.15]) and one probability per undirected edge, p_e ~ U[lo, hi], used in both directions.
         The estimate knows only the range and uses p = (lo + hi) / 2 on every edge.
  WLTR : WLT with hidden in-weights drawn as HIM's generator draws them (U(0, 1) + 1e-9 per in-neighbour, a random
         subset of random size raised by 1 + U(0, 1), normalized to sum 1) and node thresholds U[lo, hi] in every
         simulation, with the stated range (0.5, 0.9) with probability 2/3 and (0.7, 0.9) with probability 1/3. The
         estimate uses uniform in-weights and the stated range.
One policy per diffusion family, with stated information:
  ICR  : the weighted cascade p = 1/d(v) (known) with probability 1/3; otherwise hidden p_e ~ U[lo, hi] as in WICR,
         estimated with the midpoint of the stated range.
  LTR  : thresholds U[lo, hi], with [lo, hi] one of (0.3, 0.6), (0.5, 0.9), (0.7, 0.9) with probability 1/2 and
         otherwise lo ~ U[0.2, 0.75], hi = min(lo + U[0.15, 0.45], 0.95); in-weights uniform (known) or hidden from
         HIM's generator with probability 1/2 each. The estimate uses uniform in-weights and the stated range.
Without stated information (ablation):
  ICB, LTB : the regimes of ICR and LTR, with the canonical estimate (IC: p = 1/d(v); LT: unweighted, U[0.3, 0.6])
             whatever the regime, so that the policy cannot tell the regimes apart.
Importing this module registers the simulators of these regimes in glide_im.diffusion.SIM."""
import numpy as np
import scipy.sparse as sp

from . import diffusion as D
from .instance import Instance

CANONICAL = ('IC', 'LT', 'SIS')
MATCHED = ('LTH', 'WICR', 'WLTR')
FAMILY = ('ICR', 'LTR')
BLIND = ('ICB', 'LTB')
REGIMES = CANONICAL + MATCHED + FAMILY + BLIND
CANON_LT = ((0.3, 0.6), (0.5, 0.9), (0.7, 0.9))


# ---------------------------------------------------------------- linear threshold with a stated range
def lt_final(g, S, R, rng, lo, hi, W=None):
    """Final active sets (R x n) of LT with thresholds U[lo, hi] drawn per simulation. W: in-weights (row = target);
    None uses the unweighted fraction of active neighbours."""
    act = np.zeros((R, g.n), bool)
    act[:, S] = True
    th = rng.uniform(lo, hi, size=(R, g.n))
    while True:
        if W is not None:
            infl = (W @ act.T.astype(np.float32)).T
        else:
            infl = (g.AT @ act.T.astype(np.float32)).T / np.maximum(g.deg, 1)
        new = (~act) & (infl >= th) & (g.deg > 0)
        if not new.any():
            return act
        act |= new


def lt_counts(g, S, R, rng, lo, hi, W=None):
    out = np.zeros(R)
    per = max(1, int(4e7 // max(g.n, 1)))
    for a in range(0, R, per):
        b = min(R, a + per)
        out[a:b] = lt_final(g, S, b - a, rng, lo, hi, W).sum(1)
    return out


def sim_lth(g, S, R, rng):
    return lt_counts(g, np.asarray(S, dtype=np.int64), R, rng, 0.5, 0.9)


def sim_lt_stated(g, S, R, rng):
    """LT with the thresholds and (optional) in-weights stored on the graph (WLTR, LTR, LTB)."""
    return lt_counts(g, np.asarray(S, dtype=np.int64), R, rng, g.th_lo, g.th_hi, getattr(g, 'W', None))


def him_weights(g, rng):
    """In-weights drawn as HIM's generator draws them (components.py, branch 'PLT'), one row per target node."""
    A = g.A.tocsr()
    data = np.zeros(A.nnz, np.float32)
    for u in range(g.n):
        a, b = A.indptr[u], A.indptr[u + 1]
        d = b - a
        if d == 0:
            continue
        w = rng.random(d) + 1e-9
        nb = int(rng.integers(0, d + 1))            # random.randint(0, d), both ends included
        idx = rng.choice(d, nb, replace=False)
        w[idx] += 1 + rng.random(nb)
        data[a:b] = w / w.sum()
    return sp.csr_matrix((data, A.indices.copy(), A.indptr.copy()), shape=A.shape)


# ---------------------------------------------------------------- activation estimates (policy inputs)
def act_estimate(g, model, S, R, rng):
    """Activation estimate of a regime on the observed graph g, which holds the stated information."""
    S = np.asarray(S, dtype=np.int64)
    if model in CANONICAL:
        return D.act_estimate(g, model, S, R, rng)
    if len(S) == 0:
        return np.zeros(g.n)
    if model in ('WICR', 'ICR', 'ICB'):            # g.p: the stated midpoint (WICR, ICR) or 1/d(v) (ICB, and ICR's
        return D.act_estimate(g, 'IC', S, R, rng)  # weighted-cascade instances)
    if model == 'LTB':
        return D.act_estimate(g, 'LT', S, R, rng)
    if model == 'LTH':
        return lt_final(g, S, R, rng, 0.5, 0.9).mean(0)
    if model in ('WLTR', 'LTR'):                    # uniform in-weights, stated threshold range
        return lt_final(g, S, R, rng, g.th_lo, g.th_hi).mean(0)
    raise ValueError(model)


def _uniform_edge_probs(g, rng, lo, hi):
    """One probability p_e ~ U[lo, hi] per undirected edge, used in both directions."""
    canon = np.minimum(g.src, g.dst) * g.n + np.maximum(g.src, g.dst)
    uniq, inv = np.unique(canon, return_inverse=True)
    return rng.uniform(lo, hi, len(uniq))[inv]


class RegimeInstance(Instance):
    """Training instance of a regime: its hidden parameters are drawn per instance from the instance's random stream
    and stored on the true graph; the stated information is stored on the observed graph."""

    def __init__(self, G, Gobs, model, rng, **kw):
        super().__init__(G, Gobs, model, rng, **kw)
        self.estimator = act_estimate
        self.params = None
        if model in CANONICAL or model == 'LTH':
            return
        prng = np.random.default_rng(int(rng.integers(1 << 30)))
        gt, go = self.g_true, self.g_obs
        if model == 'WICR':
            lo = float(prng.uniform(0.0, 0.1)); hi = lo + float(prng.uniform(0.05, 0.15))
            gt.p = _uniform_edge_probs(gt, prng, lo, hi)
            go.p = np.full(len(go.src), 0.5 * (lo + hi))
            self.params = (lo, hi)
        elif model == 'WLTR':
            lo, hi = (0.5, 0.9) if prng.random() < 2.0 / 3.0 else (0.7, 0.9)
            gt.W = him_weights(gt, prng)
            gt.th_lo, gt.th_hi = lo, hi
            go.th_lo, go.th_hi = lo, hi
            self.params = (lo, hi)
        elif model in ('ICR', 'ICB'):
            if prng.random() < 1.0 / 3.0:
                self.params = ('wc',)                   # both graphs keep p = 1/d(v)
            else:
                lo = float(prng.uniform(0.0, 0.1)); hi = lo + float(prng.uniform(0.05, 0.15))
                gt.p = _uniform_edge_probs(gt, prng, lo, hi)
                if model == 'ICR':
                    go.p = np.full(len(go.src), 0.5 * (lo + hi))
                self.params = ('uni', lo, hi)
        elif model in ('LTR', 'LTB'):
            if prng.random() < 0.5:
                lo, hi = CANON_LT[int(prng.integers(len(CANON_LT)))]
            else:
                lo = float(prng.uniform(0.2, 0.75)); hi = min(lo + float(prng.uniform(0.15, 0.45)), 0.95)
            gt.W = None if prng.random() < 0.5 else him_weights(gt, prng)
            gt.th_lo, gt.th_hi = lo, hi
            if model == 'LTR':
                go.th_lo, go.th_hi = lo, hi
            self.params = ('w' if gt.W is not None else 'u', lo, hi)
        else:
            raise ValueError(model)


def instance_class(model):
    """Instance class for training under `model` (a canonical model or a regime of this module)."""
    if model in ('IC', 'LT', 'SIS'):
        return Instance
    if model in REGIMES:
        return RegimeInstance
    raise ValueError(f'unknown diffusion model or regime: {model}')


def stated_estimator(model, p_range=None, threshold_range=None):
    """Activation estimate for deployment when the diffusion parameters are hidden and only a range is stated:
    model 'WIC' (edge probabilities in p_range, estimated with its midpoint) or 'WLT' (in-weights unknown, node
    thresholds in threshold_range, estimated with uniform in-weights). Returns a function for select_seeds."""
    if model == 'WIC':
        lo, hi = p_range

        def est(g, m, S, R, rng):
            if getattr(g, '_stated_p', None) != (lo, hi):
                g.p = np.full(len(g.src), 0.5 * (lo + hi)); g._stated_p = (lo, hi)
            return D.act_estimate(g, 'IC', S, R, rng)
        return est
    if model == 'WLT':
        lo, hi = threshold_range

        def est(g, m, S, R, rng):
            S = np.asarray(S, dtype=np.int64)
            return lt_final(g, S, R, rng, lo, hi).mean(0) if len(S) else np.zeros(g.n)
        return est
    raise ValueError(model)


D.SIM.update({'LTH': sim_lth, 'WICR': D.ic, 'WLTR': sim_lt_stated,
              'ICR': D.ic, 'ICB': D.ic, 'LTR': sim_lt_stated, 'LTB': sim_lt_stated})
