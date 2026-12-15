"""Round-wise seed selection with a frozen GLIDE-IM policy.

Every round re-encodes the observed graph with the seed indicator and the activation estimate of the current seeds
(R_obs simulations of the diffusion model), scores all unselected nodes, and takes the B best (greedy) or samples them
(training); after each pick the neighbours of the new seed are discounted by softplus(beta_nb).

The encoder and the head run on the device of the policy (a GPU when the policy was moved there); the simulations of
the activation estimate and the selection bookkeeping stay with NumPy, and the scores come back as a host tensor."""
import math

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from .diffusion import act_estimate
from .encoder import use_chunked_forward
from .instance import Instance, LeanInstance
from .policy import policy_device

LARGE = 20000   # graphs above this size use at most 50 rounds and the memory-lean encoder pass


def cond(inst, S, k, B):
    """Conditioning inputs c_i: remaining budget, round size, component share, seeded component, component coverage,
    activation estimate. Returns (C, act)."""
    n = inst.n
    est = getattr(inst, 'estimator', None) or act_estimate
    act = est(inst.g_obs, inst.model, S, inst.R_obs, inst.rng) if len(S) else np.zeros(n)
    comp = inst.comp
    seeded_c = set(comp[list(S)]) if len(S) else set()
    seeded = np.isin(comp, list(seeded_c)).astype(float) if seeded_c else np.zeros(n)
    nc = comp.max() + 1
    csum = np.bincount(comp, weights=act, minlength=nc); ccnt = np.bincount(comp, minlength=nc)
    comp_cov = (csum / np.maximum(ccnt, 1))[comp]
    C = np.stack([np.full(n, (k - len(S)) / k), np.full(n, B / 16.0), inst.share, seeded, comp_cov, act], 1)
    return torch.tensor(C, dtype=torch.float32), act


def node_inputs(pol, inst, S, act):
    """Encoder inputs x_i = [1, 1[v_i in S], a_i(S)] (the ablations without re-encoding or activation channel zero them)."""
    x = torch.zeros(inst.n, 3)
    x[:, 0] = 1.0
    if getattr(pol, 'reencode', True):
        if len(S): x[list(S), 1] = 1.0
        if getattr(pol, 'act', True): x[:, 2] = torch.tensor(act, dtype=torch.float32)
    return x


def logits(pol, inst, k, S, B):
    """Scores of all nodes for the next round. Some ablations switch off inputs of the head: zero_c lists columns of
    c set to zero, zero_m sets the graph state z_G to zero."""
    c, act = cond(inst, S, k, B)
    zc = getattr(pol, 'zero_c', None)
    if zc:
        c[:, zc] = 0.0
    x = node_inputs(pol, inst, S, act); ei = inst.ei
    dev = policy_device(pol)
    if dev.type != 'cpu':
        if getattr(inst, '_ei_dev', None) is None or inst._ei_dev.device != dev:
            inst._ei_dev = inst.ei.to(dev)
        x, c, ei = x.to(dev), c.to(dev), inst._ei_dev
    z, zG = pol.enc(x, ei, k / inst.n)
    if getattr(pol, 'zero_m', False):
        zG = torch.zeros_like(zG)
    return pol.head(torch.cat([z, zG.expand(inst.n, -1), c], 1)).squeeze(-1).cpu()


@torch.no_grad()
def select(pol, inst, k, greedy=True, B=1, kappa=1.0, B_in=None, bias=None, gumbel=False):
    """Select k seeds in rounds of B. greedy=False samples each round (Plackett-Luce with temperature kappa);
    gumbel=True takes the top of the logits perturbed by Gumbel noise instead (sampling without replacement), and bias
    is added to the logits first (sampled teacher). B_in is the round size given to the policy (defaults to B)."""
    B_in = B if B_in is None else B_in
    S = []; taken = np.zeros(inst.n, bool); nbd = F.softplus(pol.beta_nb).item()
    while len(S) < k:
        lg = logits(pol, inst, k, S, B_in).clone()
        if bias is not None: lg = lg + bias
        lg[torch.tensor(taken)] = -1e9
        if gumbel: lg = lg / kappa - torch.log(-torch.log(torch.rand(inst.n).clamp(1e-12, 1 - 1e-12)))
        for _ in range(min(B, k - len(S))):
            u = int(torch.argmax(lg)) if (greedy or gumbel) else int(torch.distributions.Categorical(logits=lg / kappa).sample())
            S.append(u); taken[u] = True; lg[u] = -1e9
            if nbd > 0:
                for j in inst.nbrs[u]:
                    if not taken[j]: lg[j] -= nbd
    return S


def round_rule(n, k):
    """Deployment rule of the paper: B = min(8, ceil(k/64)) up to 20,000 nodes; above, at most 50 rounds
    (B = ceil(k/50)) with the round-size input capped at 16. Returns (B, B_in)."""
    if n > LARGE:
        B = max(1, math.ceil(k / 50)); return B, min(B, 16)
    B = min(8, max(1, math.ceil(k / 64))); return B, B


def select_seeds(pol, graph, model, k, seed=0, estimator=None):
    """Zero-shot seed selection on one network.
    graph: networkx.Graph with nodes 0..n-1, or a symmetric scipy sparse adjacency. model: 'IC', 'LT' or 'SIS' (the
    simulator of the activation estimate). seed: training seed of the checkpoint (fixes the random stream of the
    activation estimates). estimator: optional function (g_obs, model, S, R, rng) -> activation frequencies, used
    instead of the simulator of `model` (see glide_im.regimes.stated_estimator)."""
    if sp.issparse(graph):
        A = sp.csr_matrix(graph, dtype=np.float32); A.data[:] = 1.0; n = A.shape[0]; G = None
    else:
        G = graph; n = G.number_of_nodes(); A = None
    if n > LARGE:
        if A is None:
            A = sp.csr_matrix(nx.to_scipy_sparse_array(G, nodelist=range(n), format='csr'), dtype=np.float32); A.data[:] = 1.0
        inst = LeanInstance(A, model, np.random.default_rng(11))
        use_chunked_forward(pol.enc)
    else:
        if G is None:
            G = nx.from_scipy_sparse_array(A); G.remove_edges_from(nx.selfloop_edges(G))
        inst = Instance(G, G, model, np.random.default_rng(11))
    if estimator is not None:
        inst.estimator = estimator
    B, B_in = round_rule(n, k)
    inst.rng = np.random.default_rng(1000 + seed)
    return [int(v) for v in select(pol, inst, k, True, B, B_in=B_in)]
