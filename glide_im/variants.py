"""Encoder variants for the matched-training ablations and the sensitivity study. Every variant keeps the head,
the conditioning inputs, the selection rule and the evaluator of GLIDE-IM.

relay   : full | none (local only; an attention readout gives the graph state) | nobcast | last (relay only after the
          last iteration)
agg     : attn | mean (mean-pooled relay, as a standard virtual node)
local   : gated | softmax | gcn | gin | sage | gatv2
profile : multi-depth profile or last iteration only;  residual : broadcast added to or written over the node state
act     : activation-estimate channel;  reencode : re-encode every round or once
Two switches act on the inputs of the head (see selection.logits): zero_m sets the graph state z_G to zero and zero_c
lists columns of the conditioning vector c set to zero (0 remaining budget, 1 round size, 2 component share, 3 seeded
component, 4 component coverage, 5 activation estimate)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import Encoder
from .policy import C_DIM, GLIDEPolicy, mlp


class VarEncoder(Encoder):
    def __init__(self, d=32, L=3, H=2, d_in=3, relay='full', agg='attn', profile=True, residual=True, local='gated'):
        super().__init__(d=d, L=L, H=H, d_in=d_in)
        self.relay, self.agg, self.profile, self.residual, self.local = relay, agg, profile, residual, local
        if not profile: self.prof = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, d))
        if relay == 'none':  # attention readout of the final states for the head (never broadcast)
            self.ro_q = nn.Parameter(torch.zeros(d)); self.ro_k = nn.Linear(d, d); self.ro_v = nn.Linear(d, d)
        if local in ('gcn', 'gin', 'sage', 'gatv2'):
            self.lin = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
            self.lin2 = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
            if local == 'gin': self.eps = nn.Parameter(torch.zeros(L))
            if local == 'gatv2': self.att = nn.ModuleList([nn.Linear(d, 1, bias=False) for _ in range(L)])

    def local_step(self, l, e, src, dst, n):
        d, H, dev = self.d, self.H, e.device
        if self.local == 'gated':
            ps, pn = self.psi_s[l](e), self.psi_n[l](e)
            a_self = torch.sigmoid(self.gate_s[l](ps)); a_nb = torch.sigmoid(self.gate_n[l](ps[dst] + pn[src]))
            ms = self.Ws[l](e).view(n, H, d) * a_self[..., None]
            mn = self.Wn[l](e)[src].view(-1, H, d) * a_nb[..., None]
            agg = torch.zeros(n, H, d, device=dev).index_add_(0, dst, mn) + ms
            return F.relu(self.out[l](agg.reshape(n, H * d)))
        if self.local == 'softmax':  # GAT-style softmax over N(i) U {i}, per head
            ps, pn = self.psi_s[l](e), self.psi_n[l](e)
            ls = self.gate_s[l](ps); ln_ = self.gate_n[l](ps[dst] + pn[src])          # n,H ; E,H
            mx = torch.full((n, H), -1e9, device=dev).scatter_reduce(0, dst[:, None].expand(-1, H), ln_, 'amax', include_self=True)
            mx = torch.maximum(mx, ls)
            ws = torch.exp(ls - mx); wn = torch.exp(ln_ - mx[dst])
            den = ws + torch.zeros(n, H, device=dev).index_add_(0, dst, wn)
            ms = self.Ws[l](e).view(n, H, d) * (ws / den)[..., None]
            mn = self.Wn[l](e)[src].view(-1, H, d) * (wn / den[dst])[..., None]
            agg = torch.zeros(n, H, d, device=dev).index_add_(0, dst, mn) + ms
            return F.relu(self.out[l](agg.reshape(n, H * d)))
        deg = torch.zeros(n, device=dev).index_add_(0, dst, torch.ones(len(dst), device=dev))
        if self.local == 'gcn':
            norm = 1.0 / torch.sqrt((deg[src] + 1) * (deg[dst] + 1))
            h = self.lin[l](e); agg = torch.zeros(n, d, device=dev).index_add_(0, dst, h[src] * norm[:, None]) + h / (deg + 1)[:, None]
            return F.relu(agg)
        if self.local == 'gin':
            agg = torch.zeros(n, d, device=dev).index_add_(0, dst, e[src]) + (1 + self.eps[l]) * e
            return F.relu(self.lin2[l](F.relu(self.lin[l](agg))))
        if self.local == 'sage':
            mean = torch.zeros(n, d, device=dev).index_add_(0, dst, e[src]) / deg.clamp(min=1)[:, None]
            return F.relu(self.lin[l](e) + self.lin2[l](mean))
        if self.local == 'gatv2':
            h = self.lin[l](e); g = self.att[l](F.leaky_relu(self.lin2[l](e)[dst] + self.lin2[l](e)[src], 0.2)).squeeze(-1)
            gs = self.att[l](F.leaky_relu(2 * self.lin2[l](e), 0.2)).squeeze(-1)
            mx = torch.full((n,), -1e9, device=dev).scatter_reduce(0, dst, g, 'amax', include_self=True); mx = torch.maximum(mx, gs)
            wn = torch.exp(g - mx[dst]); ws = torch.exp(gs - mx); den = ws + torch.zeros(n, device=dev).index_add_(0, dst, wn)
            agg = torch.zeros(n, d, device=dev).index_add_(0, dst, h[src] * (wn / den[dst])[:, None]) + h * (ws / den)[:, None]
            return F.relu(agg)
        raise ValueError(self.local)

    def forward(self, x, ei, budget_frac):
        n = x.shape[0]; d = self.d
        e = self.inp(x); src, dst = ei
        m = self.mu + self.Wc(torch.tensor([budget_frac, math.log(n)], dtype=torch.float32, device=x.device))
        states = []
        for l in range(self.L):
            et = self.local_step(l, e, src, dst, n)
            use_relay = self.relay in ('full', 'nobcast') or (self.relay == 'last' and l == self.L - 1)
            if use_relay:
                vv = self.v[l](et)
                if self.agg == 'attn':
                    q = self.q[l](m); kk = self.k[l](et); a = torch.softmax(kk @ q / math.sqrt(d), dim=0); mh = a @ vv
                else:
                    mh = vv.mean(0)
                shat = (torch.sigmoid(self.ws[l](et)) * vv).sum(0) / math.log(n + 1)
                m = self.lnm[l](m + self.WM[l](mh) + self.WS[l](shat))
            bcast = self.relay in ('full', 'last') and use_relay
            if not self.residual: e = self.lne[l](self.WB[l](m).expand(n, -1).clone())
            else: e = self.lne[l](et + (self.WB[l](m) if bcast else 0.0))
            states.append(e)
        z = self.prof(torch.cat(states, 1)) if self.profile else self.prof(states[-1])
        if self.relay == 'none':
            a = torch.softmax(self.ro_k(e) @ self.ro_q / math.sqrt(d), 0); m = a @ self.ro_v(e)
        return z, m


class VarPolicy(GLIDEPolicy):
    def __init__(self, d=32, L=3, H=2, act=True, reencode=True, **enc):
        super().__init__(d=d)
        self.act, self.reencode = act, reencode
        self.enc = VarEncoder(d=d, L=L, H=H, d_in=3, **enc)
        self.head = mlp(2 * d + C_DIM, 1)


VARIANTS = {
    'full': dict(),                                   # GLIDE-IM
    # architecture ablations (matched training)
    'local': dict(relay='none'),                      # w/o relay (local only)
    'localcap': dict(relay='none', d=48),             # local only, capacity-matched
    'nobcast': dict(relay='nobcast'),                 # relay computed but never broadcast
    'last': dict(relay='last'),                       # relay after the last iteration only
    'meanbc': dict(agg='mean'),                       # mean-pooled relay (standard virtual node)
    'nores': dict(residual=False),                    # broadcast written over the node state
    'softmax': dict(local='softmax'),                 # softmax-normalized local attention
    'noprofile': dict(profile=False),                 # last iteration only
    'noact': dict(act=False),                         # no activation-estimate channel
    'noreenc': dict(reencode=False),                  # encode once, not once per round
    'gcn': dict(local='gcn', relay='none'),
    'gin': dict(local='gin', relay='none'),
    'sage': dict(local='sage', relay='none'),
    'gatv2': dict(local='gatv2', relay='none'),
    'gcn_relay': dict(local='gcn', relay='full'),
    'gcn_relay45': dict(local='gcn', relay='full', d=45),   # GCN + relay with as many parameters as GLIDE-IM
    'local_noro': dict(relay='none'),                 # local only, without readout (z_G = 0)
    'local_bare': dict(relay='none'),                 # ... and without component inputs and activation estimate in c
    'nocomp': dict(),                                 # GLIDE-IM without the component inputs of c
    # sensitivity
    'L1': dict(L=1), 'L2': dict(L=2), 'L4': dict(L=4),
    'd16': dict(d=16), 'd64': dict(d=64), 'H1': dict(H=1),
}


COMP, AHAT = [2, 3, 4], [5]
SWITCHES = {'local_noro': dict(zero_m=True), 'local_bare': dict(zero_m=True, zero_c=COMP + AHAT),
            'nocomp': dict(zero_c=COMP)}


def build(name):
    pol = VarPolicy(**VARIANTS[name])
    sw = SWITCHES.get(name, {})
    if sw:
        pol.zero_m, pol.zero_c = bool(sw.get('zero_m', False)), list(sw.get('zero_c', []))
    return pol
