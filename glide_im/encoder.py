"""Feature-free encoder of GLIDE-IM.

Every node starts from the same input channels (constant, seed indicator, activation estimate). Each of the L
iterations applies a sigmoid-gated local attention with H heads, updates one global relay state (attention mean plus a
gated sum channel), and broadcasts the relay back to every node through a residual connection followed by layer
normalization. The node embedding is the multi-depth profile of all L iterations.

Every tensor the forward pass creates is placed on the device of its input, so the encoder runs on a GPU as well.
"""
import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, d=32, L=3, H=2, d_in=3):
        super().__init__()
        self.d, self.L, self.H = d, L, H
        self.inp = nn.Linear(d_in, d)
        self.psi_s = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
        self.psi_n = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
        self.gate_s = nn.ModuleList([nn.Sequential(nn.Linear(d, 16), nn.LeakyReLU(0.2), nn.Linear(16, H)) for _ in range(L)])
        self.gate_n = nn.ModuleList([nn.Sequential(nn.Linear(d, 16), nn.LeakyReLU(0.2), nn.Linear(16, H)) for _ in range(L)])
        self.Ws = nn.ModuleList([nn.Linear(d, d * H, bias=False) for _ in range(L)])
        self.Wn = nn.ModuleList([nn.Linear(d, d * H, bias=False) for _ in range(L)])
        self.out = nn.ModuleList([nn.Linear(d * H, d) for _ in range(L)])
        self.q = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
        self.k = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
        self.v = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
        self.ws = nn.ModuleList([nn.Linear(d, 1) for _ in range(L)])
        self.WM = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
        self.WS = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
        self.WB = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
        self.lnm = nn.ModuleList([nn.LayerNorm(d) for _ in range(L)])
        self.lne = nn.ModuleList([nn.LayerNorm(d) for _ in range(L)])
        self.mu = nn.Parameter(torch.zeros(d)); self.Wc = nn.Linear(2, d)
        self.prof = nn.Sequential(nn.Linear(L * d, 64), nn.ReLU(), nn.Linear(64, d))

    def forward(self, x, ei, budget_frac):
        """x: (n, d_in) node inputs; ei: (2, E) directed edge index (both directions); budget_frac = k / n.
        Returns the node embeddings z (n, d) and the graph state z_G (d,)."""
        n = x.shape[0]; d, H = self.d, self.H
        e = self.inp(x)
        src, dst = ei
        m = self.mu + self.Wc(torch.tensor([budget_frac, math.log(n)], dtype=torch.float32, device=x.device))
        states = []
        for l in range(self.L):
            # gated local attention (sigmoid gates, sum aggregation)
            ps, pn = self.psi_s[l](e), self.psi_n[l](e)
            a_self = torch.sigmoid(self.gate_s[l](ps))                       # n,H
            a_nb = torch.sigmoid(self.gate_n[l](ps[dst] + pn[src]))          # E,H
            ms = self.Ws[l](e).view(n, H, d) * a_self[..., None]
            mn = self.Wn[l](e)[src].view(-1, H, d) * a_nb[..., None]
            agg = torch.zeros(n, H, d, device=x.device).index_add_(0, dst, mn) + ms
            et = F.relu(self.out[l](agg.reshape(n, H * d)))
            # global relay: attention mean and gated sum channel
            q = self.q[l](m); kk = self.k[l](et); vv = self.v[l](et)
            a = torch.softmax(kk @ q / math.sqrt(d), dim=0)
            shat = (torch.sigmoid(self.ws[l](et)) * vv).sum(0) / math.log(n + 1)
            m = self.lnm[l](m + self.WM[l](a @ vv) + self.WS[l](shat))
            # broadcast with residual
            e = self.lne[l](et + self.WB[l](m))
            states.append(e)
        z = self.prof(torch.cat(states, dim=1))
        return z, m


CHUNK = 400000


def chunked_forward(self, x, ei, budget_frac):
    """Memory-lean encoder pass for large graphs: the neighbour messages are accumulated over chunks of edges.
    Numerically equivalent to Encoder.forward."""
    n = x.shape[0]; d, H = self.d, self.H
    e = self.inp(x); src, dst = ei
    m = self.mu + self.Wc(torch.tensor([budget_frac, math.log(n)], dtype=torch.float32, device=x.device)); states = []
    for l in range(self.L):
        ps, pn = self.psi_s[l](e), self.psi_n[l](e)
        a_self = torch.sigmoid(self.gate_s[l](ps)); agg = self.Ws[l](e).view(n, H, d) * a_self[..., None]
        We = self.Wn[l](e).view(n, H, d)
        for a in range(0, len(src), CHUNK):
            s_, t_ = src[a:a + CHUNK], dst[a:a + CHUNK]
            a_nb = torch.sigmoid(self.gate_n[l](ps[t_] + pn[s_]))
            agg.index_add_(0, t_, We[s_] * a_nb[..., None])
        et = F.relu(self.out[l](agg.reshape(n, H * d)))
        q = self.q[l](m); kk = self.k[l](et); vv = self.v[l](et)
        a = torch.softmax(kk @ q / math.sqrt(d), dim=0)
        shat = (torch.sigmoid(self.ws[l](et)) * vv).sum(0) / math.log(n + 1)
        m = self.lnm[l](m + self.WM[l](a @ vv) + self.WS[l](shat))
        e = self.lne[l](et + self.WB[l](m)); states.append(e)
    return self.prof(torch.cat(states, dim=1)), m


def use_chunked_forward(encoder):
    """Switch an Encoder to the chunked pass (used for graphs with more than 20,000 nodes)."""
    encoder.forward = types.MethodType(chunked_forward, encoder)
    return encoder
