"""Training of GLIDE-IM on the structural-mechanism prior.

Each iteration draws eight training instances (a prior graph of a uniformly drawn family x rho-bin group, its observed
graph, a budget fraction b ~ U[0.01, 0.2] and a training round size B), labels them with the teacher, stores them in a
bank of 3,000 instances, and takes four AdamW steps on batches of eight bank instances with M = 4 random prefixes each
(next-node loss on the teacher order, plus an entropy bonus). Every 20 iterations the policy is scored on the held-out
synthetic validation graphs (spread relative to degree discount); the best policy is the accepted policy that builds the
teacher, and its weights are the checkpoint.

`model` is a canonical diffusion model (IC, LT, SIS) or a regime of glide_im.regimes (LTH, WICR, WLTR, ICR, LTR, ICB,
LTB). The policy runs on `device`; the simulations of the teacher and of the activation estimates use NumPy."""
import copy
import json
import math
import os
import pickle
import random
import time
from collections import defaultdict, deque

import numpy as np
import torch

from . import safe_pickle
from .baselines import degree_discount_fast
from .policy import resolve_device
from .prior import observe
from .regimes import instance_class
from .selection import logits, select
from .teacher import gpi_teacher, imm_teacher, sampled_teacher
from .variants import build

DEFAULTS = dict(teacher='gpi', m=8, halving=1, gumbel=1, b_round=None, order=None, beta=16, sampler='plain', rtop=3,
                eta=1e-3, bank=1, Bset='1248', R=8, obs=1, maxit=10 ** 9, resume=0, drop=None, ngraphs=None, tag=None,
                warm=20)


def val_score(pol, val, fracs=(0.05, 0.1, 0.2)):
    """Mean over prior groups of sigma_pi / sigma_DD - 1 on the true validation graphs."""
    per = defaultdict(list)
    for inst in val:
        for f in fracs:
            k = max(1, int(math.ceil(f * inst.n)))
            dd = inst.score(degree_discount_fast(inst.Gobs, k), R=64)
            per[inst.group].append(inst.score(select(pol, inst, k, True, 1), R=64) / max(dd, 1e-9) - 1)
    return float(np.mean([np.mean(v) for v in per.values()]))


def host_state(module):
    """state_dict with every tensor on the host, so that a checkpoint loads on any machine."""
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def main(variant, model, seed, budget, out, pool_path, val_path, device=None, **kw):
    """Train one policy and return the path of its checkpoint <out>/<tag>_<model>_s<seed>.pt."""
    o = dict(DEFAULTS); o.update({k: v for k, v in kw.items() if v is not None})
    teacher = o['teacher']; order = int(o['order']) if o['order'] is not None else int(teacher in ('gpi', 'imm'))
    beta, r_top, eta_H, warm, M = int(o['beta']), int(o['rtop']), float(o['eta']), int(o['warm']), 4
    Bset = {'1': (1,), '1248': (1, 2, 4, 8), '116': (1, 2, 4, 8, 16)}[str(o['Bset'])]
    R_obs, obs_on, bank_on = int(o['R']), int(o['obs']), int(o['bank'])
    tag = o['tag'] or ('glide' if variant == 'full' else variant)
    dev = resolve_device(device)
    Inst = instance_class(model)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed); torch.manual_seed(seed); random.seed(seed)
    pool = safe_pickle.load(pool_path)
    if o['drop']: pool = [p for p in pool if p['fam'] != o['drop']]
    if o['ngraphs']: pool = [pool[i] for i in np.random.default_rng(0).permutation(len(pool))[:int(o['ngraphs'])]]
    vpool = safe_pickle.load(val_path)
    groups = defaultdict(list)
    for p in pool: groups[p['group']].append(p)
    keys = sorted(groups); vr = np.random.default_rng(100)
    val = [Inst(p['G'], observe(p['G'], vr), model, vr, group=p['group']) for p in vpool[::2]]
    pol = build(variant).to(dev); star = copy.deepcopy(pol); star_val = -1e9
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-3, weight_decay=1e-4)
    bank = deque(maxlen=3000 if bank_on else 8); used = 0; it = 0; log = []; t0 = time.time()
    stf = f"{out}/{tag}_{model}_s{seed}.state"
    if int(o['resume']) and os.path.exists(stf):
        st = pickle.load(open(stf, 'rb'))               # a state file this function wrote itself
        pol.load_state_dict(st['pol']); star.load_state_dict(st['star']); opt.load_state_dict(st['opt'])
        star_val, bank, used, it, log, rng = st['star_val'], st['bank'], st['used'], st['it'], st['log'], st['rng']
        torch.set_rng_state(st['trng']); random.setstate(st['prng']); t0 = time.time() - st['elapsed']
        print(f'resumed at used={used} it={it}', flush=True)
    while used < budget and it < int(o['maxit']):
        it += 1
        # ---- labels from the teacher
        for _ in range(8):
            key = keys[int(rng.integers(len(keys)))]; p = groups[key][int(rng.integers(len(groups[key])))]
            inst = Inst(p['G'], observe(p['G'], rng) if obs_on else p['G'], model, rng, group=key, R_obs=R_obs)
            k = max(1, int(math.ceil(rng.uniform(0.01, 0.2) * inst.n)))
            B = int(rng.choice([b for b in Bset if b <= k]))
            nb = beta * 2 if it <= warm else beta; kap = 1.5 if it <= warm else 1.0
            if teacher == 'gpi':
                Sb, c = gpi_teacher(star, inst, k, B, logits, m=int(o['m']), halving=bool(int(o['halving'])),
                                    gumbel=bool(int(o['gumbel'])), b_round=o['b_round']); used += c
                bank.append(dict(inst=inst, k=k, B=B, S=Sb, perm=list(Sb)))
            elif teacher == 'imm':
                Sb, c = imm_teacher(inst, k); used += c
                bank.append(dict(inst=inst, k=k, B=B, S=Sb, perm=list(Sb)))
            else:
                Sb, perm, c = sampled_teacher(star, inst, k, B, select, rng, nb, kap, r_top, warm=it <= warm,
                                              sampler=o['sampler']); used += c
                bank.append(dict(inst=inst, k=k, B=B, S=Sb, perm=perm))
        # ---- policy update
        for _ in range(4):
            items = [bank[i] for i in rng.choice(len(bank), size=min(8, len(bank)), replace=False)]
            loss = 0.0; cnt = 0
            for itm in items:
                inst, k, B, Ss = itm['inst'], itm['k'], itm['B'], itm['S']
                for _ in range(M):
                    j = min(int(rng.integers(0, int(math.ceil(k / B)))) * B, k - 1)
                    perm = itm['perm'] if order else [int(x) for x in rng.permutation(Ss)]
                    S, Rm = perm[:j], perm[j:]
                    lg = logits(pol, inst, k, S, B); mask = torch.zeros(inst.n, dtype=torch.bool)
                    if S: mask[S] = True
                    lp = torch.log_softmax(lg.masked_fill(mask, -1e9), 0); pr = lp.exp()
                    tgt = lp[Rm[:1]].mean() if order else lp[Rm].mean()
                    loss = loss - tgt + eta_H * (pr[~mask] * lp[~mask]).sum(); cnt += 1
            opt.zero_grad(); (loss / cnt).backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        # ---- validation, accepted policy, checkpoint
        if it % 20 == 0 or used >= budget or it >= int(o['maxit']):
            vs = val_score(pol, val)
            if vs > star_val: star = copy.deepcopy(pol); star_val = vs
            log.append(dict(used=used, val=vs, star=star_val, t=time.time() - t0))
            print(f"[{tag} {model} s{seed}] used={used:.0f} it={it} val={vs:.4f} star={star_val:.4f} t={time.time()-t0:.0f}s", flush=True)
            torch.save(host_state(star), f"{out}/{tag}_{model}_s{seed}.pt"); json.dump(log, open(f"{out}/{tag}_{model}_s{seed}_log.json", "w"))
            if int(o['resume']):
                pickle.dump(dict(pol=pol.state_dict(), star=star.state_dict(), opt=opt.state_dict(), star_val=star_val, bank=bank,
                                 used=used, it=it, log=log, rng=rng, trng=torch.get_rng_state(), prng=random.getstate(),
                                 elapsed=time.time() - t0), open(stf + '.tmp', 'wb')); os.replace(stf + '.tmp', stf)
    torch.save(host_state(star), f"{out}/{tag}_{model}_s{seed}.pt")
    return f"{out}/{tag}_{model}_s{seed}.pt"
