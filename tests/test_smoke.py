"""Fast end-to-end checks: python -m pytest -q"""
import glob
import os
import pickle
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from glide_im import safe_pickle  # noqa: E402
from glide_im.baselines import degree_discount_fast, degree_discount_p, degree_seeds  # noqa: E402
from glide_im.data import BENCHMARK, SCALE, TRANSFER, load_dataset, path_of  # noqa: E402
from glide_im.diffusion import SIM, Graph, spread_pct  # noqa: E402
from glide_im.diffusion_pub import PSIM, PubGraph  # noqa: E402
from glide_im.instance import Instance  # noqa: E402
from glide_im.policy import GLIDEPolicy, load_policy, resolve_device  # noqa: E402
from glide_im.prior import FAMILIES, make_ablation_graph, make_prior_graph, observe  # noqa: E402
from glide_im.regimes import REGIMES, RegimeInstance, instance_class, stated_estimator  # noqa: E402
from glide_im.selection import round_rule, select, select_seeds  # noqa: E402
from glide_im.teacher import gpi_teacher  # noqa: E402
from glide_im.selection import logits  # noqa: E402
from glide_im.train import main as train_main  # noqa: E402
from glide_im.variants import VARIANTS, build  # noqa: E402

torch.set_num_threads(1)
CK = os.path.join(ROOT, 'checkpoints')
POOL = os.path.join(ROOT, 'data', 'prior', 'pool_train.pkl')
VAL = os.path.join(ROOT, 'data', 'prior', 'pool_val.pkl')
SHIPPED = ['glide_IC', 'glide_LT', 'glide_SIS', 'glide50k_IC', 'glide_LTH', 'glide_WICR', 'glide_WLTR',
           'glide_ICR', 'glide_LTR', 'glide_ICB', 'glide_LTB']


def test_data_files_present():
    for name in BENCHMARK + TRANSFER + SCALE:
        assert os.path.exists(path_of(name))
    for f in (POOL, VAL):
        assert os.path.exists(f)


def test_pools_load_with_the_whitelist_unpickler():
    pool, val = safe_pickle.load(POOL), safe_pickle.load(VAL)
    assert len(pool) == 720 and len(val) == 60
    assert {'G', 'rho', 'fam', 'group'} <= set(pool[0])


def test_whitelist_blocks_other_objects(tmp_path):
    f = tmp_path / 'x.pkl'
    pickle.dump(np.random.default_rng(0), open(f, 'wb'))       # a Generator is not on the whitelist
    with pytest.raises(pickle.UnpicklingError):
        safe_pickle.load(str(f))


@pytest.mark.parametrize('stem', SHIPPED)
def test_checkpoints_load(stem):
    for s in range(3):
        path = os.path.join(CK, f'{stem}_s{s}.pt')
        pol = load_policy(path)
        assert sum(p.numel() for p in pol.parameters()) == 65041
        build('full').load_state_dict(torch.load(path, weights_only=True))
    assert len(glob.glob(os.path.join(CK, '*.pt'))) == 3 * len(SHIPPED)


def test_round_rule():
    assert round_rule(1000, 10) == (1, 1)
    assert round_rule(1000, 640) == (8, 8)
    assert round_rule(100000, 500) == (10, 10)
    assert round_rule(100000, 5000) == (100, 16)


@pytest.mark.parametrize('model', ['IC', 'LT', 'SIS'])
def test_zero_shot_selection(model):
    G = load_dataset('jazz')
    pol = load_policy(os.path.join(CK, f'glide_{model}_s0.pt'), device='auto')
    S1 = select_seeds(pol, G, model, 10, seed=0)
    S2 = select_seeds(pol, G, model, 10, seed=0)
    assert S1 == S2 and len(set(S1)) == 10
    g = Graph(__import__('networkx').to_scipy_sparse_array(G, nodelist=range(G.number_of_nodes()), format='csr'))
    v = spread_pct(g, model, S1, R=20)
    assert 0 < v <= 100
    assert 0 < 100 * PSIM[model](PubGraph(G), np.asarray(S1), 20, np.random.default_rng(0)).mean() / g.n <= 100


@pytest.mark.parametrize('model', ['WIC', 'WLT'])
def test_selection_with_stated_information(model):
    G = load_dataset('jazz')
    stem = 'glide_WICR' if model == 'WIC' else 'glide_WLTR'
    pol = load_policy(os.path.join(CK, f'{stem}_s0.pt'))
    est = stated_estimator(model, p_range=(0.01, 0.1), threshold_range=(0.5, 0.9))
    S = select_seeds(pol, G, 'IC' if model == 'WIC' else 'LT', 10, seed=0, estimator=est)
    assert len(set(S)) == 10


def test_baselines():
    G = load_dataset('netscience')
    assert len(set(degree_discount_fast(G, 20))) == 20 and len(set(degree_seeds(G, 20))) == 20
    assert degree_discount_p(G, 20) == degree_discount_fast(G, 20)
    assert len(set(degree_discount_p(G, 20, 0.037))) == 20


def test_prior_and_observation():
    rng = np.random.default_rng(0)
    G, rho = make_prior_graph(FAMILIES[0], rng)
    assert 60 <= G.number_of_nodes() <= 200 and -1 <= rho <= 1
    H = observe(G, rng)
    assert H.number_of_nodes() == G.number_of_nodes()
    for kind in ('noswap', 'randswap'):
        G2, rho2 = make_ablation_graph(kind, FAMILIES[4], rng)
        assert G2.number_of_nodes() >= 60 and -1 <= rho2 <= 1


@pytest.mark.parametrize('name', list(VARIANTS))
def test_variants_select(name):
    G = load_dataset('jazz'); torch.manual_seed(0)
    inst = Instance(G, G, 'IC', np.random.default_rng(1))
    S = select(build(name), inst, 6, True, 2)
    assert len(set(S)) == 6


@pytest.mark.parametrize('name', list(VARIANTS))
def test_encoder_creates_no_tensor_off_device(name):
    """The forward pass on PyTorch's meta device fails if it creates a tensor on another device."""
    G = load_dataset('jazz'); inst = Instance(G, G, 'IC', np.random.default_rng(1))
    pol = build(name).to('meta')
    x = torch.zeros(inst.n, 3, device='meta')
    z, zG = pol.enc(x, inst.ei.to('meta'), 0.05)
    c = torch.zeros(inst.n, 6, device='meta')
    out = pol.head(torch.cat([z, zG.expand(inst.n, -1), c], 1))
    assert out.shape == (inst.n, 1) and out.device.type == 'meta'


@pytest.mark.parametrize('model', [m for m in REGIMES if m not in ('IC', 'LT', 'SIS')])
def test_regime_instances_and_teacher(model):
    pool = safe_pickle.load(POOL)[:3]
    rng = np.random.default_rng(0)
    for p in pool:
        inst = instance_class(model)(p['G'], observe(p['G'], rng), model, rng)
        assert isinstance(inst, RegimeInstance)
        S, cost = gpi_teacher(build('full'), inst, 5, 2, logits)
        assert len(set(S)) == 5 and cost > 0
        assert inst.score(S) > 0


@pytest.mark.parametrize('teacher,model', [('gpi', 'IC'), ('sample', 'LT'), ('gpi', 'WICR')])
def test_training_iteration(tmp_path, teacher, model):
    pool = safe_pickle.load(POOL)[:40]
    val = safe_pickle.load(VAL)[:4]
    pickle.dump(pool, open(tmp_path / 'pool.pkl', 'wb')); pickle.dump(val, open(tmp_path / 'val.pkl', 'wb'))
    path = train_main('full', model, 0, 10 ** 9, str(tmp_path), str(tmp_path / 'pool.pkl'), str(tmp_path / 'val.pkl'),
                      device=resolve_device('auto'), teacher=teacher, maxit=1, beta=4, resume=0)
    assert os.path.exists(path)
    GLIDEPolicy().load_state_dict(torch.load(path, weights_only=True))


def test_imm_teacher():
    pytest.importorskip('numba')
    from glide_im.teacher import imm_teacher
    pool = safe_pickle.load(POOL)[:2]
    for model in ('IC', 'LT'):
        inst = Instance(pool[0]['G'], pool[0]['G'], model, np.random.default_rng(0))
        S, cost = imm_teacher(inst, 6)
        assert len(set(S)) == 6 and cost > 0
