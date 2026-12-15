"""GLIDE-IM: zero-shot influence maximization by structural transfer across graphs.

A feature-free policy is trained once on small synthetic graphs drawn from a structural-mechanism prior and then
selects seed sets on unseen networks without retraining or node attributes.
"""
from .encoder import Encoder, use_chunked_forward
from .policy import GLIDEPolicy, load_policy, resolve_device
from .instance import Instance, LeanInstance, edge_index, comp_info
from .selection import cond, logits, select, round_rule, select_seeds
from .diffusion import Graph, SIM, spread_pct, act_estimate
from .regimes import REGIMES, stated_estimator

__version__ = '1.0.0'
__all__ = ['Encoder', 'use_chunked_forward', 'GLIDEPolicy', 'load_policy', 'resolve_device', 'Instance',
           'LeanInstance', 'edge_index', 'comp_info', 'cond', 'logits', 'select', 'round_rule', 'select_seeds', 'Graph',
           'SIM', 'spread_pct', 'act_estimate', 'REGIMES', 'stated_estimator']
