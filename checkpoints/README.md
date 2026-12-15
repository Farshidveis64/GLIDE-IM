# Trained policies

Every file is a PyTorch `state_dict` of `glide_im.policy.GLIDEPolicy` (65,041 parameters), named
`<tag>_<regime>_s<seed>.pt` for training seeds 0, 1 and 2, as `scripts/train.py` writes it. All policies were trained
once, on the synthetic graphs of `data/prior/` only, with the Gumbel teacher (m = 8 candidates, sequential halving),
the next-node loss, the observation model, training round sizes {1, 2, 4, 8} and 8 simulations for the activation
estimate. None of them has seen an evaluation network.

| Files | Training regime | Budget | Used for |
|---|---|---:|---|
| `glide_IC_s*.pt` | IC, weighted cascade p = 1/d(v) | 25,000 | IC; canonical policy under WIC |
| `glide_LT_s*.pt` | LT, thresholds U[0.3, 0.6] | 40,000 | LT; canonical policy under WLT |
| `glide_SIS_s*.pt` | SIS, beta = gamma = 0.001 | 40,000 | SIS |
| `glide50k_IC_s*.pt` | IC, as `glide_IC` | 50,000 | HIM's IC protocol |
| `glide_WICR_s*.pt` | WIC, hidden edge probabilities, stated range | 25,000 | HIM's WIC protocol |
| `glide_LTH_s*.pt` | LT, thresholds U[0.5, 0.9] | 40,000 | HIM's LT protocol |
| `glide_WLTR_s*.pt` | WLT, hidden in-weights, stated threshold range | 40,000 | HIM's WLT protocol |
| `glide_ICR_s*.pt` | IC family, randomized regime, stated information | 50,000 | one policy per family |
| `glide_LTR_s*.pt` | LT family, randomized regime, stated information | 60,000 | one policy per family |
| `glide_ICB_s*.pt` | as `glide_ICR`, canonical estimate | 50,000 | ablation without stated information |
| `glide_LTB_s*.pt` | as `glide_LTR`, canonical estimate | 60,000 | ablation without stated information |

The budget counts spread evaluations at 48 simulations. The seven policies of the paper are the three canonical ones
and the four matched to the protocols of HIM (`glide50k_IC`, `glide_WICR`, `glide_LTH`, `glide_WLTR`), which were
selected on the development networks Cora-ML and Power Grid before any test network was scored. The regimes are
defined in `glide_im/regimes.py`.

```python
from glide_im import load_policy
pol = load_policy('checkpoints/glide_LT_s0.pt', device='auto')   # a GPU if PyTorch sees one
```
