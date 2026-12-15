# GLIDE-IM

Code for the paper *Efficient and Scalable Zero-Shot Influence Maximization via Structural Transfer Across Graphs*
by Farshid Veisi, Kamal Berahmand, Sona Taheri and Mahdi Jalili.

GLIDE-IM learns a seeding policy per diffusion model and parameter regime on small synthetic graphs and applies it to
unseen real networks without retraining. On a new network it needs only the graph, the diffusion model and the budget;
it uses no node attributes and no propagation history.

## Method in brief

Every node starts from the same inputs, a constant, a seed indicator and the activation estimate of the current seeds,
so the encoder uses no node features. Each of its L = 3 iterations applies a sigmoid-gated local attention with sum
aggregation, updates a global relay state (attention mean plus a gated sum channel) and adds the relay back to every
node through a residual connection. The node embedding is the multi-depth profile of all iterations.

Seeds are selected in rounds. Each round re-encodes the graph with an activation estimate from 8 simulations of the
diffusion model, a head scores every node from its embedding, the graph state and six conditioning inputs, and the B
best unselected nodes are added. After each pick the neighbours of the new seed are discounted by a learned amount.

Training needs no solver. Labels come from a Gumbel policy-improvement teacher that uses the simulator only
(Gumbel-top-m candidates compared by sequential halving). The training graphs come from a structural-mechanism prior
(six families, with degree-preserving swaps that vary how well degree predicts seed value) and an observation model
that hides and adds edges.

## Repository layout

```
GLIDE-IM/
├── glide_im/                  # the method
│   ├── encoder.py             # feature-free encoder (gated local attention, global relay, profile)
│   ├── policy.py              # GLIDEPolicy, load_policy, device selection
│   ├── selection.py           # conditioning inputs, rounds, deployment rule, select_seeds
│   ├── instance.py            # problem instances (true graph, observed graph)
│   ├── regimes.py             # training regimes beyond IC, LT, SIS (HIM's protocols, one policy per family)
│   ├── teacher.py             # Gumbel policy-improvement teacher and the teachers of the ablation
│   ├── train.py               # training loop
│   ├── prior.py               # structural-mechanism prior and observation model
│   ├── variants.py            # encoder variants of the ablations and the sensitivity study
│   ├── diffusion.py           # IC / LT / SIS simulators (training, activation estimates, evaluation)
│   ├── diffusion_pub.py       # evaluator of the published DeepIM / DeepSN / SIMBA values
│   ├── diffusion_him.py       # IC / LT / WIC / WLT protocols of HIM
│   ├── robustness.py          # protocol of the robustness experiment
│   ├── imm.py                 # IMM for the solver teacher of the ablation
│   ├── baselines.py           # degree and degree discount
│   ├── safe_pickle.py         # whitelist unpickler for the pickled graph files
│   └── data.py                # loaders for the networks in data/
├── scripts/
│   ├── select_seeds.py        # seed selection on any network
│   ├── train.py               # train a policy or an ablation variant
│   ├── evaluate_benchmark.py  # benchmark of DeepIM / DeepSN (IC, LT, SIS)
│   ├── evaluate_him_protocol.py  # protocols of HIM (IC, WIC, LT, WLT) and regimes outside training
│   ├── evaluate_transfer.py   # six networks outside training and development
│   ├── evaluate_scale.py      # com-DBLP and com-Youtube
│   ├── evaluate_robustness.py # selection on a graph with hidden and spurious edges
│   ├── make_youtube_params.py # hidden WIC / WLT parameters of HIM's protocols for YouTube
│   ├── build_prior_pool.py    # new prior pools and the pools of the training-data ablations
│   └── prepare_data.py        # rebuild the networks of data/ from their public sources
├── checkpoints/               # trained policies (see checkpoints/README.md)
├── data/                      # networks and prior pools (see data/README.md)
└── tests/                     # fast end-to-end checks
```

## Installation

```bash
git clone https://github.com/mahnaz1/GLIDE-IM.git
cd GLIDE-IM
python -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install torch                          # choose the CUDA build for your system on pytorch.org
pip install -r requirements.txt
python -m pytest -q                        # 85 checks, about 20 s
```

Python 3.9 or later. Tested with Python 3.13, PyTorch 2.15, NumPy 2.5, SciPy 1.18, NetworkX 3.7 and numba 0.68.
Every script takes `--device` (default `auto`: the first GPU that PyTorch sees). The encoder and the scoring head run
on that device; the diffusion simulations (activation estimates, teacher, evaluation) run in NumPy.

## Quick start

```bash
# 5% of the nodes of Cora-ML under IC, with the trained policy of training seed 0
python scripts/select_seeds.py --graph data/benchmark/cora_ml.npz --model IC --frac 0.05

# your own network: an edge list with one "u v" pair per line; the seeds keep your node ids
python scripts/select_seeds.py --graph my_edges.txt --model LT --k 100 --out seeds.json

# edge probabilities unknown, only a range stated (WIC), or in-weights unknown with a threshold range (WLT)
python scripts/select_seeds.py --graph my_edges.txt --model WIC --p-range 0.01 0.1 --k 100
python scripts/select_seeds.py --graph my_edges.txt --model WLT --threshold-range 0.5 0.9 --k 100
```

From Python:

```python
from glide_im import load_policy, select_seeds
from glide_im.data import load_dataset

G = load_dataset('power_grid')                                   # networkx.Graph with nodes 0..n-1
pol = load_policy('checkpoints/glide_IC_s0.pt', device='auto')   # IC policy, training seed 0
seeds = select_seeds(pol, G, 'IC', k=50, seed=0)
```

The round size follows the deployment rule of the paper: B = min(8, ⌈k/64⌉) up to 20,000 nodes; larger graphs use
at most 50 rounds (B = ⌈k/50⌉) and a memory-lean encoder pass.

## Trained policies

`checkpoints/` holds 33 policies, three training seeds each. The seven policies of the paper are the canonical
`glide_IC`, `glide_LT` and `glide_SIS`, and the four matched to the protocols of HIM: `glide50k_IC` (IC), `glide_WICR`
(WIC), `glide_LTH` (LT) and `glide_WLTR` (WLT). The others (`glide_ICR`, `glide_LTR`, `glide_ICB`, `glide_LTB`) are the
policies per family of the comparison of training regimes. Training regimes, budgets and uses are listed in
[checkpoints/README.md](checkpoints/README.md).

## Training

```bash
python scripts/train.py --model IC   --seed 0                                 # canonical IC policy
python scripts/train.py --model LT   --seed 0                                 # canonical LT policy
python scripts/train.py --model SIS  --seed 0
python scripts/train.py --model IC   --seed 0 --budget 50000 --tag glide50k   # HIM's IC protocol
python scripts/train.py --model WICR --seed 0                                 # HIM's WIC protocol
python scripts/train.py --model LTH  --seed 0                                 # HIM's LT protocol
python scripts/train.py --model WLTR --seed 0                                 # HIM's WLT protocol
python scripts/train.py --model ICR  --seed 0                                 # one policy per family (also LTR)
```

The checkpoint is written to `runs/<tag>_<model>_s<seed>.pt`. Training uses only the synthetic pools in `data/prior/`.
On one NVIDIA RTX A6000 the IC policy trains in about 44 minutes and the LT policy in about 64 minutes. An interrupted
run continues from its last state when started again (`--resume 1`, the default, keeps a state file of about 0.25 GB
next to the checkpoint). The defaults are the settings of the trained policies.

The ablations and the sensitivity study of the paper use these options (with `--variant`, the tag defaults to the
variant name; give the other ablations their own `--tag`):

| Ablation | Option |
|---|---|
| without the relay; capacity-matched (d = 48) | `--variant local`; `--variant localcap` |
| without relay and readout; also without component inputs and activation estimate in the head | `--variant local_noro`; `--variant local_bare` |
| without component inputs | `--variant nocomp` |
| without broadcast; relay after the last layer only; mean relay (virtual node) | `--variant nobcast`; `last`; `meanbc` |
| without multi-depth profile; activation channel; re-encoding per round; residual | `--variant noprofile`; `noact`; `noreenc`; `nores` |
| softmax local attention | `--variant softmax` |
| GCN, GIN, GraphSAGE, GATv2 on constant inputs; GCN with the relay (d = 32, 45) | `--variant gcn`; `gin`; `sage`; `gatv2`; `gcn_relay`; `gcn_relay45` |
| without sequential halving; without Gumbel noise; m = 4 or 16 candidates | `--halving 0`; `--gumbel 0`; `--m 4`; `--m 16` |
| teacher re-scored after every seed | `--b-round 1` |
| best of 16 sampled seed sets | `--teacher sample --sampler wor --beta 16 --order 1` |
| IMM greedy order as labels (solver) | `--teacher imm` |
| without degree-preserving swaps; random swaps; groups by family only | `--pool` with a pool of `scripts/build_prior_pool.py --ablation noswap`, `randswap` or `famgroups` |
| without the observation model | `--obs 0` |
| depth L = 1, 2, 4; width d = 16, 64 | `--variant L1`; `L2`; `L4`; `d16`; `d64` |
| 180 or 360 training graphs; graphs of 200 to 299 nodes | `--ngraphs 180`; `--ngraphs 360`; `--pool` with `--ablation size200` |

## Evaluation

Every script appends rows to a CSV in `results/` (ignored by git) and skips the rows it already has, so an
interrupted run continues where it stopped.

```bash
# benchmark of DeepIM / DeepSN: Jazz, Network Science, Cora-ML, Power Grid, Synthetic, Digg; 1, 5, 10, 20%
python scripts/evaluate_benchmark.py --models IC,LT,SIS --seeds 0,1,2

# six networks outside training and development; 1, 5, 10%
python scripts/evaluate_transfer.py --models IC,LT --seeds 0,1,2

# com-DBLP and com-Youtube at k = 50, 100, 200, 500
python scripts/evaluate_scale.py --models IC,LT --seeds 0
```

The protocols of HIM, the regimes outside training and the robustness experiment use the graph and parameter files
released with HIM:

```bash
git clone https://github.com/PlaymakerQ/HIM third_party/HIM && git -C third_party/HIM checkout 24e9777

# IC, WIC, LT and WLT with the policies matched to each protocol
python scripts/evaluate_him_protocol.py --datasets cora_ml,power_grid,facebook,github --protocols IC,WIC,LT,WLT

# YouTube: HIM's release has no WIC / WLT parameter files for it; they are drawn once with HIM's own generator
python scripts/make_youtube_params.py
python scripts/evaluate_him_protocol.py --datasets youtube --protocols WIC,WLT

# the comparison of training regimes, and the regimes outside every training range
python scripts/evaluate_him_protocol.py --datasets cora_ml,power_grid --methods canonical,matched,family,blind
python scripts/evaluate_him_protocol.py --protocols OTV,OLTU,OLTF --methods canonical,WICR,LTH,family,degree_discount

# seeds selected on a graph with hidden and spurious edges, scored on the true graph
python scripts/evaluate_robustness.py --models IC,LT --methods glide,degree_discount,degree,imm
```

`scripts/evaluate_him_protocol.py --help` lists the methods and the information each policy's activation estimate
receives. Selection and evaluation use separate random streams: selection uses seed 1000 + the training seed, and every
method in a cell is scored on the same evaluation stream (424242; 777777 for the 1,000-run values). With the same
device and `--threads 1`, every run is deterministic.

## Data

`data/` holds the benchmark networks, the six transfer networks, com-DBLP and com-Youtube, and the synthetic training
and validation pools. Sources, formats, preprocessing and licences are in [data/README.md](data/README.md).

## Citation

```bibtex
@article{veisi2026glideim,
  title   = {Efficient and Scalable Zero-Shot Influence Maximization via Structural Transfer Across Graphs},
  author  = {Veisi, Farshid and Berahmand, Kamal and Taheri, Sona and Jalili, Mahdi},
  journal = {IEEE Transactions on Big Data},
  year    = {2026},
  note    = {Under review}
}
```

## License

The code is released under the [MIT License](LICENSE). The networks in `data/` keep the licences of their sources.

## Acknowledgements

The simulators re-implement the diffusion models of [DeepSN](https://github.com/Aselahp/DeepSN) and the ndlib-based
evaluator used by SIMBA. The benchmark graphs are those released with [DeepIM](https://github.com/triplej0079/DeepIM).
The IC, LT, WIC and WLT protocols and their files follow the release of [HIM](https://github.com/PlaymakerQ/HIM).
