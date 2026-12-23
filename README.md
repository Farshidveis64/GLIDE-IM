# GLIDE-IM

 *Efficient and Scalable Zero-Shot Influence Maximization via Structural Transfer Across Graphs*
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
