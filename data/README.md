# Data

All networks are stored as undirected simple graphs with nodes labelled `0..n-1`; load them with
`glide_im.data.load_dataset(name)` (or `load_graph(path)` for any `.npz` or edge-list file).

| Folder | Name | Nodes | Edges | Source | Original reference |
|---|---|---:|---:|---|---|
| `benchmark/` | `jazz` | 198 | 2,742 | DeepIM release | Gleiser & Danon, 2003 |
| | `netscience` | 1,589 | 2,742 | DeepIM release | Newman, 2006 |
| | `cora_ml` | 2,810 | 7,981 | DeepIM release | Bojchevski & Günnemann, 2018 |
| | `power_grid` | 4,941 | 6,594 | DeepIM release | Watts & Strogatz, 1998 |
| | `synthetic` | 50,000 | 250,000 | DeepIM release (`random5`) | Erdős–Rényi graph of Ling et al., 2023 |
| | `digg` | 279,630 | 1,548,126 | as used by DeepIM / DeepSN | Hogg & Lerman, 2012 |
| `transfer/` | `bio-yeast` | 1,458 | 1,948 | Network Repository | yeast protein interaction network |
| | `ca-GrQc` | 5,241 | 14,484 | SNAP | Leskovec et al., 2007 |
| | `celegans-neural` | 297 | 2,148 | M. Newman's network data | Watts & Strogatz, 1998 |
| | `email-Eu-core` | 986 | 16,064 | SNAP | Yin et al., 2017 |
| | `facebook` (ego-Facebook) | 4,039 | 88,234 | SNAP | McAuley & Leskovec, 2012 |
| | `inf-euroroad` | 1,174 | 1,417 | Network Repository | Šubelj & Bajec, 2011 |
| `scale/` | `com-DBLP` | 317,080 | 1,049,866 | SNAP | Yang & Leskovec, 2012 |
| | `com-Youtube` | 1,134,890 | 2,987,624 | SNAP | Yang & Leskovec, 2012 |
| `prior/` | `pool_train.pkl` | 720 graphs | | structural-mechanism prior | this work |
| | `pool_val.pkl` | 60 graphs | | structural-mechanism prior | this work |

## Formats

* `benchmark/*.npz`: the adjacency matrix exactly as released (`scipy.sparse.save_npz`). The five DeepIM graphs come
  from the `.SG` files of [DeepIM](https://github.com/triplej0079/DeepIM) (`data/`, commit `1af57b3`); `synthetic` is
  their `random5` graph.
* `transfer/*.npz`, `scale/*.npz`: arrays `n` (number of nodes) and `edges` (one row per undirected edge).
* `prior/*.pkl`: lists of dictionaries `{G, rho, fam, group}` with a `networkx.Graph`, its realized degree-value
  alignment, its family and its `(family, rho bin)` group. The training pool has 120 graphs per family; every second
  graph of the validation pool is used to select checkpoints. These are the pools of the released checkpoints;
  `scripts/build_prior_pool.py` draws new pools of the same design and the pools of the training-data ablations.
  The code reads them with a whitelist unpickler (`glide_im.safe_pickle`) that rebuilds only networkx graphs, numpy
  values and plain containers.

## Preprocessing

Every network is read as an undirected simple graph: direction dropped, self-loops and duplicate edges removed, nodes
relabelled `0..n-1`. Nodes without any edge disappear in this conversion (986 of the 1,005 nodes of email-Eu-core
remain). Node attributes and labels are not used. `scripts/prepare_data.py` rebuilds the networks from their public
sources with this conversion, checks the SHA-256 of every downloaded transfer file, and writes the result to
`data/rebuilt/` (the shipped files are never overwritten). The rebuilt transfer networks match the shipped ones up to
node labelling.

| Raw file | URL | SHA-256 |
|---|---|---|
| `ca-GrQc.txt.gz` | https://snap.stanford.edu/data/ca-GrQc.txt.gz | `a254442cdf5d684712578b630c2e0d7543518ab154ef2341cabb607572ce7230` |
| `email-Eu-core.txt.gz` | https://snap.stanford.edu/data/email-Eu-core.txt.gz | `4b47acdb80197b085fe63c819c357ae488131ee904ed93d1b219a68b0f9e245f` |
| `facebook_combined.txt.gz` | https://snap.stanford.edu/data/facebook_combined.txt.gz | `125e84db872eeba443d270c70315c256b0af43a502fcfe51f50621166ad035d7` |
| `inf-euroroad.zip` | https://nrvis.com/download/data/inf/inf-euroroad.zip | `849488dc393288b8115572b7a2006d06a205d4b428bff1811595c437255d40b2` |
| `bio-yeast.zip` | https://nrvis.com/download/data/bio/bio-yeast.zip | `93614b09ad0289ec110de94c9059b2282e03f1825bf48151ff97926e1a8c2117` |
| `celegansneural.zip` | http://www-personal.umich.edu/~mejn/netdata/celegansneural.zip | `4322642c25e38c6c9866d24f582af6ebd983f1ed5faef27a63ceda40da9c0646` |

## Networks of the HIM protocols

The experiments under the protocols of HIM (Cora-ML, Power Grid, Facebook, GitHub and YouTube, with the hidden WIC and
WLT parameters) and the robustness experiment use the graph files and parameter files released with
[HIM](https://github.com/PlaymakerQ/HIM) (revision `24e9777`). They are not redistributed here; clone that repository
into `third_party/HIM` (see the main README). These files are pickles; the code reads them with the whitelist
unpickler of `glide_im.safe_pickle`.

## Licences

The code licence of this repository does not cover the data. Every network remains under the terms of its source
(SNAP, Network Repository, M. Newman's network data, the DeepIM release); please cite the original references above
when you use them.
