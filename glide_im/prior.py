"""Structural-mechanism prior used for training.

Six graph families with 60-150 core nodes; every graph is pushed towards a target degree-value alignment rho* by
degree-preserving swaps, its realized alignment rho(G) is measured with the greedy path under IC, and the graph is
assigned to one of three rho bins. The observation model hides and adds edges to produce G_obs."""
import math

import networkx as nx
import numpy as np

FAMILIES = ["sbm_pa", "brokers", "spatial", "heavy", "smallworld", "rewired"]


# ---------------------------------------------------------------- IC live-edge worlds (used to measure rho)
def reach_worlds(G, R, rng):
    """Bool array (R, n, n): reach[w, s, v] = v reached from s in live-edge world w (weighted cascade)."""
    n = G.number_of_nodes()
    deg = np.array([max(G.degree(v), 1) for v in range(n)], dtype=np.float64)
    edges = np.array(list(G.edges()), dtype=np.int64).reshape(-1, 2)
    if len(edges):
        src = np.concatenate([edges[:, 0], edges[:, 1]])
        dst = np.concatenate([edges[:, 1], edges[:, 0]])
        p = 1.0 / deg[dst]
    out = np.zeros((R, n, n), dtype=bool)
    eye = np.eye(n, dtype=np.float32)
    steps = max(1, int(math.ceil(math.log2(max(n, 2)))))
    for w in range(R):
        A = eye.copy()
        if len(edges):
            keep = rng.random(len(src)) < p
            A[src[keep], dst[keep]] = 1.0
        M = A
        for _ in range(steps):
            M = np.minimum(M @ M, 1.0)
        out[w] = M > 0.5
    return out


def gains(reach, cov):
    """Marginal gain of every node given the covered matrix cov (R, n)."""
    return (reach & ~cov[:, None, :]).sum(axis=2).mean(axis=0)


def greedy(reach, k):
    R, n, _ = reach.shape
    cov = np.zeros((R, n), dtype=bool)
    S, path_gains = [], []
    for _ in range(k):
        g = gains(reach, cov)
        g[S] = -1
        v = int(np.argmax(g))
        path_gains.append(g.copy())
        S.append(v)
        cov |= reach[:, v, :]
    return S, np.array(path_gains)


def degree_seeds(G, k):
    return [v for v, _ in sorted(G.degree(), key=lambda x: -x[1])[:k]]


# ---------------------------------------------------------------- mechanism families
def _relabel(G):
    G = nx.Graph(G)
    G.remove_edges_from(nx.selfloop_edges(G))
    return nx.convert_node_labels_to_integers(G)


def gen_family(fam, n, rng):
    s = int(rng.integers(1 << 30))
    if fam == "sbm_pa":
        b = int(rng.integers(2, 6)); sizes = [n // b] * b; sizes[0] += n - sum(sizes)
        pin = rng.uniform(0.15, 0.35); pout = rng.uniform(0.005, 0.03)
        G = nx.stochastic_block_model(sizes, [[pin if i == j else pout for j in range(b)] for i in range(b)], seed=s)
        # preferential-attachment periphery
        nodes = list(G.nodes()); m = len(nodes)
        for extra in range(int(n * rng.uniform(0.0, 0.25))):
            degs = np.array([G.degree(v) + 1 for v in G.nodes()], dtype=float)
            tgt = rng.choice(list(G.nodes()), p=degs / degs.sum())
            G.add_edge(m + extra, int(tgt))
    elif fam == "brokers":
        k = int(rng.integers(3, 7)); size = max(4, n // k)
        G = nx.disjoint_union_all([nx.gnp_random_graph(size, rng.uniform(0.3, 0.6), seed=s + i) for i in range(k)])
        base = G.number_of_nodes(); mods = [list(range(i * size, (i + 1) * size)) for i in range(k)]
        nb = max(1, int(rng.integers(1, 3)))
        for j in range(nb):
            b = base + j
            for mod in rng.choice(k, size=min(k, int(rng.integers(2, 4))), replace=False):
                G.add_edge(b, int(rng.choice(mods[mod])))
    elif fam == "spatial":
        r = math.sqrt(rng.uniform(4, 9) / (math.pi * n))
        G = nx.random_geometric_graph(n, r, seed=s)
    elif fam == "heavy":
        m = int(rng.integers(1, 4))
        G = nx.barabasi_albert_graph(n, m, seed=s)
    elif fam == "smallworld":
        G = nx.connected_watts_strogatz_graph(n, int(rng.choice([4, 6])), rng.uniform(0.01, 0.3), seed=s)
    else:  # rewired: any base family, then degree-preserving double-edge swaps
        base = rng.choice(FAMILIES[:5])
        G = gen_family(base, n, rng)
        G = nx.Graph(G)
        try:
            nx.double_edge_swap(G, nswap=max(1, G.number_of_edges() // 2), max_tries=50 * G.number_of_edges(), seed=s)
        except Exception:
            pass
    return _relabel(G)


# ---------------------------------------------------------------- shortcut randomization (degree-value alignment)
def rich_club(G, steps, rng):
    """Degree-preserving swaps that join hubs to each other's neighbours (rho down)."""
    G = nx.Graph(G); n = G.number_of_nodes(); k = max(3, n // 15)
    for _ in range(steps):
        hubs = degree_seeds(G, k)
        h1, h2 = rng.choice(hubs, 2, replace=False)
        N2 = [b for b in G[h2] if b != h1 and not G.has_edge(h1, b)]
        N1 = [a for a in G[h1] if a != h2]
        if not N2 or not N1: continue
        b = int(rng.choice(N2)); a = int(rng.choice(N1))
        Cb = [c for c in G[b] if c not in (h1, h2, a) and not G.has_edge(a, c)]
        if not Cb: continue
        c = int(rng.choice(Cb))
        G.remove_edge(h1, a); G.remove_edge(b, c); G.add_edge(h1, b); G.add_edge(a, c)
    return G


def spread_hubs(G, steps, rng):
    """Degree-preserving swaps that move shared hub neighbours away (rho up)."""
    G = nx.Graph(G); n = G.number_of_nodes(); k = max(3, n // 15)
    for _ in range(steps):
        hubs = degree_seeds(G, k); hs = set(hubs)
        h1 = int(rng.choice(hubs))
        shared = [b for b in G[h1] if any((h != h1 and G.has_edge(h, b)) for h in hubs)]
        if not shared: continue
        b = int(rng.choice(shared))
        far = [a for a in range(n) if a not in hs and a != b and not G.has_edge(h1, a)
               and not any(G.has_edge(h, a) for h in hubs)]
        if not far: continue
        a = int(rng.choice(far))
        Ca = [c for c in G[a] if c not in (h1, b) and not G.has_edge(b, c)]
        if not Ca: continue
        c = int(rng.choice(Ca))
        G.remove_edge(h1, b); G.remove_edge(a, c); G.add_edge(h1, a); G.add_edge(b, c)
    return G


def rho_of(G, rng, R=32):
    """Alignment of degree and greedy-path value among the top-3k candidates by degree (k = n/10)."""
    n = G.number_of_nodes(); k = max(2, n // 10)
    reach = reach_worlds(G, R, rng)
    _, pg = greedy(reach, k)
    vbar = np.where(pg < 0, 0, pg).mean(axis=0)
    d = np.array([G.degree(v) for v in range(n)], dtype=float)
    top = np.argsort(-d)[:3 * k]
    from scipy.stats import spearmanr
    r = spearmanr(d[top], vbar[top]).correlation
    return 0.0 if np.isnan(r) else float(r)


def rho_bin(r):
    return 0 if r < 0.05 else (1 if r < 0.4 else 2)


def make_prior_graph(fam, rng, nmin=60, nmax=150):
    """One prior graph of family fam and its realized alignment rho(G)."""
    n = int(rng.integers(nmin, nmax + 1))
    G = gen_family(fam, n, rng)
    target = rng.uniform(-0.8, 0.8); m = G.number_of_edges()
    if target < 0:
        G = rich_club(G, int(-target * 3 * m), rng)
    else:
        G = spread_hubs(G, int(target * 1.5 * m), rng)
    return G, rho_of(G, rng)


def make_ablation_graph(kind, fam, rng):
    """One prior graph for the training-data ablations: 'noswap' (the family generator alone), 'randswap' (as many
    degree-preserving swaps as the targeted procedure would attempt, but random ones) or 'size200' (the paper's
    procedure with 200-299 nodes). Returns the graph and its realized alignment rho(G)."""
    if kind == 'size200':
        return make_prior_graph(fam, rng, 200, 299)
    n = int(rng.integers(60, 151))
    G = gen_family(fam, n, rng)
    if kind == 'randswap':
        target = rng.uniform(-0.8, 0.8); m = G.number_of_edges()
        steps = int(-target * 3 * m) if target < 0 else int(target * 1.5 * m)
        if steps > 0 and m >= 2:
            G = nx.Graph(G)
            try:
                nx.double_edge_swap(G, nswap=steps, max_tries=max(100, 20 * steps), seed=int(rng.integers(1 << 30)))
            except Exception:
                pass
    elif kind != 'noswap':
        raise ValueError(kind)
    return G, rho_of(G, rng)


# ---------------------------------------------------------------- observation model
def observe(G, rng, p_clean=0.3, qminus_max=0.3, qplus_max=0.1, force_q=None):
    """G_obs: with probability p_clean the true graph; otherwise edges hidden with rate q- ~ U[0, 0.3] and spurious
    edges added with rate q+ ~ U[0, 0.1] (alternately random pairs and closed wedges)."""
    if force_q is None and rng.random() < p_clean:
        return nx.Graph(G)
    H = nx.Graph(); H.add_nodes_from(G.nodes())
    qm = force_q if force_q is not None else rng.uniform(0, qminus_max)
    qp = 0.0 if force_q is not None else rng.uniform(0, qplus_max)
    for e in G.edges():
        if rng.random() >= qm:
            H.add_edge(*e)
    n = G.number_of_nodes(); add = int(qp * G.number_of_edges())
    for i in range(add):
        if i % 2 == 0:
            u, v = rng.integers(n), rng.integers(n)
            if u != v:
                H.add_edge(int(u), int(v))
        else:  # triadic closure
            u = int(rng.integers(n)); nb = list(H[u])
            if len(nb) >= 2:
                a, b = rng.choice(nb, 2, replace=False); H.add_edge(int(a), int(b))
    return H
