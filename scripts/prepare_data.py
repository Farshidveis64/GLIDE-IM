"""Rebuild the networks of data/ from their public sources (the repository already ships the processed files; this
script documents and reproduces the preprocessing).

  benchmark : converts DeepIM's released .SG files (github.com/triplej0079/DeepIM, data/, commit 1af57b3) into
              data/benchmark/<name>.npz (the adjacency matrix is kept unchanged; random5 is saved as synthetic).
  transfer  : downloads the six transfer networks, checks the SHA-256 of every raw file, and converts each one to an
              undirected simple graph: direction dropped, self-loops and duplicate edges removed, nodes relabelled
              0..n-1 in order of first appearance (nodes without any edge disappear, e.g. 986 of the 1,005 nodes of
              email-Eu-core remain).
  scale     : com-DBLP and com-Youtube from SNAP, same conversion.
The rebuilt transfer and scale graphs equal the shipped ones up to node labelling (same nodes, edges and degree
sequence). Output goes to --out (default data/rebuilt) so that the shipped files are never overwritten.

    python scripts/prepare_data.py transfer
    python scripts/prepare_data.py benchmark --deepim-data /path/to/DeepIM/data"""
import argparse
import gzip
import hashlib
import os
import pickle
import urllib.request
import zipfile

import numpy as np
import scipy.sparse as sp

from _common import ROOT
from glide_im import safe_pickle

TRANSFER = {   # name -> (url, raw file, member inside a zip or None, format, raw SHA-256)
    'ca-GrQc': ('https://snap.stanford.edu/data/ca-GrQc.txt.gz', 'ca-GrQc.txt.gz', None, 'pairs',
                'a254442cdf5d684712578b630c2e0d7543518ab154ef2341cabb607572ce7230'),
    'email-Eu-core': ('https://snap.stanford.edu/data/email-Eu-core.txt.gz', 'email-Eu-core.txt.gz', None, 'pairs',
                      '4b47acdb80197b085fe63c819c357ae488131ee904ed93d1b219a68b0f9e245f'),
    'facebook': ('https://snap.stanford.edu/data/facebook_combined.txt.gz', 'facebook_combined.txt.gz', None, 'pairs',
                 '125e84db872eeba443d270c70315c256b0af43a502fcfe51f50621166ad035d7'),
    'inf-euroroad': ('https://nrvis.com/download/data/inf/inf-euroroad.zip', 'inf-euroroad.zip', 'auto', 'pairs',
                     '849488dc393288b8115572b7a2006d06a205d4b428bff1811595c437255d40b2'),
    'bio-yeast': ('https://nrvis.com/download/data/bio/bio-yeast.zip', 'bio-yeast.zip', 'auto', 'pairs',
                  '93614b09ad0289ec110de94c9059b2282e03f1825bf48151ff97926e1a8c2117'),
    'celegans-neural': ('http://www-personal.umich.edu/~mejn/netdata/celegansneural.zip', 'celegansneural.zip',
                        'celegansneural.gml', 'gml', '4322642c25e38c6c9866d24f582af6ebd983f1ed5faef27a63ceda40da9c0646'),
}
SCALE = {
    'com-DBLP': ('https://snap.stanford.edu/data/bigdata/communities/com-dblp.ungraph.txt.gz', 'com-dblp.ungraph.txt.gz'),
    'com-Youtube': ('https://snap.stanford.edu/data/bigdata/communities/com-youtube.ungraph.txt.gz', 'com-youtube.ungraph.txt.gz'),
}
DEEPIM = {'jazz': 'jazz', 'netscience': 'netscience', 'cora_ml': 'cora_ml', 'power_grid': 'power_grid', 'synthetic': 'random5'}


SPARSE = ('csr_matrix', 'csc_matrix', 'coo_matrix', 'csr_array', 'csc_array', 'coo_array')


def _skipped(*args, **kwargs):
    return None


class SGUnpickler(pickle.Unpickler):
    """DeepIM's .SG files are pickles of {'adj': scipy sparse matrix, 'inverse_pairs': torch tensor}. Only the
    sparse matrix and its numpy arrays are rebuilt; torch objects become None without running torch's loader, and any
    other object stops the load."""
    def find_class(self, module, name):
        if module.startswith('torch'):
            return _skipped
        if module.startswith('scipy.sparse') and name in SPARSE:
            return super().find_class(module, name)
        if (module, name) in safe_pickle.ALLOWED or (module, name) in {('copyreg', '_reconstructor'), ('builtins', 'object')}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'{module}.{name} is not allowed in a .SG file')


def load_sg_adjacency(path):
    with open(path, 'rb') as fh:
        return SGUnpickler(fh).load()['adj']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''): h.update(block)
    return h.hexdigest()


def fetch(url, path):
    if not os.path.exists(path):
        print('downloading', url); urllib.request.urlretrieve(url, path)
    return path


def read_text(path, member):
    if path.endswith('.gz'):
        with gzip.open(path, 'rt', encoding='utf-8', errors='replace') as f: return f.read(), os.path.basename(path)
    with zipfile.ZipFile(path) as z:
        if member == 'auto':
            names = [n for n in z.namelist() if not n.endswith('/')]
            cands = [n for n in names if n.lower().endswith(('.mtx', '.edges'))] or \
                    [n for n in names if n.lower().endswith('.txt') and 'readme' not in n.lower()]
            if len(cands) != 1: raise ValueError(f'{path}: expected one edge file, found {cands}')
            member = cands[0]
        return z.read(member).decode('utf-8', errors='replace'), member


def pairs_from_text(text, member):
    """Whitespace/comma separated pairs; '%' and '#' comments; Matrix Market header skipped."""
    is_mtx = member.lower().endswith('.mtx'); header_seen = False
    for line in text.splitlines():
        s = line.strip()
        if not s or s[0] in '%#': continue
        if is_mtx and not header_seen: header_seen = True; continue
        tok = s.replace(',', ' ').split()
        if len(tok) >= 2: yield tok[0], tok[1]


def pairs_from_gml(text, tmpdir):
    import igraph as ig
    tmp = os.path.join(tmpdir, '_tmp.gml')
    with open(tmp, 'w', encoding='utf-8') as f: f.write(text)
    try: g = ig.Graph.Read_GML(tmp)
    finally: os.remove(tmp)
    for u, v in g.get_edgelist(): yield str(u), str(v)


def to_npz(pairs, out):
    index, edges = {}, set()
    for a, b in pairs:
        if a == b: continue
        u = index.setdefault(a, len(index)); v = index.setdefault(b, len(index))
        edges.add((min(u, v), max(u, v)))
    E = np.array(sorted(edges), dtype=np.int64).reshape(-1, 2)
    np.savez_compressed(out, n=np.int64(len(index)), edges=E)
    return len(index), len(E)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['benchmark', 'transfer', 'scale'])
    ap.add_argument('--raw', default=os.path.join(ROOT, 'data', 'raw'), help='folder for downloaded raw files')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'rebuilt'))
    ap.add_argument('--deepim-data', default=None, help="DeepIM's data/ folder with the .SG files")
    a = ap.parse_args()
    os.makedirs(a.raw, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    if a.what == 'benchmark':
        if not a.deepim_data: raise SystemExit('--deepim-data is required (clone github.com/triplej0079/DeepIM)')
        for name, f in DEEPIM.items():
            A = load_sg_adjacency(os.path.join(a.deepim_data, f'{f}_mean_IC10.SG'))
            sp.save_npz(os.path.join(a.out, f'{name}.npz'), sp.csr_matrix(A), compressed=True)
            print(name, A.shape[0], 'nodes')
    elif a.what == 'transfer':
        for name, (url, raw, member, fmt, digest) in TRANSFER.items():
            path = fetch(url, os.path.join(a.raw, raw))
            if sha256(path) != digest: raise SystemExit(f'{name}: SHA-256 of {raw} differs from the recorded one')
            text, member = read_text(path, member)
            pairs = pairs_from_gml(text, a.raw) if fmt == 'gml' else pairs_from_text(text, member)
            n, m = to_npz(pairs, os.path.join(a.out, f'{name}.npz')); print(f'{name}: {n} nodes, {m} edges')
    else:
        for name, (url, raw) in SCALE.items():
            path = fetch(url, os.path.join(a.raw, raw))
            text, member = read_text(path, None)
            n, m = to_npz(pairs_from_text(text, member), os.path.join(a.out, f'{name}.npz')); print(f'{name}: {n} nodes, {m} edges')
