"""Shared helpers of the command-line scripts."""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
CKPT = os.path.join(ROOT, 'checkpoints')


def ckpt_path(model, seed, ckpt_dir=CKPT, tag='glide'):
    return os.path.join(ckpt_dir, f'{tag}_{model}_s{seed}.pt')


class ResumableCSV:
    """Append rows to a CSV and skip the keys already written (runs can be interrupted and resumed)."""
    def __init__(self, path, header, key):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.key = key; self.done = set()
        if os.path.exists(path) and os.path.getsize(path) > 0:
            for r in csv.DictReader(open(path)): self.done.add(tuple(r[c] for c in key))
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        self.fh = open(path, 'a', newline=''); self.w = csv.writer(self.fh); self.header = header
        if new: self.w.writerow(header); self.fh.flush()

    def has(self, *vals):
        return tuple(str(v) for v in vals) in self.done

    def add(self, row):
        self.w.writerow(row); self.fh.flush()
