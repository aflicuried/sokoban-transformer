"""Additional full softmax checks on level zero of the two development files.

There is no addressing or hashing on the NumPy side. For speed, cache each
projected K and V exactly once. Every earlier row remains in every softmax.
"""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from check import replay
from data import load_split
from net import HERE, load, encode, linear, attend


class AllRows:
    def __init__(self, w, tag, static=None):
        self.kw = w[tag+"_k"]
        self.vw = w[tag+"_v"]
        self.k = np.empty((256, self.kw.shape[1]))
        self.v = np.empty((256, self.vw.shape[1]))
        self.n = 0
        if tag+"_null" in w:
            nil = w[tag+"_null"]
            self.k[0] = nil[:self.k.shape[1]]
            self.v[0] = nil[self.k.shape[1]:]
            self.n = 1
        if static is not None:
            for row in static:
                self.add(row)

    def add(self, row):
        if self.n == len(self.k):
            self.k = np.concatenate([self.k, np.empty_like(self.k)])
            self.v = np.concatenate([self.v, np.empty_like(self.v)])
        self.k[self.n] = linear(row, self.kw)
        self.v[self.n] = linear(row, self.vw)
        self.n += 1

    def read(self, q):
        return attend(q, self.k[:self.n], self.v[:self.n])


def dense_states(model, x):
    cfg, w = model
    banks = {op["name"]: AllRows(w, op["name"], x if op["bank"]=="input" else None)
             for op in cfg["decoder"] if op["op"] == "attention"}
    h = w["initial"]
    for _ in range(cfg["limit"]):
        z = h[None,:]
        for op in cfg["decoder"]:
            name = op["name"]
            if op["op"] == "attention":
                bank = banks[name]
                if op["bank"] == "past":
                    bank.add(h)
                readout = bank.read(linear(z, w[name+"_q"]))
                z = np.concatenate([z, readout], axis=1)
            else:
                z = linear(z, w[name])
                if op["op"] == "relu":
                    z = np.maximum(z, 0)
                elif op["op"] != "linear":
                    raise ValueError(op)
        h = z[0]
        label = cfg["labels"][np.argmax(linear(h, w["readout"]))]
        yield h, label
        if label in ("EOS", "FAIL"):
            return


def compare_first(model, split):
    name, grid = load_split(split)[0]
    with TemporaryDirectory() as temp:
        trace = Path(temp)/"trace"
        run = subprocess.run([HERE/"build/run", "--trace", trace],
                             input=grid+"\n", capture_output=True, text=True, check=True)
        stop, moves, steps, *_ = run.stdout.split("\t")
        steps = int(steps)
        print(f"{name}  comparing {steps:,} steps", flush=True)
        start = perf_counter()
        with trace.open("rb") as stream:
            x = encode(model, grid)
            np.testing.assert_array_equal(np.fromfile(stream, count=x.size), x.ravel())
            labels = []
            for i, (h, label) in enumerate(dense_states(model, x), 1):
                expected = np.frombuffer(stream.read(h.nbytes), dtype=np.float64)
                if not np.array_equal(expected, h):
                    raise AssertionError((name, i, h, expected))
                if label:
                    labels.append(label)
                if i % 10_000 == 0:
                    print(f"{i:,} steps  {perf_counter()-start:.2f}s", flush=True)
            if stream.read(1):
                raise AssertionError("Indexed trace is longer")
        elapsed = perf_counter()-start
    if (labels[-1], "".join(labels[:-1]), i) != (stop, moves, steps):
        raise AssertionError("Outputs differ")
    if stop != "EOS" or not replay(grid, moves)[0]:
        raise AssertionError("Unsolved")
    print(f"{name} matched every row through EOS in {elapsed:.3f}s", flush=True)
    return dict(name=name, steps=i, status=stop, moves=moves, encoder_scalars=x.size,
                decoder_scalars=i*h.size, all_equal=True,
                seconds_including_comparison=round(elapsed, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    m = load()
    records = [compare_first(m, split) for split in ("dev-u", "dev-m")]
    if a.out:
        a.out.write_text(json.dumps(records, indent=2)+"\n")
