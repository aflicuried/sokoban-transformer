"""Tiny authoring DSL: integer affine expressions -> dense matrices, no data."""
from dataclasses import dataclass
from itertools import count
import json
from pathlib import Path

import numpy as np

ADDR_SCALE = 8192


@dataclass(frozen=True)
class Expr:
    coeff: dict
    bias: float = 0

    @staticmethod
    def cast(x):
        return x if isinstance(x, Expr) else Expr({}, x)

    def __add__(self, other):
        other = Expr.cast(other)
        t = self.coeff.copy()
        for k, v in other.coeff.items():
            t[k] = t.get(k, 0) + v
            if not t[k]:
                del t[k]
        return Expr(t, self.bias + other.bias)

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        assert isinstance(other, (float, int))
        return Expr({k: v * other for k, v in self.coeff.items()}, self.bias * other)

    __rmul__ = __mul__
    __radd__ = __add__


def variables(keys):
    return [Expr({k: 1}) for k in keys]


def project(keys, exprs):
    """Last row of each weight matrix is its bias."""
    w = np.zeros((len(keys)+1, len(exprs)), dtype=np.float64)
    row = {name: i for i, name in enumerate(keys)}
    for col, expr in enumerate(map(Expr.cast, exprs)):
        w[-1, col] = expr.bias
        for k, v in expr.coeff.items():
            w[row[k], col] += v
    return w


class Stack:
    """Emit a stack of attention/affine/ReLU layers.

    Live nonnegative features pass through affine layers via explicit
    identity columns. Dropping unused columns is a dimensionality choice
    at authoring time only. All serialized matrices include their zeros.
    """
    def __init__(self, width):
        self.n = count()
        self.keys = self._allocate(width)
        self.input = variables(self.keys)
        self.ops = []

    def _allocate(self, width):
        return [next(self.n) for _ in range(width)]

    def relu(self, *expressions):
        dest = self._allocate(len(expressions))
        self.ops.append(("relu", list(expressions), dest, None))
        return variables(dest)

    def attend(self, bank, kv_width, query, key, value, null=None):
        src = variables(list(range(kv_width)))
        k, v = key(src), value(src)
        assert len(k) == len(query)
        dest = self._allocate(len(v))
        self.ops.append(("attention", [q*ADDR_SCALE for q in query], dest,
                         (bank, kv_width, k, v, null)))
        return variables(dest)

    def finish(self, name, output, weights):
        self.ops.append(("linear", output, [], None))
        last = {}
        for i, (_, expressions, _, _) in enumerate(self.ops):
            for e in expressions:
                for k in Expr.cast(e).coeff:
                    last[k] = i
        keys = self.keys.copy()
        ops = []
        for i, (kind, expressions, dest, extra) in enumerate(self.ops):
            tag = f"{name}_{i:02d}"
            op = {"op": kind, "name": tag}
            if kind == "attention":
                bank, dim, k, v, null = extra
                weights[tag+"_q"] = project(keys, expressions)
                weights[tag+"_k"] = project(range(dim), k)
                weights[tag+"_v"] = project(range(dim), v)
                if null is not None:
                    weights[tag+"_null"] = np.array(null, dtype=np.float64)
                    assert len(null) == len(k)+len(v)
                op.update(bank=bank)
                keys.extend(dest)
            else:
                kept = [s for s in keys if last.get(s, -1) > i]
                weights[tag] = project(keys, variables(kept) + expressions)
                keys = kept + dest
            ops.append(op)
        return ops


def save(folder, cfg, weights):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.json").write_text(json.dumps(cfg, indent=2)+"\n")
    np.savez_compressed(folder / "model.npz", **weights)
    return sum(w.size for w in weights.values()), sum(int(np.count_nonzero(w)) for w in weights.values())
