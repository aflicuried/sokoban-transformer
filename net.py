"""NumPy reference: literal dense attention over the entire prefix, no index."""
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE / "weights"


def load(folder=MODEL):
    cfg = json.loads((folder / "model.json").read_text())
    with np.load(folder / "model.npz", allow_pickle=False) as z:
        weights = {k: z[k] for k in z.files}
    return cfg, weights


def linear(x, w):
    return x @ w[:-1] + w[-1]


def attend(q, k, v):
    logits = (q @ k.T) / np.sqrt(k.shape[1])
    logits -= logits.max(axis=-1, keepdims=True)
    with np.errstate(under="ignore"):
        e = np.exp(logits)
    return (e / e.sum(axis=-1, keepdims=True)) @ v


def stack(layers, w, x, banks):
    for layer in layers:
        op, name = layer["op"], layer["name"]
        if op == "attention":
            src = banks[layer["bank"]]
            q = linear(x, w[name+"_q"])
            k = linear(src, w[name+"_k"])
            v = linear(src, w[name+"_v"])
            if name+"_null" in w:
                null = w[name+"_null"]
                k, v = np.vstack((k, null[:k.shape[1]])), np.vstack((v, null[k.shape[1]:]))
            x = np.column_stack((x, attend(q, k, v)))
        else:
            x = linear(x, w[name])
            if op == "relu":
                x = np.maximum(x, 0)
            elif op != "linear":
                raise ValueError(op)
    return x


def encode(model, chars):
    cfg, w = model
    ids = [cfg["alphabet"].index(c) for c in chars]
    x = w["position"] + w["characters"][ids]
    for _ in range(cfg["repeats"]):
        x = stack(cfg["encoder"], w, x, {"self": x})
    return x


def states(model, chars, limit=None):
    cfg, w = model
    x = encode(model, chars)
    hist = np.empty((256, len(w["initial"])))
    hist[0] = w["initial"]
    for t in range(1, min(limit or cfg["limit"], cfg["limit"]) + 1):
        if t >= len(hist):
            hist = np.vstack((hist, np.empty_like(hist)))
        hist[t] = stack(cfg["decoder"], w, hist[t-1:t], {"past": hist[:t], "input": x})[0]
        label = cfg["labels"][np.argmax(linear(hist[t], w["readout"]))]
        yield hist[t], label
        if label in ("EOS", "FAIL"):
            return


def predict(model, chars, limit=None):
    moves = []
    for t, (_, label) in enumerate(states(model, chars, limit), 1):
        if label in ("EOS", "FAIL"):
            return "".join(moves), label, t
        if label:
            moves.append(label)
    return "".join(moves), "LIMIT", t
