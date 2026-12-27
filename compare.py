"""Check the indexed runtime against literal softmax, including hidden states."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from check import replay
from fixtures import CASES
from net import HERE, load, states, encode
from data import load_split


def compare(model, name, board, limit, exe):
    with tempfile.TemporaryDirectory() as d:
        trace = Path(d)/"records.bin"
        proc = subprocess.run([exe, "--trace", trace, "--limit", str(limit)],
                              input=board+"\n", text=True, capture_output=True, check=True)
        data = np.fromfile(trace, dtype=np.float64)
    stop, moves, steps, *_ = proc.stdout.strip().split("\t")
    steps = int(steps)
    encoded = encode(model, board)
    np.testing.assert_array_equal(data[:encoded.size].reshape(encoded.shape), encoded)
    trajectory = data[encoded.size:].reshape(steps, -1)
    pred, end = [], "LIMIT"
    for i, (hidden, label) in enumerate(states(model, board, limit), 1):
        if not np.array_equal(trajectory[i-1], hidden):
            raise AssertionError((name, i, trajectory[i-1], hidden))
        if label in ("EOS", "FAIL"):
            end = label
        elif label:
            pred.append(label)
    if (end, "".join(pred), i) != (stop, moves, steps):
        raise AssertionError(f"{name}: label or timing mismatch")
    if stop == "EOS" and not replay(board, moves)[0]:
        raise AssertionError(f"{name}: invalid solution")
    print(f"{name} {steps} steps identical, {stop}, {len(moves)} moves", flush=True)
    return dict(name=name, steps=steps, status=stop, moves=moves,
                encoder_scalars=encoded.size, decoder_scalars=trajectory.size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=HERE/"build/run")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    model = load()
    rows = []
    for name, board in CASES.items():
        result = compare(model, name, board, 2000, args.exe)
        if result["status"] != ("FAIL" if name == "blocked" else "EOS"):
            raise AssertionError(name)
        rows.append(result)
    for split, inds in (("dev-u", [0, 24, 35, 44, 120, 180]), ("dev-m", [0, 1, 2, 3])):
        subset = load_split(split)
        for i in inds:
            name, board = subset[i]
            rows.append(compare(model, name, board, 1536, args.exe))
    result = {"exact": True, "traces": rows, "total_steps": sum(r["steps"] for r in rows)}
    print("Total equal latent rows:", result["total_steps"])
    if args.out:
        args.out.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
