"""More complete medium traces and spot checks using full late KV histories."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from compare import compare
from net import HERE, encode, load, stack
from data import load_split


def late(model, name, board, exe):
    cfg, w = model
    # Generate the full fast trajectory, then evaluate single-step transitions
    # with dense softmax at widely separated early and late positions.
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/"h.bin"
        r = subprocess.run([exe, "--trace", path], text=True, input=board+"\n",
                           capture_output=True, check=True)
        end, moves, nt, *_ = r.stdout.split("\t")
        assert end == "EOS"
        n = int(nt)
        enc = encode(model, board)
        width = len(w["initial"])
        history = np.empty((n+1, width))
        history[0] = w["initial"]
        with path.open("rb") as f:
            np.testing.assert_array_equal(np.fromfile(f, count=enc.size), enc.ravel())
            history[1:] = np.fromfile(f, dtype=np.float64).reshape(n, width)
        selected = sorted(set([100, 101, n//4, n//2, n*3//4, n-2*len(moves)-1,
                               n-2*len(moves), n-len(moves), n-1, n]))
        for t in selected:
            out = stack(cfg["decoder"], w, history[t-1:t],
                        {"input": enc, "past": history[:t]})[0]
            np.testing.assert_array_equal(out, history[t])
    print(f"{name}: {len(selected)} late and early individual transitions match up to step {n}")
    return {"name": name, "total": n, "dense_at": selected, "all_equal": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    model, exe = load(), HERE/"build/run"
    m, u = load_split("dev-m"), load_split("dev-u")
    full = [compare(model, *m[i], 3000, exe) for i in (479, 186, 654, 971)]
    assert all(x["status"] == "EOS" for x in full)
    spot = [late(model, *u[i], exe) for i in (0, 1)]
    if args.out:
        args.out.write_text(json.dumps(dict(complete=full, spot=spot), indent=2)+"\n")
