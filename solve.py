"""Run a single 10x10 board through the frozen model, then check its output."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from check import replay
from data import ROOT
from fixtures import CASES


def parse_board(text):
    lines = text.splitlines()
    if len(lines) != 10 or any(len(row) != 10 for row in lines):
        raise ValueError("Expect ten 10-character rows, including spaces, with no level header.")
    if lines[0] != "#"*10 or lines[-1] != "#"*10 or any(r[0]+r[-1] != "##" for r in lines):
        raise ValueError("A solid wall border is required.")
    grid = "".join(lines)
    if set(grid)-set("# .$@+*") or any(sum(grid.count(c) for c in symbols) != n
                                      for symbols, n in [("@+", 1), ("$*", 4), (".*+", 4)]):
        raise ValueError("Expect Boxoban symbols, one player, four boxes and four targets.")
    return grid


def indexed(board, limit):
    exe = ROOT / "build" / "run"
    if not exe.exists():
        raise SystemExit("Run python compile_net.py first or use --dense.")
    raw = subprocess.run([exe, "--limit", str(limit)], check=True, text=True,
                         input=board+"\n", stdout=subprocess.PIPE).stdout
    stop, moves, steps, *_ = raw.rstrip("\n").split("\t")
    return moves, stop, int(steps)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    source = args.add_mutually_exclusive_group()
    source.add_argument("--example", choices=CASES, default="corridor")
    source.add_argument("--file", help="A ten-line ASCII file, or - for standard input")
    args.add_argument("--dense", action="store_true", help="Use literal NumPy softmax, O(T²) work")
    args.add_argument("--limit", type=int, help="Decoder steps, default 2,000 dense or 32,000,000 indexed")
    a = args.parse_args()
    if a.limit is not None and not 1 <= a.limit <= 32_000_000:
        args.error("--limit should be between 1 and 32000000")
    try:
        if a.file:
            board = parse_board(sys.stdin.read() if a.file == "-" else Path(a.file).read_text())
        else:
            board = CASES[a.example]
    except (OSError, ValueError) as e:
        args.error(str(e))
    print("\n".join(board[t:t+10] for t in range(0, 100, 10)), flush=True)
    start = time.perf_counter()
    if a.dense:
        from net import load, predict
        moves, stop, steps = predict(load(), board, a.limit or 2000)
    else:
        moves, stop, steps = indexed(board, a.limit or 32_000_000)
    elapsed = time.perf_counter() - start
    ok, pushes, reason = replay(board, moves)
    print(f"moves = {moves}\n{stop} | {steps:,} decoder steps | {len(moves)} moves | "
          f"{pushes} pushes | {elapsed:.4f}s | replay = {reason}")
    return 0 if ok and stop == "EOS" else 1


if __name__ == "__main__":
    sys.exit(main())
