"""Second replay. Independent ASCII parser and mutable flat-board simulation.

Runs without NumPy, model execution, a compiler or the primary scorer.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
SPLITS = {"test": (["unfiltered/test/000.txt"], 1000),
          "hard": ([f"hard/{i:03}.txt" for i in range(4)], 3332),
          "dev-u": (["unfiltered/train/000.txt"], 1000),
          "dev-m": (["medium/train/000.txt"], 1000)}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def boards(files):
    lock = {s.split()[1]: s.split()[0] for s in (ROOT/"levels.lock").read_text().splitlines()}
    for file in files:
        raw = (ROOT/"levels"/file).read_bytes()
        blob = b"blob %d\x00" % len(raw) + raw
        require(hashlib.sha1(blob).hexdigest() == lock[file], "Wrong input version")
        cases = re.split(r"(?m)^;[^\n]*\n", raw.decode("ascii"))
        require(not cases[0].strip(), "Expected header")
        for j, text in enumerate(cases[1:]):
            grid = text.strip("\n\r").splitlines()
            require(len(grid) == 10 and all(len(line) == 10 for line in grid), "Shape")
            require(grid[0] == grid[-1] == "#"*10 and
                    all(line[0] == line[-1] == "#" for line in grid), "Expected closed boundaries")
            yield f"{file}:{j}", "".join(grid)


def replay(board, moves):
    require(sum(board.count(c) for c in "@+") == 1 and
            sum(board.count(c) for c in "$*") == 4 and
            sum(board.count(c) for c in ".*+") == 4, "Actor counts")
    goals = [i for i, v in enumerate(board) if v in ".*+"]
    pos = max(board.find("@"), board.find("+"))
    board = list(board.translate(str.maketrans({"*": "$", "@": " ", "+": " ", ".": " "})))
    pushes = 0
    for m in moves:
        step = {"U": -10, "R": 1, "D": 10, "L": -1}.get(m, 0)
        if not step:
            return False, pushes
        pos += step
        if board[pos] == "$":
            if board[pos+step] != " ":
                return False, pushes
            board[pos], board[pos+step] = " ", "$"
            pushes += 1
        if board[pos] != " ":
            return False, pushes
    return all(board[i] == "$" for i in goals), pushes


def audit(split, folder):
    files, expected = SPLITS[split]
    records = (folder/(split+".jsonl")).read_bytes()
    report = json.loads((folder/(split+".json")).read_text())
    require(report["split"] == split, "Split mismatch")
    for key, raw in [("predictions", records),
                     ("model", (ROOT/"weights/model.json").read_bytes()),
                     ("weights", (ROOT/"weights/model.npz").read_bytes())]:
        require(report[key+"_sha256"] == hashlib.sha256(raw).hexdigest(), key+" digest")
    rows = [json.loads(line) for line in records.splitlines()]
    require(len(rows) == report["levels"] == expected, "Incorrect denominator")
    fails, total_pushes, total_moves, total_steps = [], 0, 0, 0
    for (name, grid), row in zip(boards(files), rows, strict=True):
        require(name == row["id"], "Order/identity mismatch")
        valid, pushes = replay(grid, row["moves"])
        solved = valid and row["stop"] == "EOS"
        require(solved == row["solved"] and pushes == row["pushes"], name+" replay mismatch")
        require(1 <= row["steps"] <= 32000000, "Budget exceeded")
        if not solved:
            fails.append(name)
        total_moves += len(row["moves"])
        total_pushes += pushes
        total_steps += row["steps"]
    require(fails == report["failures"] and report["solved"] == expected-len(fails), "Results mismatch")
    require(total_moves == report["moves"]["total"] and total_pushes == report["pushes"]["total"]
            and total_steps == report["decoder_steps"]["total"], "Counts mismatch")
    print(f"{split}: {expected-len(fails)}/{expected}, {total_moves} moves, {total_pushes} pushes, "
          f"{total_steps} decoder steps, second replay agrees.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=SPLITS)
    parser.add_argument("--out", type=Path, default=ROOT/"results")
    a = parser.parse_args()
    for split in a.splits:
        audit(split, a.out)
