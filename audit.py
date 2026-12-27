"""Audit the archive without rerunning search or importing NumPy."""
import argparse
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path

from data import ROOT, FILES, LOCK, load_split
from evaluate import metrics
from verify import audit as verify


def symmetries(board):
    """The eight rotations and reflections, with all characters preserved."""
    for _ in range(4):
        yield board
        yield "".join(board[i:i+10][::-1] for i in range(0, 100, 10))
        board = "".join(board[y*10+x] for x in range(10) for y in reversed(range(10)))


def quantiles(values):
    values = sorted(values)
    return {f"p{p}": values[math.ceil(p*len(values)/100)-1] for p in (90, 95, 99)}


def compare_to_archive(folder, include_dev):
    """A timing or machine difference must not hide a change in trajectory."""
    for split in (list(FILES) if include_dev else ["test", "hard"]):
        filename = split+".jsonl"
        with (ROOT/"results"/filename).open() as a, (folder/filename).open() as b:
            for n, (original, new) in enumerate(zip(a, b, strict=True), 1):
                ref, trial = json.loads(original), json.loads(new)
                ref.pop("seconds")
                trial.pop("seconds")
                if ref != trial:
                    raise ValueError(f"{filename} line {n} differs from archive")
        print(f"{split} matches all archived per-level fields except time (ignored)")


def inspect(folder, include_dev):
    splits = list(FILES) if include_dev else ["test", "hard"]
    grids, canonical, info, hashes = {}, {}, {}, set()
    for split in splits:
        verify(split, folder)
        pairs = load_split(split)
        grids[split] = {b for _, b in pairs}
        canonical[split] = {min(symmetries(b)) for b in grids[split]}
        report = json.loads((folder/f"{split}.json").read_text())
        rows = list(map(json.loads, (folder/f"{split}.jsonl").read_text().splitlines()))
        if report["data_oids"] != {name: LOCK[name] for name in FILES[split]}:
            raise ValueError(f"{split} data provenance")
        for key, val in metrics(rows).items():
            if val != report[key]:
                raise ValueError(f"{split} aggregate mismatch for {key}")
        hashes.add(tuple(report[f"{k}_sha256"] for k in ("weights", "model", "compiled")))
        for board, row in zip(pairs, rows, strict=True):
            serial, cells1, cells2, point = row["cache_rows"]
            if cells1 != 100 or cells2 != 100 or not 1 <= point <= row["steps"]:
                raise ValueError(f"Unexpected cache geometry for {board[0]}")
            if row["solved"] and serial != point + len(row["moves"]) + 1:
                raise ValueError(f"Missing start or reverse rows for {board[0]}")
        heavy = max(rows, key=lambda row: row["steps"])
        info[split] = dict(
            levels=len(pairs), distinct=len(grids[split]), distinct_dihedral=len(canonical[split]),
            end_labels=dict(Counter(r["stop"] for r in rows)),
            steps_above_one_million=sum(r["steps"]>1_000_000 for r in rows),
            max_steps_case=heavy["id"], max_steps_case_moves=len(heavy["moves"]),
            longest_case=max(rows, key=lambda r: len(r["moves"]))["id"],
            steps=quantiles(r["steps"] for r in rows),
            moves=quantiles(len(r["moves"]) for r in rows),
            pushes=quantiles(r["pushes"] for r in rows),
        )
    if len(hashes) != 1:
        raise ValueError("The experiment used different weight files, graphs or generated headers")
    def overlaps(groups):
        return {f"{a} vs {b}": len(groups[a] & groups[b]) for a,b in combinations(splits, 2)}
    return dict(splits=info, exact_overlaps=overlaps(grids), dihedral_overlaps=overlaps(canonical),
                same_weights_graph_and_generated_header=True,
                quantile_rule="nearest rank, ceil(p*N), one-based")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"results", help="Directory to read")
    parser.add_argument("--include-dev", action="store_true")
    parser.add_argument("--match-archive", action="store_true",
                        help="Compare all per-level fields other than seconds to the original runs")
    parser.add_argument("--save", type=Path, help="Write an additional JSON summary")
    a = parser.parse_args()
    obj = inspect(a.out, a.include_dev)
    if a.match_archive:
        compare_to_archive(a.out, a.include_dev)
    text = json.dumps(obj, indent=2)
    print(text)
    if a.save:
        a.save.write_text(text+"\n")
