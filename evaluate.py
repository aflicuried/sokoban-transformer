"""One forward pass per level followed by independent action replay."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import argparse
import json
import statistics
import subprocess
import threading
import time

from check import replay
from data import load_split, SIZES, FILES, LOCK, ROOT

local = threading.local()
workers = []


def init_worker(exe):
    local.process = subprocess.Popen([exe], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    workers.append(local.process)


def solve(pair):
    name, chars = pair
    proc = local.process
    proc.stdin.write(chars+"\n")
    proc.stdin.flush()
    raw = proc.stdout.readline()
    if not raw:
        raise RuntimeError(f"Neural runtime stopped while processing {name}")
    stop, moves, t, secs, *sizes = raw.rstrip("\n").split("\t")
    ok, pushes, reason = replay(chars, moves)
    return dict(id=name, solved=stop == "EOS" and ok, stop=stop, replay=reason,
                moves=moves, pushes=pushes, steps=int(t), cache_rows=list(map(int, sizes)),
                seconds=float(secs))


def metrics(rows):
    def summary(items):
        values = sorted(items)
        return dict(min=values[0], median=statistics.median(values), mean=statistics.mean(values),
                    max=values[-1], total=sum(values))
    return dict(levels=len(rows), solved=sum(x["solved"] for x in rows),
                failures=[x["id"] for x in rows if not x["solved"]],
                decoder_steps=summary([x["steps"] for x in rows]),
                moves=summary([len(x["moves"]) for x in rows]),
                pushes=summary([x["pushes"] for x in rows]),
                indexed_rows=summary([x["cache_rows"][-1] for x in rows]))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=FILES)
    p.add_argument("--out", type=Path, default=ROOT/"runs")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--exe", type=Path, default=ROOT/"build/run")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    dest = args.out / (args.split + ".jsonl")
    report = args.out / (args.split + ".json")
    if dest.exists() or report.exists():
        p.error("Output already exists. Choose a new --out directory.")
    started, start = utc(), time.perf_counter()
    levels = load_split(args.split)
    rows = []
    print(f"{started} {args.split} {len(levels)} boards on {args.workers} workers", flush=True)
    try:
        with dest.open("x") as f, ThreadPoolExecutor(max_workers=args.workers,
                initializer=init_worker, initargs=(args.exe,)) as pool:
            for i, row in enumerate(pool.map(solve, levels), 1):
                f.write(json.dumps(row, separators=(",", ":"))+"\n")
                f.flush()
                rows.append(row)
                if i % 100 == 0 or i == len(levels):
                    elapsed = time.perf_counter() - start
                    print(f"{i} complete, {sum(r['solved'] for r in rows)} solved, "
                          f"max {max(r['steps'] for r in rows):,} steps, {elapsed:.2f}s", flush=True)
    finally:
        for proc in workers:
            proc.stdin.close()
            proc.stdout.close()
            if proc.wait() != 0:
                raise RuntimeError("Neural runtime exited with error")
    end = utc()
    elapsed = time.perf_counter()-start
    result = dict(split=args.split, started=started, finished=end,
                  wall_seconds=round(elapsed, 4), workers=args.workers,
                  data_oids={k: LOCK[k] for k in FILES[args.split]},
                  weights_sha256=digest(ROOT/"weights/model.npz"),
                  model_sha256=digest(ROOT/"weights/model.json"),
                  compiled_sha256=digest(args.exe.parent/"compiled.hpp"),
                  predictions_sha256=digest(dest), **metrics(rows))
    report.write_text(json.dumps(result, indent=2)+"\n")
    print(report.read_text(), flush=True)
    if result["solved"] != SIZES[args.split]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
