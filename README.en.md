# Sokoban Transformer

[简体中文](README.md) · **English**

A recurrent Transformer solved **all 4,332 Sokoban puzzles** in the Unfiltered Test
and Hard sets of the Boxoban benchmark. Handwritten formulas define all
**38,651 parameters**. No training was required.

The model reads a 10 × 10 character grid and outputs every move in order, including
the steps the player takes between pushes. You can [verify the archived solutions](#verify-the-archived-solutions)
with Python's standard library or [rebuild the model](#rebuild-the-model) from the formulas.

[How the model works](METHOD.md) · [Evaluation protocol](PROTOCOL.md) · [Run log](RUNLOG.md)

## First-run results

Both sets used the same frozen weights. The model ran once per level, starting with Unfiltered Test.

| Order | Boxoban set | Solved | Legal moves | Box pushes | Wall time |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | [Unfiltered Test](results/test.json) | 1,000 / 1,000 | 31,986 | 12,957 | 26.1769 s |
| 2 | [Hard](results/hard.json) | 3,332 / 3,332 | 189,474 | 61,518 | 40.5600 s |
| | **Total** | **4,332 / 4,332** | **221,460** | **74,475** | **66.7369 s** |

[Test move sequences](results/test.jsonl) · [Hard move sequences](results/hard.jsonl) · [Duplicate checks and percentiles](results/audit.json)

Two independent verifiers replayed every move from the original boards. Both accepted
all 4,332 solutions. To pass, a sequence had to contain only legal moves, leave all
four boxes on targets and end with the end-of-sequence token (EOS) within the step
budget. Scoring did not require the shortest solution.

The 2,000 development levels are separate from the scores above. Across all four
sets, no two boards were identical, even after rotations or reflections.

## How the search works

The encoder marks cells from which a box could reach a target if other boxes were
absent. The decoder uses that information to rule out some dead ends. It explores
legal moves in breadth-first order, tracks visited states and follows parent links
back from the goal to reconstruct the solution.

- **Weights.** [build_model.py](build_model.py) defines the attention, ReLU and state
  update equations. [layers.py](layers.py) turns them into dense matrices. The builder
  reads no puzzles, existing checkpoints or solutions. It performs no fitting or
  parameter search.
- **Inference.** The [NumPy reference](net.py) computes full softmax attention over
  the entire history. **The timed runs used the [indexed C++ implementation](indexed.hpp)**,
  which uses arrays and a hash table to accelerate two types of attention. The hash
  table serves as a visited-state lookup. The network decides which states to
  record, which successors to accept, when to backtrack and which moves to emit.
- **Scoring.** The [primary scorer](check.py) and [independent verifier](verify.py)
  inspect the moves only after inference. No external solver generated, repaired
  or selected solutions.

## Verify the archived solutions

With Git and Python 3.10 or later, run the following commands in a terminal.
You can skip the first two lines if you are already in the repository root.
Verification requires no compiler, NumPy installation or model execution.

```sh
git clone https://github.com/aflicuried/sokoban-transformer.git
cd sokoban-transformer
python3 fetch_levels.py
python3 verify.py test hard
```

The download script fetches seven files from the pinned Boxoban revision and
checks their Git object IDs against [levels.lock](levels.lock). If you already
have that revision, you can place the files under `levels/` with their original
directory structure. Run `python3 audit.py --include-dev` to check the development
sets, board overlap, aggregate statistics and cache row counts as well.

## Rebuild the model

The original runs used Python 3.12, NumPy 2.4.6 and a C++17 compiler on macOS
arm64. From the repository root, run these commands in a POSIX shell.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python build_model.py
python solve.py --dense
python compile_net.py
python solve.py
python -m unittest -v
```

Both sample runs should return `RRDLLRRRU` after 1,120 decoder steps.
That sequence contains 9 moves, including 3 pushes. The letters `U`, `D`, `L`
and `R` stand for up, down, left and right.

To try your own puzzle, run `python solve.py --file board.txt`. Supply ten rows
of ten characters each, preserving spaces. The board must have an outer wall,
one player, four boxes and four targets. The cost of full attention grows with
the square of the decoder step count, so `--dense` defaults to a limit of
2,000 steps. Use `--limit` to change it.

### Reproduce the evaluation

After fetching the levels and compiling the model, run the two sets in the
original order. Keep the virtual environment active.

```sh
python evaluate.py test --workers 4 --out runs/reproduction
python evaluate.py hard --workers 4 --out runs/reproduction
python verify.py test hard --out runs/reproduction
python audit.py --out runs/reproduction --match-archive
```

The budget is 32,000,000 decoder steps per level, including the initial scan,
search, backtracking and output. Choose a fresh output directory for each
reproduction to avoid overwriting results. Use `--workers 1` if memory is
limited. The final command compares each record with the archive, ignoring
elapsed time because it varies by machine.

### Compare indexed attention with full softmax

```sh
python compare.py
python compare_extra.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python compare_long.py
```

Before evaluation, the [first](results/equivalence.json) and
[second](results/equivalence_extra.json) checks compared 21,700 hidden-state
vectors on handmade and development boards. They also checked 20 individual
transitions with longer histories. All comparisons matched exactly.

The [longer check](results/equivalence_long.json) ran after evaluation. It keeps
every projected key and value and computes full softmax at every step. On two
development boards, the runs reached EOS after 42,298 and 181,938 decoder steps.
All 6,727,080 decoder state values matched exactly. This check can take several
minutes or longer. The full 4,332-level benchmark ran only on the indexed backend.

## Time and computational cost

The first weight export took **6 min 49 s** from the start of the task. The
inference and scoring code was frozen at **12 min 37 s**, and both evaluation
runs finished at about **13 min 49 s**. These elapsed times include data setup
and development checks. They exclude earlier reading, later audits, documentation
and publication. The wall times in the results table include the first replay
and reflect four CPU worker processes.

| Per-level statistic | Unfiltered Test | Hard |
| --- | ---: | ---: |
| Median moves | 30 | 55 |
| Median pushes | 12 | 18 |
| Median decoder steps | 157,388 | 106,090 |
| 99th percentile of decoder steps | 4,366,569 | 2,207,830 |
| Maximum decoder steps | 11,394,162 | 9,465,361 |
| Maximum distinct state keys | 3,056,529 | 2,449,062 |

The median Hard solution took more moves, yet the median search took fewer
decoder steps. The archived traces show that a cap of one million decoder steps
per level would have let the model solve 891 Test levels and 3,156 Hard levels.

The two runs consumed **1,297,690,231 decoder steps** in total. The attention
cache grows as the search progresses, so the parameter count alone says little
about peak memory or runtime. The results cover these two sets of fixed-size
boards. They do not establish performance on other board sizes or box counts.

## Experiment history

| Milestone | Local Git commit |
| --- | --- |
| Record scoring rules, data checksums and step budget | [f26c97e](https://github.com/aflicuried/sokoban-transformer/commit/f26c97ec3b270dc57f129f37b07cba4b9487e902) |
| Commit the first weights and NumPy reference | [11a04e3](https://github.com/aflicuried/sokoban-transformer/commit/11a04e321eec86b061ff4589005236319f1a0b50) |
| Freeze the model, runtime and scoring code | [d9d3bfa](https://github.com/aflicuried/sokoban-transformer/commit/d9d3bfa9b8048010d946641cc1c0e2bcb8e2ba35) |
| Archive Unfiltered Test results | [215fead](https://github.com/aflicuried/sokoban-transformer/commit/215feaddb6e63fd1ff22dbcb38299f029a1bb920) |
| Archive Hard results | [b191b59](https://github.com/aflicuried/sokoban-transformer/commit/b191b59954e0465a0502f038d8fd16309c8e303b) |

The SHA-256 digest of [the weights](weights/model.npz) is
`7de01ec2776132eca729e056545950eb0851755b58baa3fd67db258ddf1fb736`.
The timeline comes from local logs and commits, published together after
evaluation. The [revision erratum](RUNLOG.md#revision-erratum) documents a
typo in the original protocol. All seven input file checksums stayed the same.

## Credits

- Arthur Guez and colleagues released the [Boxoban levels (2018)](https://github.com/google-deepmind/boxoban-levels/tree/78011d8c86ad423bfb2e1005012393b4c3c24409).
  This repository omits the original puzzles. See the
  [recommended dataset citation](https://github.com/google-deepmind/boxoban-levels#bibtex).
- GPT carried out this independent experiment in Codex, inspired by
  [Looped Weight-Space Programming](https://arxiv.org/abs/2612.41432).
  Differences in architecture, task and evaluation protocol limit direct
  comparisons of scores and development times across language models.
