# Local run chronology (UTC, 2026-12-27)

- 20:58:11 — request received. Timing starts here, including data setup.
- 20:58:19 — created an empty repository. Used only official level files
  for data. First inspected the format of two training files.
- 21:03:00 — committed the evaluation protocol, source revision, file IDs
  and 32,000,000-step decoder budget. No model weights were supplied.
- 21:05:00 — exported the first weights after 6 min 49 s. 38,651 scalars,
  1,341 nonzero. No further edits to these weights.
- 21:05:34 — first dense checks on seven handmade boards. Five solved
  within 800 steps, a blocked board returned FAIL, and a corridor hit
  that short diagnostic cutoff. With a longer trace the corridor solved
  at step 1,120. This first model was committed at 21:06:10.
- 21:07:24 — compiled the same matrices to indexed attention and checked
  the handmade cases. No logical transitions were added to the runner.
- 21:07:48 — first 12 levels in each development file all passed replay.
- 21:08:18 to 21:09:03 — full development runs. All 1,000 unfiltered/train
  and 1,000 medium/train levels in the first files solved. No restarts or
  model selection. The diagnostic reruns below do not alter any score.
- 21:08–21:10 — compared 17 literal dense traces (five prefixes) plus
  four complete medium traces to the indexed version, then spot-checked
  20 additional dense transitions using stored early and late histories
  up to step 537,842. All rows were exactly equal. Two different replay
  implementations agreed on all 2,000 development results.
- 21:10:48 — froze the model, indexed runner, original diagnostics and
  scoring code as d9d3bfa, 12 min 37 s from start. The code uses a
  32,000,000-step cap per board. The same cap applies to both sets.
- 21:10:48.317 to 21:11:14.493 — Unfiltered Test in file order. All
  1,000 solved, 31,986 moves, 12,957 pushes. The measured wall time
  was 26.1769 s. Committed as 215fead before launching Hard.
- 21:11:19.337 to 21:11:59.904 — Hard in file order, all four files.
  All 3,332 solved, 189,474 moves, 61,518 pushes in 40.5600 s. This
  finished about 13 min 49 s after the request. Committed as b191b59.
- Both sets were independently replayed from raw input after inference.
  Both scorers agreed on all 221,460 moves and 74,475 pushes in aggregate
  and on each level's validity and push count. No skipped levels or retries.
- The two measured batch times sum to 66.7369 s. This includes reading
  input, four CPU processes, indexed inference, the first replay, writing
  JSONL and shutting down workers. It excludes compilation, preparation,
  the gap between batches, the second replay and later audits. The tiny
  difference between timestamp subtraction and elapsed seconds comes
  from using separate UTC and monotonic clocks.

## Reproduction notes

The original machine used macOS on arm64, Python 3.12.14, NumPy 2.4.6
and Apple clang 15 with C++17. No GPU inference. The time to model freeze
includes the dataset checkout, design, construction, debugging, development
runs and initial consistency checks. It excludes the preceding separate
discussion of related architectures and subsequent repository packaging.
The commit times and this clock log are local evidence. Publication happened
after evaluation.

Additional checks after scoring included comparing all 6,332 input grids,
their rotations and reflections, testing both graders on invalid sequences,
and verifying the serialized model against freshly constructed tensors.
Additional dense traces are diagnostic runs on development files only.
The model, compiler, indexed backend, original graders and predictions
are unchanged.

## Additional dense validation

From 21:17:04 to 21:23:20 the two longer comparisons covered the
first board of each development file. Each step used NumPy softmax over
every preceding projected key, with a standard KV cache and no indexed
lookup. All 224,236 hidden rows matched the indexed backend exactly,
including the final move strings and EOS. The two checks took 20.057 s
and 356.153 s including comparison. See
[the log](results/equivalence_long.json). Neither run used a formal board.

## Revision erratum

The original text in f26c97e accidentally prefixed the 40-character
upstream revision with an extra zero. The actual checkout was
[78011d8c86ad423bfb2e1005012393b4c3c24409](https://github.com/google-deepmind/boxoban-levels/tree/78011d8c86ad423bfb2e1005012393b4c3c24409).
The seven Git blob IDs in levels.lock were correct from the start. They
match the original checkout, the files used in the evaluation and a
separate download from that revision. The protocol text now shows the
correct revision. The earlier log rounded the 21:06:09 commit to 21:06:10.
