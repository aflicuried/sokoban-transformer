# How the 38,651 weights implement the search

This is a task-specific recurrent encoder–decoder Transformer. The input is 100
characters. The output is a complete sequence of single-cell actions and an
end token. A blank output lets the network spend many iterations on one search.
The internal states are continuous vectors evaluated in binary64. The intended
computations keep their coordinates integral.

[build_model.py](build_model.py) specifies the equations. [layers.py](layers.py)
expands the expressions into ordinary dense affine matrices with a final bias
row. A value carried across a layer uses an explicit identity column. Each
attention head appends its values to the current features. This is a custom
architecture with sequential heads, variable intermediate widths, tied
recurrent weights and no layer normalization. It differs from a standard
language-model block.

| Component | Shape or width | Dense entries | Nonzero |
| --- | --- | ---: | ---: |
| Position table | 100 × 7 | 700 | 198 |
| Character table | 7 × 7 | 49 | 11 |
| Tied encoder | 7 channels, 4 heads | 532 | 67 |
| Recurrent decoder | 30 state channels, 4 heads | 37,123 | 1,055 |
| Initial state | 30 | 30 | 2 |
| Readout | 31 × 7 including bias | 217 | 8 |
| **Total** | **largest intermediate width 73** | **38,651** | **1,341** |

The count includes all zeros, biases, embeddings and the special null key
and value. The model has zero fitted values. Its count excludes the graph
description, software, input and growing attention history. The tensor values
occupy 309,208 bytes before serialization or compression.

## 1. Grid encoder

Each cell starts with its row-major index, index squared and five flags for
wall, goal, box, player and live. The initial live cells are the goals. In
each round, four self-attention heads read the neighbors at offsets −10,
+10, −1 and +1. A cell becomes live if it is open and there is a direction
in which a box could be pushed onto a live neighbor with a non-wall support
square behind it. Already live cells remain live. The same block runs 64
times. The outer wall leaves at most 64 interior cells.

Consider any box that reaches a goal. Removing all the other boxes and
ignoring player connectivity can only make each push easier. Its route
in that relaxation can be shortened to a simple path. Reverse propagation
from the goals therefore reaches every square on a feasible box route.
Rejecting a push to a non-live square is sound. Many dynamic deadlocks
survive this relaxation. No preprocessing code computes this mask.

## 2. Search and action generation

Each decoder iteration adds the preceding vector to a causal memory, then
predicts a new vector and one label. The first vector supplies address zero.
Here is the layout of the 30 channels in [the construction](build_model.py).

| Zero-based channels | Contents |
| --- | --- |
| 0–2 | Scan flag, cell index and read address |
| 3–7 | One-hot direction and backward-trace flag |
| 8–11 | Last serial number, its square, serial-valid bit and state-valid bit |
| 12–19 | Player and its square, four sorted boxes, box squared norm and boxes on goals |
| 20–24 | Parent address and incoming move |
| 25–29 | Emitted direction and termination code |

1. **Scan.** Read one encoded cell per step for 100 iterations. This fills the
   player position, a shift register of four boxes, the squared norms and
   target count. An already solved root ends here.
2. **Read.** A causal head retrieves the state at the queue cursor. A pair of
   cross-attention heads reads the grid one and two steps ahead. Four
   successive iterations consider U, D, L and R, one transition at a time.
3. **Propose.** The feed-forward layers check for walls, boxes and pushes
   onto non-live cells. They update a candidate state, including the squared
   norm and goal count. Five compare-exchanges in three stages sort the boxes.
   This gives identical boxes a unique representation. For integer features,
   equality to zero is `ReLU(1 − ReLU(x) − ReLU(−x))`. The swap primitive
   uses `min(a,b) = a − ReLU(a−b)` and `max(a,b) = b + ReLU(a−b)`.
4. **Decide.** The last causal head queries the player and four box
   coordinates. The returned value indicates whether this exact tuple has
   previously been accepted. The feed-forward layers accept a new legal
   tuple, assign a serial number and store its parent and action. The queue
   cursor advances after four directions. Once it runs out of states, the
   decoder signals FAIL.
5. **Read back.** When all four goals are occupied, the cursor follows
   parents from the winning state. This appends move labels in reverse.
   The network then reads those labels in descending address order. A
   linear readout and argmax produce U/D/L/R followed by EOS. The runtime
   strips blank labels and reports the stop reason.

Every graph edge costs one player action. The queue order implements
breadth-first search over elementary moves. The benchmark checks legality
and completion only. We did not compare lengths to an optimality oracle.
Each solved trace has exactly one address-zero row, one serial row for
every accepted state and one extra serial row per emitted move.
[audit.py](audit.py) checks that identity across the saved runs.

## 3. Full softmax and the indexed implementation

[net.py](net.py) is the simplest inference specification. It imports only
NumPy and the standard library. It performs projections and computes
`softmax(Q Kᵀ / √d) V` over **all** rows in each bank, including penalized
rows. The causal banks grow by one row per iteration. This costs quadratic
time in the number of decoder iterations, which reaches millions here.

[compile_net.py](compile_net.py) reads only the serialized graph and tensors
to produce numerical C++ projections. It omits zero products. The timed
[runner](run.cpp) applies the projections, ReLUs, indexed attention and
argmax. [indexed.hpp](indexed.hpp) specializes two kinds of attention heads.
This specialization matters for the reported speed.

### Line attention

With scale `S = 8192`, the query is `S(2i, 1)` and row j has key
`(j, −j² − penalty)`. The unscaled dot product divided by S is

`i² − (i−j)² − penalty`.

The unpenalized indices are consecutive and unique. A causal query
requests an existing index. A grid query outside the range has a unique
closest endpoint. The runner checks these conditions. The winning dot
product exceeds every other one by at least S. The loss in a masked row
is at least S even when the address matches. An array of projected values
implements this head.

### Point attention

Let x and y denote five integer coordinates. Use query
`S(2x, 1, −‖x‖²)` and keys `(y, −‖y‖² − penalty, 1)`. The resulting dot
product is `−S(‖x−y‖² + penalty)`. An extra key `(0, −1/2, 0)` with
value zero always scores `−S/2`. An exact unpenalized match wins over it.
On a miss, the null key wins over every historical row.

The fast implementation packs the projected coordinates into an integer
and uses a hash table of projected values. In this model that table
serves the same function as a visited-state lookup. This is a substantive
runtime optimization. The network constructs the key, generates the
penalty bit and decides what to do with the returned value. The index
checks the norm, byte range, null key and uniqueness of unpenalized keys.
It aborts on a duplicate valid key. It cannot silently reject repeated
states on behalf of the network. The dense reference contains no such
table and can run on its own.

### Why the indexed results can agree exactly

The relevant claim is about the specified float64 computation. It relies
on saturation in a max-subtracted exponential. In the point head the
minimum scaled-logit gap is `4096/√7 > 1548`. For the line head, even at
the 32,000,000-step cap, `2ij` and `j²` stay within the exact integer
range of binary64. Multiplication by a power of two preserves exactness.
For causal indices the largest absolute divided score is under `6 × 10¹⁸`,
whose binary64 spacing is at most 1,024. Even allowing for rounding of
both divided scores, the `8192/√2` minimum gap remains above 4,000.
The grid addresses and five-coordinate keys are much smaller.

These gaps exceed the roughly 746 units at which the losing exponentials
round to zero on the reference implementation. The normalized float64
winner has weight 1. This argument depends on the checked key families,
the bound, the numeric format and ordinary max-subtracted softmax.
It makes no claim of exact equality over real numbers or arbitrary
low-precision kernels.

## 4. Evidence and limits

- Two independently written board parsers and simulators replay the saved
  predictions in file order. Both check move legality and final coverage.
  The second checks file digests, identity, order, denominators, EOS,
  step limit and aggregate statistics. A replay certifies an action
  string. It does not establish the provenance of the string by itself.
- Before formal evaluation, [compare.py](compare.py) and
  [compare_extra.py](compare_extra.py) checked 21 traces, including 16
  complete ones and five prefixes. They compared 21,700 hidden rows
  (651,000 decoder scalars) exactly and checked 20 additional transitions
  on stored histories up to step 537,842. The latter are spot checks.
- [compare_long.py](compare_long.py) adds a post-evaluation check on the
  first level of each development file. It caches K and V projections,
  computes full softmax over the entire history at each iteration, and
  compares each hidden row against a separately generated indexed trace.
  No indexed row is fed back into this dense computation. The two
  [long runs](results/equivalence_long.json) agreed through EOS at 42,298
  and 181,938 steps. All 6,727,080 decoder scalars matched. These runs
  include prefixes previously checked, so the counts overlap.
- The formal 4,332 levels ran on the indexed implementation. Running
  full dense attention over all their histories would have a dramatically
  higher cost. The numerical checks on development levels are evidence
  for the specialization. Only the indexed run contributes to the formal scores.
- The model assumes a 10 × 10 wall-bordered grid with four boxes, four
  goals and one player. The history grows with search effort. There is
  no claim that every solvable board finishes within the chosen cap or
  that this construction generalizes to other board sizes.
