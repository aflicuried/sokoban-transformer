# Boxoban from handwritten weights

Clock start: 2026-12-27 20:58:11 UTC. This local plan precedes any model
construction or held-out evaluation. It is not external registration.

## Task

Given a 10 by 10 character grid with four boxes and four targets, return a
sequence of individual moves (U, D, L, R) followed by EOS. Each direction
moves one cell and pushes a box if necessary. No pulling or simultaneous
pushes. Every move must be legal. The independent replay starts from the
original map and checks that every box is on a target at the end. A bad
move, nontermination, missing EOS, invalid token, resource cutoff or
unsolved final board scores zero. No optimality requirement. Score is
solved levels divided by the entire split. Report absolute counts.

## Data and order

Use [DeepMind's Boxoban levels](https://github.com/google-deepmind/boxoban-levels)
at commit 78011d8c86ad423bfb2e1005012393b4c3c24409. See the [revision erratum](RUNLOG.md#revision-erratum).
Check Git object IDs before each evaluation. Do not publish the input levels here.

1. Develop only on handmade boards and the 000.txt files of unfiltered/train
   and medium/train. No training, weight fitting or search over parameters.
   I have previously studied other looped transformers. In this project
   I will not read, import or copy any prior model or solver.
2. Freeze parameters and inference code in Git before the first test.
3. Evaluate unfiltered/test/000.txt in file order, all 1,000 levels.
4. Then evaluate hard/000.txt through hard/003.txt, all 3,332 levels.
   Use the same network, inference implementation and rules. Preserve any
   failures in the primary scores. No selecting between solutions, test
   tuning, skipping or reference-assisted retries.
5. Archive all predicted strings and run a second independent replay.
   Report construction time separately from inference and verification.

One inference per level. Use a generous fixed upper bound of 32,000,000
recurrent passes including initialization and output, a resource limit,
not a promised sufficient number. If the implementation has a smaller
bound, document it before freezing. Time starts at request receipt.

## Separation

Implement a small recurrent Transformer with softmax attention, affine
projections, ReLUs, weight sharing and latent memory. Count all dense
entries, including zeros, positional tables and embeddings. Include the
separate nonzero count. Report data-dependent cache use separately.
An iteration may append a latent token. Token readout has a blank symbol
for internal iterations. Only blanks and EOS may be removed by the host.

Host code may tokenize characters, execute neural operations, cache and
index attention, repeat the network to EOS or a fixed budget, and decode
argmax labels. It may not compute any game features, run a search, identify
deadlocks, choose successors, deduplicate puzzle states, trace a path or
complete moves outside the learned-architecture operations. The reference
inference must be a literal dense softmax implementation. Any accelerated
runtime must operate on the same weights and match it, with numerical
conditions and equivalence checks documented. Confidence in a compiled
implementation requires more than matching final solved counts.
