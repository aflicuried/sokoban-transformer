"""Analytically construct a recurrent encoder-decoder. No levels or checkpoints."""
from pathlib import Path
import numpy as np
from layers import Stack, project, save, variables

# Board character lookup. Row-major grid position goes in independent channels.
CHARS = "# .$@*+"
DIRECTIONS = (-10, 10, -1, 1)
MEM = 30
LIMIT = 32_000_000
BIG = 2**26


def encoder(w):
    # Each row contains position, square, wall, target, box, player, live.
    w["position"] = np.zeros((100, 7))
    w["position"][:, 0] = np.arange(100)
    w["position"][:, 1] = np.arange(100)**2
    w["characters"] = np.array([[0, 0, c == "#", c in ".*+", c in "$*",
                                  c in "@+", c in ".*+"] for c in CHARS], dtype=float)
    net = Stack(7)
    p, sq, wall, goal, box, person, live = net.input
    # A single box could move from here to a live neighbor if its
    # support cell on the opposite side were free of walls.
    heads = [net.attend("self", 7, [2*(p+d), 1],
                        lambda m: [m[0], -m[1]], lambda m: [m[2], m[6]])
             for d in DIRECTIONS]
    options = net.relu(*(heads[i][1] - heads[i^1][0] - wall for i in range(4)))
    dead, = net.relu(1 - live - sum(options))
    return net.finish("enc", [p, sq, wall, goal, box, person, 1-dead], w)


def decoder(w):
    net = Stack(MEM)
    R = net.relu
    h = net.input
    # h layout (also the source of all causal keys and values).
    # 0..2 scanning, scan position, read pointer
    # 3..6 search direction, 7 reverse phase
    # 8..11 append counter and square, append bit, indexed-position bit
    # 12..19 player and square, sorted boxes, box sum of squares, boxes on target
    # 20..24 parent and transition label, 25..29 move readout and stop
    scan, j, cursor = h[:3]
    dirs, back = h[3:7], h[7]
    count, count2 = h[8:10]
    search = sum(dirs)
    emit = 1-scan-search-back
    delta = sum(d*a for d, a in zip(DIRECTIONS, dirs))

    # Attention 1: causal memory addressed by serial number. A row that
    # did not append gets an extra negative bias. h0 is address zero.
    rec = net.attend("past", MEM, [2*cursor, 1],
                     lambda m: [m[8], -m[9] - 1 + m[10]],
                     lambda m: [m[12], *m[14:20], *m[20:25], m[10]-m[11]])
    p, boxes, box2, targets = rec[0], rec[1:5], rec[5], rec[6]
    parent, action, reversed_row = rec[7], rec[8:12], rec[12]

    # Attention 2 and 3: read the terrain one and two steps ahead. During
    # the first 100 steps both heads scan the grid via the prefix address 0.
    u, u2, wall, goal, box, player = net.attend(
        "input", 7, [2*(p + j + delta), 1], lambda m: [m[0], -m[1]], lambda m: m[:6])
    v, v2, wall2, goal2, live2 = net.attend(
        "input", 7, [2*(p + j + 2*delta), 1], lambda m: [m[0], -m[1]],
        lambda m: [m[0], m[1], m[2], m[3], m[6]])

    # The only nonlinear scalar primitive in the feedforward blocks is ReLU.
    # For an integer x, ReLU(1-ReLU(x)-ReLU(-x)) indicates equality to 0.
    diff = [a-b for b in (u, v) for a in boxes]
    diffs = R(*(s*x for x in diff for s in (1, -1)), scan+box-1, scan+player-1,
              j-98, parent-1, count-cursor)
    is_box, is_player, init_end, parent_gap, queue_gap = diffs[16:]
    eq = R(*(search-diffs[2*i]-diffs[2*i+1] for i in range(8)),
           scan+box+goal-2, back-parent_gap, queue_gap-1)
    hit, occupied = eq[:4], sum(eq[4:8])
    scan_target, turn_around, gap_tail = eq[8:]
    push = sum(hit)

    # An integer gate for |x|<=M is ReLU(x-M(1-b))-ReLU(-x-M(1-b)).
    def gate(x, bit, bound):
        return x - bound*(1-bit)

    def switch(x, bit, bound):
        return (gate(x, bit, bound), gate(-x, bit, bound))

    # Insert a scanned box at the right of the four-slot shift register.
    shift = [*h[15:18], u]
    parts = R(*(t for flag in hit for t in switch(delta, flag, 10)),
              *switch(v2-u2, push, 10000), goal2+push-1, goal+push-1,
              gate(h[18], scan, 40000), gate(u2, is_box, 10000), gate(h[19], scan, 4),
              gate(h[12], scan-is_player, 100), gate(u, 1-scan+is_player, 100),
              gate(h[13], scan-is_player, 10000), gate(u2, 1-scan+is_player, 10000),
              *(gate(x, scan-is_box, 100) for x in h[14:18]),
              *(gate(x, is_box, 100) for x in shift),
              push + wall2 - 1, push + occupied - 1, push - live2)
    moved = [a + parts[2*i] - parts[2*i+1] for i, a in enumerate(boxes)]
    new_sq = box2 + parts[8] - parts[9] + parts[12] + parts[13]
    new_targets = targets + parts[10] - parts[11] + parts[14] + scan_target
    new_p = parts[15] + parts[16]
    new_p2 = parts[17] + parts[18]
    blocked = wall + sum(parts[27:30])

    # Five compare-exchanges canonicalize the identical boxes.
    def swap(vec, pairs):
        vec = vec.copy()
        differences = R(*(vec[a]-vec[b] for a, b in pairs))
        for (a, b), diff in zip(pairs, differences):
            vec[a], vec[b] = vec[a] - diff, vec[b] + diff
        return vec

    ordered = swap(swap(swap(moved, [(0, 1), (2, 3)]), [(0, 2), (1, 3)]), [(1, 2)])
    new_boxes = [a + parts[19+i] + parts[23+i] for i, a in enumerate(ordered)]

    # Attention 4: exact five-coordinate equality via a negative squared
    # distance. A constant null key wins all misses with a half-unit margin.
    seen, = net.attend("past", MEM,
        [2*new_p, *(2*a for a in new_boxes), 1, -new_p2-new_sq],
        lambda m: [m[12], *m[14:18], -m[13]-m[18]-1+m[11], 1],
        lambda m: [m[11]], null=[0, 0, 0, 0, 0, -0.5, 0, 0])

    accept, solved = R(search-blocked-seen, new_targets-3)
    win, root_solved = R(accept+solved-1, init_end+solved-1)
    append = init_end+accept+back
    # If a final direction leaves the queue empty, emit an invalid label.
    # The grader also rejects budget exhaustion. No external fallback.
    extra = R(gate(count, append, BIG), gate(count+1, win+turn_around, BIG),
              gate(parent, back-turn_around, BIG), gate(cursor+dirs[3], search-win, BIG),
              gate(cursor-1, emit, BIG), *(a-win for a in dirs),
              *(a+back-1 for a in action),
              *(a+emit+reversed_row-2 for a in action), emit-reversed_row,
              dirs[3] - (queue_gap-gap_tail) - accept)
    ptr = init_end + sum(extra[1:5])
    # Backtracking appends labels in reverse. Reading those rows in
    # decreasing address order supplies forward U,D,L,R actions.
    y = [scan-init_end, j+scan-100*init_end, ptr,
         extra[8]+init_end, *extra[5:8], back+win-turn_around,
         count+append, count2+2*extra[0]+append, append, init_end+accept,
         new_p, new_p2, *new_boxes, new_sq, new_targets, cursor,
         *(a+t for a, t in zip(dirs, extra[9:13])),
         *extra[13:17], extra[17]+root_solved+extra[18]*2]
    assert len(y) == MEM
    w["initial"] = np.zeros(MEM)
    w["initial"][[0, 10]] = 1
    # Argmax: blank, U, D, L, R, EOS, failure.
    z = variables(range(MEM))
    w["readout"] = project(range(MEM), [1, *(2*a for a in z[25:29]),
                                          2*z[29], 4*z[29]-3])
    return net.finish("dec", y, w)


def build():
    w = {}
    cfg = dict(alphabet=CHARS, labels=["", "U", "D", "L", "R", "EOS", "FAIL"],
               repeats=64, limit=LIMIT, encoder=encoder(w), decoder=decoder(w))
    return cfg, w


if __name__ == "__main__":
    cfg, weights = build()
    total, nz = save(Path(__file__).parent / "weights", cfg, weights)
    for name, m in weights.items():
        print(f"{name:15} {str(m.shape):15} {m.size:6} {np.count_nonzero(m):4}")
    print(f"{total} parameters, {nz} nonzero")
