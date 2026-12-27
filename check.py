"""Independent post-hoc verifier. No planning or completion of moves."""
DELTAS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


def replay(chars, moves):
    if len(chars) != 100 or set(chars) - set("# .$@*+"):
        raise ValueError("Invalid board")
    def find(symbols):
        return {divmod(i, 10) for i, c in enumerate(chars) if c in symbols}
    player, = find("@+")
    targets, boxes, walls = find(".*+"), find("$*"), find("#")
    if len(boxes) != 4 or len(targets) != 4:
        raise ValueError("Four boxes and targets required")

    def walkable(cell):
        return cell not in walls and min(cell) >= 0 and max(cell) < 10

    pushes = 0
    for ch in moves:
        if ch not in DELTAS:
            return False, pushes, "invalid symbol"
        dy, dx = DELTAS[ch]
        y, x = player
        to = y+dy, x+dx
        if not walkable(to):
            return False, pushes, "walk into wall"
        if to in boxes:
            dest = y+2*dy, x+2*dx
            if not walkable(dest) or dest in boxes:
                return False, pushes, "illegal push"
            boxes.remove(to)
            boxes.add(dest)
            pushes += 1
        player = to
    ok = boxes == targets
    return ok, pushes, "solved" if ok else "incomplete"
