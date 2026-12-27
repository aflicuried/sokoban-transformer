"""Input only. Verify the original Git blob IDs and decode 10x10 grids."""
from pathlib import Path
from hashlib import sha1

ROOT = Path(__file__).resolve().parent
LOCK = {name: oid for oid, name in (s.split() for s in (ROOT/"levels.lock").read_text().splitlines())}
FILES = {
    "dev-u": ["unfiltered/train/000.txt"],
    "dev-m": ["medium/train/000.txt"],
    "test": ["unfiltered/test/000.txt"],
    "hard": [f"hard/{i:03}.txt" for i in range(4)],
}
SIZES = {"dev-u": 1000, "dev-m": 1000, "test": 1000, "hard": 3332}


def file_levels(name):
    blob = (ROOT/"levels"/name).read_bytes()
    head = f"blob {len(blob)}\x00".encode()
    if sha1(head + blob).hexdigest() != LOCK[name]:
        raise ValueError(f"Upstream file mismatch: {name}")
    rows = blob.decode("ascii").splitlines()
    i = 0
    index = 0
    while i < len(rows):
        if not rows[i].strip():
            i += 1
            continue
        if not rows[i].startswith(";"):
            raise ValueError((name, index, "missing separator"))
        board = rows[i+1:i+11]
        if len(board) != 10 or any(len(r) != 10 for r in board):
            raise ValueError((name, index, "unexpected grid dimensions"))
        yield f"{name}:{index}", "".join(board)
        i += 11
        index += 1


def load_split(split):
    pairs = [pair for name in FILES[split] for pair in file_levels(name)]
    if len(pairs) != SIZES[split]:
        raise ValueError((split, "unexpected count", len(pairs)))
    return pairs
