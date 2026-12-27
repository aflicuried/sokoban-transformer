"""Fetch only the seven pinned upstream files. Standard library only."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen

from data import LOCK, ROOT

COMMIT = "78011d8c86ad423bfb2e1005012393b4c3c24409"
BASE = f"https://raw.githubusercontent.com/google-deepmind/boxoban-levels/{COMMIT}/"


def check(name, raw):
    oid = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    if oid != LOCK[name]:
        raise ValueError(f"Git blob ID mismatch for {name} ({oid})")


def fetch(name):
    dest = ROOT / "levels" / name
    if dest.exists():
        check(name, dest.read_bytes())
        return f"verified {name}"
    with urlopen(BASE + name, timeout=60) as response:
        raw = response.read()
    check(name, raw)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "data"
        staged.write_bytes(raw)
        # Never replace an existing local file.
        dest.hardlink_to(staged)
    return f"downloaded and verified {name}"


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(fetch, LOCK):
            print(result)
