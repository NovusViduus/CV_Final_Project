"""Restore files omitted from the code submission using Python's standard library."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
REVISION = "cbb6cdce7d06620d1688f778e0a1f3b2fe662576"
BASE = f"https://raw.githubusercontent.com/NovusViduus/CV_Final_Project/{REVISION}/"
DEMO = {
    "data/shared/nasa_transmission_binned.npz",
    "data/shared/nasa_transmission_meta.csv",
    "pipeline/planets.csv",
    "results/pipeline/crossmatch.csv",
}


def restore(full=False):
    for line in (ROOT / "inputs.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if not full and name not in DEMO:
            continue
        path = ROOT / name
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise SystemExit(f"{name} has changed. Use a fresh directory to keep your edits.")
            continue
        print(f"Downloading {name}")
        with urlopen(BASE + name, timeout=90) as response:
            data = response.read(64 * 1024 ** 2)
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch for {name}. No file was written.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(data)
    print("Ready. Run python -m pipeline.run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Include analysis, plots and test inputs")
    restore(parser.parse_args().all)
