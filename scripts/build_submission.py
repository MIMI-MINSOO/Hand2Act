"""Build the complete simulation + PiPER source submission (never opens hardware)."""
import argparse
from pathlib import Path

from build_sim_submission import ROOT, build


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist")
    build(parser.parse_args().out_dir.resolve(), full=True)
