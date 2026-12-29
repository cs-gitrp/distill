"""python -m invoices <folder> --out results.json"""

import argparse
import sys
from pathlib import Path

from invoices.job import run

parser = argparse.ArgumentParser(prog="invoices", description="Reads a folder of invoices with a language model.")
parser.add_argument("folder", type=Path)
parser.add_argument("--out", type=Path, default=Path("results.json"))
asked = parser.parse_args()
if not asked.folder.is_dir():
    parser.error(f"{asked.folder} is no folder")
sys.exit(0 if run(asked.folder, asked.out) else 1)
