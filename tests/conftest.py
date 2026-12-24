"""Lets the tests import the code in assistant/ and training/."""
import sys
from pathlib import Path

for folder in ("assistant", "training"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / folder))
