"""The tests import from ``support`` and from each other's folder by name, as ``unittest discover -s
tests`` lets them. This does the same for ``python -m unittest tests.test_x``."""
import sys
from pathlib import Path

if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))
