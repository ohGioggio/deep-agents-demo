"""Run test files under the real-data guard (real_data_guard.py).

    python tests/guarded.py test_config.py      # one file (a glob pattern also works)

Exit code: 0 when the tests pass and nothing touched the real data; 1 for failing tests;
3 when a test opened the real ``data/`` folder or ``demo_checkpoints.sqlite``.
"""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]  # as `python -m unittest discover -s tests` from the root

import real_data_guard  # noqa: E402

real_data_guard.install()
suite = unittest.defaultTestLoader.discover(str(HERE), pattern=sys.argv[1] if len(sys.argv) > 1 else "test_*.py")
result = unittest.TextTestRunner(verbosity=1).run(suite)
if real_data_guard.HITS:
    print("REAL DATA OPENED:", *real_data_guard.HITS, sep="\n  ", file=sys.stderr)
    sys.exit(3)
sys.exit(0 if result.wasSuccessful() else 1)
