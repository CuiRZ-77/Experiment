"""Repository-root entry point (delegates to Experiment2/main.py).

The assignment requires a `main.py` at the project root. This repository holds
two experiments under Experiment1/ and Experiment2/, so this thin wrapper
forwards every argument to Experiment2/main.py, letting you call either:

    python main.py index_papers Experiment2/data/papers_raw
    python main.py search_paper "transformer architecture"

    # or equivalently from inside Experiment2/
    python Experiment2/main.py search_paper "transformer architecture"
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

_REAL = Path(__file__).resolve().parent / "Experiment2" / "main.py"

if __name__ == "__main__":
    # Make `import config/paper_manager/image_manager` resolve inside Experiment2/
    sys.path.insert(0, str(_REAL.parent))
    # run_path executes the real main.py with __name__ == "__main__" so its
    # argparse CLI runs unchanged.
    runpy.run_path(str(_REAL), run_name="__main__")
