"""Check that every dependency can actually be loaded in this environment.

    python scripts/check_environment.py

Imports each library the pipeline needs and exercises the compiled parts PhenoFirst relies on with
trivial in-memory calls. Touches no dataset and writes nothing. Its main purpose is to catch Windows
Application Control blocking a freshly released binary wheel before a long pipeline step does.
"""

from __future__ import annotations

import importlib
import sys

CHECKS = [
    ("numpy", "import numpy as np; np.unique(np.zeros((2, 2)), axis=0, return_inverse=True)"),
    ("scipy.sparse", "import scipy.sparse as sp, numpy as np; sp.csc_matrix(np.eye(2)).tocsr().max(axis=1)"),
    ("scipy.special", "from scipy.special import logsumexp; logsumexp([0.0, 0.0])"),
    ("pandas", "import pandas as pd; pd.DataFrame({'a': [1]}).groupby('a').size()"),
    ("pyarrow.parquet", "import pyarrow as pa, pyarrow.parquet as pq; pa.table({'a': [1]})"),
    ("yaml", "import yaml; yaml.safe_load('a: 1')"),
    ("requests", "import requests"),
    ("tqdm", "import tqdm"),
]


def main() -> None:
    print(f"Python {sys.version.split()[0]} at {sys.executable}")
    failed = []
    for module, statement in CHECKS:
        try:
            exec(statement, {})  # noqa: S102 - fixed statements defined above
            version = getattr(importlib.import_module(module.split(".")[0]), "__version__", "")
            print(f"  ok       {module:18s} {version}")
        except Exception as exc:  # noqa: BLE001 - report whatever stops the import
            failed.append(module)
            print(f"  FAILED   {module:18s} {type(exc).__name__}: {str(exc)[:150]}")
    if failed:
        print(
            "\nSome libraries cannot be loaded. If the message mentions an 'Application Control policy', Windows is\n"
            "blocking a newly released binary. Install the previous release of that package, for example:\n"
            "    python -m pip install \"pandas<3\" \"pyarrow<26\"\n"
            "and run this check again."
        )
        raise SystemExit(1)
    print("\nEnvironment is usable.")


if __name__ == "__main__":
    main()
