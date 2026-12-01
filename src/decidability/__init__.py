"""P8 Recovery Catalog Decidability Analysis (Z3/SMT prototype aligned to Draft v1.2).

Canonical package path: ``src/decidability/{model.py, encoding.py, witness.py, cli.py}``
(distribution name ``recovery-decidability``, CLI entry ``p8``).
"""

from __future__ import annotations

import os

# Fallback for local Homebrew libz3 when using local bindings without bundled dylib
if "Z3_LIBRARY_PATH" not in os.environ and os.path.isfile("/opt/homebrew/lib/libz3.dylib"):
    os.environ["Z3_LIBRARY_PATH"] = "/opt/homebrew/lib"

__version__ = "0.1.0"
