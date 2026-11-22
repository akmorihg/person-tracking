"""Single import point for OC-SORT's reference implementation (third_party/OC_SORT).

The upstream code is a copy-paste module with package-relative imports, so it is
imported as `trackers.ocsort_tracker.ocsort` after putting the pinned clone on
sys.path. Nothing here is modified: the baseline must stay bit-identical to what
its authors published.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from ..paths import repo_root, third_party  # noqa: E402

REPO_ROOT = repo_root()
OCSORT_ROOT = third_party("OC_SORT")


@lru_cache(maxsize=1)
def load():
    if not (OCSORT_ROOT / "trackers" / "ocsort_tracker" / "ocsort.py").exists():
        raise FileNotFoundError(
            f"OC-SORT not found at {OCSORT_ROOT}; run ./scripts/fetch_third_party.sh"
        )
    if str(OCSORT_ROOT) not in sys.path:
        sys.path.insert(0, str(OCSORT_ROOT))
    from pt.compat import apply_legacy_numpy_aliases

    apply_legacy_numpy_aliases()
    from trackers.ocsort_tracker import association as assoc
    from trackers.ocsort_tracker import ocsort as ref

    return ref, assoc
