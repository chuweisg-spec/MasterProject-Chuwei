"""Compatibility wrapper for Phase 2 metrics.

New code should import from ``vsm_sim.metrics``. This file keeps existing
scripts that use ``from metrics import ...`` working.
"""

from vsm_sim.metrics import *  # noqa: F401,F403
