#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Compatibility wrapper for the Phase 2 simulation API.

New code should import from ``vsm_sim.api``. This file keeps existing scripts
that use ``from sim_api import ...`` working.
"""

from vsm_sim.api import *  # noqa: F401,F403


if __name__ == "__main__":
    from vsm_sim.api import main

    main()
