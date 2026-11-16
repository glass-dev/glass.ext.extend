"""glass.ext.extend.paths: thin per-suite dispatcher for base-simulation resolution.

Suite-specific location knowledge (local trees, mapping CSVs, NERSC layouts) lives in
each loader module (loaders/gowerstreet.py, loaders/cosmogrid.py, ...), one module
per suite. This module only routes.
"""

import logging

logger = logging.getLogger("glass.ext.extend.paths")

_SUITES = {}

def _get_suite(suite):
    if suite not in _SUITES:
        if suite == 'gowerstreet':
            from glass.ext.extend.loaders import gowerstreet as m
        elif suite == 'gowerstreet2':
            from glass.ext.extend.loaders import gowerstreet2 as m
        elif suite == 'cosmogrid':
            from glass.ext.extend.loaders import cosmogrid as m
        elif suite == 'agora':
            from glass.ext.extend.loaders import agora as m
        else:
            raise ValueError(f"unknown suite '{suite}'")
        _SUITES[suite] = m
    return _SUITES[suite]

def resolve_sim(sim_name=None, serial=None, sim_dir=None, suite='gowerstreet'):
    """Location-agnostic resolution, dispatched to the suite's own loader."""
    return _get_suite(suite).resolve(sim_name=sim_name, serial=serial, sim_dir=sim_dir)
