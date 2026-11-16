"""Tests for the paths dispatcher (per-suite routing)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from glass.ext.extend.paths import resolve_sim


class TestDispatcher:
    def test_unknown_suite_raises(self):
        with pytest.raises(ValueError, match='unknown suite'):
            resolve_sim(sim_dir='/x/y', suite='atacama')

    def test_gowerstreet_route(self):
        d, name = resolve_sim(sim_dir='/some/where/sim00777', suite='gowerstreet')
        assert (d, name) == ('/some/where/sim00777', 'sim00777')

    def test_cosmogrid_route_dispatches(self):
        # a bad dir must fail with the CosmoGrid loader's own error, showing
        # dispatch reached the right suite
        with pytest.raises(FileNotFoundError, match="CosmoGrid"):
            resolve_sim(sim_dir='/x', suite='cosmogrid')

    def test_cosmogrid_rejects_serial_resolution(self):
        # no serial/CSV mapping exists for cosmogrid, so this must raise rather
        # than fall back to the Gower Street mapping file
        with pytest.raises(ValueError, match="sim_dir only"):
            resolve_sim(serial=230, suite='cosmogrid')
