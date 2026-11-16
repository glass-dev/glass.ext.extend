"""Regression tests for the sampler's pure-math pieces.

Modules factored out of produce/validate are tested against known reference
numbers (sim00230 values are the reference case). These tests cover the pure
functions that need no simulation data.
"""

import numpy as np
import pytest

from glass.ext.extend.sampler import get_gl_index, scale_factor_grid


class TestGetGlIndex:
    """GLASS triangular ordering: (0,0), (1,1), (1,0), (2,2), (2,1), (2,0), ..."""

    def test_glass_ordering_first_entries(self):
        assert get_gl_index(0, 0, 10) == 0
        assert get_gl_index(1, 1, 10) == 1
        assert get_gl_index(1, 0, 10) == 2
        assert get_gl_index(2, 2, 10) == 3
        assert get_gl_index(2, 1, 10) == 4
        assert get_gl_index(2, 0, 10) == 5

    def test_symmetric_in_ij(self):
        for i in range(6):
            for j in range(6):
                assert get_gl_index(i, j, 10) == get_gl_index(j, i, 10)

    def test_total_count_matches_triangle(self):
        # indices for an n-shell set must exactly fill n(n+1)/2 slots
        n = 12
        seen = {get_gl_index(i, j, n) for i in range(n) for j in range(i + 1)}
        assert seen == set(range(n * (n + 1) // 2))

    def test_n_shells_argument_is_inert(self):
        # kept for API compatibility only; must not affect the result
        assert get_gl_index(5, 3, 10) == get_gl_index(5, 3, 999) == get_gl_index(5, 3, None)


class TestScaleFactorGrid:
    def test_edge_count(self):
        # num shells -> num+1 edges
        edges = np.asarray(scale_factor_grid(2.0, 1100.0, num=100))
        assert len(edges) == 101

    def test_range_and_monotonic(self):
        edges = np.asarray(scale_factor_grid(2.0, 1100.0, num=100))
        assert edges[0] == pytest.approx(2.0, rel=1e-10)
        assert edges[-1] == pytest.approx(1100.0, rel=1e-10)
        assert np.all(np.diff(edges) > 0)

    def test_uniform_in_scale_factor(self):
        edges = np.asarray(scale_factor_grid(2.0, 1100.0, num=100))
        a = 1.0 / (1.0 + edges)
        da = np.diff(a)
        assert np.allclose(da, da[0], rtol=1e-8)

    def test_production_grid_regression(self):
        # the ladder grid used by the production runs: shell 40 must be the
        # z=4.03 shell (window zeff 4.033)
        edges = np.asarray(scale_factor_grid(2.0, 1100.0, num=100))
        z_mid_40 = 0.5 * (edges[40] + edges[41])
        assert z_mid_40 == pytest.approx(4.03, abs=0.05)
