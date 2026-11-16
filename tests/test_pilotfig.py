"""Tests for glass-extend-pilotfig: parsing and naming only, no heavy compute."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from glass.ext.extend import pilotfig


def test_parser_defaults():
    args = pilotfig.build_parser().parse_args(["runs/a", "runs/b"])
    # corrected is the default target (the raw-theory target gives a worse tail)
    assert args.target == "corrected" and args.figures == "ma,ma_sims"
    assert args.ell_min == 20 and args.ell_max == 1500 and args.window == 200


def test_unknown_figure_exits(tmp_path):
    with pytest.raises(SystemExit):
        pilotfig.main([str(tmp_path), "--figures", "vibes"])


def test_sim_name_of():
    assert pilotfig.sim_name_of(Path("production_runs/gowerstreet_grid_2048_dchi400_sh100_sim00230_mytag")) == "sim00230"
    assert pilotfig.sim_name_of(Path("production_runs/cosmogrid_grid_1024_dchi400_sh100_cg0009")) == "cg0009"


def test_bias_stats_sem():
    """Box quotes mean +- standard error of the mean over sims, not the scatter."""
    import numpy as np
    # 4 sims, flat ratios: per-sim biases +1%, -1%, +3%, -3% -> mean 0, std 2.582%
    all_ma = np.array([[1.01] * 5, [0.99] * 5, [1.03] * 5, [0.97] * 5])
    mean_bias, sem, scatter = pilotfig.bias_stats(all_ma)
    assert abs(mean_bias) < 1e-12
    assert abs(sem - np.std([1, -1, 3, -3], ddof=1) / 2) < 1e-9
    assert abs(scatter - np.std([1, -1, 3, -3], ddof=1)) < 1e-9
    # one sim: no error bar
    _, sem1, _ = pilotfig.bias_stats(all_ma[:1])
    assert np.isnan(sem1)
