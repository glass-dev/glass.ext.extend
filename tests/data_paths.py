"""Where the data-dependent tests find their data.

The tests look in a data root, set with GLASS_EXTEND_DATA_ROOT. Unset, it is the
directory that holds the repository checkout. Inside it they expect the same
layout the pipeline commands use when run from the data root:

    data_gower/sim00230/       Gower Street simulation sim00230
    data_cosmogrid/run_0009/   CosmoGrid run 0009 (metadata specimen)
    data_agora/                Agora shells

Two inputs have no standard place and are set directly:

    GLASS_EXTEND_GS2_DIR    a Gower Street 2 run directory (run W/001)
    GLASS_EXTEND_REAL_RUN   a finished production run directory of sim00230

A test whose data is missing is skipped, so the suite runs on any machine.
"""

import os

TESTS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TESTS)
DATA_ROOT = os.environ.get("GLASS_EXTEND_DATA_ROOT") or os.path.dirname(os.path.dirname(TESTS))

SIM230 = os.path.join(DATA_ROOT, "data_gower", "sim00230")
COSMOGRID_RUN = os.path.join(DATA_ROOT, "data_cosmogrid", "run_0009")
AGORA_DIR = os.path.join(DATA_ROOT, "data_agora")
GS2_DIR = os.environ.get("GLASS_EXTEND_GS2_DIR", "")
REAL_RUN = os.environ.get("GLASS_EXTEND_REAL_RUN", "")


def subprocess_env():
    """Environment for running the package as a subprocess from any directory."""
    return dict(os.environ, PYTHONPATH=ROOT)
