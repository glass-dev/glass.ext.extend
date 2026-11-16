"""Tests for --z-max-base (produce.py), which sets the base/ladder boundary.

The flag supports a boundary sweep (z=3/4/5), e.g. for Agora, whose N-body
shells extend to z~8.6. z=2.0 is the boundary used in the paper and must stay
the default for every suite.

glass/ext/extend/produce.py cannot be imported directly in a test: like
validate.py, it calls argparse.parse_args() at module level (before any
`if __name__` guard), so `import glass.ext.extend.produce` from a test would fail
while parsing pytest's own argv. As in test_regressions.py, these tests
search the source text for the expected pattern instead of importing the
module. test_validate_agora.py's module docstring has the same note for
validate.py.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

SRC = os.path.join(os.path.dirname(__file__), "..", "glass", "ext", "extend")


def src_of(name):
    return open(os.path.join(SRC, name)).read()


# ---------------------------------------------------------------- static (produce.py)

def test_z_max_base_flag_exists_with_default_2_0():
    s = src_of("produce.py")
    idx = s.index("'--z-max-base'")
    snippet = s[idx:idx + 200]
    assert "type=float" in snippet
    assert "default=2.0" in snippet


def test_z_max_base_constant_reads_from_args_not_hardcoded():
    """Same opt-in pattern as --ladder-pixwin etc.: the constant must be
    assigned from args, not left as a hardcoded 2.0 with the flag unused.
    This also makes the flag value reach every downstream use of Z_MAX_BASE,
    since they all reference the variable rather than a literal."""
    s = src_of("produce.py")
    assert "Z_MAX_BASE = args.z_max_base" in s
    assert "Z_MAX_BASE = 2.0" not in s, (
        "Z_MAX_BASE is hardcoded instead of reading --z-max-base, so the flag "
        "would be silently ignored")


def test_z_max_base_flows_to_all_three_suite_loaders_and_ladder():
    """Every use of the boundary (the three suite loader calls and the ladder
    zgrid construction) must reference the Z_MAX_BASE
    variable (assigned from args, see above), not a separate hardcoded 2.0."""
    s = src_of("produce.py")
    load_block_start = s.index("# 3. LOAD SIMULATION DATA")
    load_block_end = s.index("# 4. AMPLITUDE")
    load_block = s[load_block_start:load_block_end]
    assert load_block.count("Z_MAX_BASE") >= 3, (
        "expected all three suite loader calls (cosmogrid/agora/gowerstreet) "
        "to pass Z_MAX_BASE")
    assert "scale_factor_grid(Z_MAX_BASE, Z_MAX_LADDER" in s


def test_z_max_base_recorded_in_cosmology_used_provenance():
    """Recorded like ladder_theory/ladder_pixwin/etc.: the chosen boundary must
    be traceable from cosmology_used.txt, the same file validate.py and
    corrections.py read the other conventions from."""
    s = src_of("produce.py")
    idx = s.index('f.write(f"z_max_base:')
    # must sit in the same provenance block as the other ladder flags
    window = s[idx:idx + 300]
    assert "ladder_theory" in window or "ladder_theory" in s[max(0, idx - 200):idx]


def test_z_max_base_help_documents_default_is_bit_identical():
    """Package convention: every opt-in flag's help text states that the default is bit-identical to the behaviour
    without the flag."""
    s = src_of("produce.py")
    idx = s.index("'--z-max-base'")
    snippet = s[idx:idx + 1000]
    assert "bit-identical" in snippet


def test_zgrid_ladder_has_thinner_shells_comment():
    """produce.py must keep the comment explaining that NUM_NEW_SHELLS stays
    fixed, so a higher boundary makes ladder shells thinner (expected
    behaviour, not an error)."""
    s = src_of("produce.py")
    idx = s.index("zgrid_ladder = scale_factor_grid(")
    window = s[max(0, idx - 700):idx]
    assert "thinner" in window


# ---------------------------------------------------------------- real (scale_factor_grid)

@pytest.mark.parametrize("z_max_base", [2.0, 3.0, 4.0, 5.0])
def test_scale_factor_grid_sane_at_every_boundary_sweep_value(z_max_base):
    """scale_factor_grid must produce a valid, monotonic ladder z-grid for
    any boundary, covering the z=3/4/5 sweep values and the z=2.0
    default."""
    from glass.ext.extend.sampler import scale_factor_grid

    num_shells = 30
    zgrid = scale_factor_grid(z_max_base, 1100.0, num=num_shells)
    assert len(zgrid) == num_shells + 1
    assert zgrid[0] == pytest.approx(z_max_base)
    assert zgrid[-1] == pytest.approx(1100.0)
    assert np.all(np.diff(zgrid) > 0), "ladder z-grid must be strictly increasing"


def test_scale_factor_grid_ladder_shells_get_thinner_at_higher_boundary():
    """Checks the "thinner shells" comment directly: NUM_NEW_SHELLS is fixed,
    so the first ladder shell's comoving-distance width (the physically
    relevant shell thickness, in the same units as load_shells and the base
    shells) must shrink as z_max_base rises, even though its redshift width
    grows. Uniform-in-scale-factor spacing bunches shells together in z at
    low z and spreads them out at high z; comoving distance is the measure
    that behaves as the produce.py comment describes."""
    import camb
    from glass.ext.extend.loaders import agora
    from glass.ext.extend.theory import setup_camb_from_cosmology
    from glass.ext.extend.sampler import scale_factor_grid

    cosmo = agora.load_agora_cosmology()
    pars = setup_camb_from_cosmology(cosmo, 100)
    results = camb.get_results(pars)
    h = cosmo["h"]

    chi_widths_first_shell = []
    for z_max_base in (2.0, 3.0, 4.0, 5.0):
        zgrid = scale_factor_grid(z_max_base, 1100.0, num=30)
        chi0 = results.comoving_radial_distance(zgrid[0]) * h
        chi1 = results.comoving_radial_distance(zgrid[1]) * h
        chi_widths_first_shell.append(chi1 - chi0)
    assert all(w > 0 for w in chi_widths_first_shell)
    assert chi_widths_first_shell == sorted(chi_widths_first_shell, reverse=True), (
        "expected the first ladder shell's comoving-distance width to shrink "
        f"as z_max_base rises: {chi_widths_first_shell}")
