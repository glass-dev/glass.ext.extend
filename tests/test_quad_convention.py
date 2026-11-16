"""Source-level guards for the ladder-convention flags.

As in test_regressions.py: the flags that select a ladder convention must exist,
must be recorded in the run's provenance, and the validator must read them back.
A flag that silently stops acting would invalidate every run made with it.
"""

import os

SRC = os.path.join(os.path.dirname(__file__), "..", "glass", "ext", "extend")


def _read(name):
    return open(os.path.join(SRC, name)).read()


def test_producer_has_ladder_convention_flags():
    src = _read("produce.py")
    assert "--ladder-theory" in src and "--ladder-pixwin" in src
    # nonlinear is the default (paper recipe)
    assert "default='nonlinear'" in src


def test_producer_pixwin_uses_glass_convention():
    """The imprint must go through glass's own discretized_cls (cls x W^2 before
    the lognormal solve), not a separate implementation that could drift."""
    src = _read("produce.py")
    assert src.count("glass.fields.discretized_cls") >= 2   # main table + K=0 branch


def test_producer_records_conventions_in_provenance():
    src = _read("produce.py")
    assert "ladder_theory: {LADDER_THEORY}" in src
    assert "ladder_pixwin: {LADDER_PIXWIN}" in src


def test_producer_linear_arm_forces_linear():
    """With --ladder-theory linear, NonLinear must be forced back to linear after
    set_for_lmax (which otherwise switches it on)."""
    src = _read("produce.py")
    assert "if LADDER_THEORY == 'linear':" in src
    assert "pars.NonLinear = camb.model.NonLinear_none" in src


def test_validator_reads_ladder_conventions():
    src = _read("validate.py")
    assert "ladder_pixwin" in src and "ladder leg x W_l^2" in src
    assert "ladder_theory" in src   # NL-arm warning path


def test_conditional_theory_flavour_exists():
    """The conditional-physical benchmark: measured base + continuous mead2020
    theory ladder, provenance-aware pixwin, versioned cache, its own target
    class, never combined with the other classes."""
    src = _read("validate.py")
    assert "--conditional-theory" in src
    assert "compute_conditional_benchmark" in src
    assert "CT_CACHE_VERSION" in src
    assert "CONDITIONAL-PHYSICAL (measured base + theory extension)" in src
    assert "never combine with --corrected-theory" in src


def test_validator_defaults_to_corrected_unless_conditional():
    src = _read("validate.py")
    assert "args.corrected_theory = not args.conditional_theory" in src


def test_producer_refuses_to_guess_a_simulation():
    src = _read("produce.py")
    assert "no simulation given" in src
    assert "sim00790" not in src

