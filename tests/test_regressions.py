"""Regression tests for silent-default and convention errors.

Each test guards against a specific failure mode. If one fails, read its
docstring before changing the code.

Failure modes covered:
  target defaults - theory targets must not default mnu (to 0.06) or ns when a
                    key is absent from cosmology_used.txt
  ns reset        - InitPower.set_params(As only) silently resets ns to 0.96
  NonLinear flip  - set_for_lmax(lens_potential_accuracy>0) silently switches
                    NonLinear on
  masses          - the nbodykit m_ncdm entry follows a different convention from
                    the HDF5 class_params mass that seeded the simulation
  seam            - a target computed only up to the cutoff gives a spurious
                    moving-average bump at the boundary
  drift           - fix markers must remain in the sources
"""

import os
import re
import sys

import camb
import pytest
from camb import model

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

SRC = os.path.join(os.path.dirname(__file__), '..', 'glass', 'ext', 'extend')

def src_of(name):
    return open(os.path.join(SRC, name)).read()


class TestNsReset:
    """set_params(As=...) without ns resets the tilt to 0.96, so any ladder
    built this way is generated at the wrong tilt."""

    def test_camb_footgun_still_exists(self):
        # Documents why calling set_params with As only is not allowed. If CAMB
        # changes this behaviour, this test shows the rule can be revisited.
        pars = camb.CAMBparams()
        pars.InitPower.set_params(As=2e-9, ns=0.9714)
        pars.InitPower.set_params(As=2.1e-9)
        assert pars.InitPower.ns == pytest.approx(0.96), \
            "CAMB no longer resets ns; the rule to always pass ns may be revisited"

    @pytest.mark.parametrize('fname', ['produce.py', 'validate.py'])
    def test_no_naked_set_params_in_sources(self, fname):
        naked = re.findall(r'InitPower\.set_params\(As=[^,)]+\)', src_of(fname))
        assert naked == [], f"InitPower.set_params without ns in {fname}: {naked} (ns would reset to 0.96)"


class TestNonLinearFlip:
    """set_for_lmax(lpa=1.0) switches NonLinear to NonLinear_lens; glass then
    returns halofit-boosted shell spectra. Without the guard, the ladder theory
    becomes nonlinear while the reference stays linear, which shows up as a
    spurious excess."""

    def test_camb_footgun_still_exists(self):
        pars = camb.CAMBparams()
        assert pars.NonLinear == model.NonLinear_none
        pars.set_for_lmax(500, lens_potential_accuracy=1.0)
        assert pars.NonLinear != model.NonLinear_none, \
            "CAMB no longer switches NonLinear on in set_for_lmax; this guard may be revisited"

    def test_produce_forces_linear_after_every_lpa_call(self):
        lines = src_of('produce.py').split('\n')
        for i, l in enumerate(lines):
            if 'lens_potential_accuracy=1.0' in l and 'set_for_lmax' in l:
                window = '\n'.join(lines[i:i + 12])
                assert 'NonLinear_none' in window, \
                    f"set_for_lmax(lpa=1.0) at produce.py:{i+1} without NonLinear_none within 12 lines (shell spectra would be nonlinear)"


class TestSilentTargetDefaults:
    """A theory target must not default mnu to 0.06 when its regex finds no
    match. A defaulted mass gives a mass-correlated spurious offset (about
    +1.6%) in the target."""

    def test_validate_has_no_defaulted_seeding_params_in_targets(self):
        s = src_of('validate.py')
        # the defaulted-parse pattern: _g(regex, 0.06)
        assert not re.search(r'_g\(r"\^mnu[^)]*,\s*0\.06\)', s), \
            "a target parse falls back to a default mnu of 0.06"
        assert not re.search(r'_g\(r"\^n_s[^)]*,\s*0\.9', s), \
            "a target parse falls back to a default ns"

    def test_guard_messages_present(self):
        s = src_of('validate.py')
        assert 'h/mnu/n_s/w0 missing' in s


class TestMassPlaceholder:
    """The m_ncdm entry of nbodykit_cosmology.txt follows a different convention
    and can differ from the simulation's neutrino mass; HDF5 class_params holds
    the value that seeded the run."""

    def test_loader_prefers_hdf5_over_nbodykit(self):
        sys.path.insert(0, os.path.dirname(__file__))
        from data_paths import SIM230 as sim
        if not os.path.isdir(sim):
            pytest.skip('sim00230 not present')
        from glass.ext.extend.loaders.gowerstreet import load_gowerstreet_cosmology
        c = load_gowerstreet_cosmology(sim)
        assert c['mnu'] == pytest.approx(0.073342, abs=1e-5), \
            "sim00230 must load the HDF5 value (0.0733), not the nbodykit entry (0.06)"

    def test_loader_source_has_hard_stop(self):
        s = open(os.path.join(SRC, 'loaders', 'gowerstreet.py')).read()
        assert 'no silent fallback' in s and 'refusing' in s


class TestSeamAndTags:
    """A target cut exactly at the science cutoff gives a spurious bump where the
    moving-average window crosses into a different theory convention. Also,
    validation runs sharing a tag would silently overwrite each other's outputs."""

    def test_conditional_target_extends_past_cutoff(self):
        assert 'max(2000, ELL_MAX_SCIENCE)' in src_of('validate.py'), \
            "conditional target no longer extends past the cutoff (moving-average edge artefact)"

    def test_validation_tags_are_distinct_and_single(self):
        from glass.ext.extend.cli import build_parser, build_plan
        args = build_parser().parse_args(['--sim', 'x'])
        tags = []
        for stage, cmd in build_plan(args):
            assert cmd.count('--tag') <= 1, f"{stage}: duplicate --tag (argparse keeps only the last one)"
            if '--tag' in cmd:
                tags.append(cmd[cmd.index('--tag') + 1])
        assert len(tags) == len(set(tags)), "validation tags collide, so outputs would overwrite each other"


class TestDriftGuards:
    """Each guard leaves a marker string in the source. These assertions fail if
    a guard is silently removed from the package."""

    @pytest.mark.parametrize('fname,markers', [
        ('produce.py', ['ns=pars.InitPower.ns', 'pars.NonLinear = camb.model.NonLinear_none']),
        ('validate.py', ['max(2000, ELL_MAX_SCIENCE)']),
        (os.path.join('loaders', 'gowerstreet.py'),
         ['no silent fallback', 'no silent LCDM fallback', 'refusing']),
    ])
    def test_fix_markers_present(self, fname, markers):
        s = src_of(fname)
        for m in markers:
            assert m in s, f"{fname} lost guard marker '{m}' (a guard may have been removed)"
