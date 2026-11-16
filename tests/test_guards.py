"""Guard tests: missing seeding-critical metadata must raise an error, not fall
back to a default.

Two layers:
  - loader guards: direct import, doctored copies of the real sim00230 HDF5
  - validator guards: subprocess runs of glass.ext.extend.validate against a tiny fixture
    run-dir (nside-16 kappa map + cosmology_used.txt with selected lines removed),
    asserting a non-zero exit and the specific refusal message. These show the
    guards fire in the real execution path, not only in unit isolation.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

import h5py
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from glass.ext.extend.loaders.gowerstreet import load_gowerstreet_cosmology

sys.path.insert(0, os.path.dirname(__file__))
from data_paths import DATA_ROOT, REAL_RUN, SIM230, subprocess_env

pytestmark = pytest.mark.skipif(not os.path.isdir(SIM230),
                                reason='sim00230 data not present')


def _doctored_sim(tmp, drop_attrs):
    """Copy sim230's metadata files, deleting the given class_params attrs."""
    for f in ('control.par', 'nbodykit_cosmology.txt'):
        shutil.copy(os.path.join(SIM230, f), tmp)
    dst = os.path.join(tmp, 'class_processed_batch3_042.hdf5')
    shutil.copy(os.path.join(SIM230, 'class_processed_batch3_042.hdf5'), dst)
    with h5py.File(dst, 'r+') as h:
        for a in drop_attrs:
            for grp in h.keys():                      # w0 etc. live in several groups
                if a in h[grp].attrs:
                    del h[grp].attrs[a]
    return tmp


class TestLoaderGuards:
    def test_missing_mnu_errors_not_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            _doctored_sim(td, ['m_ncdm'])
            with pytest.raises(RuntimeError, match='mnu missing'):
                load_gowerstreet_cosmology(td)

    def test_missing_w0_errors_not_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            _doctored_sim(td, ['w0', 'w_0', 'w0_fld', 'wa_fld', 'w_a', 'w'])
            with pytest.raises(RuntimeError, match='w0 missing'):
                load_gowerstreet_cosmology(td)

    def test_intact_files_still_load(self):
        # guards must not fire on healthy metadata
        c = load_gowerstreet_cosmology(SIM230)
        assert c['mnu'] > 0 and c['w0'] != 0


def _make_fixture_run(tmp, strip_patterns, dirname):
    """Tiny validator fixture: nside-16 map + real cosmology_used minus stripped lines."""
    import healpy as hp
    run = os.path.join(tmp, dirname)
    os.makedirs(run)
    hp.write_map(os.path.join(run, 'kappa_map_0000.fits'),
                 np.random.default_rng(1).normal(0, 1e-3, hp.nside2npix(16)).astype(np.float32))
    src = open(os.path.join(REAL_RUN, 'cosmology_used.txt')).read()
    kept = [l for l in src.split('\n')
            if not any(re.match(p, l) for p in strip_patterns)]
    open(os.path.join(run, 'cosmology_used.txt'), 'w').write('\n'.join(kept))
    return run


def _run_validate(run_dir, *extra):
    cmd = [sys.executable, '-m', 'glass.ext.extend.validate', '--input', run_dir,
           '--theory-mode', 'linear', '--ell-cutoff', '20', *extra]
    env = subprocess_env()
    return subprocess.run(cmd, cwd=DATA_ROOT, env=env,
                          capture_output=True, text=True, timeout=600)


@pytest.mark.skipif(not os.path.isdir(REAL_RUN), reason='set GLASS_EXTEND_REAL_RUN to a finished run directory')
class TestValidatorGuards:
    def test_conditional_missing_mnu_refuses(self, tmp_path):
        run = _make_fixture_run(str(tmp_path), [r'^mnu:'], 'grid_16_test_sim00230_guard')
        r = _run_validate(run, '--conditional-theory')
        blob = r.stdout + r.stderr
        assert r.returncode != 0
        assert 'h/mnu/n_s/w0 missing' in blob

    def test_conditional_missing_w0_refuses(self, tmp_path):
        run = _make_fixture_run(str(tmp_path), [r'^w0:'], 'grid_16_test_sim00230_guard')
        r = _run_validate(run, '--conditional-theory')
        blob = r.stdout + r.stderr
        assert r.returncode != 0
        assert 'h/mnu/n_s/w0 missing' in blob

    def test_unidentifiable_run_dir_refuses_default_sim(self, tmp_path):
        # class_hmcode theory needs a sim id from the dir name; a dir without one
        # must be refused, not silently mapped to a hardcoded default sim.
        run = _make_fixture_run(str(tmp_path), [], 'grid_16_test_nameless_guard')
        cmd = [sys.executable, '-m', 'glass.ext.extend.validate', '--input', run,
               '--theory-mode', 'class_hmcode', '--ell-cutoff', '20']
        env = subprocess_env()
        r = subprocess.run(cmd, cwd=DATA_ROOT, env=env,
                           capture_output=True, text=True, timeout=600)
        blob = r.stdout + r.stderr
        assert r.returncode != 0
        assert ('could not infer sim id' in blob
                or 'Could not detect simulation ID' in blob)


class TestProducerGuards:
    def test_two_total_matter_corrections_refused(self):
        # b(k,z) and the sqrt(R_i R_j) rescaling correct the same mismatch;
        # both on would double count it
        cmd = [sys.executable, '-m', 'glass.ext.extend.produce', '--sim-dir', '/nonexistent',
               '--matter-cls-total', '--matter-cls-biaskz']
        env = subprocess_env()
        r = subprocess.run(cmd, cwd=DATA_ROOT, env=env,
                           capture_output=True, text=True, timeout=600)
        assert r.returncode != 0
        assert 'mutually exclusive' in r.stdout + r.stderr
