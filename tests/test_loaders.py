"""Loader regression tests against the real sim00230 metadata (the reference case).

Finds data_gower/sim00230 in the test data root (see data_paths.py) and skips
when it is absent."""

import os
import sys
import shutil
import tempfile

import h5py
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from glass.ext.extend.loaders.gowerstreet import load_gowerstreet_cosmology
from glass.ext.extend.paths import resolve_sim

sys.path.insert(0, os.path.dirname(__file__))
from data_paths import DATA_ROOT, SIM230

pytestmark = pytest.mark.skipif(not os.path.isdir(SIM230),
                                reason='sim00230 data not present')


class TestSim230Cosmology:
    def test_seeding_params_exact(self):
        c = load_gowerstreet_cosmology(SIM230)
        assert c['mnu'] == pytest.approx(0.073342, abs=1e-5)      # value from the HDF5, not 0.06
        assert c['w0'] == pytest.approx(-0.649687572234, rel=1e-9)
        assert c['n_s'] == pytest.approx(0.971419, abs=1e-6)
        assert c['h'] == pytest.approx(0.697249, abs=1e-6)
        assert c['A_s'] == pytest.approx(7.578509e-09, rel=1e-6)
        assert c['box_size'] == 1250.0
        assert c['n_grid'] == 1080

    def test_mnu_guard_raises_without_class_params(self):
        with tempfile.TemporaryDirectory() as td:
            for f in ('control.par', 'nbodykit_cosmology.txt'):
                shutil.copy(os.path.join(SIM230, f), td)
            dst = os.path.join(td, 'class_processed_batch3_042.hdf5')
            shutil.copy(os.path.join(SIM230, 'class_processed_batch3_042.hdf5'), dst)
            with h5py.File(dst, 'r+') as f:
                del f['class_params'].attrs['m_ncdm']
            with pytest.raises(RuntimeError, match='mnu missing'):
                load_gowerstreet_cosmology(td)


class TestResolveSim:
    def test_local_resolution(self, monkeypatch):
        monkeypatch.chdir(DATA_ROOT)
        d, name = resolve_sim(sim_name='sim00230')
        assert name == 'sim00230'
        assert os.path.isdir(d)

    def test_explicit_dir_wins(self):
        d, name = resolve_sim(sim_dir='/some/where/sim99999')
        assert d == '/some/where/sim99999' and name == 'sim99999'

    def test_needs_something(self):
        with pytest.raises(ValueError):
            resolve_sim()


class TestLoaderErrorPaths:
    def test_empty_dir_raises_filenotfound(self, tmp_path):
        from glass.ext.extend.loaders.gowerstreet import load_gowerstreet_cosmology
        with pytest.raises((FileNotFoundError, ValueError)):
            load_gowerstreet_cosmology(str(tmp_path))

    def test_parse_control_par_real_file(self):
        from glass.ext.extend.loaders.gowerstreet import parse_control_par
        par = parse_control_par(os.path.join(SIM230, 'control.par'))
        assert float(par['dBoxSize']) == 1250.0
        assert int(par['nGrid']) == 1080

    def test_resolve_unknown_serial_raises(self, monkeypatch):
        from glass.ext.extend.loaders.gowerstreet import resolve
        monkeypatch.chdir(DATA_ROOT)
        with pytest.raises((KeyError, ValueError, FileNotFoundError)):
            resolve(serial=999999)

    def test_sigma8_csv_missing_raises(self, tmp_path, monkeypatch):
        from glass.ext.extend.loaders.gowerstreet import get_sigma8_from_csv
        monkeypatch.chdir(str(tmp_path))   # no CSV anywhere here
        with pytest.raises((FileNotFoundError, KeyError, ValueError, StopIteration)):
            get_sigma8_from_csv('sim99999')
