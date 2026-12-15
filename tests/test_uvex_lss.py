import os
import sys

import numpy as np
import pytest
import astropy.units as u
from synphot import SpectralElement

from uvex_lss_sim import uvex_lss
from uvex_lss_sim.uvex_lss import UVEX_LSS
from conftest import CALDB

REAL_CALDB_DIR = os.path.join(uvex_lss.response_files_dir, CALDB)
REQUIRED = [('config', 'response_files.json'),
            ('etc', 'lss', 'lss_bandpass_lyman_dispersed.fits'),
            ('etc', 'lss', 'lss_bandpass_lyman.fits'),
            ('etc', 'lss', 'lss_bandpass.fits'),
            ('etc', 'lss', 'lss_pixel_map.fits')]


@pytest.fixture
def fake_response_dir(tmp_path, monkeypatch):
    '''Point the package at an empty, temporary response_files directory.'''
    monkeypatch.setattr(uvex_lss, 'response_files_dir', str(tmp_path))
    return tmp_path


# ---------------------------------------------------------------- UVEX_LSS

class TestUVEX_LSS:
    def test_caldb(self, telescope):
        assert telescope.get_caldb() == CALDB
        assert telescope.config['info']['caldb_ver'] == CALDB

    def test_bandpasses(self, telescope):
        assert isinstance(telescope.lss_bandpass, SpectralElement)
        assert isinstance(telescope.lss_lyman_bandpass, SpectralElement)
        thru = telescope.lss_bandpass(telescope.WAVE_BINS)
        assert np.all(thru >= 0) and np.all(thru <= 1)

    def test_pixel_bins(self, telescope):
        n = len(telescope.WAVE_BINS)
        assert len(telescope.DET_BINS) == len(telescope.RESOLUTION) == n
        assert set(np.unique(telescope.DET_BINS)) == {0, 1}
        # Bins increase monotonically within each detector, with positive widths
        for d in (0, 1):
            assert np.all(np.diff(telescope.WAVE_BINS[telescope.DET_BINS == d]) > 0)
        assert np.all(telescope.BIN_WIDTHS > 0)
        assert telescope.LSF > 0 * u.nm

    def test_invalid_caldb(self):
        with pytest.raises(ValueError, match='not available'):
            UVEX_LSS(caldb='19990101_v0.0.0')

    def test_no_caldbs(self, fake_response_dir):
        (fake_response_dir / '.gitkeep').touch()  # hidden files are ignored
        with pytest.raises(ValueError, match='No available CALDBs'):
            UVEX_LSS()

    def test_default_picks_latest(self, fake_response_dir):
        for name in ['20250101_v0.1', '20261208_v1.0.0']:
            os.symlink(REAL_CALDB_DIR, fake_response_dir / name)
        assert UVEX_LSS().get_caldb() == '20261208_v1.0.0'

    def test_default_same_date_warns_and_picks_highest_version(self, fake_response_dir):
        for name in ['20261208_v1.0.0', '20261208_v1.0.1']:
            os.symlink(REAL_CALDB_DIR, fake_response_dir / name)
        with pytest.warns(UserWarning, match='Multiple CALDBs'):
            tel = UVEX_LSS()
        assert tel.get_caldb() == '20261208_v1.0.1'


# ------------------------------------------------------- CALDB management

def _make_caldb(root, files=REQUIRED):
    for parts in files:
        path = root.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return root


class TestInstallCaldb:
    def test_no_argument(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, 'argv', ['install_uvex_lss_caldb'])
        assert uvex_lss.install_uvex_lss_caldb() is False
        assert 'Usage' in capsys.readouterr().out

    def test_valid_install(self, tmp_path, fake_response_dir, monkeypatch):
        src = _make_caldb(tmp_path / 'src' / '20270101_v2.0.0')
        monkeypatch.setattr(sys, 'argv', ['install_uvex_lss_caldb', str(src)])
        uvex_lss.install_uvex_lss_caldb()
        for parts in REQUIRED:
            assert fake_response_dir.joinpath('20270101_v2.0.0', *parts).exists()

    def test_missing_files(self, tmp_path, fake_response_dir, monkeypatch):
        src = _make_caldb(tmp_path / 'src' / '20270101_v2.0.0', REQUIRED[:-1])
        monkeypatch.setattr(sys, 'argv', ['install_uvex_lss_caldb', str(src)])
        with pytest.raises(ValueError, match='Invalid CALDB'):
            uvex_lss.install_uvex_lss_caldb()
        assert not (fake_response_dir / '20270101_v2.0.0').exists()


class TestListCaldbs:
    def test_none_installed(self, fake_response_dir, capsys):
        (fake_response_dir / '.gitkeep').touch()
        uvex_lss.list_installed_caldbs()
        assert 'No available CALDBs' in capsys.readouterr().out

    def test_lists_only_caldb_dirs(self, fake_response_dir, capsys):
        (fake_response_dir / '20261208_v1.0.0').mkdir()
        (fake_response_dir / '20250101_v0.1').mkdir()
        (fake_response_dir / '2_not_a_dir.txt').touch()
        (fake_response_dir / 'other').mkdir()
        uvex_lss.list_installed_caldbs()
        out = capsys.readouterr().out
        assert '20261208_v1.0.0' in out and '20250101_v0.1' in out
        assert 'not_a_dir' not in out and 'other' not in out
