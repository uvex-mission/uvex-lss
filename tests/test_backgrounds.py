import numpy as np
import pytest
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
from synphot import SourceSpectrum

from uvex_lss_sim import backgrounds

OBSTIME = Time('2030-06-01 09:00:00')
COORD = SkyCoord(120., 45., unit=u.deg, frame='galactic')
WAVE = 1800 * u.AA


class TestLyaSpec:
    def test_shape_and_units(self, telescope):
        spec = backgrounds.make_lya_spec(telescope, kr=2)
        assert spec.shape == telescope.WAVE_BINS.shape
        assert spec.unit == u.electron / u.s
        assert np.all(spec.value >= 0) and spec.sum().value > 0

    def test_scales_linearly_with_kr(self, telescope):
        one = backgrounds.make_lya_spec(telescope, kr=1)
        assert np.allclose(backgrounds.make_lya_spec(telescope, kr=3), 3 * one)
        assert np.all(backgrounds.make_lya_spec(telescope, kr=0) == 0)


class TestGalacticSpec:
    def test_scalar_latitude(self, telescope):
        specs = backgrounds.make_galactic_spec(telescope, 45 * u.deg)
        assert len(specs) == 1 and isinstance(specs[0], SourceSpectrum)

    def test_array_latitude(self, telescope):
        specs = backgrounds.make_galactic_spec(telescope, [30, 60, -45] * u.deg)
        assert len(specs) == 3

    def test_warns_in_plane(self, telescope):
        with pytest.warns(UserWarning, match='in the plane'):
            backgrounds.make_galactic_spec(telescope, 5 * u.deg)


class TestZodi:
    def test_zodi_spec_default_and_scaling(self, telescope):
        default = backgrounds.zodi_spec(telescope)
        assert len(default) == 1
        a, b = backgrounds.zodi_spec(telescope, scale=[100, 200])
        assert b(WAVE).value == pytest.approx(2 * a(WAVE).value)

    def test_make_zodi_spec_multiple_times(self, telescope):
        times = OBSTIME + [0, 90, 180] * u.day
        assert len(backgrounds.make_zodi_spec(telescope, COORD.icrs, times)) == 3


class TestMakeBackground:
    def test_single(self, telescope):
        bgd = backgrounds.make_background(telescope, COORD, OBSTIME, 2)
        assert bgd.shape == (1, len(telescope.WAVE_BINS))
        assert bgd.unit == u.electron / u.s
        assert np.all(bgd.value >= 0)

    def test_multiple_coords(self, telescope):
        coords = SkyCoord([120., 200.], [30., 60.], unit=u.deg, frame='galactic')
        assert backgrounds.make_background(telescope, coords, OBSTIME, 2).shape[0] == 2

    def test_multiple_times(self, telescope):
        times = OBSTIME + [0, 180] * u.day
        bgd = backgrounds.make_background(telescope, COORD, times, 2)
        assert bgd.shape[0] == 2
        assert not np.allclose(bgd[0], bgd[1])  # zodi changes with time

    def test_increases_with_lya(self, telescope):
        lo = backgrounds.make_background(telescope, COORD, OBSTIME, 1)
        hi = backgrounds.make_background(telescope, COORD, OBSTIME, 10)
        assert np.all(hi >= lo) and hi.sum() > lo.sum()
