import numpy as np
import pytest
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
from synphot import SourceSpectrum
from synphot.models import ConstFlux1D, Empirical1D

from uvex_lss_sim.uvex_lss_sim import LSS

NPIX = 8192
COORDS2 = SkyCoord([120., 200.], [30., 60.], unit=u.deg, frame='galactic')
TIMES2 = Time('2030-06-01') + [0, 90] * u.day
TIMES3 = Time('2030-06-01') + [0, 90, 180] * u.day


def flat(mag):
    return SourceSpectrum(ConstFlux1D, amplitude=mag * u.ABmag)


# ------------------------------------------------------------ construction

class TestInit:
    def test_wave_det_bins_from_telescope(self, lss, telescope):
        assert lss.WAVE_BINS is telescope.WAVE_BINS
        assert lss.DET_BINS is telescope.DET_BINS

    def test_custom_args(self, telescope, flat_source):
        coord, time = COORDS2[0], TIMES2[0]
        l = LSS(flat_source, coordinate=coord, obstime=time, telescope=telescope, kr=5)
        assert l.coord is coord and l.obstime is time and l.lya_kr == 5

    def test_none_source(self, telescope):
        with pytest.raises(ValueError, match='No source'):
            LSS(None, telescope=telescope)

    def test_get_info(self, telescope, flat_source, capsys):
        LSS([flat_source] * 2, telescope=telescope).get_info()
        out = capsys.readouterr().out
        assert telescope.get_caldb() in out and 'x 2' in out


# ---------------------------------------------------------------- setters

class TestSetters:
    def test_set_source_single_and_list(self, lss, flat_source):
        lss.set_source([flat_source, flat(20)], regen=False)
        assert lss.n_source == 2 and lss.source_info == 'User-defined spectra'
        lss.set_source(flat_source, regen=False)
        assert lss.n_source == 1 and lss.source == [flat_source]

    def test_set_source_array(self, lss, flat_source):
        lss.set_source(np.array([flat_source, flat_source]), regen=False)
        assert lss.n_source == 2

    def test_set_source_regen(self, lss):
        lss.set_source([flat(18), flat(20)])
        assert lss.source_count_rate.shape == (2, NPIX)
        assert len(lss.background_count_rate) == 1

    @pytest.mark.parametrize('bad', ['spectrum', 1.0, {'a': 1}])
    def test_set_source_invalid(self, lss, bad):
        with pytest.raises(ValueError, match='SourceSpectrum'):
            lss.set_source(bad)

    def test_set_source_invalid_list(self, lss):
        with pytest.raises(ValueError):
            lss.set_source([1, 2])

    def test_set_source_resets_incompatible_coord_and_time(self, telescope, flat_source):
        l = LSS([flat_source] * 2, coordinate=COORDS2, obstime=TIMES2, telescope=telescope)
        with pytest.warns(UserWarning) as record:
            l.set_source([flat_source] * 3, regen=False)
        assert len(record) == 2
        assert l.coord is l.default_coord and l.obstime is l.default_obstime

    def test_set_coord(self, lss):
        lss.set_coord(COORDS2)
        assert lss.n_coord == 2 and lss.background_count_rate.shape == (2, NPIX)

    def test_set_coord_invalid_type(self, lss):
        with pytest.raises(ValueError, match='SkyCoord'):
            lss.set_coord((120, 15))

    def test_set_coord_length_mismatch_sources(self, lss, flat_source):
        lss.set_source([flat_source] * 3, regen=False)
        with pytest.raises(ValueError, match='number of sources'):
            lss.set_coord(COORDS2)

    def test_set_coord_length_mismatch_obstimes(self, lss):
        lss.set_obstime(TIMES3, regen=False)
        with pytest.raises(ValueError, match='obs times'):
            lss.set_coord(COORDS2, regen=False)

    def test_set_coord_matching_obstimes(self, lss):
        # One source, two coords, two obs times is a valid combination
        lss.set_obstime(TIMES2, regen=False)
        lss.set_coord(COORDS2, regen=False)
        assert lss.n_coord == 2

    def test_set_obstime(self, lss):
        lss.set_obstime(TIMES2)
        assert lss.n_obstime == 2 and lss.background_count_rate.shape == (2, NPIX)

    def test_set_obstime_invalid_type(self, lss):
        with pytest.raises(ValueError, match='Time'):
            lss.set_obstime('2030-06-01')

    def test_set_obstime_length_mismatch_sources(self, lss, flat_source):
        lss.set_source([flat_source] * 3, regen=False)
        with pytest.raises(ValueError, match='number of sources'):
            lss.set_obstime(TIMES2)

    def test_set_obstime_length_mismatch_coords(self, lss):
        lss.set_coord(COORDS2, regen=False)
        with pytest.raises(ValueError, match='number of coordinates'):
            lss.set_obstime(TIMES3)

    def test_set_telescope(self, lss, telescope):
        lss.set_telescope(telescope)
        assert lss.source_count_rate.shape == (1, NPIX)

    def test_set_telescope_invalid(self, lss):
        with pytest.raises(ValueError, match='UVEX_LSS'):
            lss.set_telescope('uvex')


# ------------------------------------------------------------ count rates

class TestCountRates:
    def test_source_count_rate(self, lss):
        rate = lss.get_source_count_rate()
        assert rate.shape == (1, NPIX) and rate.unit == u.electron / u.s
        assert np.all(rate.value >= 0) and rate.sum().value > 0

    def test_source_rate_scales_with_flux(self, telescope):
        rate = LSS([flat(18), flat(20.5)], telescope=telescope).get_source_count_rate()
        assert (rate[0].sum() / rate[1].sum()).value == pytest.approx(10, rel=1e-6)

    def test_source_none_raises(self, lss):
        lss.source = None
        with pytest.raises(ValueError, match='No source'):
            lss._calc_source_count_rate()

    def test_background_count_rate(self, lss):
        bgd = lss.get_background_count_rate()
        assert bgd.shape == (1, NPIX) and np.all(bgd.value >= 0)

# ------------------------------------------------------------------ ETC

class TestSNR:
    def test_shape_and_default(self, lss):
        snr = lss.get_snr()
        assert snr.shape == (1, NPIX) and np.all(snr >= 0)
        assert np.array_equal(snr, lss.get_snr(30 * u.min))

    def test_scaling(self, lss):
        base = lss.get_snr()
        assert np.allclose(lss.get_snr(n_frames=4), 2 * base)
        assert np.all(lss.get_snr(3600 * u.s) >= base)

    def test_brighter_source_higher_snr(self, telescope):
        snr = LSS([flat(18), flat(21)], telescope=telescope).get_snr()
        assert np.all(snr[0] >= snr[1])

    @pytest.mark.parametrize('kwargs, match', [({'exptime': 1800}, 'Exptime'),
                                               ({'n_frames': 2.0}, 'N_frames')])
    def test_invalid(self, lss, kwargs, match):
        with pytest.raises(ValueError, match=match):
            lss.get_snr(**kwargs)


class TestExposure:
    def test_per_pixel(self, lss):
        exp = lss.get_exposure()
        assert exp.shape == (1, NPIX) and exp.unit == u.s

    def test_roundtrip_with_snr(self, lss):
        wave = 200 * u.nm
        idx = np.argmin(np.abs(lss.WAVE_BINS - wave))
        exp = lss.get_exposure(snr=10, wave=wave)
        assert exp.shape == (1,)
        assert lss.get_snr(exp[0])[0, idx] == pytest.approx(10, rel=1e-6)

    def test_multiple_waves(self, lss):
        assert lss.get_exposure(wave=[180, 200, 250] * u.nm).shape == (1, 3)

    def test_higher_snr_longer_exposure(self, lss):
        assert np.all(lss.get_exposure(snr=10) > lss.get_exposure(snr=5))

    @pytest.mark.parametrize('snr', [0, -1])
    def test_nonpositive_snr(self, lss, snr):
        with pytest.raises(ValueError, match='SNR'):
            lss.get_exposure(snr=snr)

    def test_wave_not_quantity(self, lss):
        with pytest.raises(ValueError, match='Wave'):
            lss.get_exposure(wave=200)

    def test_req_source_inverts_calc_exposure(self, lss):
        k, bgd, rn, neff, src = 5., 0.1, 3., 3., 2.
        t = lss._calc_exposure(k, src, bgd, rn, neff)
        assert lss._req_source(k, t.value, bgd, rn, neff).value == pytest.approx(src)


class TestFrames:
    def test_frames(self, lss):
        frames = lss.get_frames(snr=20)
        assert frames.shape == (1, NPIX)
        assert np.issubdtype(frames.dtype, np.integer) and np.all(frames >= 1)

    def test_frames_sufficient_and_minimal(self, lss):
        wave = 200 * u.nm
        n = lss.get_frames(snr=50, wave=wave)[0]
        snr1 = lss.get_snr()[0, np.argmin(np.abs(lss.WAVE_BINS - wave))]
        assert snr1 * np.sqrt(n) >= 50 > snr1 * np.sqrt(n - 1)

    def test_multiple_waves(self, lss):
        assert lss.get_frames(wave=[180, 200] * u.nm).shape == (1, 2)

    @pytest.mark.parametrize('snr', [0, -1])
    def test_nonpositive_snr(self, lss, snr):
        with pytest.raises(ValueError, match='SNR'):
            lss.get_frames(snr=snr)

    def test_wave_not_quantity(self, lss):
        with pytest.raises(ValueError, match='Wave'):
            lss.get_frames(wave=200)


# ----------------------------------------------------------- simulation

class TestMakeSpectrum:
    def test_output(self, lss):
        spec = lss.make_spectrum()
        assert spec.shape == (1, NPIX)
        assert np.all(spec >= 0) and np.all(spec == np.floor(spec))
        assert np.all(spec <= 12000 * lss.telescope.NPIX_LSS)  # saturation per row

    def test_counts_scale_with_frames(self, lss):
        one = lss.make_spectrum().sum()
        four = lss.make_spectrum(n_frames=4).sum()
        assert four / one == pytest.approx(4, rel=0.02)

    @pytest.mark.parametrize('kwargs, match', [({'exptime': 1800}, 'Exptime'),
                                               ({'n_frames': 1.5}, 'N_frames')])
    def test_invalid(self, lss, kwargs, match):
        with pytest.raises(ValueError, match=match):
            lss.make_spectrum(**kwargs)
