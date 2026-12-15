import pytest
import astropy.units as u
from synphot import SourceSpectrum
from synphot.models import ConstFlux1D

from uvex_lss_sim.uvex_lss import UVEX_LSS
from uvex_lss_sim.uvex_lss_sim import LSS

CALDB = '20261208_v1.0.0'


@pytest.fixture(scope='session')
def telescope():
    '''Single UVEX_LSS instance shared by the whole test session.'''
    return UVEX_LSS(caldb=CALDB)


@pytest.fixture(scope='session')
def flat_source():
    '''Flat-in-AB source, bright enough for high-SNR spectra.'''
    return SourceSpectrum(ConstFlux1D, amplitude=18 * u.ABmag)


@pytest.fixture
def lss(telescope, flat_source):
    '''Fresh LSS object (cheap) built on the shared telescope.'''
    return LSS(flat_source, telescope=telescope)
