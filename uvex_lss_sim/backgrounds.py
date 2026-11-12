'''
    Contains utility functions to create sky backgrounds
    for the imaging channels
'''
import os
import numpy as np
import warnings

from synphot import GaussianFlux1D, ConstFlux1D, Empirical1D, SourceSpectrum, Observation
from scipy.interpolate import RectBivariateSpline

from astropy.coordinates import SkyCoord, get_sun, GeocentricTrueEcliptic
import astropy.units as u
from astropy.constants import h, c


background_dir = os.path.join(os.path.dirname(__file__), 'background_data')


def make_background(uvex, coord, obstime, kr):
    """
    Function to generate the standard total background for a spectroscopic observation,
    incorporating Ly-alpha, Galactic, and Zodi contributions
    
    Parameters
    ----------
    uvex : UVEX_LSS
        UVEX object containing telescope configuration
    
    coord : SkyCoord
        Coordinates for the observation
        
    obstime : Time
        Survey observation time
        
    kr : float
        Lyman-alpha contribution in kR.
    
    Returns
    -------
    background_rate : arr
        An array of the per-pixel background in e/s for each spectral bin
    """
    # Get the wavelength bins for each separate detector
    det0bins = uvex.WAVE_BINS[uvex.DET_BINS == 0]
    det1bins = uvex.WAVE_BINS[uvex.DET_BINS == 1]
    
    sky_coord = coord.icrs
    gal_coord = coord.galactic

    # Lya background in e/s
    lya_background = make_lya_spec(uvex, kr)
    
    # Get Zodiacal light and Galactic background spectra
    zodi_spec = make_zodi_spec(uvex, sky_coord, obstime)
    galactic_spec = make_galactic_spec(uvex, gal_coord.b)
    
    n_back = np.maximum(coord.size, obstime.size)
    zodi_rate = np.zeros((n_back,len(uvex.WAVE_BINS)))
    gal_rate = np.zeros((n_back,len(uvex.WAVE_BINS)))
    for i in range(n_back):
        # To correctly handle the chip gap, we need to treat the two detector wave bins separately
        for j, dbins in enumerate([det0bins, det1bins]):
            # TODO: Make this more efficient
            lss_zodi = Observation(zodi_spec[i], uvex.lss_bandpass, binset=dbins, force='extrap')
            zodi_rate[i][j*4096:(1+j)*4096] = lss_zodi.sample_binned(flux_unit='count', area=uvex.AREA).value
            
            if i < coord.size:
                # Only generate multiple gal_rate if multiple coordinates are present
                lss_galactic = Observation(galactic_spec[i], uvex.lss_bandpass, binset=dbins, force='extrap')
                gal_rate[i][j*4096:(1+j)*4096] = lss_galactic.sample_binned(flux_unit='count', area=uvex.AREA).value
            else: gal_rate[i] = gal_rate[0]
    
    zodi_rate *= u.electron / u.s
    gal_rate *= u.electron / u.s

    # Sum backgrounds together
    spec_npix = uvex.NPIX_LSS * uvex.SLIT_WIDTH / u.arcsec
    bgd_rate = spec_npix * (lya_background + gal_rate + zodi_rate)
    
    return bgd_rate


def make_lya_spec(uvex, kr=None):
    '''
    Builds the Ly-alpha background for the spectrometer
    
    Parameters
    ----------
    uvex : UVEX_LSS
        UVEX object containing telescope configuration
    
    kr : float
        Ly-alpha in kR, defaults to 2.

    Returns
    -------
    lya_background : Spectrum
        In e/s
    '''
    # Calculate line flux
    if kr is None: kr = uvex.lya_kr
    
    mean = 1216 * u.AA
    ph_ergs = (h * c / mean).to(u.erg) / u.ph
    R = kr*1e3 * 3.15e-17 * u.erg / u.cm**2 / u.s / u.arcsec**2
    R_pixel = R * uvex.PIXEL
    ph_flux = R_pixel / ph_ergs # In ph / s / cm2
    
    # Apply scattered light scaling
    ph_flux *= (1. + uvex.scattered_light_scaling_lya)
    ly_rate = uvex.AREA * ph_flux
    
    # Distribute the photon rate across the lyman-alpha response
    response = uvex.lss_lyman_bandpass(uvex.WAVE_BINS)
    ly_spec_rate = (ly_rate * response * uvex.BIN_WIDTHS.to(u.AA)).value * u.electron / u.s
    
    return ly_spec_rate


def make_galactic_spec(uvex, lat):
    """
    Takes as input the galactic latitude and generates a flat (in photon units)
    spectrum with flux scaled from Murthy (2014)
    
    NOTE: Not applicable for observations in the plane

    Parameters
    -----------
    uvex : UVEX
        UVEX object containing telescope configuration
    
    lat: Quantity or array of Quantities
        Galactic latitude in angular units
    
    Returns
    -------
    SourceSpectrum object
    """
    if np.any(np.abs(lat) < 15*u.deg):
        warnings.warn("Galactic background invalid for observations in the plane")
    
    # Get the scaling for each latitude
    south = lat < -0*u.deg
    north = lat >= 0*u.deg

    # Using scaling for the FUV band as it is a little more conservative
    gal_flux = np.zeros(lat.shape)
    gal_flux[north] = 93.4 + 133.2 / np.sin(np.abs(lat[north]))
    gal_flux[south] = -205.5 + 401.8 / np.sin(np.abs(lat[south]))

    gal_flux *= u.ph / (u.cm**2 * u.sr * u.s * u.AA)
    
    # Convert to per-pixel units
    gal_flux = gal_flux.to(u.ph /(u.cm**2 * u.Angstrom * u.arcsec**2 * u.s)) * uvex.PIXEL
    
    # Apply scattered light scaling
    gal_flux *= (1. + uvex.scattered_light_scaling_galactic)
    
    if gal_flux.size == 1: gal_flux = [gal_flux]
    return [SourceSpectrum(ConstFlux1D, amplitude=f) for f in gal_flux]


def make_zodi_spec(uvex, coord, obstime):
    """
    Return the Zodiacal spectrum appropriately scaled for the given coordinates and time
    
    Parameters
    -----------
    uvex : UVEX
        UVEX object containing telescope configuration
    
    coord : SkyCoord
        
    obstime : Time
    
    Returns
    -------
    SourceSpectrum object
    """
    # Convert to ecliptic coords:
    sun = get_sun(obstime).transform_to(GeocentricTrueEcliptic(equinox=obstime))
    target = coord.transform_to(GeocentricTrueEcliptic(equinox=obstime))
    
    lat = np.abs(target.lat.deg)
    high_lat = lat > 75
    low_lat = lat <= 75
    
    # Compute longitude wrt the sun:
    lon = np.abs((target.lon - sun.lon).wrap_at(180 * u.deg).deg)
    
    # Set Zodi scaling
    zodi_model = load_zodi_spatial()
    scale = np.zeros(lat.shape)
    scale[high_lat] = 72
    scale[low_lat] = scale[low_lat] = zodi_model(lat[low_lat], lon[low_lat])

    if scale.size == 1: scale = [scale]
    return zodi_spec(uvex, scale=scale)


def load_zodi_spatial():
    """
    Loads the 2D spatial map of the Zodiacal background
    
    Data from Leinert 1997, table 17
    """
    data = np.genfromtxt(os.path.join(background_dir, 'Leinert97_table17.txt'))
    lon = data[1:, 0]
    lat = data[0, 1:]
    zodi = data[1:, 1:]
    
    model_t = RectBivariateSpline(lat, lon, zodi.T, kx=1, ky=1)
    model = lambda xnew, ynew: model_t.ev(xnew, ynew)

    return model


def zodi_spec(uvex, scale = [77]):
    """
    Creates an appropriately-scaled Zodiacal light spectrum
    
    From here
    https://cads.iiap.res.in/tools/zodiacalCalc/Documentation

    They provied the tabulated Zodi spectrum:
    https://cads.iiap.res.in/download/simulations/scaled_zodiacal_spec.txt

    From here
    Colina et al
    http://adsabs.harvard.edu/abs/1996AJ....112..307C

    According to this, the flux has been scaled so that at 5000 Ang
    the flux has units of 252 W / m2 / sr / micon

    This takes as input the flux density as read off from Table 17 of
    https://aas.aanda.org/articles/aas/pdf/1998/01/ds1449.pdf

    scale = scale in units of [1e-8 W / m2 / sr / micron at 500 nm]
    
    Default is for polar zodiacal emission, which is 77 in the above units.

    Toward the ecliptic plane this number can grow to be >1000

    For a Sun avoidance of 45 degrees this looks like a value of 200 - 900
    based strongly on the heliocentric longitdue. However, if you try
    72, 300, and 1000 it looks like you'll probably span this space.
    
    Optional Parameters
    -------------------
    scale : array
        See above for definition. Default is 77 (suitable for NEP)

    Returns
    -------
    SourceSpectrum object
    """
    # Load Zodi spectrum
    data = np.genfromtxt(os.path.join(background_dir, 'scaled_zodiacal_spec.txt'))
    wave = data[:, 0] * u.AA
    
    # Scale term:
    scale = scale * u.ph /(u.cm**2 * u.Angstrom * u.sr * u.s)
    
    flux = data[:, 1].reshape(1,len(data[:, 1])).repeat(len(scale),0) * scale.reshape(len(scale),1)

    # Convert to per-pixel units
    flux = flux.to(u.ph /(u.cm**2 * u.Angstrom * u.arcsec**2 * u.s)) * uvex.PIXEL
    
    # Apply scattered light scaling
    flux *= (1. + uvex.scattered_light_scaling_zodi)

    return [SourceSpectrum(Empirical1D, points=wave, lookup_table=f) for f in flux]

