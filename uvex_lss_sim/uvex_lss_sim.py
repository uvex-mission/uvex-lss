import numpy as np
import warnings

import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord
from astropy.stats import signal_to_noise_oir_ccd
from astropy.convolution import convolve, Gaussian1DKernel

from synphot import SourceSpectrum, SpectralElement, Observation
from synphot.models import Empirical1D

from . import uvex_lss
from . import backgrounds

class LSS():
    '''
        Class to perform ETC and simulation operations for the UVEX LSS
        
        Parameters
        ----------
        source : SourceSpectrum
            A synphot SourceSpectrum object
        
        coordinate : SkyCoord
            Source coordinates as SkyCoord object.
            Defaults to an 'average' location 15° out of Galactic Plane
        
        obstime : Time
            Time of observation for each source.
            Defaults to arbitrary time of 2030-06-01 09:00:00
        
        telescope : UVEX_LSS
            UVEX_LSS object containing a particular telescope configuration

        kr : float
            Lyman-alpha background level in kR; defaults to 2
    '''
    def __init__(self, source, coordinate=None, obstime=None, telescope=None, kr=2):
        # Standard observation definition
        self.lss_exposure = 1800*u.s
        self.default_coord = SkyCoord(120., 15., unit=u.deg, frame='galactic')
        self.default_obstime = Time('2030-06-01 09:00:00', scale='utc', format='iso')
        
        # Initialize input counts
        self.n_source = 0
        self.n_coord = 0
        self.n_obstime = 0
        
        # Set the telescope properties
        if telescope is None: telescope = uvex_lss.UVEX_LSS()
        self.set_telescope(telescope, regen=False)
        
        # Ingest sources
        if source is None:
            raise ValueError('No source spectrum provided.')
        self.set_source(source, regen=False)
        
        # Set source locations (used for calculating background)
        # Default 'average' location 15-deg out of Galactic Plane
        if coordinate is None: coordinate = self.default_coord
        self.set_coord(coordinate, regen=False)
        
        # Set the observation times (used for calculating background)
        if obstime is None: obstime = self.default_obstime
        self.set_obstime(obstime, regen=False)
        
        # Ly-alpha background level in kR
        self.lya_kr = kr
        
        # Initialize source and background count rates
        self.source_count_rate = []
        self.background_count_rate = []
    
    @property
    def WAVE_BINS(self):
        '''
            Wavelength bins per pixel - from UVEX_LSS
        '''
        return self.telescope.WAVE_BINS

    @property
    def DET_BINS(self):
        '''
            Detector ID per pixel - from UVEX_LSS
        '''
        return self.telescope.DET_BINS

    # Functions
    def get_info(self):
        '''
            Returns current information about the input setup
        '''
        print(f'UVEX version: {self.telescope.get_caldb()}')
        if self.n_source > 1: n_s = f' x {self.n_source}'
        else: n_s = ''
        print(f'Source: {self.source_info}{n_s}')
        print(f'Source position: {self.coord}')
        print(f'Observation time: {self.obstime}')
    
    def get_source_count_rate(self):
        '''
            Returns source count rate spectrum in given band
        '''
        if len(self.source_count_rate) < 1: self._calc_source_count_rate()
        return self.source_count_rate
    
    def get_background_count_rate(self):
        '''
            Returns background count rate spectrum in given band
        '''
        if len(self.background_count_rate) < 1: self._calc_background_count_rate()
        return self.background_count_rate
    
    def _calc_source_count_rate(self):
        '''
            Calculate and set the count rate for all sources
        '''
        if self.source is None:
            raise ValueError("No source defined. Please use set_source() to define the input source.")
            
        # Get the wavelength bins for each separate detector
        det0bins = self.telescope.WAVE_BINS[self.telescope.DET_BINS == 0]
        det1bins = self.telescope.WAVE_BINS[self.telescope.DET_BINS == 1]
        
        lss_rate = np.zeros((len(self.source),len(self.telescope.WAVE_BINS)))
        for i, s in enumerate(self.source):
            
            if s.waveset is not None:
                # If spectrum sampling is higher than UVEX resolution,
                # then convolve to the UVEX resolution
                input_dlam = np.mean(s.waveset[1:] - s.waveset[:-1])
                if input_dlam < self.telescope.LSF:
                    # Define the kernel with stddev in input bin units
                    kernel = Gaussian1DKernel(stddev = self.telescope.LSF / 2.355 / input_dlam)
                    new_flux = convolve(s(s.waveset), kernel=kernel)
                    new_source = SourceSpectrum(Empirical1D, points=s.waveset, lookup_table=new_flux)
                    s = new_source
        
            # To correctly handle the chip gap, we need to treat the two detector wave bins separately
            for j, dbins in enumerate([det0bins, det1bins]):
                # TODO: Make this more efficient
                lss_obs = Observation(s, self.telescope.lss_bandpass, binset=dbins, force='extrap')
                lss_rate[i][j*4096:(1+j)*4096] = lss_obs.sample_binned(flux_unit='count', area=self.telescope.AREA).value

        self.source_count_rate = lss_rate * u.electron / u.s

    def _calc_background_count_rate(self):
        '''
            Calculate and set the background rate for all observation locations and times
        '''
        # Create background sount rate spectra
        self.background_count_rate = backgrounds.make_background(self.telescope, self.coord, self.obstime, self.lya_kr)
    
    def _req_source(self, k, exposure, bgd_rate, read_noise, neff):
        """
        Isolate source flux to get at least SNR of k in exposure seconds

        Parameters
        -----------
        k : float
            Desired SNR
        exposure: float
            Exposure in seconds
        bgd_rate : float
            Combined sky and dark current
        read_noise : float
            Read noise per pixel
        neff : float
            Effective number of pixels
        """
        c = neff * k**2 * (read_noise**2 + exposure*(bgd_rate))
        source =  (k**2 + np.sqrt(k**4 + 4*c))/ (2*exposure)
        return source * u.ct / u.s
        
        
    def _calc_exposure(self, k, src_rate, bgd_rate, read_noise, neff):
        """
        Compute the time to get to a given significance (k) given the source rate,
        the background rate, the read noise, and the number
        of effective background pixels. Inversion of the standard CCD SNR equation.
        
        Parameters
        -----------
        k : float
            Desired SNR
        src_rate : float
            Source count rate
        bgd_rate : float
            Combined sky and dark current
        read_noise : float
            Read noise per pixel
        neff : float
            Effective number of pixels
        """
        denom = 2 * src_rate**2

        nom1 = (k**2) * (src_rate + neff*bgd_rate)
        nom2 = ( k**4 *(src_rate + neff*bgd_rate)**2 +
                        4 * k**2 * src_rate**2 * neff * read_noise**2)**(0.5)
        exposure = (nom1 + nom2) / denom
        return exposure * u.s

    def get_snr(self, exptime=None, n_frames=1):
        """
        Calculate the SNR of an observation of a source with UVEX.

        Parameters
        ----------
        exptime : Quantity
            Exposure time.
            Defaults to a standard exposure of 1800s.
        
        n_frames : int
            Number of exposures to add. Defaults to 1.
        
        Returns
        -------
        float array
            The signal to noise ratio per pixel
        """
        # Determine inputs
        if exptime is None: exptime = self.lss_exposure
        if not isinstance(exptime, u.quantity.Quantity):
            raise ValueError("Exptime must be a Quantity.")
        if not isinstance(n_frames, int):
            raise ValueError("N_frames must be a positive integer.")
        
        # Load appropriate read noise and dark current from telescope
        dark_current = self.telescope.DARK_CURRENT
        read_noise = self.telescope.READ_NOISE
        npix = self.telescope.NPIX_LSS
        
        # Trigger generation of count rates if necessary
        if len(self.source_count_rate) < 1: self._calc_source_count_rate()
        if len(self.background_count_rate) < 1: self._calc_background_count_rate()
        
        source = self.source_count_rate
        sky = self.background_count_rate
    
        snr = signal_to_noise_oir_ccd(exptime.to(u.s).value,
            source.value,
            sky.value,
            dark_eps=dark_current.value,
            rd=read_noise.value,
            npix=npix,
            gain=1.)
        snr *= np.sqrt(n_frames)
    
        return snr
        
    def get_exposure(self, snr=5., wave=None):
        """
        Get the required exposure time in a single observation to detect a
        source to a given SNR at a given wavelength

        Parameters
        ----------
        snr : float
            Desired signal-to-noise ratio
        
        wave : Quantity
            The wavelength at which to calculate the exposure time, optional
            If specified, the function returns a value per provided wavelength,
            otherwise an exposure time per pixel.
        
        Returns
        -------
        exptime : float array
            The required exposure time in seconds for each source
        """
        if not (snr > 0):
            raise ValueError("SNR must be positive.")
        # Load appropriate read noise and dark current from telescope
        dark_current = self.telescope.DARK_CURRENT.value
        read_noise = self.telescope.READ_NOISE.value
        npix = self.telescope.NPIX_LSS
        
        # Trigger generation of count rates if necessary
        if len(self.source_count_rate) < 1: self._calc_source_count_rate()
        if len(self.background_count_rate) < 1: self._calc_background_count_rate()
        
        if wave is not None:
            if not isinstance(wave, u.quantity.Quantity):
                raise ValueError("Wave must be a Quantity.")
            if wave.size > 1:
                ind = [np.argmin(np.abs(self.telescope.WAVE_BINS - w)) for w in wave]
            else:
                ind = np.argmin(np.abs(self.telescope.WAVE_BINS - wave))

            src_rate = self.source_count_rate[:,ind]
            bkg_rate = self.background_count_rate[:,ind]
        else:
            src_rate = self.source_count_rate
            bkg_rate = self.background_count_rate
        
        # Get the required single-exposure time
        exptime = self._calc_exposure(snr, src_rate.value,
                                      bkg_rate.value + dark_current,
                                      read_noise, npix)
        
        return exptime
    
    def get_frames(self, snr=5., wave=None):
        """
        Get the required number of standard UVEX spectroscopy frames (1800s each) 
        to detect a source to a given SNR
        
        Parameters
        ----------
        snr : float
            Desired signal-to-noise ratio
        
        wave : Quantity
            The wavelength at which to calculate the exposure time, optional
            If specified, the function returns a value per provided wavelength,
            otherwise a number of frames per pixel.
        
        Returns
        -------
        n_frames : int array
            The required number of frames for each source
        """
        if not (snr > 0):
            raise ValueError("SNR must be positive.")
        
        # Get the required number of standard frames
        snr_per_frame = self.get_snr(self.lss_exposure, n_frames=1)
        n_frames = np.ceil((snr / snr_per_frame)**2).astype(int)
        
        if wave is not None:
            if not isinstance(wave, u.quantity.Quantity):
                raise ValueError("Wave must be a Quantity.")
            if wave.size > 1:
                ind = [np.argmin(np.abs(self.telescope.WAVE_BINS - w)) for w in wave]
            else:
                ind = np.argmin(np.abs(self.telescope.WAVE_BINS - wave))
            n_frames = n_frames[:,ind]
        
        return n_frames
    
    def make_spectrum(self, exptime=None, n_frames=1):
        '''
        Create simulated 1D count spectra including noise
        
        Parameters
        ----------
        exptime : Quantity
            Exposure time.
            Defaults to a standard exposure of 1800s.
        
        n_frames : int
            Number of exposures to add. Defaults to 1.
        
        Returns
        -------
        count_spec : int array
            
        '''
        # Determine inputs
        if exptime is None: exptime = self.lss_exposure
        if not isinstance(exptime, u.quantity.Quantity):
            raise ValueError("Exptime must be a Quantity.")
        if not isinstance(n_frames, int):
            raise ValueError("N_frames must be a positive integer.")
        
        # Trigger generation of count rates if necessary
        if len(self.source_count_rate) < 1: self._calc_source_count_rate()
        if len(self.background_count_rate) < 1: self._calc_background_count_rate()
        
        # Calculate count rate per detector row and get number of rows to coadd
        row_rate = (self.source_count_rate / self.telescope.NPIX_LSS) + self.background_count_rate
        n_rows = self.telescope.NPIX_LSS * n_frames
        
        # Generate simulated spectra
        rng = np.random.default_rng()
        count_spec = np.zeros(self.source_count_rate.shape)
        for i in np.arange(n_rows):
            # Apply dark current, read noise
            spec = rng.poisson(((row_rate + self.telescope.DARK_CURRENT) * exptime).value).astype(float)
            spec += rng.normal(loc=0, scale=self.telescope.READ_NOISE.value, size=spec.shape)
            # Very approximate saturation level
            spec[spec<0] = 0
            spec[spec>12000] = 12000 
            count_spec += np.floor(spec)
            
        return count_spec
    
    def set_source(self, source, regen=True):
        '''
        Setter for the input source
        
        Parameters
        ----------
        source : SourceSpectrum
            A synphot SourceSpectrum object
        
        regen : bool
            Whether to immediately regenerate source and background count rates.
            Defaults to True; only False in case of ETC initialization.
        '''
        if isinstance(source, SourceSpectrum):
            # Add into a list
            self.source = [source]
            self.n_source = 1
            self.source_info = 'User-defined spectrum'
        elif isinstance(source, list) | isinstance(source, np.ndarray):
            if all(isinstance(s, SourceSpectrum) for s in source):
                # Directly assign list/array of spectra
                self.source = source
                self.n_source = len(source)
                # Check against coord and obstime - if number of sources provided is different
                # to a pre-existing number of coord or obstime > 1, warn and reset coord and obstime to defaults
                if (self.n_coord > 1) and (self.n_coord != self.n_source):
                    warnings.warn("Incompatible number of coordinates for this number of sources; resetting to default coordinates")
                    self.set_coord(self.default_coord, regen=False)
                if (self.n_obstime > 1) and (self.n_obstime != self.n_source):
                    warnings.warn("Incompatible number of obs times for this number of sources; resetting to default obs times")
                    self.set_obstime(self.default_obstime, regen=False)
                self.source_info = 'User-defined spectra'
            else:
                raise ValueError("Source must be a synphot SourceSpectrum (or list thereof)")
        else:
            raise ValueError("Source must be a synphot SourceSpectrum (or list thereof)")

        if regen:
            # Regenerate source and background count rates
            self._calc_source_count_rate()
            self._calc_background_count_rate()
    
    def set_coord(self, coordinate, regen=True):
        '''
        Setter for source coordinates
        
        Parameters
        ----------
        coordinate : SkyCoord
            Source coordinates as SkyCoord object
        
        regen : bool
            Whether to immediately regenerate background count rates
            Defaults to True; only False in case of initialization
        '''
        if not isinstance(coordinate, SkyCoord):
            raise ValueError("Coordinate must be a `SkyCoord` object.")
        if coordinate.size > 1 and self.n_source > 1 and coordinate.size != self.n_source:
                raise ValueError("Length of coordinate must be 1 or equal to number of sources.")
        if coordinate.size > 1 and self.n_obstime > 1 and coordinate.size != self.n_obstime:
                raise ValueError("Length of coordinate must be 1 or equal to number of obs times.")
        self.coord = coordinate
        self.n_coord = coordinate.size
        
        if regen:
            # Regenerate background count rates
            self._calc_background_count_rate()
    
    def set_obstime(self, obstime, regen=True):
        '''
        Setter for observation times
        
        Parameters
        ----------
        obstime : Time
            Time of observation for each source
        
        regen : bool
            Whether to immediately regenerate background count rates.
            Defaults to True; only False in case of initialization
        '''
        if not isinstance(obstime, Time):
            raise ValueError("Obstime must be a `Time` object.")
        if obstime.size > 1 and self.n_source > 1 and obstime.size != self.n_source:
            raise ValueError("Length of obstime must be 1 or equal to number of sources.")
        if obstime.size > 1 and self.n_coord > 1 and obstime.size != self.n_coord:
            raise ValueError("Length of obstime must be 1 or equal to number of coordinates.")
        self.obstime = obstime
        self.n_obstime = self.obstime.size
            
        if regen:
            # Regenerate background count rates
            self._calc_background_count_rate()
    
    def set_telescope(self, telescope, regen=True):
        '''
        Setter for UVEX telescope configuration
        
        Parameters
        ----------
        telescope : UVEX_LSS
            UVEX LSS configuration object
        
        regen : bool
            Whether to immediately regenerate source and background count rates.
            Defaults to True; only False in case of initialization
        '''
        if not isinstance(telescope, uvex_lss.UVEX_LSS):
            raise ValueError("Telescope must be a `UVEX_LSS` object.")
        self.telescope = telescope
    
        if regen:
            # Regenerate source and background count rates
            self._calc_source_count_rate()
            self._calc_background_count_rate()
