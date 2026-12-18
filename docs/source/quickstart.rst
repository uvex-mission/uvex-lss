Quickstart
==========

Here is how to use the ETC via a worked example. A more detailed demonstration in Jupyter notebook form can be found in uvex-lss/notebooks/example.ipynb. 


Set up the ETC with a source
----------------------------

The :class:`~uvex_lss_sim.uvex_lss_sim.LSS` object can be initialized with a coordinate (an Astropy :class:`~astropy.coordinates.SkyCoord` object), an observation time (an Astropy :class:`~astropy.time.Time` object), and a source. A source is defined as a synphot :class:`~synphot.spectrum.SourceSpectrum`. 

.. code-block:: python
 
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.time import Time
 
    from uvex_lss_sim.uvex_lss_sim import LSS

    # A single 16th AB-magnitude source with a flat spectrum, observed at a chosen 
    # sky position and time (used to compute background rates).
    source = SourceSpectrum(ConstFlux1D, amplitude=16. * u.ABmag)
    coord = SkyCoord(120.0, 15.0, unit=u.deg, frame="galactic")
    obstime = Time("2030-06-01 09:00:00")
    
    lss = LSS(
        source=source,
        coordinate=coord,
        obstime=obstime
    )
    lss.get_info()

If the coordinate or observation time are not set, they will default to values that produce a fairly typical sky background.

Perform ETC calculations
------------------------

The :class:`~uvex_lss_sim.uvex_lss_sim.LSS` has a number of functions that can be called to perform sensitivity calculations for the provided source, coordinate and time inputs. 

:func:`~uvex_lss_sim.uvex_lss_sim.get_snr` can be called either by specifying the number of standard-duration spectroscopy frames taken with UVEX (defined as 1800s exposures) or by explicitly defining an exposure time and number of frames taken.

.. code-block:: python

    snr_frame = lss.get_snr()
    print(f"LSS SNR in a single 1800s frame: {snr_frame}")
    
    snr_obs = lss.get_snr(exptime=900 * u.s, n_frames=2)
    print(f"LSS SNR in two 900s frames: {snr_obs}")

The reverse operation can be performed using :func:`~uvex_lss_sim.uvex_lss_sim.get_frames` to compute the number of 1800s exposures needed to reach the required depth, or :func:`~uvex_lss_sim.uvex_lss_sim.get_exposure` to get the exposure time of a single observation. A wavelength or list of wavelengths can be specified for these calculations.

.. code-block:: python

    frames = lss.get_frames(snr=20)
    print(f"Number of frames needed for SNR=20: {frames}")
    
    exptime = lss.get_exposure(snr=5, wave=[1200.,1500.] * u.Angstrom)
    print(f"Exposure time needed for SNR=5 at 1200 and 1500Å: {exptime}")

Multiple coordinates, observation times, and sources can be passed to the LSS at once. If any one of these properties has length 1, the same value will be used for all calculations. However, for any containing multiple entries, they must all have the same length so it is unambiguous which should be grouped together. For example, a single source object could be observed at three coordinates and three observation times (and three results will be provided by the above functions).

Setter functions allow setting different combinations of inputs, although will not allow an incompatible number to be set.

.. code-block:: python

   new_coord = SkyCoord([100.,120.,140.], [30.,15.,-40.], unit=u.deg, frame='galactic')
   new_obstime = Time(['2030-03-01','2030-04-01','2030-05-01'], scale='utc', format='iso')

   lss.set_coord(new_coord)
   lss.set_obstime(new_obstime)

Specify telescope version
-------------------------

The LSS Simulator will automatically use the most recent CALDB version in uvex_lss_sim/response_files, and a new version will be released each time there is a major update to the UVEX response files. In order to replicate old results, you may wish to specify a particular version of UVEX, using the :class:`~uvex_lss_sim.uvex_lss.UVEX_LSS` class.

.. code-block:: python
 
   from uvex_lss_sim.uvex_lss import UVEX_LSS
   uvex_old = UVEX_LSS(caldb='20261208_v1.0.0')
   
   lss_old = LSS(
       source=source,
       coordinate=coord,
       obstime=obstime,
       telescope=uvex_old
   )
   lss_old.get_info()

See the :doc:`api` reference for the full set of methods.
