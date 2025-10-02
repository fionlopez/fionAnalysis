import numpy as np
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u
from astropy.io import fits
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS



def get_cluster_properties(fits_path, detuid):
    """
    Retrieve the R200, R1500 radii (both in Mpc and kpc) and redshift
    for a galaxy cluster from a FITS catalog.

    Parameters
    ----------
    fits_path : str
        Path to the cluster catalog FITS file.
    detuid : str
        Unique cluster ID.

    Returns
    -------
    R200 : Quantity
        Cluster radius R200 in Mpc.
    R1500 : Quantity
        Cluster radius R1500 in Mpc.
    R200_kpc : float
        R200 converted to kpc.
    R1500_kpc : float
        R1500 converted to kpc.
    z : float
        Cluster redshift.
    """
    from astropy.io import fits
    import astropy.units as u

    R200 = calc_r200(fits_path, detuid)
    R1500 = calc_r1500(fits_path, detuid)

    #convert to kpc
    R200_kpc = R200.to(u.kpc).value
    R1500_kpc = R1500.to(u.kpc).value

    #get redshift
    data = fits.open(fits_path)[1].data
    z = data['BEST_Z'][np.where(data['DETUID'] == detuid)[0][0]]

    return R200, R1500, R200_kpc, R1500_kpc, z


def calc_r200(fits_path, detuid, H0=70, Om0=0.3):
    """
    Calculate R200 for a given cluster using its M500 value and redshift.

    Parameters
    ----------
    fits_path : str
        Path to the cluster catalog FITS file.
    detuid : str
        Cluster ID to look up in the catalog.
    H0 : float, optional
        Hubble constant (km/s/Mpc). Default is 70.
    Om0 : float, optional
        Matter density parameter. Default is 0.3.

    Returns
    -------
    R200 : Quantity
        Radius R200 [Mpc].
    """
    #load eROSITA catalog
    data = fits.open(fits_path)[1].data
    matches = np.where(data['DETUID'] == detuid)[0]
    if len(matches) == 0:
        raise ValueError(f"Cluster {detuid} not found in catalog.")
    idx = matches[0]

    #cosmology constant
    cosmo = FlatLambdaCDM(H0=H0, Om0=Om0)
    h = cosmo.H0.value / 100

    #extract values for this cluster from catalog
    M500 = data['M500'][idx] * 1e13 * u.Msun
    z = data['BEST_Z'][idx]

    #NFW mass profile
    def nfw_mass(c):
        return np.log(1 + c) - c / (1 + c)
        
    #Duffy+08 mass–concentration relation for \Delta=200
    def concentration_200(M200, z):
        return 5.71 * ((M200 / (2e12 / h * u.Msun))**(-0.084)) * (1 + z)**(-0.47)

    rho_c = cosmo.critical_density(z).to(u.Msun / u.Mpc**3)
    R500 = ((3 * M500) / (4 * np.pi * 500 * rho_c))**(1/3)
    R200 = R500 * 1.5
    M200 = (200 / 500) * M500 * (R200 / R500)**3

    for _ in range(50):
        c200 = concentration_200(M200, z)
        rs = ((3 * M200) / (4 * np.pi * 200 * rho_c))**(1/3) / c200
        x500 = (((3 * M500) / (4 * np.pi * 500 * rho_c))**(1/3)) / rs
        ratio = nfw_mass(x500) / nfw_mass(c200)
        M200_new = M500 / ratio
        if np.abs((M200_new - M200) / M200) < 1e-6:
            break
        M200 = M200_new

    R200 = ((3 * M200) / (4 * np.pi * 200 * rho_c))**(1/3)
    return R200



def calc_r1500(fits_path, detuid, H0=70, Om0=0.3):
    """
    Calculate R1500 for a given cluster using its M500 value and redshift.

    Parameters
    ----------
    fits_path : str
        Path to the cluster catalog FITS file.
    detuid : str
        Cluster ID to look up in the catalog.
    H0 : float, optional
        Hubble constant (km/s/Mpc). Default is 70.
    Om0 : float, optional
        Matter density parameter. Default is 0.3.

    Returns
    -------
    R1500 : Quantity
        Radius R1500 [Mpc].
    """
    #load eROSITA catalog
    data = fits.open(fits_path)[1].data
    matches = np.where(data['DETUID'] == detuid)[0]
    if len(matches) == 0:
        raise ValueError(f"Cluster {detuid} not found in catalog.")
    idx = matches[0]

    #cosmology constant
    cosmo = FlatLambdaCDM(H0=H0, Om0=Om0)
    h = cosmo.H0.value / 100

    #extract values for this cluster from catalog
    M500 = data['M500'][idx] * 1e13 * u.Msun
    z = data['BEST_Z'][idx]

    #NFW mass profile
    def nfw_mass(c):
        return np.log(1 + c) - c / (1 + c)

    #Duffy+08 mass–concentration relation for \Delta=1500
    def concentration_1500(M1500, z):
        return 5.71 * ((M1500 / (2e12 / h * u.Msun))**(-0.084)) * (1 + z)**(-0.47)

    rho_c = cosmo.critical_density(z).to(u.Msun / u.Mpc**3)
    R500 = ((3 * M500) / (4 * np.pi * 500 * rho_c))**(1/3)
    R1500 = R500 * (1500 / 500)**(-1/3) 
    M1500 = (1500 / 500) * M500 * (R1500 / R500)**3

    for _ in range(50):
        c1500 = concentration_1500(M1500, z)
        rs = ((3 * M1500) / (4 * np.pi * 1500 * rho_c))**(1/3) / c1500
        x500 = (((3 * M500) / (4 * np.pi * 500 * rho_c))**(1/3)) / rs
        ratio = nfw_mass(x500) / nfw_mass(c1500)
        M1500_new = M500 / ratio
        if np.abs((M1500_new - M1500) / M1500) < 1e-6:
            break
        M1500 = M1500_new

    R1500 = ((3 * M1500) / (4 * np.pi * 1500 * rho_c))**(1/3)
    return R1500



def radial_flux_profile(smoothed_image, wcs, ra_center, dec_center, radius, bin_width=5, plot=True):
    """
    Compute the radial flux profile of a 2D image around a given center.

    Parameters
    ----------
    smoothed_image : 2D array
        The smoothed image data.
    wcs : WCS
        World Coordinate System object from FITS header.
    ra_center, dec_center : float
        RA and Dec of the center in degrees.
    radius : float
        Radius (in pixels) within which to compute the profile.
    bin_width : float, optional
        Width of radial bins (pixels). Default is 5.
    plot : bool, optional
        Whether to plot the radial flux profile. Default is True.

    Returns
    -------
    radii : 1D array
        Radii (center of each bin) in pixels.
    mean_flux : 1D array
        Mean flux in each annulus.
    total_flux : float
        Total flux within the given radius.
    """
    #convert RA/Dec to pixel coordinates
    x_center, y_center = wcs.world_to_pixel(SkyCoord(ra_center*u.deg, dec_center*u.deg))

    y_indices, x_indices = np.indices(smoothed_image.shape)
    r = np.sqrt((x_indices - x_center)**2 + (y_indices - y_center)**2)

    #mask pixels within radius
    mask = r <= radius
    total_flux = np.sum(smoothed_image[mask])

    #radial bins
    annuli_edges = np.arange(0, radius + bin_width, bin_width)
    mean_flux = []
    for i in range(len(annuli_edges) - 1):
        annulus_mask = (r >= annuli_edges[i]) & (r < annuli_edges[i+1])
        mean_flux.append(np.mean(smoothed_image[annulus_mask]))

    #radii for plotting (center of each bin)
    radii = (annuli_edges[:-1] + annuli_edges[1:]) / 2

    if plot:
        plt.figure()
        plt.plot(radii, mean_flux, marker='o')
        plt.xlabel('Radius (pixels)')
        plt.ylabel('Mean Flux')
        plt.title('Radial Flux Profile')
        plt.grid(True)
        plt.show()

    return radii, mean_flux, total_flux
