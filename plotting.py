import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.ndimage import gaussian_filter
from astropy.wcs import WCS
from matplotlib.patches import Circle
from astropy.visualization import ZScaleInterval, ImageNormalize
from astropy.cosmology import Planck18 as cosmo
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.wcs.utils import skycoord_to_pixel


def plot_smoothed_flux_contours(smoothed_image, wcs, ra_center, dec_center,
                                radius, sigma=2, n_annuli=16, zoom_pix=30,
                                cmap='magma', show=True):
    """
    Generate smoothed radial flux profile contours over an image.

    Parameters
    ----------
    smoothed_image : 2D array
        Smoothed image data.
    wcs : WCS
        WCS object for the image.
    ra_center, dec_center : float
        RA and Dec of the center in degrees.
    radius : float
        Radius in pixels to compute the radial flux profile.
    sigma : float, optional
        Gaussian smoothing sigma. Default is 2.
    n_annuli : int, optional
        Number of annuli for radial profile. Default is 16.
    zoom_pix : float, optional
        Half-width/height in pixels around center for plotting. Default is 30.
    cmap : str, optional
        Colormap for the image. Default is 'magma'.
    show : bool, optional
        Whether to display the plot. Default is True.

    Returns
    -------
    smoothed_rpm : 2D array
        Smoothed radial profile map.
    total_flux : float
        Total flux within the specified radius.
    """
    x_center, y_center = wcs.world_to_pixel_values(ra_center, dec_center)
    y_indices, x_indices = np.indices(smoothed_image.shape)
    r = np.sqrt((x_indices - x_center)**2 + (y_indices - y_center)**2)

    #mask within radius
    mask = r <= radius
    flux_values = smoothed_image[mask]
    total_flux = np.sum(flux_values)

    #radial profile: mean flux in annuli
    annuli_edges = np.linspace(0, radius, n_annuli + 1)
    mean_flux = []
    for i in range(n_annuli):
        ann_mask = (r >= annuli_edges[i]) & (r < annuli_edges[i + 1])
        mean_flux.append(np.mean(smoothed_image[ann_mask]))

    radial_profile_map = np.full_like(smoothed_image, np.nan, dtype=float)
    for i in range(n_annuli):
        ann_mask = (r >= annuli_edges[i]) & (r < annuli_edges[i + 1])
        radial_profile_map[ann_mask] = mean_flux[i]

    fill_val = np.nanmin(radial_profile_map[np.isfinite(radial_profile_map)])
    temp_map = np.copy(radial_profile_map)
    temp_map[np.isnan(temp_map)] = fill_val

    smoothed_rpm = gaussian_filter(temp_map, sigma=sigma)

    masked_rpm = np.ma.masked_where(np.isnan(radial_profile_map), smoothed_rpm)

    fig, ax = plt.subplots(figsize=(8, 8))
    norm = ImageNormalize(smoothed_image, interval=ZScaleInterval())
    im = ax.imshow(smoothed_image, origin='lower', cmap=cmap, norm=norm)

    levels = np.linspace(np.nanmin(smoothed_rpm), np.nanmax(smoothed_rpm), 6)
    ax.contour(masked_rpm, levels=levels, colors='black', linewidths=1.2, alpha=0.8)

    ax.set_xlabel('X Pixel')
    ax.set_ylabel('Y Pixel')
    ax.set_xlim(x_center - zoom_pix, x_center + zoom_pix)
    ax.set_ylim(y_center - zoom_pix, y_center + zoom_pix)
    ax.set_title('Smoothed Image with Smoothed Radial Flux Profile Contours')
    fig.colorbar(im, ax=ax, label='Flux')

    if show:
        plt.show()
    else:
        plt.close(fig)

    return smoothed_rpm, total_flux





def plot_cluster_radii(image_path, ra_center, dec_center, R200_kpc, R1500_kpc, z,
                       width_deg=3.0, height_deg=3.0, cmap='inferno',
                       output_path=None, show=True):
    """
    Plot a FITS image with R200 and R1500 circles overlaid.

    Parameters
    ----------
    image_path : str
        Path to the FITS image.
    ra_center, dec_center : float
        RA and Dec of the cluster center in degrees.
    R200_kpc, R1500_kpc : float
        Radii in kpc for R200 and R1500.
    z : float
        Redshift of the cluster.
    width_deg, height_deg : float, optional
        Width and height of the plot region in degrees. Default 3 deg each.
    cmap : str, optional
        Colormap for the image. Default 'inferno'.
    output_path : str, optional
        If given, saves the figure to this path.
    show : bool, optional
        Whether to display the figure. Default True.

    Returns
    -------
    R200_deg, R1500_deg : float
        Angular radii in degrees for R200 and R1500.
    """
    with fits.open(image_path) as hdul:
        img_data = hdul[0].data
        img_header = hdul[0].header
    wcs = WCS(img_header)

    DA = cosmo.angular_diameter_distance(z).value  

    R200_deg = (R200_kpc / 1000.0) / DA * (180 / np.pi)
    R1500_deg = (R1500_kpc / 1000.0) / DA * (180 / np.pi)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection=wcs)

    #normalize with ZScale
    norm = ImageNormalize(img_data, interval=ZScaleInterval())
    im = ax.imshow(img_data, origin='lower', cmap=cmap, norm=norm)
    ax.set_xlabel("RA")
    ax.set_ylabel("Dec")

    ra_min = ra_center - width_deg / 2
    ra_max = ra_center + width_deg / 2
    dec_min = dec_center - height_deg / 2
    dec_max = dec_center + height_deg / 2

    c1 = SkyCoord(ra=ra_min * u.deg, dec=dec_min * u.deg)
    c2 = SkyCoord(ra=ra_max * u.deg, dec=dec_max * u.deg)
    x1, y1 = skycoord_to_pixel(c1, wcs)
    x2, y2 = skycoord_to_pixel(c2, wcs)
    ax.set_xlim(x1, x2)
    ax.set_ylim(y1, y2)

    
    fig.colorbar(im, ax=ax)

    circ_r200 = Circle((ra_center, dec_center), R200_deg, transform=ax.get_transform('world'),
                       edgecolor='white', facecolor='none', lw=2, label='R200')
    circ_r1500 = Circle((ra_center, dec_center), R1500_deg, transform=ax.get_transform('world'),
                        edgecolor='blue', facecolor='none', lw=2, label='R1500')
    ax.add_patch(circ_r200)
    ax.add_patch(circ_r1500)
    ax.legend()

    # Save or show figure
    if output_path:
        plt.savefig(output_path, dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)

    return R200_deg, R1500_deg


def plot_spectrum(pha_file, logy=False, title=None, save_path=None):
    """
    Plot counts vs detector channel for a PHA spectrum file.

    Parameters
    ----------
    pha_file : str
        Path to the PHA FITS file.
    logy : bool, optional
        If True, use a logarithmic y-axis. Default is False.
    title : str, optional
        Title for the plot. Default is the PHA file name.
    save_path : str, optional
        If provided, saves the plot to this path instead of showing it.
    """

    #load the spectrum
    with fits.open(pha_file) as pha:
        spec = pha['SPECTRUM'].data
        channels = spec['CHANNEL']  #detector channels
        counts = spec['COUNTS']     #counts in each channel

    plt.figure(figsize=(8, 5))
    plt.step(channels, counts, where='mid', color='darkorange', label='Spectrum')
    plt.xlabel('Channel')
    plt.ylabel('Counts')
    if logy:
        plt.yscale('log')
    plt.title(title if title else pha_file.split('/')[-1])
    plt.legend()
    plt.grid(alpha=0.3)

    #save or show
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Spectrum plot saved to {save_path}")
    else:
        plt.show()
    


    