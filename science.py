import os
import subprocess
import glob
import numpy as np
import astropy.units as u
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from astropy.table import Table
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
import pandas as pd
import matplotlib.pyplot as plt
from astropy.wcs.utils import skycoord_to_pixel
from astropy.cosmology import Planck18 as cosmo
from scipy.interpolate import interp1d
from fionAnalysis.utils import cluster_row, read_clusters_from_csv, EROSITAPaths, Cluster



def nfw_mass(c):
    """
    Dimensionless enclosed mass for an NFW halo

    """
    return np.log(1 + c) - c / (1 + c)




def concentration_duffy08(M, z, h):
    """
    Duffy et al. (2008) mass–concentration relation for Δ = 200
    (WMAP5 cosmology, median concentrations).

    Parameters
    ----------
    M : Quantity
        Halo mass [Msun]
    z : float
        Redshift
    h : float
        Hubble parameter

    Returns
    -------
    c : float
        Halo concentration
    """
    M_pivot = 2e12 / h * u.Msun
    return 5.71 * (M / M_pivot)**(-0.084) * (1 + z)**(-0.47)




def calc_rdelta(fits_path, detuid, delta, H0=70, Om0=0.3):
    """
    Calculate R_delta for a cluster using M500 and an NFW profile.

    Parameters
    ----------
    delta : int
        Overdensity with respect to the critical density (e.g. 200, 1500)

    Returns
    -------
    R_delta : Quantity
        Cluster radius [Mpc]
    """
    # Load eROSITA catalog
    row = cluster_row(fits_path, detuid)

    # Cosmology constant 
    cosmo = FlatLambdaCDM(H0=H0, Om0=Om0)

    # Hubble parameter
    h = cosmo.H0.value / 100

    # Extract M500 and redshift
    M500 = row['M500'] * 1e13 * u.Msun
    z = row['BEST_Z']

    #Critical density
    rho_c = cosmo.critical_density(z).to(u.Msun / u.Mpc**3)

    #Initial estimates
    R500 = ((3 * M500) / (4 * np.pi * 500 * rho_c))**(1/3)
    R_delta = R500 * (delta / 500)**(-1/3)
    M_delta = (delta / 500) * M500 * (R_delta / R500)**3

    # Since R200 and M200 depend on concentration but concentration depends
    # on M200. Loops until reaches convergence
    for _ in range(50):
        c = concentration_duffy08(M_delta, z, h)

        # Scale radius from NFW definition: r_s = R_delta / c_delta
        rs = ((3 * M_delta) / (4 * np.pi * delta * rho_c))**(1/3) / c
        
        # Ratio of enclosed masses at R500 and R200 for an NFW profile
        x500 = R500 / rs
        ratio = nfw_mass(x500) / nfw_mass(c)

        # Update mass using NFW mass ratio
        M_new = M500 / ratio

        # Relative change in mass 
        if np.abs((M_new - M_delta) / M_delta) < 1e-6:
            break

        M_delta = M_new

    # Final R_delta
    R_delta = ((3 * M_delta) / (4 * np.pi * delta * rho_c))**(1/3)
    return R_delta




def cluster_props(fits_path, detuid):
    """
    Retrieve the R200, R1500 radii (in Mpc and kpc) and redshift
    for a cluster from the FITS catalog provided

    Parameters
    ----------
    fits_path : str
        Path to the cluster catalog FITS file
    detuid : str
        Cluster ID

    Returns
    -------
    R200 : Quantity
        Cluster radius enclosing 200x critical density [Mpc]
    R1500 : Quantity
        Cluster radius enclosing 1500x critical density [Mpc]
    R200_kpc : float
        Cluster radius enclosing 1500x critical density [kpc]
    R1500_kpc : float
        R1500 converted to kpc
    z : float
        Cluster redshift
    """

    R200 = calc_rdelta(fits_path, detuid, delta=200)
    R1500 = calc_rdelta(fits_path, detuid, delta=1500)

    # Convert to kpc
    R200_kpc = R200.to(u.kpc).value
    R1500_kpc = R1500.to(u.kpc).value

    # Retrieve redshift
    data = fits.open(fits_path)[1].data
    z = data['BEST_Z'][np.where(data['DETUID'] == detuid)[0][0]]

    return R200, R1500, R200_kpc, R1500_kpc, z


def run_expmap(inputdatasets, templateimage, mergedmaps, emin=0.2, emax=2.0):
    """
    Run eSASS expmap to generate an exposure map from an event image.

    Parameters
    ----------
    inputdatasets : str
        Path to the input event dataset (event list file).
    templateimage : str
        Path to the input template image (e.g., evtool image).
    mergedmaps : str
        Path for the output exposure map.
    emin : float, optional
        Minimum energy bound in keV (default is 0.2).
    emax : float, optional
        Maximum energy bound in keV (default is 2.0).
    """

    cmd = (
        f'expmap inputdatasets="{inputdatasets}" '
        f'templateimage="{templateimage}" '
        f'mergedmaps="{mergedmaps}" '
        f'emin={emin} emax={emax} '
        f'withvignetting=NO withweights=NO'
    )
    
    print("Running command:")
    print(cmd)
    
    subprocess.run(cmd, shell=True, check=True)



def run_erbackmap(image, expimage, boxlist, detmask, emin, emax, out_bkgimage):
    """
    Run eSASS erbackmap with a inputted detection mask.

    Parameters
    ----------
    image : str
        Path to input xevent image (evtool image)
    expimage : str
        Path to exposure map
    boxlist : str
        Path to ERBOX boxlist file
    detmask : str
        Path to custom detection mask FITS
    emin : int or str
        Minimum energy (eV)
    emax : int or str
        Maximum energy (eV)
    out_bkgimage : str
        Output background map path
    """
    
    cmd = [
        "erbackmap",
        f"image={image}",
        f"expimage={expimage}",
        f"boxlist={boxlist}",
        f"detmask={detmask}",
        f"emin={emin}",
        f"emax={emax}",
        f"bkgimage={out_bkgimage}"
    ]
    
    print("Running:", " ".join(cmd))
    
    # Run SAS task
    subprocess.run(cmd, check=True)

    print(f"Background map created: {out_bkgimage}")





def run_erbox(
    images,
    boxlist,
    expimages,
    detmasks,
    emin="200",
    emax="10000",
    ecf="1.0",
    likemin="10"
):
    """
    Proper erbox call WITH exposure map + detection mask.
    """

    cmd = [
        "erbox",
        f"images={images}",
        f"boxlist={boxlist}",
        f"expimages={expimages}",
        f"detmasks={detmasks}",
        "expima_flag=Y",
        "detmask_flag=Y",
        "bkgima_flag=N",
        f"emin={emin}",
        f"emax={emax}",
        f"ecf={ecf}",
        f"likemin={likemin}"
    ]

    subprocess.run(cmd, check=True)
    print(f"Source list created: {boxlist}")




def run_ermask(expimage, detmask):
    """
    Create an eROSITA detector mask from an exposure map.

    This function runs the eSASS ``ermask`` task to generate a detector mask,
    which identifies valid detector regions for subsequent source detection
    and image analysis.

    Parameters
    ----------
    expimage : str
        Path to the input exposure map.

    detmask : str
        Path where the output detector mask will be written.

    Returns
    -------
    None
        The detector mask is written to disk.
    """
    cmd = [
        "ermask",
        f"expimage={expimage}",
        f"detmask={detmask}"
    ]
    subprocess.run(cmd, check=True)
    print(f"Detection mask created: {detmask}")




def neighboring_clusters(cluster_csv, catalog_fits):
    """
    Identify the nearest neighboring cluster for each target cluster.

    This function reads a list of target clusters from a CSV file, retrieves
    the physical properties of each cluster from the eROSITA catalog, computes
    the angular separation between every pair of clusters, and records the
    nearest neighboring cluster along with its separation and several derived
    radius quantities.

    Parameters
    ----------
    cluster_csv : str
        Path to the CSV file containing the target cluster list.

    catalog_fits : str
        Path to the eROSITA cluster catalog used to retrieve cluster
        properties such as R200 and redshift.

    Returns
    -------
    astropy.table.Table
        Table containing the original cluster information together with the
        nearest neighboring cluster, angular separation, redshift, R200, and
        additional derived radius values.
    """

    clusters = read_clusters_from_csv(cluster_csv)

    coords = SkyCoord(
        [c["ra"] for c in clusters] * u.deg,
        [c["dec"] for c in clusters] * u.deg
    )

    rows = []

    # Loop through each cluster and retrieve properties
    for i, cl in enumerate(clusters):
        # Use catalog FITS to find R200, R1500, and redshift
        R200, R1500, R200_kpc, R1500_kpc, z = cluster_props(
            catalog_fits, cl["detuid"]
        )

        # Calculate angular separation from this cluster to others
        sep = coords[i].separation(coords)
        #Make sure ignore the cluster itself, by setting self-separation to infinity
        sep[i] = np.inf * u.deg
        # Index of nearest cluster
        j = np.argmin(sep)
        # Save row with information
        rows.append({
            "name": cl["name"],
            "detuid": cl["detuid"],
            "ra": cl["ra"],
            "dec": cl["dec"],
            "z": z,
            "R200_kpc": R200_kpc,
            "nearest_cluster": clusters[j]["name"],
            "nearest_sep_arcmin": sep[j].to(u.arcmin).value,
            "R200_0p1": 0.1 * R200_kpc,
            "R200_0p2": 0.2 * R200_kpc,
            "R200_0p4": 0.4 * R200_kpc
        })

    return Table(rows)





def radial_surface_brightness(image, wcs, ra_center, dec_center, annuli_pix):
    """
    Compute mean surface brightness in concentric annuli using photutils.
    Input:
      - image: 2D array (counts or counts/sec per pixel)
      - wcs: WCS object for image
      - ra_center, dec_center: cluster center in degrees
      - annuli_pix: list of (inner_radius, outer_radius) in pixels
    Returns:
      - r_mid: array of annulus midpoints
      - sb_profile: array of mean surface brightness per annulus
    """

    # Import photutils for annulus photometry
    from photutils.aperture import CircularAnnulus, aperture_photometry
    from astropy.coordinates import SkyCoord
    from astropy.wcs.utils import skycoord_to_pixel
    import numpy as np


    # Convert RA/Dec of cluster center to pixel coordinates
    # cx, cy = floating-point pixel coordinates of cluster center
    cx, cy = skycoord_to_pixel(SkyCoord(ra_center, dec_center, unit="deg"), wcs)

    # Initialize lists to store:
    # r_mid = midpoint radius of each annulus
    # sb_profile = mean surface brightness in each annulus
    r_mid, sb_profile = [], []

    # Loop over each annulus defined by (rin, rout)
    for rin, rout in annuli_pix:

        # Define a circular annulus at cluster center with inner/outer radii
        ann = CircularAnnulus((cx, cy), r_in=rin, r_out=rout)

        # Perform aperture photometry: sum pixel values inside the annulus
        phot = aperture_photometry(image, ann)

        # Compute mean surface brightness = sum / number of pixels in annulus
        # phot['aperture_sum'][0] is total counts/sum of pixel values in annulus
        mean_sb = phot['aperture_sum'][0] / ann.area

        # Append midpoint radius of this annulus
        r_mid.append((rin + rout) / 2)

        # Append computed mean surface brightness
        sb_profile.append(mean_sb)

    # Convert lists to numpy arrays for convenience and return
    return np.array(r_mid), np.array(sb_profile)





def stack_sb_profiles(cluster_table, cluster_annuli, paths, output_csv,
                      jk_fraction=0.7, jk_iterations=500):
    """
    Stack exposure-corrected surface brightness profiles for multiple clusters.

    Parameters
    ----------
    cluster_table : list of objects
        Each cluster must have .name, .ra, .dec, .R200_kpc, .z
    cluster_annuli : dict
        Annuli definitions (in arcmin) per cluster.
    paths : EROSITAPaths
        Paths to data/images.
    output_csv : str
        Output CSV file to save individual cluster SB profiles.
    """
    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

    all_profiles = []
    rows = []
    r_grid = None

    for i, cl in enumerate(cluster_table):
        print(f"Processing {i+1}/{len(cluster_table)}: {cl.name}")

        # Paths
        image_file = os.path.join(paths.image_root, f"{cl.name}_mosaic.fits")
        expmap_file = os.path.join(paths.image_root, f"{cl.name}_mosaic_expmap.fits")

        # Load images
        with fits.open(image_file) as hdul:
            counts = hdul[0].data
            wcs = WCS(hdul[0].header)

        with fits.open(expmap_file) as hdul:
            exposure = hdul[0].data

        # Exposure-corrected image
        image_corr = counts / exposure
        image_corr[~np.isfinite(image_corr)] = np.nan

        # Pixel scale
        pixscale = np.abs(wcs.wcs.cdelt[0]) * u.deg

        # Convert R200_kpc → pixels
        DA = cosmo.angular_diameter_distance(cl.z)
        theta_r200 = (cl.R200_kpc * u.kpc / DA).to(u.deg)
        R200_pix = (theta_r200 / pixscale).value

        # Annuli for this cluster (arcmin → deg → pixels)
        annuli_deg = cluster_annuli[cl.name]
        annuli_pix = [(rin/60./pixscale.value, rout/60./pixscale.value) for rin, rout in annuli_deg]

        # Compute SB profile
        r_pix, sb_profile = radial_surface_brightness(
            image=image_corr,
            wcs=wcs,
            ra_center=cl.ra,
            dec_center=cl.dec,
            annuli_pix=annuli_pix
        )

        r_over_r200 = r_pix / R200_pix
        if r_grid is None:
            r_grid = r_over_r200

        all_profiles.append(sb_profile)

        # Save per-cluster SB
        for rfrac, sb_val in zip(r_over_r200, sb_profile):
            rows.append({
                "cluster": cl.name,
                "r_over_r200": rfrac,
                "surface_brightness": sb_val,
                "R200_kpc": cl.R200_kpc,
                "nearest_cluster": getattr(cl, "nearest_cluster", ""),
                "nearest_sep_arcmin": getattr(cl, "nearest_sep_arcmin", np.nan)
            })

    # Save CSV
    Table(rows).write(output_csv, format="csv", overwrite=True)

    # Convert to array for stacking
    sb_array = np.array(all_profiles)
    sb_mean = np.nanmean(sb_array, axis=0)

    # Jackknife errors
    n_clusters = sb_array.shape[0]
    if n_clusters < 2:
        sb_jk_std = np.zeros_like(sb_mean)
    else:
        n_jk = max(1, int(jk_fraction * n_clusters))
        jk_samples = []
        for _ in range(jk_iterations):
            idx = np.random.choice(n_clusters, size=n_jk, replace=False)
            jk_samples.append(np.nanmean(sb_array[idx, :], axis=0))
        sb_jk_std = np.nanstd(jk_samples, axis=0)

    return r_grid, sb_mean, sb_jk_std





def stack_sb_profiles_bgsub(cluster_table, cluster_annuli, paths, output_csv,
                            jk_fraction=0.7, jk_iterations=500):
    """
    Stack surface brightness profiles for multiple clusters,
    subtracting background (without exposure correction).
    """
    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

    all_profiles = []
    rows = []
    r_grid = None

    for i, cl in enumerate(cluster_table):
        print(f"Processing {i+1}/{len(cluster_table)}: {cl.name}")

        # Paths
        image_file = os.path.join(paths.image_root, f"{cl.name}_mosaic.fits")
        bgd_prefix = os.path.join(paths.output_root, cl.name, "bgd_")

        # Load image
        with fits.open(image_file) as hdul:
            image = hdul[0].data
            wcs = WCS(hdul[0].header)

        # Pixel scale
        pixscale = np.abs(wcs.wcs.cdelt[0]) * u.deg

        # Convert R200_kpc to pixels
        DA = cosmo.angular_diameter_distance(cl.z)  # Mpc
        theta_r200 = np.degrees((cl.R200_kpc * u.kpc / DA.to(u.kpc)).value)
        R200_pix = (theta_r200 / pixscale).value

        # Annuli for this cluster (arcmin to deg to pixels)
        annuli_deg = cluster_annuli[cl.name]

        min_pix_width = 1.0
        annuli_pix = []
        for rin_frac, rout_frac in cluster_annuli[cl.name]:
            rin_pix = rin_frac * R200_pix
            rout_pix = rout_frac * R200_pix
            # ensure at least 1 pixel width
            if rout_pix - rin_pix < 1.0:
                rout_pix = rin_pix + 1.0
            annuli_pix.append((rin_pix, rout_pix))

        print(f"{cl.name}: R200_pix={R200_pix:.2f}, annuli_pix={annuli_pix}")

        # Compute SB profile
        r_pix, sb_profile = radial_surface_brightness(
            image=image,
            wcs=wcs,
            ra_center=cl.ra,
            dec_center=cl.dec,
            annuli_pix=annuli_pix
        )

        # Background subtraction 
        bkg_counts_per_pix = read_bgd_counts_per_pixel(bgd_prefix)
        sb_profile_bgsub = sb_profile - bkg_counts_per_pix

        r_over_r200 = r_pix / R200_pix
        if r_grid is None:
            r_grid = r_over_r200

        all_profiles.append(sb_profile_bgsub)

        # Save per cluster SB
        for rfrac, sb_val in zip(r_over_r200, sb_profile_bgsub):
            rows.append({
                "cluster": cl.name,
                "r_over_r200": rfrac,
                "surface_brightness": sb_val,
                "R200_kpc": cl.R200_kpc,
                "nearest_cluster": getattr(cl, "nearest_cluster", ""),
                "nearest_sep_arcmin": getattr(cl, "nearest_sep_arcmin", np.nan)
            })

    # Save CSV
    Table(rows).write(output_csv, format="csv", overwrite=True)

    # Convert to array for stacking
    sb_array = np.array(all_profiles)
    sb_mean = np.nanmean(sb_array, axis=0)

    # Jackknife errors
    n_clusters = sb_array.shape[0]
    if n_clusters < 2:
        sb_jk_std = np.zeros_like(sb_mean)
    else:
        n_jk = max(1, int(jk_fraction * n_clusters))
        jk_samples = []
        for _ in range(jk_iterations):
            idx = np.random.choice(n_clusters, size=n_jk, replace=False)
            jk_samples.append(np.nanmean(sb_array[idx, :], axis=0))
        sb_jk_std = np.nanstd(jk_samples, axis=0)

    return r_grid, sb_mean, sb_jk_std




def read_bgd_counts_per_pixel(bgd_prefix):
    """
    Read all background spectra for a cluster and return
    mean counts per pixel (ignoring exposure).
    Only includes TMs that exist; prints which TMs are used.
    """
    bgd_files = glob.glob(bgd_prefix + "*_BackgrSpec_*.fits")
    if len(bgd_files) == 0:
        print(f"WARNING: No background spectra found for prefix {bgd_prefix}")
        return 0.0

    counts_list = []
    used_tms = []

    for pha_file in bgd_files:
        # Extract TM number from filename
        tm_num = None
        fname = pha_file.split(os.sep)[-1]
        import re
        m = re.search(r"bgd_(\d+)_BackgrSpec", fname)
        if m:
            tm_num = int(m.group(1))
        
        with fits.open(pha_file) as hdul:
            counts = hdul[1].data['COUNTS']       #counts per channel
            npix = hdul[1].header.get('AREAPIX', 1)
            
            if npix <= 0:
                print(f"Skipping {fname}: invalid npix ({npix})")
                continue

            counts_per_pix = counts.sum() / npix
            counts_list.append(counts_per_pix)

            if tm_num is not None:
                used_tms.append(tm_num)

    if len(counts_list) == 0:
        print(f"WARNING: No valid background counts found for prefix {bgd_prefix}")
        return 0.0

    mean_counts_per_pix = np.mean(counts_list)
    print(f"Used TMs for {bgd_prefix}: {sorted(used_tms)} → counts/pix = {mean_counts_per_pix:.3e}")
    return mean_counts_per_pix


def rebin_image(img, factor):
    """
    Rebin a 2D image by summing groups of neighboring pixels.

    This function reduces the spatial resolution of an image by dividing it
    into non-overlapping blocks of equal size and summing the pixel values
    within each block. Any pixels that do not fit into a complete block are
    discarded.

    Parameters
    ----------
    img : numpy.ndarray
        Two-dimensional image to be rebinned.

    factor : int
        Linear rebinning factor. Each output pixel represents the sum of a
        ``factor × factor`` block of input pixels.

    Returns
    -------
    numpy.ndarray
        Rebinned image.
    """
    h, w = img.shape
    img = img[:(h // factor) * factor, :(w // factor) * factor]

    return img.reshape(
        img.shape[0] // factor,
        factor,
        img.shape[1] // factor,
        factor
    ).sum(axis=(1, 3))


def match_shapes(a, b, c):
    """
    Trim multiple images to a common shape.

    This function crops three two-dimensional arrays to the smallest common
    dimensions so that they can be combined or analyzed together.

    Parameters
    ----------
    a, b, c : numpy.ndarray
        Two-dimensional arrays to be matched in size.

    Returns
    -------
    tuple of numpy.ndarray
        Cropped versions of the input arrays with identical dimensions.
    """
    h = min(a.shape[0], b.shape[0], c.shape[0])
    w = min(a.shape[1], b.shape[1], c.shape[1])
    return a[:h, :w], b[:h, :w], c[:h, :w]


def stacked_sb_profile(
    cluster_table,
    image_root,
    output_root,
    common_r=np.linspace(0.0, 1.0, 60),
    bin_factor=8,
    nbins=50,
):
    """
    Compute a stacked X-ray surface brightness profile for a sample of clusters.

    This function loads the counts image, exposure map, and background map for
    each cluster, computes an exposure-corrected surface brightness profile,
    interpolates each profile onto a common radial grid normalized by R200,
    and averages the individual profiles to produce a stacked surface
    brightness profile for the cluster sample.

    Parameters
    ----------
    cluster_table : astropy.table.Table
        Table containing the cluster properties, including the cluster name,
        sky coordinates, redshift, and R200.

    image_root : str
        Directory containing the mosaic images and exposure maps.

    output_root : str
        Directory containing the background maps for each cluster.

    common_r : numpy.ndarray, optional
        Common radial grid (in units of R200) onto which all individual
        profiles are interpolated before stacking.

    bin_factor : int, optional
        Factor by which the images are spatially rebinned prior to computing
        radial profiles.

    nbins : int, optional
        Number of radial bins used to construct each individual surface
        brightness profile.

    Returns
    -------
    tuple
        A tuple containing

        - common_r : numpy.ndarray
            Common normalized radial grid.

        - stacked_signal : numpy.ndarray
            Mean exposure-corrected signal profile.

        - stacked_background : numpy.ndarray
            Mean exposure-corrected background profile.

        - stacked_sb : numpy.ndarray
            Mean background-subtracted surface brightness profile.

        - stacked_counts : numpy.ndarray
            Mean counts profile.

        - sb_err : numpy.ndarray
            Estimated statistical uncertainty on the stacked surface
            brightness profile.
    """

    all_signal_profiles = []
    all_background_profiles = []
    all_counts_profiles = []

    for cl in cluster_table:

        name = cl["name"]

        try:
            image_file = os.path.join(image_root, f"{name}_mosaic.fits")
            exp_file = os.path.join(image_root, f"{name}_mosaic_expmap.fits")
            outdir = os.path.join(output_root, name)
            bkg_map_file = os.path.join(outdir, f"{name}_bkgmap.fits")

            if not (os.path.exists(image_file) and os.path.exists(exp_file)):
                continue
            if not os.path.exists(bkg_map_file):
                continue

            with fits.open(image_file) as hdul:
                counts = hdul[0].data.astype(float)
                wcs = WCS(hdul[0].header)

            with fits.open(exp_file) as hdul:
                exposure = hdul[0].data.astype(float)

            with fits.open(bkg_map_file) as hdul:
                background = hdul[0].data.astype(float)

            counts[~np.isfinite(counts)] = 0
            exposure[~np.isfinite(exposure)] = 0
            background[~np.isfinite(background)] = 0

            h = min(counts.shape[0], exposure.shape[0], background.shape[0])
            w = min(counts.shape[1], exposure.shape[1], background.shape[1])

            counts = counts[:h, :w]
            exposure = exposure[:h, :w]
            background = background[:h, :w]

            counts = counts[:(h//bin_factor)*bin_factor, :(w//bin_factor)*bin_factor]
            exposure = exposure[:(h//bin_factor)*bin_factor, :(w//bin_factor)*bin_factor]
            background = background[:(h//bin_factor)*bin_factor, :(w//bin_factor)*bin_factor]

            counts = counts.reshape(h//bin_factor, bin_factor, w//bin_factor, bin_factor).sum(axis=(1,3))
            exposure = exposure.reshape(h//bin_factor, bin_factor, w//bin_factor, bin_factor).sum(axis=(1,3))
            background = background.reshape(h//bin_factor, bin_factor, w//bin_factor, bin_factor).sum(axis=(1,3))

            pixel_scale_deg = np.mean(np.abs(wcs.pixel_scale_matrix.diagonal()))
            pixel_scale_arcsec = pixel_scale_deg * 3600.0
            pixel_area_arcsec2 = (pixel_scale_arcsec * bin_factor) ** 2

            center = SkyCoord(cl["ra"], cl["dec"], unit="deg")
            cx_full, cy_full = skycoord_to_pixel(center, wcs)

            cx = (cx_full + 0.5) / bin_factor - 0.5
            cy = (cy_full + 0.5) / bin_factor - 0.5

            yy, xx = np.indices(counts.shape)
            rr_pix = np.sqrt((xx - cx)**2 + (yy - cy)**2)

            rr_arcsec = rr_pix * pixel_scale_arcsec * bin_factor
            DA = cosmo.angular_diameter_distance(cl["z"]).to("kpc").value
            rr_norm = (rr_arcsec / 206265.0 * DA) / cl["R200_kpc"]

            valid = exposure > 0
            if np.sum(valid) == 0:
                continue

            count_rate = np.where(valid, counts / (exposure * pixel_area_arcsec2), np.nan)
            bkg_rate = np.where(valid, background / (exposure * pixel_area_arcsec2), np.nan)

            edges = np.linspace(0.0, 1.0, nbins)

            signal_profile, background_profile, counts_profile, rmid = [], [], [], []

            for i in range(len(edges) - 1):

                mask = (rr_norm >= edges[i]) & (rr_norm < edges[i + 1]) & valid

                if np.sum(mask) < 5:
                    continue

                signal_profile.append(np.nanmean(count_rate[mask]))
                background_profile.append(np.nanmean(bkg_rate[mask]))
                counts_profile.append(np.nansum(counts[mask]))
                rmid.append((edges[i] + edges[i + 1]) / 2)

            if len(rmid) < 5:
                continue

            rmid = np.array(rmid)

            f_signal = interp1d(rmid, signal_profile, bounds_error=False, fill_value=np.nan)
            f_bkg = interp1d(rmid, background_profile, bounds_error=False, fill_value=np.nan)
            f_counts = interp1d(rmid, counts_profile, bounds_error=False, fill_value=np.nan)

            all_signal_profiles.append(f_signal(common_r))
            all_background_profiles.append(f_bkg(common_r))
            all_counts_profiles.append(f_counts(common_r))

        except Exception as e:
            print(f"FAILED: {name}")
            print(e)

    all_signal_profiles = np.array(all_signal_profiles)
    all_background_profiles = np.array(all_background_profiles)
    all_counts_profiles = np.array(all_counts_profiles)

    if len(all_signal_profiles) == 0:
        return common_r, np.nan, np.nan, np.nan, np.nan


    stacked_signal = np.nanmean(all_signal_profiles, axis=0)
    stacked_background = np.nanmean(all_background_profiles, axis=0)

    stacked_counts = np.nanmean(all_counts_profiles, axis=0)
    stacked_counts_safe = np.where(stacked_counts > 0, stacked_counts, np.nan)

    stacked_sb = stacked_signal - stacked_background

    sb_err = stacked_signal / np.sqrt(stacked_counts_safe)

    return common_r, stacked_signal, stacked_background, stacked_sb, stacked_counts, sb_err 






def stacked_sb_profile_reg(
    cluster_table,
    image_root,
    output_root,
    region_mask_func=None,
    common_r=np.linspace(0.0, 1.0, 60),
    bin_factor=8,
    nbins=50,
):
    """
    Compute a stacked X-ray surface brightness profile for a selected spatial
    region within a sample of clusters.

    This function follows the same procedure as ``stacked_sb_profile`` but
    allows the analysis to be restricted to user-defined spatial regions
    through a masking function. The counts image, exposure map, and background
    map are loaded for each cluster, exposure-corrected surface brightness
    profiles are computed within the selected region, interpolated onto a
    common radial grid normalized by R200, and averaged to produce a stacked
    surface brightness profile.

    Parameters
    ----------
    cluster_table : astropy.table.Table
        Table containing the cluster properties, including the cluster name,
        sky coordinates, redshift, and R200.

    image_root : str
        Directory containing the mosaic images and exposure maps.

    output_root : str
        Directory containing the background maps for each cluster.

    region_mask_func : callable, optional
        Function that returns a boolean mask selecting the pixels to include
        in the profile calculation. The function is called as

        ``region_mask_func(xx, yy, rr_norm, cl, cx, cy)``

        where ``xx`` and ``yy`` are pixel coordinate grids, ``rr_norm`` is
        the radius normalized by R200, ``cl`` is the current cluster, and
        ``cx`` and ``cy`` are the cluster center coordinates in pixel units.
        If None, all pixels are included.

    common_r : numpy.ndarray, optional
        Common radial grid (in units of R200) onto which all individual
        profiles are interpolated before stacking.

    bin_factor : int, optional
        Factor by which the images are spatially rebinned prior to computing
        radial profiles.

    nbins : int, optional
        Number of radial bins used to construct each individual surface
        brightness profile.

    Returns
    -------
    tuple
        A tuple containing

        - common_r : numpy.ndarray
            Common normalized radial grid.

        - stacked_signal : numpy.ndarray
            Mean exposure-corrected signal profile.

        - stacked_background : numpy.ndarray
            Mean exposure-corrected background profile.

        - stacked_sb : numpy.ndarray
            Mean background-subtracted surface brightness profile.

        - stacked_counts : numpy.ndarray
            Mean counts profile.

        - sb_err : numpy.ndarray
            Estimated statistical uncertainty on the stacked surface
            brightness profile.
    """

    all_signal_profiles = []
    all_background_profiles = []
    all_counts_profiles = []

    for cl in cluster_table:

        name = cl["name"]

        try:
            image_file = os.path.join(image_root, f"{name}_mosaic.fits")
            exp_file = os.path.join(image_root, f"{name}_mosaic_expmap.fits")
            outdir = os.path.join(output_root, name)
            bkg_map_file = os.path.join(outdir, f"{name}_bkgmap.fits")

            if not (os.path.exists(image_file) and os.path.exists(exp_file)):
                continue
            if not os.path.exists(bkg_map_file):
                continue

            with fits.open(image_file) as hdul:
                counts = hdul[0].data.astype(float)
                wcs = WCS(hdul[0].header)

            with fits.open(exp_file) as hdul:
                exposure = hdul[0].data.astype(float)

            with fits.open(bkg_map_file) as hdul:
                background = hdul[0].data.astype(float)

            counts[~np.isfinite(counts)] = 0
            exposure[~np.isfinite(exposure)] = 0
            background[~np.isfinite(background)] = 0

            h = min(counts.shape[0], exposure.shape[0], background.shape[0])
            w = min(counts.shape[1], exposure.shape[1], background.shape[1])

            counts = counts[:h, :w]
            exposure = exposure[:h, :w]
            background = background[:h, :w]

            counts = counts[:(h//bin_factor)*bin_factor, :(w//bin_factor)*bin_factor]
            exposure = exposure[:(h//bin_factor)*bin_factor, :(w//bin_factor)*bin_factor]
            background = background[:(h//bin_factor)*bin_factor, :(w//bin_factor)*bin_factor]

            counts = counts.reshape(h//bin_factor, bin_factor, w//bin_factor, bin_factor).sum(axis=(1,3))
            exposure = exposure.reshape(h//bin_factor, bin_factor, w//bin_factor, bin_factor).sum(axis=(1,3))
            background = background.reshape(h//bin_factor, bin_factor, w//bin_factor, bin_factor).sum(axis=(1,3))

            pixel_scale_deg = np.mean(np.abs(wcs.pixel_scale_matrix.diagonal()))
            pixel_scale_arcsec = pixel_scale_deg * 3600.0
            pixel_area_arcsec2 = (pixel_scale_arcsec * bin_factor) ** 2

            center = SkyCoord(cl["ra"], cl["dec"], unit="deg")
            cx_full, cy_full = skycoord_to_pixel(center, wcs)

            cx = (cx_full + 0.5) / bin_factor - 0.5
            cy = (cy_full + 0.5) / bin_factor - 0.5

            yy, xx = np.indices(counts.shape)
            rr_pix = np.sqrt((xx - cx)**2 + (yy - cy)**2)

            rr_arcsec = rr_pix * pixel_scale_arcsec * bin_factor
            DA = cosmo.angular_diameter_distance(cl["z"]).to("kpc").value
            rr_norm = (rr_arcsec / 206265.0 * DA) / cl["R200_kpc"]


            if region_mask_func is None:
                region_mask = np.ones_like(rr_norm, dtype=bool)
            else:
                region_mask = region_mask_func(
                    xx,
                    yy,
                    rr_norm,
                    cl,
                    cx,
                    cy
                )

            valid = exposure > 0
            if np.sum(valid) == 0:
                continue

            count_rate = np.where(valid, counts / (exposure * pixel_area_arcsec2), np.nan)
            bkg_rate = np.where(valid, background / (exposure * pixel_area_arcsec2), np.nan)

            edges = np.linspace(0.0, 1.0, nbins)

            signal_profile, background_profile, counts_profile, rmid = [], [], [], []

            for i in range(len(edges) - 1):

                mask = (
                    (rr_norm >= edges[i])
                    & (rr_norm < edges[i + 1])
                    & valid
                    & region_mask
                )

                if np.sum(mask) < 5:
                    continue

                signal_profile.append(np.nanmean(count_rate[mask]))
                background_profile.append(np.nanmean(bkg_rate[mask]))
                counts_profile.append(np.nansum(counts[mask]))
                rmid.append((edges[i] + edges[i + 1]) / 2)

            if len(rmid) < 5:
                continue

            rmid = np.array(rmid)

            f_signal = interp1d(rmid, signal_profile, bounds_error=False, fill_value=np.nan)
            f_bkg = interp1d(rmid, background_profile, bounds_error=False, fill_value=np.nan)
            f_counts = interp1d(rmid, counts_profile, bounds_error=False, fill_value=np.nan)

            all_signal_profiles.append(f_signal(common_r))
            all_background_profiles.append(f_bkg(common_r))
            all_counts_profiles.append(f_counts(common_r))

        except Exception as e:
            print(f"FAILED: {name}")
            print(e)

    all_signal_profiles = np.array(all_signal_profiles)
    all_background_profiles = np.array(all_background_profiles)
    all_counts_profiles = np.array(all_counts_profiles)

    if len(all_signal_profiles) == 0:
        return common_r, np.nan, np.nan, np.nan, np.nan


    stacked_signal = np.nanmean(all_signal_profiles, axis=0)
    stacked_background = np.nanmean(all_background_profiles, axis=0)

    stacked_counts = np.nanmean(all_counts_profiles, axis=0)
    stacked_counts_safe = np.where(stacked_counts > 0, stacked_counts, np.nan)

    stacked_sb = stacked_signal - stacked_background

    sb_err = stacked_signal / np.sqrt(stacked_counts_safe)

    return common_r, stacked_signal, stacked_background, stacked_sb, stacked_counts, sb_err 



def stack_events_simple(voxel_table, event_radius_arcmin=20):
    """
    Stack X-ray events from multiple filament voxels into a single 2D image.

    Each voxel is treated as the center of a cutout. Event coordinates are
    converted into angular offsets relative to the voxel center, binned into
    a common image grid, and summed across all voxels. The final stacked image
    is normalized by the number of voxels.

    Parameters
    ----------
    voxel_table : astropy.table.Table
        Table containing the filament voxel positions and corresponding
        event files. The table must include the columns:
        'ra', 'dec', and 'event_file'.

    event_radius_arcmin : float, optional
        Half-width of the stacked image in arcminutes. Events within
        ±event_radius_arcmin of each voxel center are included.
        Default is 20 arcmin.

    Returns
    -------
    numpy.ndarray
        Two-dimensional stacked event image, averaged over all voxels.
    """

    cut = event_radius_arcmin / 60.0  # degrees

    # bin size for stacked image
    npix = 100
    stack = np.zeros((npix, npix))

    for v in voxel_table:

        ra0 = v["ra"]
        dec0 = v["dec"]
        evtfile = v["event_file"]

        try:
            with fits.open(evtfile) as hdul:
                data = hdul[1].data
                ra = data["RA"]
                dec = data["DEC"]

            # angular offsets (small-angle approx)
            dx = (ra - ra0) * np.cos(np.deg2rad(dec0))
            dy = (dec - dec0)

            dx *= 60.0   # deg to arcmin
            dy *= 60.0

            # histogram stack
            img, _, _ = np.histogram2d(
                dx,
                dy,
                bins=npix,
                range=[[-event_radius_arcmin, event_radius_arcmin],
                       [-event_radius_arcmin, event_radius_arcmin]],
            )

            stack += img

        except Exception as e:
            print("fail:", evtfile, e)

    return stack / len(voxel_table)




def stack_profile(coords, evtfile,
                  max_radius_arcmin=20,
                  nbins=20):
    """
    Create a stacked radial surface-brightness profile from X-ray
    events centered on a list of sky positions.

    Parameters
    ----------
    coords : iterable
        List of (RA, Dec) coordinate pairs in degrees.

    evtfile : str
        Path to the FITS event file containing photon positions
        stored in the RA and DEC columns.

    max_radius_arcmin : float, optional
        Maximum radius of the profile in arcminutes.

    nbins : int, optional
        Number of radial bins in the profile.

    Returns
    -------
    rcent : ndarray
        Radial bin centers in arcminutes.

    surface_brightness : ndarray
        Average counts per arcmin² per target.
    """

    # ---------------------------------------------------------
    # Define radial bins.
    #
    # Example:
    #   max_radius_arcmin = 20
    #   nbins = 20
    #
    # gives bins:
    #   0-1 arcmin
    #   1-2 arcmin
    #   ...
    #   19-20 arcmin
    # ---------------------------------------------------------
    rbins = np.linspace(
        0,
        max_radius_arcmin,
        nbins + 1
    )

    # store total counts accumulated from all targets
    total_counts = np.zeros(nbins)

    # read all X-ray photon coordinates from the event file
    # each row corresponds to an individual detected photon
    with fits.open(evtfile) as hdul:

        data = hdul[1].data

        ra_evt = data["RA"]
        dec_evt = data["DEC"]

    # loop over every target coordinate
    # each target is treated as the center of a stack
    for ra0, dec0 in coords:

        # compute angular offsets from the current target
        dx = (ra_evt - ra0) * np.cos(np.deg2rad(dec0))
        dy = dec_evt - dec0

        # convert degrees to arcminutes
        dx *= 60.0
        dy *= 60.0

        # compute radial distance of every photon from the
        # current target center.
        #
        # r = sqrt(dx² + dy²)
        r = np.sqrt(dx**2 + dy**2)

        # count photons in each radial bin
        counts, _ = np.histogram(
            r,
            bins=rbins
        )

        # add to the running stack
        total_counts += counts

    # average counts profile per target
    avg_counts = total_counts / len(coords)

    # compute area of each annulus.
    # area = π(r_outer² - r_inner²)
    # units: arcmin²
    annulus_area = np.pi * (
        rbins[1:]**2 -
        rbins[:-1]**2
    )

    # convert counts to counts per unit area to get
    # stacked surface-brightness profile
    surface_brightness = avg_counts / annulus_area

    # radial bin centers
    rcent = 0.5 * (
        rbins[:-1] +
        rbins[1:]
    )

    return rcent, surface_brightness



def stack_events_with_r200_cut(voxel_table):
    """
    Stack X-ray events from multiple clusters after normalizing each image to
    its individual R200 radius.

    Each cluster is converted into a common coordinate system where the stacked
    image spans ±R200. Photon events are binned into a 2D histogram, masked to
    include only the region within R200, and combined into an average stacked
    image. A normalization map is used so that each pixel is averaged only over
    the clusters that contribute to it.

    Parameters
    ----------
    voxel_table : astropy.table.Table
        Table containing one row per cluster. The table must include the
        following columns:
        - 'ra' : cluster right ascension (degrees)
        - 'dec' : cluster declination (degrees)
        - 'event_file' : path to the event FITS file
        - 'r200_arcmin' : angular R200 radius (arcminutes)

    Returns
    -------
    stack : numpy.ndarray
        Mean stacked event image after averaging over all contributing
        clusters.

    stack_n : numpy.ndarray
        Normalization map giving the number of clusters contributing to each
        pixel in the stacked image.

    stack_sum : numpy.ndarray
        Sum of the masked event images before normalization.

    n_files_used : int
        Number of event files successfully processed.

    pixel_area : float
        Area of one pixel in the stacked image, in square arcminutes.
    """

    # define size of each stacked image (100 x 100 pixels)
    npix = 100

    # initialize array to accumulate summed counts across all clusters
    stack_sum = np.zeros((npix, npix))

    # initialize array to count how many clusters contribute to each pixel
    stack_n = np.zeros((npix, npix))

    # counter for number of successfully processed event files
    n_files_used = 0

    # counter for total number of photon events read from all files
    total_events = 0

    print("Rows received by stack_events_with_r200_cut:", len(voxel_table))

    # loop over each voxel entry (each cluster-event file pair)
    for v in voxel_table:

        # cluster center right ascension
        ra0 = v["ra"]

        # cluster center declination
        dec0 = v["dec"]

        # path to event file for this cluster
        evtfile = v["event_file"]

        # angular size of r200 for this cluster in arcminutes
        r200_arcmin = v["r200_arcmin"]

        if (
            not np.isfinite(r200_arcmin)
            or r200_arcmin <= 0
        ):
            print("Skipping invalid R200:", r200_arcmin)
            continue

        try:
            # open fits file
            with fits.open(evtfile) as hdul:

                # extract event table from first extension
                data = hdul[1].data

                # extract photon right ascension values
                ra = data["RA"]

                # extract photon declination values
                dec = data["DEC"]

            # accumulate total number of photons processed
            total_events += len(ra)

            # compute angular offset in RA direction relative to cluster center
            dx = (
                (ra - ra0)
                * np.cos(np.deg2rad(dec0))
            )

            # compute angular offset in declination direction
            dy = dec - dec0

            # convert degree offsets into arcminutes
            dx *= 60.0
            dy *= 60.0

            # bin photon counts into a 2d histogram scaled to r200 extent
            img, xedges, yedges = np.histogram2d(
                dx,
                dy,
                bins=npix,
                range=[[-r200_arcmin, r200_arcmin],
                       [-r200_arcmin, r200_arcmin]],
            )

            dx_pix = xedges[1] - xedges[0]
            dy_pix = yedges[1] - yedges[0]
            pixel_area = dx_pix * dy_pix

            # compute bin center positions in x direction
            x = (xedges[:-1] + xedges[1:]) / 2

            # compute bin center positions in y direction
            y = (yedges[:-1] + yedges[1:]) / 2

            # create 2d coordinate grid of pixel centers
            xx, yy = np.meshgrid(x, y, indexing="ij")

            # compute radial distance of each pixel from cluster center
            r = np.sqrt(xx**2 + yy**2)

            # create circular mask selecting only region inside r200
            mask = r <= r200_arcmin

            # apply r200 mask so only physically relevant region is kept
            img *= mask

            # add this cluster's counts into stacked image
            stack_sum += img

            # update normalization map for averaging across clusters
            stack_n += mask.astype(float)

            # increment successful file counter
            n_files_used += 1

        except Exception as e:

            # report file failures without stopping full stack
            print("fail:", evtfile, e)
            

    print("Total rows:", len(voxel_table))
    print("Successfully processed:", n_files_used)

    # initialize final stacked image
    stack = np.zeros_like(stack_sum)

    # identify pixels that received at least one contribution
    good = stack_n > 0

    # compute mean stacked signal per pixel
    stack[good] = stack_sum[good] / stack_n[good]


    print("Event files used:", n_files_used)
    print("Total events:", total_events)

    # return final stacked image, normalization map, number of files used, and pixel area
    return (
        stack,
        stack_n,
        stack_sum,
        n_files_used,
        pixel_area
    )






def stack_events_outside_r200(
    cluster_table,
    rmin=0.0,
    rmax=1.0,
):
    """
    Stack X-ray events around filament voxels using coordinates normalized by
    the host cluster's R200 radius.

    Each voxel is treated as the center of the stacked image. Photon event
    positions are converted into angular offsets relative to the voxel,
    normalized by the cluster's R200, and binned into a common image grid.
    Only events within the specified normalized radial range are retained
    before averaging over all voxels.

    Parameters
    ----------
    cluster_table : astropy.table.Table
        Table containing one row per voxel. The table must include the
        following columns:
        - 'ra' : voxel right ascension (degrees)
        - 'dec' : voxel declination (degrees)
        - 'event_file' : path to the event FITS file
        - 'r200_arcmin' : angular R200 radius of the associated cluster
          (arcminutes)

    rmin : float, optional
        Inner radius of the region to stack, expressed in units of R200.
        Default is 0.0.

    rmax : float, optional
        Outer radius of the region to stack, expressed in units of R200.
        Default is 1.0.

    Returns
    -------
    stack : numpy.ndarray
        Mean stacked event image after averaging over all contributing
        voxels.

    stack_n : numpy.ndarray
        Normalization map giving the number of voxels contributing to each
        pixel in the stacked image.

    stack_sum : numpy.ndarray
        Sum of the masked event images before normalization.

    n_files_used : int
        Number of event files successfully processed.

    pixel_area : float
        Approximate area of one pixel in the stacked image, in square
        arcminutes, computed using the mean R200 of the input sample.
    """

    # number of pixels in stacked image
    npix = 100


    # initialize stacked counts
    stack_sum = np.zeros((npix, npix))


    # initialize contribution map
    stack_n = np.zeros((npix, npix))


    n_files_used = 0
    total_events = 0


    print(
        "Rows received by stack_events_outside_r200_cut:",
        len(cluster_table)
    )


    # fixed normalized stack size
    # stack from -1 R200 to +1 R200 around each voxel
    stack_radius_r200 = 1.0


    for v in cluster_table:


        # voxel center (NOT cluster center)
        ra0 = v["ra"]
        dec0 = v["dec"]


        evtfile = v["event_file"]


        # R200 angular size of associated cluster
        r200_arcmin = v["r200_arcmin"]


        if (
            not np.isfinite(r200_arcmin)
            or r200_arcmin <= 0
        ):
            print(
                "Skipping invalid R200:",
                r200_arcmin
            )
            continue


        try:

            with fits.open(evtfile) as hdul:

                data = hdul[1].data

                ra = data["RA"]
                dec = data["DEC"]



            total_events += len(ra)



            # offsets from voxel center
            dx = (
                (ra - ra0)
                *
                np.cos(np.deg2rad(dec0))
            )

            dy = dec - dec0



            # convert degrees -> arcmin
            dx *= 60.0
            dy *= 60.0



            # convert to R200-normalized coordinates
            dx_r200 = dx / r200_arcmin
            dy_r200 = dy / r200_arcmin



            # histogram in fixed units of R200
            img, xedges, yedges = np.histogram2d(
                dx_r200,
                dy_r200,
                bins=npix,
                range=[
                    [-stack_radius_r200, stack_radius_r200],
                    [-stack_radius_r200, stack_radius_r200]
                ],
            )



            # pixel area in R200-normalized coordinates
            # physical angular area calculated later
            dx_pix = xedges[1] - xedges[0]
            dy_pix = yedges[1] - yedges[0]



            # pixel centers
            x = (xedges[:-1] + xedges[1:]) / 2
            y = (yedges[:-1] + yedges[1:]) / 2


            xx, yy = np.meshgrid(
                x,
                y,
                indexing="ij"
            )


            r = np.sqrt(
                xx**2 + yy**2
            )



            # select radial region around voxel
            mask = (
                (r >= rmin)
                &
                (r < rmax)
            )


            img *= mask



            stack_sum += img


            stack_n += mask.astype(float)



            n_files_used += 1



        except Exception as e:

            print(
                "fail:",
                evtfile,
                e
            )



    print(
        "Total rows:",
        len(cluster_table)
    )

    print(
        "Successfully processed:",
        n_files_used
    )


    stack = np.zeros_like(stack_sum)


    good = stack_n > 0


    stack[good] = (
        stack_sum[good]
        /
        stack_n[good]
    )


    print(
        "Event files used:",
        n_files_used
    )

    print(
        "Total events:",
        total_events
    )


    # calculate actual angular pixel area
    # using average R200 of the stack
    mean_r200 = np.mean(
        cluster_table["r200_arcmin"]
    )


    pixel_size_arcmin = (
        2 * mean_r200
        /
        npix
    )


    pixel_area = (
        pixel_size_arcmin**2
    )


    # return final stacked image, normalization map, number of files used, and pixel area
    return (
        stack,
        stack_n,
        stack_sum,
        n_files_used,
        pixel_area
    )


def stack_events_outside_r200_exposure(
    cluster_table,
    stack_radius_r200=5.0,
):
    """
    Stack X-ray events around filament voxels using exposure-weighted
    normalization.

    Each voxel is treated as the center of the stacked image. Photon event
    positions are converted into coordinates normalized by the host cluster's
    R200 radius and binned into a common image grid. Rather than averaging by
    the number of contributing voxels, the stacked image is normalized by the
    total exposure time contributing to each pixel, producing an exposure-
    corrected count-rate map.

    Parameters
    ----------
    cluster_table : astropy.table.Table
        Table containing one row per voxel. The table must include the
        following columns:
        - 'ra' : voxel right ascension (degrees)
        - 'dec' : voxel declination (degrees)
        - 'event_file' : path to the event FITS file
        - 'r200_arcmin' : angular R200 radius of the associated cluster
          (arcminutes)
        - 'exp' : exposure time for the associated cluster

    stack_radius_r200 : float, optional
        Half-width of the stacked image in units of R200. Events within
        ±stack_radius_r200 are included. Default is 5.0.

    Returns
    -------
    stack : numpy.ndarray
        Exposure-corrected stacked event image.

    stack_err : numpy.ndarray
        Poisson uncertainty of the exposure-corrected stacked image.

    stack_exp : numpy.ndarray
        Total exposure contributing to each pixel in the stacked image.

    stack_sum : numpy.ndarray
        Sum of the event counts before exposure correction.

    n_files_used : int
        Number of event files successfully processed.

    pixel_area : float
        Approximate area of one pixel in the stacked image, in square
        arcminutes, computed using the mean R200 of the input sample.
    """


    # number of pixels in stacked image
    npix = 500

    # summed counts map
    stack_sum = np.zeros((npix, npix))

    # summed exposure map
    stack_exp = np.zeros((npix, npix))

    n_files_used = 0
    total_events = 0

    print("Rows received:", len(cluster_table))

    for v in cluster_table:

        ra0 = v["ra"]
        dec0 = v["dec"]
        evtfile = v["event_file"]
        r200_arcmin = v["r200_arcmin"]

        # exposure from catalog (eROSITA column EXP)
        exposure = v["exp"] if "exp" in v.colnames else np.nan

        # -------------------------
        # basic validity checks
        # -------------------------
        if not np.isfinite(r200_arcmin) or r200_arcmin <= 0:
            continue

        if not np.isfinite(exposure) or exposure <= 0:
            print("Skipping bad exposure:", evtfile, exposure)
            continue

        try:
            with fits.open(evtfile) as hdul:
                data = hdul[1].data
                ra = data["RA"]
                dec = data["DEC"]

            total_events += len(ra)

            # -------------------------
            # sky offsets in arcmin
            # -------------------------
            dx = (ra - ra0) * np.cos(np.deg2rad(dec0))
            dy = dec - dec0

            dx *= 60.0
            dy *= 60.0

            # convert to R200 units
            dx_r200 = dx / r200_arcmin
            dy_r200 = dy / r200_arcmin

            # -------------------------
            # histogram per cluster
            # -------------------------
            img, xedges, yedges = np.histogram2d(
                dx_r200,
                dy_r200,
                bins=npix,
                range=[
                    [-stack_radius_r200, stack_radius_r200],
                    [-stack_radius_r200, stack_radius_r200],
                ],
            )

            # build radial mask
            x = (xedges[:-1] + xedges[1:]) / 2
            y = (yedges[:-1] + yedges[1:]) / 2

            xx, yy = np.meshgrid(x, y, indexing="ij")
            r = np.sqrt(xx**2 + yy**2)

            mask = r <= stack_radius_r200
            img *= mask

            # -------------------------
            # STACKING (CORRECT FORM)
            # -------------------------
            # counts accumulate normally
            stack_sum += img

            # exposure accumulates per pixel
            stack_exp += mask * exposure

            n_files_used += 1

        except Exception as e:
            print("fail:", evtfile, e)

    print("Used files:", n_files_used)
    print("Total events:", total_events)

    # -------------------------
    # final exposure-corrected stack
    # -------------------------
    stack = np.zeros_like(stack_sum)
    good = stack_exp > 0

    stack[good] = stack_sum[good] / stack_exp[good]

    # statistical (Poisson) uncertainty
    stack_err = np.zeros_like(stack_sum)
    stack_err[good] = np.sqrt(stack_sum[good]) / stack_exp[good]

    # -------------------------
    # pixel scale estimate
    # -------------------------
    mean_r200 = np.mean(cluster_table["r200_arcmin"])
    pixel_size_arcmin = (2 * stack_radius_r200 * mean_r200 / npix)
    pixel_area = pixel_size_arcmin**2

    return (
        stack,
        stack_err,
        stack_exp,
        stack_sum,
        n_files_used,
        pixel_area,
    )







def stack_events_voxel_angular(
    voxel_table,
    stack_radius_arcmin=5.0,
):
    """
    Stack X-ray events in angular (RA/Dec) coordinates centered on voxel positions.

    This function constructs a stacked X-ray image by projecting event lists from
    multiple voxels into a common angular coordinate system (arcminutes) and
    averaging their contributions.

    Key features:
    - Uses only angular separations (no physical scaling such as R200)
    - Works directly in RA/Dec projected offsets (arcmin)
    - Designed for stacking diffuse emission in cosmic web / filament voxels
    - Produces both signal and exposure-weighted normalization

    Parameters
    ----------
    voxel_table : astropy.table.Table
        Table containing voxel entries. Must include:
        - 'ra' : central right ascension (deg)
        - 'dec' : central declination (deg)
        - 'event_file' : path to FITS event file
        Optional:
        - 'exp' : exposure weight per voxel

    stack_radius_arcmin : float, optional
        Half-size of the stacking window in arcminutes (default is 5.0).

    Returns
    -------
    stack : 2D numpy.ndarray
        Exposure-corrected stacked image.

    stack_err : 2D numpy.ndarray
        Poisson-based error estimate on stacked image.

    stack_exp : 2D numpy.ndarray
        Effective exposure map accumulated over all stacks.

    stack_sum : 2D numpy.ndarray
        Raw summed counts before exposure correction.

    n_files_used : int
        Number of successfully processed event files.

    pixel_area : float
        Area of a single pixel in arcmin^2.

    Notes
    -----
    This implementation assumes small-angle approximation for coordinate
    conversion and is most accurate for small stacking radii (<~ a few degrees).
    """

    import numpy as np
    from astropy.io import fits

    npix = 500

    stack_sum = np.zeros((npix, npix))
    stack_exp = np.zeros((npix, npix))

    n_files_used = 0
    total_events = 0

    print("Rows received:", len(voxel_table))

    for v in voxel_table:

        ra0 = v["ra"]
        dec0 = v["dec"]
        evtfile = v["event_file"]

        # optional exposure column if it exists
        exposure = v["exp"] if "exp" in voxel_table.colnames else 1.0

        if not np.isfinite(exposure) or exposure <= 0:
            continue

        try:
            with fits.open(evtfile) as hdul:
                data = hdul[1].data
                ra = data["RA"]
                dec = data["DEC"]

            total_events += len(ra)

            # ----------------------------------------
            # angular offsets in arcmin
            # ----------------------------------------
            dx = (ra - ra0) * np.cos(np.deg2rad(dec0))
            dy = dec - dec0

            dx *= 60.0
            dy *= 60.0

            # ----------------------------------------
            # histogram in arcmin space
            # ----------------------------------------
            img, xedges, yedges = np.histogram2d(
                dx,
                dy,
                bins=npix,
                range=[
                    [-stack_radius_arcmin, stack_radius_arcmin],
                    [-stack_radius_arcmin, stack_radius_arcmin],
                ],
            )

            # radial mask
            x = (xedges[:-1] + xedges[1:]) / 2
            y = (yedges[:-1] + yedges[1:]) / 2

            xx, yy = np.meshgrid(x, y, indexing="ij")
            r = np.sqrt(xx**2 + yy**2)

            mask = r <= stack_radius_arcmin
            img *= mask

            # ----------------------------------------
            # stacking
            # ----------------------------------------
            stack_sum += img
            stack_exp += mask * exposure

            n_files_used += 1

        except Exception as e:
            print("fail:", evtfile, e)

    print("Used files:", n_files_used)
    print("Total events:", total_events)

    # ----------------------------------------
    # exposure-corrected stack
    # ----------------------------------------
    stack = np.zeros_like(stack_sum)
    good = stack_exp > 0

    stack[good] = stack_sum[good] / stack_exp[good]

    stack_err = np.zeros_like(stack_sum)
    stack_err[good] = np.sqrt(stack_sum[good]) / stack_exp[good]

    # ----------------------------------------
    # pixel scale (arcmin)
    # ----------------------------------------
    pixel_size_arcmin = (2 * stack_radius_arcmin / npix)
    pixel_area = pixel_size_arcmin ** 2

    return (
        stack,
        stack_err,
        stack_exp,
        stack_sum,
        n_files_used,
        pixel_area,
    )