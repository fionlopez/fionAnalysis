import os
import subprocess

import numpy as np
import astropy.units as u

from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits

from fionAnalysis.regions import excl_src, reg_to_mask
from fionAnalysis.science import run_erbox, run_expmap
from fionAnalysis.utils import (
    EROSITAPaths,
    cluster_row,
    read_clusters_from_csv,
)



def extract_spec(eventfile, srccoord, prefix, insts, srcreg, backreg=None,
                todo="SPEC ARF RMF", xgrid="0.5 1.0", 
                gtitype="GTI", psftype="NONE", clobber="yes"):
    """
    Run srctool to extract spectra, ARF, RMF, etc. with source and background regions.

    Parameters
    ----------
    eventfile : str
        Path to the input event file.
    srccoord : str
        Source coordinates (e.g., 'fk5;10:36:39.8114,-27:30:55.547').
    prefix : str
        Output prefix for data products.
    insts : str
        Instrument(s) to use (e.g., '1').
    srcreg : str
        Source region string (e.g., 'fk5; circle ...').
    backreg : str
        Background region string (e.g., 'fk5; annulus ...').
    todo : str, optional
        What to extract (default "SPEC ARF RMF").
    xgrid : str, optional
        Energy grid (default "0.5 1.0").
    gtitype : str, optional
        GTI type (default "GTI").
    psftype : str, optional
        PSF type (default "NONE").
    clobber : str, optional
        Overwrite existing files (default "yes").
    """

    cmd = [
        "srctool",
        f"eventfiles={eventfile}",
        f"srccoord={srccoord}",
        f"prefix={prefix}",
        f"todo={todo}",
        f"insts={insts}",
        f"srcreg={srcreg}",
        f"backreg={backreg}",
        f"xgrid={xgrid}",
        f"gtitype={gtitype}",
        f"psftype={psftype}",
        f"clobber={clobber}"
    ]

    if backreg is not None:
        cmd.append(f"backreg={backreg}")

    print("Running:", " ".join(cmd))  

    subprocess.run(cmd, check=True)
    print(f"srctool completed → {prefix}")


def rebin_spec(infile, outfile, grouptype="constant", groupscale=5,
                   minchannel=-1, maxchannel=-1, clobber="yes"):
    """
    Run ftgrouppha to group PHA spectrum channels in a way that works in both
    Jupyter notebooks and Python scripts (via a login shell).

    Parameters
    ----------
    infile : str
        Path to the input PHA spectrum file.
    outfile : str
        Path to the output grouped PHA spectrum file.
    grouptype : str, optional
        Grouping type (default "constant").
    groupscale : int, optional
        Grouping scale (default 5).
    minchannel : int, optional
        Minimum channel (default -1, meaning use file value).
    maxchannel : int, optional
        Maximum channel (default -1, meaning use file value).
    clobber : str, optional
        Overwrite existing file ("yes" or "no", default "yes").
    """

    cmd = f"""
    ftgrouppha \
      infile="{infile}" \
      outfile="{outfile}" \
      grouptype={grouptype} \
      groupscale={groupscale} \
      minchannel={minchannel} \
      maxchannel={maxchannel} \
      clobber={clobber}
    """

    subprocess.run(["bash", "-l", "-c", cmd], check=True)
    print(f"ftgrouppha completed → {outfile}")




def extract_bgd_spec(evt, ra, dec, bgreg_file, outdir, name):
    """
    Extract a background spectrum using an existing background region.

    This function builds the coordinate and source region strings required
    by ``srctool`` and extracts a background spectrum using a user-supplied
    background region file.

    Parameters
    ----------
    evt : str
        Path to the input event file.

    ra : float
        Right ascension of the cluster center (degrees).

    dec : float
        Declination of the cluster center (degrees).

    bgreg_file : str
        DS9 region file defining the background extraction region.

    outdir : str
        Directory where the extracted spectrum will be written.

    name : str
        Cluster name. Used only for logging.
    """

    # --------------------------------------------------
    # Convert the cluster coordinates into the FK5
    # coordinate string required by srctool.
    # --------------------------------------------------
    center = SkyCoord(
        ra * u.deg,
        dec * u.deg,
        frame="fk5",
    )

    coord_str = (
        f"{center.ra.to_string(unit=u.hour, sep=':', precision=4, pad=True)},"
        f"{center.dec.to_string(sep=':', precision=3, alwayssign=True, pad=True)}"
    )

    # --------------------------------------------------
    # Define a small circular source region centered on
    # the cluster. This region is required by srctool,
    # while the supplied background region defines where
    # the background spectrum is extracted.
    # --------------------------------------------------
    srccoord = f"fk5;{coord_str}"
    srcreg = f"fk5;circle({coord_str},0.01d)"

    print(f"\nExtracting background spectrum for {name}")

    # --------------------------------------------------
    # Run srctool to extract the background spectrum.
    # --------------------------------------------------
    extract_spec(
        eventfile=evt,
        srccoord=srccoord,
        prefix=os.path.join(outdir, "bgd_"),
        insts="1 2 3 4 5 6 7",
        srcreg=srcreg,
        backreg=bgreg_file,
        todo="SPEC",
        clobber="yes",
    )

    print("Background spectrum extraction complete.")




def extract_cluster_annular_src_spec(
    cl,
    paths,
    eventfile,
    n_steps=5,
    rmax_frac=1.0,
    insts="1 2 3 4 5 6 7",
    xgrid="0.5 1.0",
    clobber="yes",
    rcut_frac=1.3,
):
    import os
    import numpy as np
    import subprocess
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from astropy.cosmology import FlatLambdaCDM

    name = cl.name
    ra = float(cl.ra)
    dec = float(cl.dec)

    coord = SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame="fk5")
    coord_str = coord.to_string("hmsdms", sep=":", precision=4)

    # Angular scale
    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

    da = cosmo.angular_diameter_distance(float(cl.z)).to(u.Mpc).value
    r200_mpc = float(cl.R200_kpc) / 1000.0

    theta_r200_rad = r200_mpc / da
    theta_r200_deg = float(theta_r200_rad * (180.0 / np.pi))

    theta_r200_deg = max(min(theta_r200_deg, 5.0), 0.001)

    # crop using evtool
    rcut_deg = float(rcut_frac) * theta_r200_deg

    cluster_dir = os.path.join(paths.output_root, name)
    os.makedirs(cluster_dir, exist_ok=True)

    filtered_evt = os.path.join(cluster_dir, "filtered_evt.fits")

    if not os.path.exists(filtered_evt):
        print(f"Filtering event file to {rcut_frac:.2f} × R200 ({rcut_deg:.4f} deg)")

        region = f"fk5;circle({ra:.8f},{dec:.8f},{rcut_deg:.6f})"

        cmd = [
            "evtool",
            f"eventfiles={eventfile}",
            f"outfile={filtered_evt}",
            f"region={region}",
            "clobber=yes",
        ]

        subprocess.run(cmd, check=True)
        print(f"Filtered event file created: {filtered_evt}")
    else:
        print(f"Using existing filtered event file: {filtered_evt}")

    # annuli
    edges = np.linspace(0, rmax_frac, n_steps + 1)
    annuli_deg = []

    for i in range(n_steps):
        rin = float(edges[i]) * theta_r200_deg
        rout = float(edges[i + 1]) * theta_r200_deg
        annuli_deg.append((rin, rout))

    # -----------------------------
    # Spectra extraction
    # -----------------------------
    for i, (rin, rout) in enumerate(annuli_deg):

        ann_name = f"{rin:.5f}_{rout:.5f}".replace(".", "p")
        outdir = os.path.join(cluster_dir, f"annulus_{ann_name}")
        os.makedirs(outdir, exist_ok=True)

        prefix = f"spec_{i:02d}"

        if rin == 0:
            srcreg = f"fk5;circle({coord_str},{rout:.6f})"
        else:
            srcreg = f"fk5;annulus({coord_str},{rin:.6f},{rout:.6f})"

        print(f"[SRC ANNULUS] {name} {rin:.4f}-{rout:.4f} deg → {outdir}")

        extract_spec(
            eventfile=filtered_evt,
            srccoord=f"fk5;{coord_str}",
            prefix=os.path.join(outdir, prefix),  # ✔ correct directory binding
            insts=insts,
            srcreg=srcreg,
            todo="SPEC ARF RMF",
            xgrid=xgrid,
            gtitype="GTI",
            psftype="NONE",
            clobber=clobber,
        )

    return annuli_deg




def extract_res_based_annular_spec(
    cl,
    cluster_dir,
    eventfile,
    coord_str,
    name,
    insts,
    xgrid,
    clobber=False,
    n_psf_per_annulus=None,
    psf_arcsec=13.0,
    rmax_frac=1.0,
    radius_name="R500",
):
    """
    Extract spectra from annuli defined by the eROSITA spatial resolution.

    Instead of dividing the cluster into annuli of equal fractional radius,
    this function constructs annuli whose widths are based on a specified
    number of eROSITA point spread function (PSF) elements. This approach
    ensures that each annulus samples a comparable spatial resolution across
    the cluster while extending to a user-defined fraction of either R500 or
    R200.

    Parameters
    ----------
    cl : Cluster
        Cluster object containing the cluster redshift and physical radius
        (R500_kpc and/or R200_kpc).

    cluster_dir : str
        Directory where the extracted spectra and response files will be saved.

    eventfile : str
        Input eROSITA event file.

    coord_str : str
        Cluster center formatted as an FK5 coordinate string compatible with
        ``srctool``.

    name : str
        Cluster name used for output messages.

    insts : str
        Space-separated list of eROSITA telescope modules to include during
        spectral extraction.

    xgrid : str
        Energy grid supplied to ``srctool``.

    clobber : bool, optional
        If True, overwrite existing output files.

    n_psf_per_annulus : int, optional
        Number of PSF elements contained within each annulus. If not
        provided, the value is selected automatically based on the angular
        size of the cluster.

    psf_arcsec : float, optional
        Assumed eROSITA PSF size in arcseconds.

    rmax_frac : float, optional
        Maximum extraction radius expressed as a fraction of the selected
        cluster radius.

    radius_name : {"R500", "R200"}, optional
        Cluster radius used to define the extraction region.

    Returns
    -------
    list of tuple
        List of annular boundaries in degrees as
        ``[(r_in, r_out), ...]``.
    """

    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

    # choose cluster radius
    if radius_name.upper() == "R500":

        radius_kpc = float(cl.R500_kpc)

    elif radius_name.upper() == "R200":

        radius_kpc = float(cl.R200_kpc)

    else:

        raise ValueError(
            "radius_name must be R500 or R200"
        )

    # angular diameter distance
    DA_kpc = cosmo.angular_diameter_distance(
        float(cl.z)
    ).to(u.kpc).value

    # convert to angular scale
    theta_rad = radius_kpc / DA_kpc

    theta_arcsec = theta_rad * 206265.0

    rmax_arcsec = rmax_frac * theta_arcsec

    # print out info
    theta_01_arcsec = 0.1 * theta_arcsec

    n_res_01 = theta_01_arcsec / psf_arcsec

    print("\n" + "=" * 60)
    print(f"{name}")
    print(f"{radius_name}: {theta_arcsec:.1f} arcsec")
    print(
        f"0.1 {radius_name}: "
        f"{theta_01_arcsec:.1f} arcsec"
    )
    print(f"PSF: {psf_arcsec:.1f} arcsec")

    print(
        f"Resolution elements across "
        f"0.1 {radius_name}: "
        f"{n_res_01:.2f}"
    )

    # choose annulus psf amount per annulus based on resolution
    if n_psf_per_annulus is None:

        if n_res_01 < 7:

            n_psf_per_annulus = 4

        elif n_res_01 < 12:

            n_psf_per_annulus = 3

        else:

            n_psf_per_annulus = 2

        print(
            f"[AUTO] Using "
            f"{n_psf_per_annulus} "
            f"PSF elements per annulus"
        )

    else:

        # manual override
        print(
            f"[MANUAL OVERRIDE] Using "
            f"{n_psf_per_annulus} "
            f"PSF elements per annulus"
        )

    print("=" * 60)

    # annulus width
    annulus_width_arcsec = (
        n_psf_per_annulus * psf_arcsec
    )

    print(
        f"Annulus width: "
        f"{annulus_width_arcsec:.1f} arcsec "
        f"({n_psf_per_annulus} PSF elements)"
    )

    # create edges
    edges_arcsec = np.arange(
        0,
        rmax_arcsec + annulus_width_arcsec,
        annulus_width_arcsec
    )

    # outer boundary
    if edges_arcsec[-1] < rmax_arcsec:

        edges_arcsec = np.append(
            edges_arcsec,
            rmax_arcsec
        )

    # convert to annuli in arcsecs

    annuli_arcsec = [

        (
            edges_arcsec[i],
            edges_arcsec[i + 1]
        )

        for i in range(
            len(edges_arcsec) - 1
        )
    ]

    annuli_deg = [

        (
            rin / 3600.0,
            rout / 3600.0
        )

        for rin, rout in annuli_arcsec
    ]

    # extract spectra for each annulus
    for i, (rin, rout) in enumerate(
        annuli_deg
    ):

        ann_name = (
            f"{rin:.5f}_{rout:.5f}"
            .replace(".", "p")
        )

        outdir = os.path.join(
            cluster_dir,
            f"annulus_{ann_name}"
        )

        os.makedirs(
            outdir,
            exist_ok=True
        )

        prefix = f"spec_{i:02d}"

        if rin == 0:

            srcreg = (
                f"fk5;circle("
                f"{coord_str},"
                f"{rout:.6f})"
            )

        else:

            srcreg = (
                f"fk5;annulus("
                f"{coord_str},"
                f"{rin:.6f},"
                f"{rout:.6f})"
            )

        print(
            f"[SRC ANNULUS] "
            f"{name} "
            f"{rin:.4f}-{rout:.4f} deg "
            f"→ {outdir}"
        )

        extract_spec(
            eventfile=eventfile,
            srccoord=f"fk5;{coord_str}",
            prefix=os.path.join(
                outdir,
                prefix
            ),
            insts=insts,
            srcreg=srcreg,
            todo="SPEC ARF RMF",
            xgrid=xgrid,
            gtitype="GTI",
            psftype="NONE",
            clobber=clobber,
        )

    return annuli_deg




def extract_bgd_spec_from_erbox_excl(
    cluster,
    paths,
    mosaic_evt_file,
    src_fraction=0.5,
    cosmo=None,
):
    """
    Extract a background spectrum using automatically detected and excluded
    point sources.

    This function performs the complete background extraction pipeline for an
    eROSITA cluster. It generates a detector mask and exposure map, detects
    point sources with ``erbox``, constructs a background annulus surrounding
    the cluster, excludes detected sources from the annulus, and finally
    extracts a background spectrum using ``srctool``.

    Parameters
    ----------
    cluster : Cluster
        Cluster object containing the sky coordinates, redshift, and physical
        cluster properties.

    paths : EROSITAPaths
        Object containing the locations of the event files, images, and output
        directories.

    mosaic_evt_file : str
        Path to the input mosaic event file used for spectral extraction.

    src_fraction : float, optional
        Fraction of R200 used to define the circular source region supplied to
        ``srctool``. The default is 0.5.

    cosmo : astropy.cosmology.Cosmology, optional
        Cosmology used to convert the cluster's physical radius into an angular
        size. If not supplied, a Flat ΛCDM cosmology with H0 = 70 km s⁻¹ Mpc⁻¹
        and Ωm = 0.3 is used.

    Returns
    -------
    None
        The extracted background spectrum, detector mask, source catalogs,
        background maps, and region files are written to disk.
    """

    if cosmo is None:
        cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

    # ----------------------------
    # OUTPUT DIR
    # ----------------------------
    raw_name = cluster.name
    name = re.sub(r"[^A-Za-z0-9_+\-]", "_", raw_name.strip())[:60]

    outdir = os.path.join(paths.output_root, name)
    os.makedirs(outdir, exist_ok=True)

    evt_file = mosaic_evt_file
    ev_img = paths.image_path(name)

    print("\n================ PIPELINE START ================")
    print(f"Cluster: {name}")

    # ----------------------------
    # INPUT VALIDATION
    # ----------------------------
    print("\n[CHECK INPUTS]")
    print("Event file:", evt_file, "| exists?", os.path.exists(evt_file))
    print("Image file:", ev_img, "| exists?", os.path.exists(ev_img))

    if not os.path.exists(evt_file):
        raise FileNotFoundError(f"Missing event file: {evt_file}")

    if not os.path.exists(ev_img):
        raise FileNotFoundError(
            f"Missing image file (required for erbox): {ev_img}\n"
            "→ You likely need to generate the image before running this pipeline."
        )

    # ----------------------------
    # CLUSTER SCALE
    # ----------------------------
    theta_r200 = (
        cluster.R200_kpc * u.kpc /
        cosmo.angular_diameter_distance(cluster.z)
    ).to(u.rad, equivalencies=u.dimensionless_angles())

    theta_r200_deg = theta_r200.to(u.deg).value
    print(f"[DEBUG] theta_r200 = {theta_r200_deg:.4f} deg")

    # ----------------------------
    # ERBOX (FIRST PASS)
    # ----------------------------
    mask_file = os.path.join(outdir, f"{name}_detmask.fits")
    boxlist = os.path.join(outdir, f"{name}_boxlist.fits")
    expmap = os.path.join(
        paths.output_root,
        "expmaps",
        f"{name}_expmap.fits"
    )

    print("\n[CHECK expmap]")
    print(expmap, "| exists?", os.path.exists(expmap))

    if not os.path.exists(expmap):
        raise RuntimeError(f"Missing expmap (required for ermask): {expmap}")
    
    print("\n[RUN] ermask (create detmask)")

    subprocess.run([
        "ermask",
        f"expimage={expmap}",
        f"detmask={mask_file}",
        "threshold1=0.1",
        "threshold2=100"
    ], check=True)




    print("\n[RUN] erbox (initial)")

    run_erbox(
        images=ev_img,
        boxlist=boxlist,
        expimages=expmap,
        detmasks=mask_file
    )

    # --- VALIDATE OUTPUTS ---
    print("\n[CHECK erbox OUTPUTS]")
    print("detmask:", mask_file, "| exists?", os.path.exists(mask_file))
    print("expmap :", expmap, "| exists?", os.path.exists(expmap))
    print("boxlist:", boxlist, "| exists?", os.path.exists(boxlist))

    if not os.path.exists(mask_file):
        raise RuntimeError(f"erbox failed → detmask not created: {mask_file}")
    if not os.path.exists(expmap):
        raise RuntimeError(f"erbox failed → expmap not created: {expmap}")
    if not os.path.exists(boxlist):
        raise RuntimeError(f"erbox failed → boxlist not created: {boxlist}")

    # ----------------------------
    # ERBACKMAP
    # ----------------------------
    bkg_map = os.path.join(outdir, f"{name}_bkgmap.fits")

    print("\n[RUN] erbackmap")

    subprocess.run([
        "erbackmap",
        f"image={ev_img}",
        f"expimage={expmap}",
        f"boxlist={boxlist}",
        f"detmask={mask_file}",
        "emin=200",
        "emax=10000",
        f"bkgimage={bkg_map}"
    ], check=True)

    print("\n[CHECK erbackmap OUTPUT]")
    print("bkg_map:", bkg_map, "| exists?", os.path.exists(bkg_map))

    if not os.path.exists(bkg_map):
        raise RuntimeError(f"erbackmap failed → background map not created: {bkg_map}")

    # ----------------------------
    # ERBOX (REFINED)
    # ----------------------------
    boxlist2 = os.path.join(outdir, f"{name}_boxlist_refined.fits")

    print("\n[RUN] erbox (refined)")

    run_erbox(
        images=ev_img,
        boxlist=boxlist2,
        expimages=bkg_map,
        detmasks=mask_file
    )

    print("\n[CHECK refined erbox OUTPUT]")
    print("boxlist2:", boxlist2, "| exists?", os.path.exists(boxlist2))

    if not os.path.exists(boxlist2):
        raise RuntimeError(f"refined erbox failed → boxlist not created: {boxlist2}")

    # =========================================================
    # BACKGROUND GEOMETRY 
    # =========================================================
    with fits.open(boxlist2) as hdul:
        data = hdul[1].data

    srcs = SkyCoord(data["RA"] * u.deg, data["DEC"] * u.deg)
    center = SkyCoord(ra=cluster.ra*u.deg, dec=cluster.dec*u.deg)

    sep = center.separation(srcs).deg

    r_min = np.nanmin(sep)
    r_max = np.nanmax(sep)
    r_med = np.nanmedian(sep)

    print("\n================ SOURCE DISTRIBUTION ================")
    print(f"Total sources: {len(sep)}")
    print(f"Min sep: {r_min:.3f} deg")
    print(f"Median sep: {r_med:.3f} deg")
    print(f"Max sep: {r_max:.3f} deg")

    # ----------------------------
    # BACKGROUND ANNULUS
    # ----------------------------
    bkg_in = max(r_min + 0.05, 0.1)
    bkg_out = r_max + 0.1

    if (bkg_out - bkg_in) < 0.2:
        bkg_out = bkg_in + 0.3

    print("\n================ BACKGROUND ANNULUS ================")
    print(f"bkg_in  = {bkg_in:.3f} deg")
    print(f"bkg_out = {bkg_out:.3f} deg")

    # ----------------------------
    # COORD STRING
    # ----------------------------
    coord_str = (
        f"{center.ra.to_string(unit=u.hour, sep=':', precision=4, pad=True)},"
        f"{center.dec.to_string(sep=':', precision=4, alwayssign=True, pad=True)}"
    )

    srcreg = f"fk5;circle({coord_str},{(src_fraction*theta_r200_deg):.6f}d)"

    # write annulus
    bgreg_file = os.path.join(outdir, f"{name}_bg_annulus.reg")
    with open(bgreg_file, "w") as f:
        f.write(f"fk5;annulus({coord_str},{bkg_in:.6f}d,{bkg_out:.6f}d)\n")

    # ----------------------------
    # EXCLUSION CHECK
    # ----------------------------
    mask_test = (sep > bkg_in) & (sep < bkg_out)
    print("\n================ PRE-EXCLUSION CHECK ================")
    print(f"Sources inside annulus BEFORE exclusion: {np.sum(mask_test)}")

    # ----------------------------
    # EXCLUDE SOURCES
    # ----------------------------
    from fionAnalysis.regions import excl_src

    bgreg_excl = excl_src(bgreg_file, boxlist2)

    bgreg_excl_file = os.path.join(outdir, f"{name}_bg_annulus_excl.reg")
    with open(bgreg_excl_file, "w") as f:
        f.write(bgreg_excl + "\n")

    print("\n[BG REGION FINALIZED]")
    print(bgreg_excl_file)

    # ----------------------------
    # SRCTOOL
    # ----------------------------
    print("\n[RUN] srctool")

    subprocess.run([
        "srctool",
        f"eventfiles={evt_file}",
        f"srccoord=fk5;{coord_str}",
        f"prefix={os.path.join(outdir, 'bgd_')}",
        "todo=SPEC",
        "insts=1 2 3 4 5 6 7",
        f"srcreg={srcreg}",
        f"backreg={bgreg_excl_file}",
        "xgrid=0.5 1.0",
        "gtitype=GTI",
        "psftype=NONE",
        "clobber=yes"
    ], check=True)

    print(f"\n✔ FULL PIPELINE COMPLETE: {name}")







def extract_bgd_spec_manual_excl(cl, paths: EROSITAPaths, mosaic_evt_file=None):
    """
    Extract background spectra for one cluster using an annulus from R200 → 3*R200.

    Parameters
    ----------
    cl : Cluster object
        Must have attributes: name, ra, dec, z, R200_kpc
    paths : EROSITAPaths
        Paths object for data storage.
    mosaic_evt_file : str, optional
        Full path to the mosaic event file. If None, uses the single-tile event file.
    """

    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

    name = cluster.name.replace(" ", "_")
    ra, dec = cluster.ra, cluster.dec

    outdir = os.path.join(paths.output_root, name)
    os.makedirs(outdir, exist_ok=True)

    # Use mosaic 
    if mosaic_evt_file is None:
        evt = paths.eventfile(cluster.detuid)
    else:
        evt = mosaic_evt_file

    ev_img = paths.image_path(name)

    # Convert R200_kpc to degrees 
    theta_r200 = (cluster.R200_kpc * u.kpc / cosmo.angular_diameter_distance(cluster.z)).to(
       u.rad, equivalencies=u.dimensionless_angles()
    )
    rin_deg = theta_r200.value
    rout_deg = rin_deg * 3.0

    # create annular background region 
    coord = SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame="fk5")
    coord_str = f"{coord.ra.to_string(unit=u.hour, sep=':', precision=4, pad=True)},{coord.dec.to_string(sep=':', precision=4, alwayssign=True, pad=True)}"
    reg_str = f"fk5;annulus({coord_str},{rin_deg},{rout_deg})"

    reg_file = os.path.join(outdir, f"{name}_bg_annulus.reg")
    with open(reg_file, "w") as f:
        f.write("# Region file format: DS9 version 4.1\n")
        f.write("global color=green dashlist=8 3 width=1 font=\"helvetica 10 normal\"\n")
        f.write(reg_str + "\n")

    # Mask detected sources 
    mask_file = os.path.join(outdir, f"{name}_detmask.fits")
    reg_to_mask(ev_img, reg_file, mask_file)

    boxlist = os.path.join(outdir, f"{name}_boxlist.fits")
    run_erbox(
        images=ev_img,
        boxlist=boxlist,
        expimages=os.path.join(outdir, f"{name}_expmap.fits"),
        detmasks=mask_file
    )

    # Exclude detected sources from background region
    bgreg = excl_src(reg_file, boxlist)
    bgreg_file = os.path.join(outdir, f"{name}_background_excl.reg")
    with open(bgreg_file, "w") as f:
        f.write(bgreg + "\n")

    # Extract background spectrum using srctool
    extract_bgd_spec(evt, ra, dec, bgreg_file, outdir, name)

    print(f"Background spectrum extracted for {name} (annulus: {rin_deg:.4f} – {rout_deg:.4f} deg)")
