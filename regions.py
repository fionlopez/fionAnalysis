import glob
import os
import subprocess

import numpy as np
import pyregion

import astropy.units as u
from astropy.coordinates import SkyCoord, Angle
from astropy.io import fits
from astropy.table import Table


def save_reg(reg_str, filename):
    """
    Save a DS9 region string to a region (.reg) file.

    Parameters
    ----------
    reg_str : str
        DS9 region definition (e.g., a circle or annulus).

    filename : str
        Output region file.
    """

    with open(filename, "w") as f:
        f.write(reg_str + "\n")def save_reg(reg_str, filename):
    """
    Save a DS9 region string to a region (.reg) file.

    Parameters
    ----------
    reg_str : str
        DS9 region definition (e.g., a circle or annulus).

    filename : str
        Output region file.
    """

    with open(filename, "w") as f:
        f.write(reg_str + "\n")



def make_bgd_reg(name, ra, dec, back_rad, outdir):
    """
    Create a circular background region centered on an object.

    Parameters
    ----------
    name : str
        Object name used when naming the output region file.

    ra, dec : str or float
        Right ascension and declination of the background region.

    back_rad : str
        Radius of the background region in DS9 format.

    outdir : str
        Directory where the region file will be written.

    Returns
    -------
    str
        Path to the background region file.
    """

    reg_str = f"fk5; circle({ra}, {dec}, {back_rad})"
    reg_file = f"{outdir}/{name}_background.reg"

    save_reg(reg_str, reg_file)

    return reg_file

    


def reg_to_mask(image_fits, ds9_region, out_mask):
    """
    Convert a DS9 region file into a FITS mask.

    The output mask has the same dimensions and WCS as the input science
    image. Pixels inside the region are assigned a value of 1, while all
    other pixels are assigned a value of 0.

    Parameters
    ----------
    image_fits : str
        Path to the input FITS image.

    ds9_region : str
        Path to the DS9 region file.

    out_mask : str
        Output FITS mask filename.
    """

    # --------------------------------------------------
    # Read the science image header to obtain the image
    # dimensions and WCS information.
    # --------------------------------------------------
    with fits.open(image_fits) as hdul:
        header = hdul[0].header
        shape = (header["NAXIS2"], header["NAXIS1"])

    # --------------------------------------------------
    # Convert the DS9 region into image coordinates.
    # --------------------------------------------------
    region = pyregion.open(ds9_region)
    region_image = region.as_imagecoord(header)

    # --------------------------------------------------
    # Generate the boolean mask and save it as an integer
    # FITS image.
    # --------------------------------------------------
    mask = region_image.get_mask(shape=shape)

    fits.PrimaryHDU(
        mask.astype("int8"),
        header=header
    ).writeto(out_mask, overwrite=True)

    print(f"Wrote detection mask: {out_mask}")



def excl_src(reg_file, boxlist_fits, radius_factor=1.5):
    """
    Create a source-excluded DS9 region.

    The function reads an annulus region, identifies catalogued sources
    located inside the annulus, and appends circular exclusion regions
    around each source.

    Parameters
    ----------
    reg_file : str
        DS9 annulus region defining the background region.

    boxlist_fits : str
        FITS catalog containing detected source positions.

    radius_factor : float, optional
        Multiplier applied to the default exclusion radius.

    Returns
    -------
    str
        DS9 region string containing the original annulus and all
        source exclusion circles.
    """

    # ----------------------------
    # read base annulus
    # ----------------------------
    with open(reg_file, "r") as f:
        reg = f.read().strip()

    # ----------------------------
    # load sources
    # ----------------------------
    with fits.open(boxlist_fits) as hdul:
        data = hdul[1].data

    srcs = SkyCoord(data["RA"] * u.deg, data["DEC"] * u.deg)

    # ----------------------------
    # parse annulus
    # ----------------------------
    inside = reg.split("annulus(")[1].split(")")[0]
    ra_str, dec_str, r_in_str, r_out_str = inside.split(",")

    r_in = float(r_in_str.replace("d", "").replace("'", ""))
    r_out = float(r_out_str.replace("d", "").replace("'", ""))

    center = SkyCoord(
        ra_str,
        dec_str,
        unit=(u.hourangle, u.deg),
        frame="fk5"
    )

    # ----------------------------
    # compute separations
    # ----------------------------
    sep = center.separation(srcs).deg
    mask = (sep > r_in) & (sep < r_out)

    print("\n================ EXCL_SRC DEBUG ================")
    print(f"Total sources: {len(srcs)}")
    print(f"Annulus inner (deg): {r_in:.6f}")
    print(f"Annulus outer (deg): {r_out:.6f}")
    print(f"Separation min/max (deg): {np.min(sep):.6f} / {np.max(sep):.6f}")
    print(f"Sources inside annulus mask: {np.sum(mask)}")
    print(f"Sources inside outer radius only: {np.sum(sep < r_out)}")
    print("================================================\n")

    # ----------------------------
    # exclusion radius
    # ----------------------------
    radius = 0.0008 * radius_factor  # ~few arcsec

    # ----------------------------
    # srctool-compatible region file
    # ----------------------------
    lines = []

    # base annulus
    lines.append(
        f"fk5;annulus({ra_str},{dec_str},{r_in:.6f}d,{r_out:.6f}d)"
    )

    # exclusions
    for s in srcs[mask]:
        lines.append(
            f"fk5;-circle("
            f"{s.ra.to_string(unit=u.hour, sep=':', precision=5, pad=True)},"
            f"{s.dec.to_string(sep=':', precision=5, alwayssign=True, pad=True)},"
            f"{radius:.6f}d)"
        )

    print(f"Exclusions added: {np.sum(mask)} sources")

    return "\n".join(lines)




# -------------- Sky regions (Tiles) ---------------------------------- #

erodatadir = "/Users/fl/projects/eROSITA_clusters/data"
skymap_file = os.path.join(erodatadir, "SKYMAPS_052022.fits")

_SKYTAB = Table.read(skymap_file)


def tiles_overlap(
    center_coords,
    radius,
    ra_min,
    ra_max,
    dec_min,
    dec_max,
    edge_sample_n=64,
):
    """
    Determine whether a circular sky region overlaps an eROSITA sky tile.

    Parameters
    ----------
    center_coords : SkyCoord
        Sky coordinates of the circular region center.

    radius : Quantity
        Radius of the circular region.

    ra_min, ra_max : float
        Minimum and maximum right ascension of the tile (degrees).

    dec_min, dec_max : float
        Minimum and maximum declination of the tile (degrees).

    edge_sample_n : int, optional
        Number of points sampled along each tile edge when checking
        for an intersection.

    Returns
    -------
    bool
        True if the circular region overlaps the tile.
    """

    radius_deg = radius.to(u.deg).value

    # --------------------------------------------------
    # Test 1:
    # Check whether the circle center lies inside the tile.
    # --------------------------------------------------
    if (
        ra_min <= center_coords.ra.deg <= ra_max
        and dec_min <= center_coords.dec.deg <= dec_max
    ):
        return True

    # --------------------------------------------------
    # Test 2:
    # Check whether any tile corner lies inside the circle.
    # --------------------------------------------------
    corners = SkyCoord(
        [ra_min, ra_max, ra_max, ra_min] * u.deg,
        [dec_min, dec_min, dec_max, dec_max] * u.deg,
    )

    if np.any(center_coords.separation(corners).deg <= radius_deg):
        return True

    # --------------------------------------------------
    # Test 3:
    # Sample points along each tile edge to detect partial
    # intersections that do not include the corners.
    # --------------------------------------------------
    ras_edges = [
        np.linspace(ra_min, ra_max, edge_sample_n),
        np.full(edge_sample_n, ra_max),
        np.linspace(ra_max, ra_min, edge_sample_n),
        np.full(edge_sample_n, ra_min),
    ]

    dec_edges = [
        np.full(edge_sample_n, dec_min),
        np.linspace(dec_min, dec_max, edge_sample_n),
        np.full(edge_sample_n, dec_max),
        np.linspace(dec_max, dec_min, edge_sample_n),
    ]

    for ras, decs in zip(ras_edges, dec_edges):
        edge_points = SkyCoord(ras * u.deg, decs * u.deg)

        if np.any(center_coords.separation(edge_points).deg <= radius_deg):
            return True

    return False


def list_overlap_tiles(center_coords, radius, data_root):
    """
    Identify all eROSITA event files that overlap a circular sky region.

    Parameters
    ----------
    center_coords : SkyCoord
        Center of the target sky region.

    radius : Quantity
        Radius of the target region.

    data_root : str
        Root directory containing the downloaded eROSITA tile
        directories.

    Returns
    -------
    list of str
        List of event file paths corresponding to overlapping tiles.
    """

    event_files = []

    # --------------------------------------------------
    # Loop over every tile in the survey footprint and
    # determine whether it overlaps the requested region.
    # --------------------------------------------------
    for row in _SKYTAB:

        overlap = tiles_overlap(
            center_coords,
            radius,
            float(row["RA_MIN"]),
            float(row["RA_MAX"]),
            float(row["DE_MIN"]),
            float(row["DE_MAX"]),
        )

        if not overlap:
            continue

        # --------------------------------------------------
        # Construct the directory corresponding to this tile.
        # --------------------------------------------------
        tile_id = str(int(row["SRVMAP"])).zfill(6)

        ra_part = tile_id[:3]
        dec_part = tile_id[-3:]

        tile_folder = os.path.join(
            data_root,
            dec_part,
            ra_part,
            "EXP_010",
        )

        # --------------------------------------------------
        # Locate the event list stored within the tile folder.
        # --------------------------------------------------
        pattern = os.path.join(
            tile_folder,
            "*_EventList_*.fits.gz",
        )

        matches = glob.glob(pattern)

        if matches:
            event_files.append(matches[0])
        else:
            print(f"Warning: No event file found in {tile_folder}")

    print("\nIntersecting event files:")
    for filename in event_files:
        print(f"  {filename}")

    return event_files


def combine_tiles_to_mosaic(
    center_coords,
    radius,
    data_root,
    output_file,
):
    """
    Merge all overlapping eROSITA event files into a single mosaic.

    Parameters
    ----------
    center_coords : SkyCoord
        Center of the desired mosaic.

    radius : Quantity
        Radius of the mosaic region.

    data_root : str
        Root directory containing the eROSITA tile archive.

    output_file : str
        Output merged event file.

    Returns
    -------
    str
        Path to the merged event file.
    """

    # --------------------------------------------------
    # Determine which tiles overlap the requested region.
    # --------------------------------------------------
    tiles = list_overlap_tiles(center_coords, radius, data_root)

    tiles = [tile for tile in tiles if os.path.exists(tile)]

    if not tiles:
        raise RuntimeError("No valid event files found for this region.")

    print(f"\nCombining {len(tiles)} event files into a mosaic...")

    # --------------------------------------------------
    # Ensure the output directory exists.
    # --------------------------------------------------
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # --------------------------------------------------
    # Write the list of event files required by evtool.
    # --------------------------------------------------
    list_file = os.path.join(
        os.path.dirname(output_file),
        "evtool_filelist.txt",
    )

    with open(list_file, "w") as f:
        for tile in tiles:
            f.write(tile + "\n")

    # --------------------------------------------------
    # Run evtool to merge all event lists.
    # --------------------------------------------------
    command = [
        "evtool",
        f"eventfiles=@{list_file}",
        f"outfile={output_file}",
    ]

    print("\nRunning evtool...")
    print(f"File list : {list_file}")
    print(f"N files   : {len(tiles)}")
    print(f"First     : {tiles[0]}")
    print(f"Last      : {tiles[-1]}")

    subprocess.run(command, check=True)

    print(f"\nMosaic created: {output_file}")

    return output_file