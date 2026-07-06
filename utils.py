import csv
import glob
import os

import astropy.units as u
import numpy as np
import pandas as pd

from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from astropy.table import Table

def cluster_row(fits_path, detuid):
    """
    Retrieve a single cluster entry from an eROSITA catalog.

    Parameters
    ----------
    fits_path : str
        Path to the eROSITA FITS catalog.

    detuid : str
        Detection identifier (DETUID) of the desired cluster.

    Returns
    -------
    FITS_record
        Catalog row corresponding to the requested cluster.
    """

    # --------------------------------------------------
    # Open the FITS catalog and search for the requested
    # cluster using its DETUID.
    # --------------------------------------------------
    data = fits.open(fits_path)[1].data

    matches = np.where(data["DETUID"] == detuid)[0]

    if len(matches) == 0:
        raise ValueError(f"Cluster {detuid} not found in catalog.")

    return data[matches[0]]

def read_clusters_from_csv(csv_path):
    """
    Read the cluster target list from a CSV file.

    The function converts numerical quantities to floats and
    removes any extra whitespace from text fields.

    Parameters
    ----------
    csv_path : str
        Path to the cluster CSV file.

    Returns
    -------
    list of dict
        List containing one dictionary for each cluster.
    """

    clusters = []

    with open(csv_path, newline="") as f:

        reader = csv.DictReader(f)

        for row in reader:

            # ------------------------------------------
            # Clean string entries.
            # ------------------------------------------
            row["name"] = row["name"].strip()
            row["detuid"] = row["detuid"].strip()
            row["back_rad"] = row["back_rad"].strip()

            # ------------------------------------------
            # Convert coordinates and redshift to floats.
            # ------------------------------------------
            row["ra"] = float(row["ra"])
            row["dec"] = float(row["dec"])
            row["z"] = float(row["z"])

            # ------------------------------------------
            # Convert the background radius from the CSV
            # into a numerical value (degrees).
            # ------------------------------------------
            background_radius = (
                row["back_rad"]
                .lower()
                .rstrip("d")
            )

            row["back_rad"] = float(background_radius)

            clusters.append(row)

    return clusters


class EROSITAPaths:
    """
    Store commonly used file paths for the eROSITA analysis.

    This class provides helper functions for locating event
    files and images without repeatedly rebuilding paths.
    """

    def __init__(
        self,
        data_root,
        image_root,
        output_root,
        exp_dir="EXP_010",
    ):

        self.data_root = data_root
        self.image_root = image_root
        self.output_root = output_root
        self.exp_dir = exp_dir

    def eventfile(self, detuid):
        """
        Locate the event file corresponding to a cluster.

        Rather than reconstructing filenames, this function
        searches the directory tree for an existing file.
        """

        # ------------------------------------------
        # Search recursively for files containing
        # the requested DETUID.
        # ------------------------------------------
        pattern = os.path.join(
            self.data_root,
            "**",
            detuid + "*",
        )

        matches = glob.glob(pattern, recursive=True)

        if len(matches) == 0:
            raise FileNotFoundError(
                f"No file found for detuid: {detuid}"
            )

        # ------------------------------------------
        # Prefer EventList files if multiple matches
        # are found.
        # ------------------------------------------
        if len(matches) > 1:

            for match in matches:
                if "EventList" in match:
                    return match

        return matches[0]

    def image_path(self, name):
        """
        Return the expected evtool image filename for a cluster.
        """

        return os.path.join(
            self.image_root,
            f"{name}_evtool_image.fits",
        )



class Cluster:
    """
    Representation of a single eROSITA cluster.

    Cluster properties are loaded from the master target
    CSV file and stored as class attributes.
    """

    _clusters_df = None

    def __init__(
        self,
        name,
        csv_file="/Users/fl/projects/eROSITA_clusters/data/final_c32eROSITAtargetsheet.csv",
    ):

        # ------------------------------------------
        # Read the master cluster table only once.
        # ------------------------------------------
        if Cluster._clusters_df is None:
            Cluster._clusters_df = pd.read_csv(csv_file)

        # ------------------------------------------
        # Locate the requested cluster.
        # ------------------------------------------
        row = Cluster._clusters_df[
            Cluster._clusters_df["name"] == name
        ]

        if row.empty:
            raise ValueError(
                f"Cluster {name} not found in CSV."
            )

        row = row.iloc[0]

        # ------------------------------------------
        # Store cluster properties.
        # ------------------------------------------
        self.name = row["name"]
        self.detuid = row["detuid"]
        self.ra = row["ra"]
        self.dec = row["dec"]
        self.z = row["z"]
        self.back_rad = row["back_rad"]

    def __repr__(self):
        return (
            f"<Cluster {self.name}, "
            f"detuid={self.detuid}, z={self.z}>"
        )

    @classmethod
    def all_clusters(
        cls,
        csv_file="/Users/fl/projects/eROSITA_clusters/data/final_c32eROSITAtargetsheet.csv",
    ):
        """
        Return a list of every cluster contained in the CSV.
        """

        if cls._clusters_df is None:
            cls._clusters_df = pd.read_csv(csv_file)

        return [
            cls(name)
            for name in cls._clusters_df["name"]
        ]



def annular_outputs_exist(
    paths,
    name,
    cl,
    n_steps=10,
    rmax_frac=1.0,
):
    """
    Check whether all annular spectral products already exist.

    The function divides the region into concentric annuli,
    computes the expected output directory for each annulus,
    and verifies that spectral products have already been
    generated.

    Parameters
    ----------
    paths : EROSITAPaths
        Object containing output directory locations.

    name : str
        Cluster name.

    cl : Cluster
        Cluster object containing the redshift and R200.

    n_steps : int, optional
        Number of annuli.

    rmax_frac : float, optional
        Maximum radius expressed as a fraction of R200.

    Returns
    -------
    bool
        True if every annulus already contains spectral
        products.
    """

    # ------------------------------------------
    # Divide the radial range into annuli.
    # ------------------------------------------
    edges = np.linspace(
        0,
        rmax_frac,
        n_steps + 1,
    )

    # ------------------------------------------
    # Convert R200 into an angular radius.
    # ------------------------------------------
    cosmology = FlatLambdaCDM(
        H0=70,
        Om0=0.3,
    )

    angular_distance = cosmology.angular_diameter_distance(cl.z)

    theta_r200 = (
        cl.R200_kpc * u.kpc
        / angular_distance
    ) * u.rad

    theta_r200 = theta_r200.to(u.deg).value

    # ------------------------------------------
    # Check every annulus for spectral products.
    # ------------------------------------------
    for i in range(n_steps):

        inner_radius = edges[i] * theta_r200
        outer_radius = edges[i + 1] * theta_r200

        annulus_name = (
            f"{inner_radius:.3f}_{outer_radius:.3f}"
            .replace(".", "p")
        )

        output_directory = os.path.join(
            paths.output_root,
            name,
            f"annulus_{annulus_name}",
        )

        products_exist = (
            glob.glob(os.path.join(output_directory, "*.pi"))
            or glob.glob(os.path.join(output_directory, "*.arf*"))
            or glob.glob(os.path.join(output_directory, "*.rmf*"))
        )

        if not products_exist:
            return False

    return True