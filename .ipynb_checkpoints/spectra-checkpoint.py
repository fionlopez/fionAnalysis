import subprocess
from xspec import *
import os

def extract_spec(eventfile, srccoord, prefix, insts, srcreg, backreg,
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

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"Spectral products successfully extracted with srctool → {prefix}")
    except subprocess.CalledProcessError:
        print("Error: srctool failed to extract spectral products.")


import subprocess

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

    try:
        #run inside a login shell so HEASOFT environment variables are available
        subprocess.run(["bash", "-l", "-c", cmd], check=True)
        print(f"ftgrouppha completed successfully → {outfile}")
    except subprocess.CalledProcessError:
        print("Error: ftgrouppha failed to run.")


def xspec_fit_spec(spectrum_file, workdir, tbabs_nH=0.0344, apec_kT=3.10, 
                       apec_abund=0.3, apec_redshift=0.0114, apec_norm=0.001,
                       title="MS 10302-2757"):
    """
    Load a PHA spectrum into XSPEC, fit a tbabs*apec model, and plot data + model + residuals.

    Parameters
    ----------
    spectrum_file : str
        Filename of the grouped PHA spectrum (fits file).
    workdir : str
        Directory where the spectrum file is located and where outputs will be plotted.
    tbabs_nH : float, optional
        Hydrogen column density for tbabs (default 0.0344).
    apec_kT : float, optional
        Temperature for apec model in keV (default 3.10).
    apec_abund : float, optional
        Abundance for apec model (default 0.3).
    apec_redshift : float, optional
        Redshift for apec model (default 0.0114).
    apec_norm : float, optional
        Normalization for apec model (default 0.001).
    title : str, optional
        Title for the XSPEC plot (default "MS 10302-2757").
    """

    os.chdir(workdir)

    AllData.clear()
    AllModels.clear()

    #;oad the spectrum
    s = Spectrum(spectrum_file)
    s.notice = "all"  

    Fit.statMethod = "cstat"

    m = Model("tbabs*apec")
    m.setPars(tbabs_nH, apec_kT, apec_abund, apec_redshift, apec_norm)

    Fit.perform()

    Plot.device = "/xs"
    Plot.xAxis = "keV"
    Plot.addCommand(f'la top "{title}"')
    Plot("data resid")



