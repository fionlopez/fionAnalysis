from astropy.io import fits
import matplotlib.pyplot as plt
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.convolution import Gaussian2DKernel, convolve
from astropy.visualization import ZScaleInterval, ImageNormalize
import astropy.units as u
from astropy.wcs.utils import skycoord_to_pixel
import numpy as np
from matplotlib.patches import Circle
from astropy.cosmology import Planck18 as cosmo
from joeXray import events
import os




def center_crop(infile, outfile, coords, boxdims=(30.*u.arcmin, 30.*u.arcmin), clobber=True):
    """
    Crop a FITS image around sky coordinate `coords` with spatial size `boxdims`.

    Parameters:
    - infile: str, input FITS filename
    - outfile: str, output FITS filename for cropped image
    - coords: astropy.coordinates.SkyCoord, center of crop
    - boxdims: tuple of astropy.units.Quantity, (width, height) of crop in sky units (default 30 arcmin each)
    - clobber: bool, overwrite outfile if True
    """
    with fits.open(infile) as hdul:
        header = hdul[0].header.copy()
        data = hdul[0].data
        w = WCS(header)

        #convert sky coords to pixel coords
        x_center, y_center = w.world_to_pixel(coords)

        #convert box size from sky units to pixels 
        pix_scale_x = np.abs(w.wcs.cdelt[0])  # deg/pix
        pix_scale_y = np.abs(w.wcs.cdelt[1])  # deg/pix

        width_pix = int((boxdims[0].to(u.deg).value) / pix_scale_x)
        height_pix = int((boxdims[1].to(u.deg).value) / pix_scale_y)

        #pixel bounds 
        x_start = max(int(x_center - width_pix // 2), 0)
        x_end = min(int(x_center + width_pix // 2), data.shape[1])
        y_start = max(int(y_center - height_pix // 2), 0)
        y_end = min(int(y_center + height_pix // 2), data.shape[0])

        cropped_data = data[y_start:y_end, x_start:x_end]

        cropped_wcs = w.slice((slice(y_start, y_end), slice(x_start, x_end)))
        new_header = cropped_wcs.to_header()
        
        for key in ['DATE', 'INSTRUME', 'TELESCOP']:  
            if key in header:
                new_header[key] = header[key]

    hdu = fits.PrimaryHDU(data=cropped_data, header=new_header)
    hdu.writeto(outfile, overwrite=clobber)
    print(f"Cropped image saved to {outfile}")


    
    
def smoothed_image(image_path, ra_center, dec_center, width_deg=0.6, height_deg=0.6,
                   kernel_std=0.35, cmap='inferno', output_path=None, show=True):
    """
    Load a FITS image, smooth it, and plot with WCS axes.

    Returns both the smoothed image and the WCS object.
    """
    hdul = fits.open(image_path)
    img_data = hdul[0].data
    img_header = hdul[0].header
    wcs = WCS(img_header)
    hdul.close()  # close the FITS file

    #smooth the image
    kernel = Gaussian2DKernel(x_stddev=kernel_std)
    smoothed = convolve(img_data, kernel)

    #ZScale normalization
    norm = ImageNormalize(smoothed, interval=ZScaleInterval())

    fig = plt.figure(figsize=(8,8))
    ax = fig.add_subplot(111, projection=wcs)
    im = ax.imshow(smoothed, origin='lower', cmap=cmap, norm=norm)
    ax.set_xlabel('RA')
    ax.set_ylabel('Dec')

    ra_min = ra_center - width_deg / 2
    ra_max = ra_center + width_deg / 2
    dec_min = dec_center - height_deg / 2
    dec_max = dec_center + height_deg / 2

    c1 = SkyCoord(ra=ra_min*u.deg, dec=dec_min*u.deg)
    c2 = SkyCoord(ra=ra_max*u.deg, dec=dec_max*u.deg)
    x1, y1 = skycoord_to_pixel(c1, wcs)
    x2, y2 = skycoord_to_pixel(c2, wcs)
    ax.set_xlim(x1, x2)
    ax.set_ylim(y1, y2)

    fig.colorbar(im, ax=ax)

    if output_path:
        plt.savefig(output_path, dpi=300)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return smoothed, wcs






def create_counts_image_from_mosaic(mosaic_evt_file, image_file,
                                    emin=0.2, emax=10.0,
                                    binning=80):
    """
    Create counts image from mosaic event file using joeXray.
    """ 

    os.makedirs(os.path.dirname(image_file), exist_ok=True)

    events.extract_image(
        mosaic_evt_file,
        image_file,
        emin=emin * u.keV,
        emax=emax * u.keV,
        binning=binning,
        events=True,
        clobber=True
    )

    print(f"Image created: {image_file}")