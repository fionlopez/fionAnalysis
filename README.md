# fionAnalysis

fionAnalysis is a lightweight Python toolkit for X-ray event analysis and angular stacking of astrophysical data.

It supports:
- FITS event file processing  
- RA/Dec image construction  
- Angular stacking of voxels/sources  
- Exposure-weighted signal estimation  
- Basic region and spectral utilities  

---

## Structure

- `images.py` → event to image tools  
- `plotting.py` → visualization routines  
- `science.py` → stacking and analysis  
- `spectra.py` → spectral utilities  
- `regions.py` → region handling  
- `utils.py` → helper functions  

---

## Example

```python
from science import stack_events_voxel_angular

stack, err, exp, raw, n, area = stack_events_voxel_angular(voxel_table)
