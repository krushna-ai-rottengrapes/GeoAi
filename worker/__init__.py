"""GPU worker package (also imported by the host for settings and validation)."""

import os

# rasterio ships its own PROJ/GDAL data. System-wide variables, such as those set by
# PostGIS, point it at incompatible files, so drop them before rasterio is imported.
for _name in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
    os.environ.pop(_name, None)
