"""VistaFlow host application."""

# Clears system PROJ/GDAL variables (e.g. from PostGIS) before any module imports rasterio.
import worker  # noqa: F401
