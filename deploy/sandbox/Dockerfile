# Image for model-written Python (app/sandbox.py). Build:
#   docker build -t vistaflow-sandbox:1 deploy/sandbox
# Library versions match the pins of GeoNeMo's skill scripts, so results are comparable.
FROM python:3.12-slim

# libexpat1: required by rasterio's bundled GDAL, absent from the slim image.
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir \
        numpy==2.3.2 \
        rasterio==1.4.3 \
        shapely==2.1.1 \
        pillow==13.0.0 \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin sandbox

USER 10001:10001
WORKDIR /work
