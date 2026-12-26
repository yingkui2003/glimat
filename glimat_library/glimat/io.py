"""
Reading of the model output and of the field data.

This file is part of GLIMAT (GPL-3.0-or-later). Author: Yingkui Li.
"""

import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS, Transformer

from .glimat_utils import detect_xy_coords, fix_time_coordinates, infer_crs

# Vector formats that GLIMAT reads (the same list as in Q_ACME)
VECTOR_FILTER = (
    "All supported vector files "
    "(*.shp *.gpkg *.geojson *.json *.kml *.gml *.gpx *.fgb *.sqlite *.db);;"
    "ESRI Shapefile (*.shp);;"
    "GeoPackage (*.gpkg);;"
    "GeoJSON (*.geojson *.json);;"
    "KML (*.kml);;"
    "GML (*.gml);;"
    "GPX (*.gpx);;"
    "FlatGeobuf (*.fgb);;"
    "SQLite / SpatiaLite (*.sqlite *.db);;"
    "All files (*.*)"
)
NETCDF_FILTER = "NetCDF files (*.nc *.nc4 *.cdf *.netcdf);;All files (*.*)"

# Raster formats of the converter. Esri grids (folders with hdr.adf) are read too.
RASTER_EXTENSIONS = (
    '.tif', '.tiff', '.asc', '.img', '.vrt', '.bil', '.flt', '.sdat', '.rst',
    '.dem', '.grd', '.jp2',
)


def _quiet(message):
    """Default logger: no messages."""


# --------------------------------------------------------------------------- #
# Model output
# --------------------------------------------------------------------------- #
def open_model(model, log=None):
    """
    Open the NetCDF output of a glacier model.

    The time becomes the number of the time step (0, 1, 2, ...). Grids with y
    from north to south, or with x before y, are rearranged, because the
    analyses need y from south to north and the order (y, x).

    model : path of a NetCDF file, or an xarray.Dataset
    """
    log = log or _quiet
    ds = rename_xy(model if isinstance(model, xr.Dataset) else xr.open_dataset(model, decode_times=False))

    if {'x', 'y'} <= set(ds.dims):
        for name, var in ds.data_vars.items():
            dims = list(var.dims)
            if 'x' in dims and 'y' in dims and dims.index('x') < dims.index('y'):
                i, j = dims.index('x'), dims.index('y')
                dims[i], dims[j] = 'y', 'x'
                ds[name] = var.transpose(*dims)
        if 'y' in ds.coords and ds.y.ndim == 1 and ds.y.size > 1 and ds.y.values[0] > ds.y.values[-1]:
            log("The y coordinates run from north to south: the grid is turned over")
            ds = ds.isel(y=slice(None, None, -1))

    if 'time' not in ds.dims:
        ds = ds.drop_vars('time', errors='ignore').expand_dims(time=[0])
    return fix_time_coordinates(ds, logger=log)


def rename_xy(ds):
    """Grids of some models (such as GLIMMER) have the coordinates x1 and y1."""
    if {'x1', 'y1'} <= set(ds.dims) and not {'x', 'y'} & set(ds.variables) and not {'x', 'y'} & set(ds.dims):
        return ds.rename({'x1': 'x', 'y1': 'y'})
    return ds


def model_crs(ds):
    """Coordinate system of a model grid (pyproj.CRS), or None if the file does not tell."""
    crs = infer_crs(ds)
    if crs is not None:
        return crs
    sources = [ds[name].attrs for name in ds.variables] + [ds.attrs]
    for attrs in sources:
        for key in ('proj_params', 'proj4_params', 'proj4text', 'proj4', 'proj', 'epsg_code', 'epsg'):
            value = attrs.get(key)
            if value is None or not str(value).strip():
                continue
            text = str(value).strip().replace('+init=', '')
            if text.isdigit():
                text = f"EPSG:{text}"
            try:
                return CRS.from_user_input(text)
            except Exception:
                continue
    return _grid_mapping(ds)


def _grid_mapping(ds):
    """Coordinate system from the projection parameters of the CF conventions, or None"""
    for name in ds.variables:
        attrs = dict(ds[name].attrs)
        mapping = attrs.get('grid_mapping_name')
        if not mapping:
            continue
        if mapping == 'albers_equal_area':          # PISM; the name in the conventions is longer
            attrs['grid_mapping_name'] = 'albers_conical_equal_area'
        for key, value in attrs.items():
            if key != 'grid_mapping_name':          # numbers that are saved as text
                try:
                    attrs[key] = [float(v) for v in str(value).strip('[]').replace(',', ' ').split()]
                    attrs[key] = attrs[key][0] if len(attrs[key]) == 1 else attrs[key]
                except ValueError:
                    attrs[key] = value
        # Models use different names for the central longitude; pyproj would take 0 for a name that it does not expect
        names = 'longitude_of_projection_origin', 'longitude_of_central_meridian', 'straight_vertical_longitude_from_pole'
        center = next((attrs[key] for key in names if key in attrs), None)
        if center is None and mapping != 'latitude_longitude':
            continue
        if center is not None:
            attrs.update(dict.fromkeys(names, center))
        try:
            return CRS.from_cf(attrs)
        except Exception:
            continue
    return None


# --------------------------------------------------------------------------- #
# Field data
# --------------------------------------------------------------------------- #
def split_layer(path):
    """Split 'file.gpkg|layername=outlines' (as QGIS writes it) into the file and the layer."""
    path, *options = str(path).split('|')
    for option in options:
        key, _, value = option.partition('=')
        if key.lower() == 'layername':
            return path, value
        if key.lower() == 'layerid':
            return path, int(value)
    return path, None


def list_layers(path):
    """Names of the layers with geometries in a vector file."""
    import pyogrio
    layers = [str(name) for name, geometry in pyogrio.list_layers(split_layer(path)[0]) if geometry is not None]
    if len(layers) > 1:                 # GPX files always have five layers, most of them empty
        filled = [name for name in layers if pyogrio.read_info(
            split_layer(path)[0], layer=name, force_feature_count=True)['features']]
        layers = filled or layers
    return layers


def read_vector(source, layer=None, log=None):
    """
    Read field data into a geopandas.GeoDataFrame.

    source : GeoDataFrame, or path of a file: Shapefile, GeoPackage, GeoJSON,
             KML, GML, GPX, FlatGeobuf, SQLite or another format of GDAL.
             'file.gpkg|layername=outlines' selects a layer.
    layer  : name of the layer. Without it the first layer with features is read.
    """
    log = log or _quiet
    if isinstance(source, gpd.GeoDataFrame):
        gdf, name = source.copy(), "field data"
    else:
        path, named = split_layer(source)
        layer = named if layer is None else layer
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")
        name = Path(path).name
        if layer is None:
            layers = list_layers(path)
            if not layers:
                raise ValueError(f"{name} has no layer with geometries.")
            layer = layers[0]
            if len(layers) > 1:
                log(f"{name} has the layers {', '.join(layers)}: '{layer}' is used")
        log(f"Reading {path}" + (f" (layer {layer})" if layer != Path(path).stem else ""))
        gdf = gpd.read_file(path, layer=layer, engine="pyogrio")
        if Path(path).suffix.lower() in ('.kml', '.gml', '.gpx'):
            for column in gdf.columns:      # these formats can hold numbers as text
                if column != gdf.geometry.name and not pd.api.types.is_numeric_dtype(gdf[column]):
                    given = gdf[column].notna()
                    numbers = pd.to_numeric(gdf[column], errors='coerce')
                    if given.any() and numbers[given].notna().all():
                        gdf[column] = numbers

    geometry = gdf.geometry
    gdf = gdf[geometry.notna() & ~geometry.is_empty]
    if gdf.empty:
        raise ValueError(f"{name}: there are no features with a geometry.")
    if gdf.geometry.has_z.any():
        gdf = gdf.set_geometry(gdf.geometry.force_2d())
    return gdf


def match_crs(gdf, ds, crs=None, log=None):
    """
    Bring field data into the coordinate system of the model grid.

    Data that are in place already (within 1 m) are returned unchanged.

    crs : coordinate system of the model, if the NetCDF file does not tell it
    """
    log = log or _quiet
    info = detect_xy_coords(ds)
    target = CRS.from_user_input(crs) if crs else model_crs(ds)
    if gdf.crs is None:
        return gdf

    if target is None:
        x = info['x']
        projected = x is not None and not info['is_geographic'] and np.nanmax(np.abs(x)) > 360
        if gdf.crs.is_geographic and projected:
            raise ValueError(
                "The field data are in longitude/latitude, but the NetCDF file does not tell the coordinate system "
                "of the model. Please save the field data in the coordinate system of the model, or give this "
                "coordinate system to the tool.")
        return gdf
    if target.is_geographic != bool(info['is_geographic']) and crs is None:
        return gdf                      # the metadata do not fit the coordinates of the grid

    if target.is_geographic == gdf.crs.is_geographic:
        west, south, east, north = gdf.total_bounds
        x, y = np.array([west, east, west, east]), np.array([south, south, north, north])
        x2, y2 = Transformer.from_crs(gdf.crs, target, always_xy=True).transform(x, y)
        if np.nanmax(np.hypot(x2 - x, y2 - y)) < (1e-5 if target.is_geographic else 1.0):
            return gdf
    moved = gdf.to_crs(target)
    if crs is None and info['x'] is not None and target.is_geographic == gdf.crs.is_geographic:
        def on_grid(data):
            west, south, east, north = data.total_bounds
            x, y = info['x'], info['y']
            return west <= np.nanmax(x) and east >= np.nanmin(x) and south <= np.nanmax(y) and north >= np.nanmin(y)
        if on_grid(gdf) and not on_grid(moved):
            log("Warning: the coordinate system in the NetCDF file does not fit its grid. The field data are used as they are.")
            return gdf
    name = target.name if target.name != 'undefined' else target.to_dict().get('proj', 'as in the NetCDF file')
    log(f"Field data: from {gdf.crs.name} to the coordinate system of the model ({name})")
    return moved


def select_times(n_times, start=0, end=None, step=1):
    """Numbers of the time steps from start to end (including the end)."""
    last = n_times - 1 if end is None else min(int(end), n_times - 1)
    times = list(range(max(0, int(start or 0)), last + 1, max(1, int(step or 1))))
    if not times:
        raise ValueError(f"No time steps from {start} to {end}: the model has the time steps 0 to {n_times - 1}.")
    return times
