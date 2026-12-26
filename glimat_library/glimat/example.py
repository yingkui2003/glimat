"""
A small synthetic glacier with field data, to try the tools.

This file is part of GLIMAT (GPL-3.0-or-later). Author: Yingkui Li.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import xarray as xr
from shapely.geometry import LineString, Point, Polygon

CRS = 'EPSG:32645'


def make_example(folder):
    """
    Write a synthetic model run and field data to a folder.

    The ice cap grows from time step 0 to 7 and then shrinks. The field data
    were made from time step 5 (margin, extent and surface elevation) and time
    step 6 (flow direction). The dates tell when the ice left the sites, if the ice cap
    existed from 2000 to 1000 years BP (first_age=2000, last_age=1000).

    Returns a dict with the paths: model, margins, outlines, lineations, points,
    dates.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    nx, ny, nt, dx = 90, 70, 11, 500.0
    x, y = 400000.0 + np.arange(nx) * dx, 4700000.0 + np.arange(ny) * dx
    xx, yy = np.meshgrid(x, y)
    cx, cy = x[40], y[28]
    bed = 3000 + 0.01 * (yy - y[0]) + 30 * np.sin(xx / 4000)
    angle = np.arctan2(yy - cy, xx - cx)
    distance = np.hypot((xx - cx) / 1.3, yy - cy) * (1 + 0.12 * np.sin(3 * angle))

    data = {name: np.zeros((nt, ny, nx), 'f4') for name in ('thk', 'uvelbase', 'vvelbase', 'usurf', 'mask')}
    for t in range(nt):
        radius = 5000 + 1100 * (t if t <= 7 else 14 - t)
        thickness = 300 * np.sqrt(np.clip(1 - (distance / radius) ** 2, 0, None))
        ice = thickness > 0
        speed = np.where(ice, 40 * distance / radius + 0.5, 0)
        direction = angle + 0.1 * (t - 6)
        data['thk'][t], data['usurf'][t], data['mask'][t] = thickness, bed + thickness, np.where(ice, 2, 0)
        data['uvelbase'][t], data['vvelbase'][t] = speed * np.cos(direction), speed * np.sin(direction)
    names = {'thk': ('ice thickness', 'm'), 'usurf': ('ice surface elevation', 'm'),
             'uvelbase': ('basal velocity in x direction', 'm year-1'),
             'vvelbase': ('basal velocity in y direction', 'm year-1'), 'mask': ('mask, 2 = grounded ice', '')}
    model = xr.Dataset({name: (('time', 'y', 'x'), values, {'long_name': names[name][0], 'units': names[name][1]})
                        for name, values in data.items()},
                       coords={'time': np.arange(nt) * 100.0, 'y': y, 'x': x}, attrs={'crs': CRS})
    paths = {'model': folder / 'model.nc', 'margins': folder / 'margins.geojson',
             'outlines': folder / 'outlines.gpkg', 'lineations': folder / 'lineations.shp',
             'points': folder / 'points.gpkg', 'dates': folder / 'dates.gpkg'}
    model.to_netcdf(paths['model'])

    a = np.linspace(0, 2 * np.pi, 200)
    r = 10700 / (1 + 0.12 * np.sin(3 * a))
    margin = list(zip(cx + 1.3 * r * np.cos(a), cy + r * np.sin(a)))
    west = Polygon([(cx - 1e6, cy - 1e6), (cx, cy - 1e6), (cx, cy + 1e6), (cx - 1e6, cy + 1e6)])
    outline = Polygon(margin)
    gpd.GeoDataFrame({'lobe': ['west', 'east']}, geometry=[outline.intersection(west), outline.difference(west)],
                     crs=CRS).to_file(paths['outlines'])
    gpd.GeoDataFrame({'moraine': [1, 2, 3]}, crs=CRS, geometry=[
        LineString(margin[10:50]), LineString(margin[70:110]), LineString(margin[130:180])
    ]).to_crs(4326).to_file(paths['margins'])           # GeoJSON files are in longitude/latitude

    random = np.random.default_rng(3)
    lines, points, elevations = [], [], []
    for _ in range(120):
        q, r = random.uniform(0, 2 * np.pi), random.uniform(1500, 9000)
        px, py, flow = cx + r * np.cos(q), cy + r * np.sin(q), q + random.normal(0, 0.12)
        ux, uy = 400 * np.cos(flow), 400 * np.sin(flow)
        lines.append(LineString([(px - ux, py - uy), (px + ux, py + uy)]))
        points.append(Point(px, py))
        elevations.append(float(data['usurf'][5, np.argmin(abs(y - py)), np.argmin(abs(x - px))] + random.normal(0, 8)))
    gpd.GeoDataFrame({'number': range(120)}, geometry=lines, crs=CRS).to_file(paths['lineations'])
    gpd.GeoDataFrame({'elevation': elevations, 'site': [i % 3 + 1 for i in range(120)]}, geometry=points,
                     crs=CRS).to_file(paths['points'])

    sites, ages = [], []
    ice = data['thk'] > 0
    last = nt - 1 - np.argmax(ice[::-1], axis=0)                # last time step with ice
    rows, columns = np.nonzero(ice.any(axis=0) & (last < nt - 1))
    for k in random.choice(len(rows), 60, replace=False):
        sites.append(Point(x[columns[k]], y[rows[k]]))
        ages.append(round(2000 - 100 * float(last[rows[k], columns[k]]) - random.normal(40, 60)))
    gpd.GeoDataFrame({'age': ages, 'error': 50}, geometry=sites, crs=CRS).to_file(paths['dates'])
    return paths