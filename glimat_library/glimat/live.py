"""
Results of the time steps while an analysis runs (for the dashboard).

The analyzers give their results to a LiveView, which sends them as simple
dictionaries to a function (on_step of the run_... functions):

    {'event': 'setup', ...}   once: mapped features, groups and time steps
    {'event': 'step', ...}    for each time step: modeled ice and metrics

This file is part of GLIMAT (GPL-3.0-or-later). Author: Yingkui Li.
"""

import numpy as np

MAX_CELLS = 1000        # largest side of the ice maps (larger grids are thinned out)
MAX_POINTS = 5000       # most points on the map

# Metrics over time, as in the summary plots of the tools:
# (axis label, [(metric, label)], metric of the +/- band, limits of the axis)
PANELS = {
    'APCA': [("Mean offset (m)", [('mean_offset_m', "Mean offset")], 'mean_offset_spread', None),
             ("Std. deviation (m)", [('std_offset_m', "Standard deviation")], 'std_offset_spread', None),
             ("Ice area (km²)", [('ice_area_km2', "Modeled ice area")], None, None)],
    'AFDA': [("Vector mean (°)", [('vec_mean_deg', "Vector mean")], None, None),
             ("Lineations (%)", [('normal_alignment_pct', "Active ice"), ('frozen_bed_pct', "Frozen bed"),
                                 ('ice_free_pct', "Ice-free")], None, (0, 100)),
             ("Strength", [('vec_strength', "Vector strength")], None, None),
             ("Cells (10³)", [('active_ice_cells', "Active ice"), ('frozen_bed_cells', "Frozen bed"),
                                    ('ice_free_cells', "Ice-free")], None, None)],
    'APOA': [("Score", [('f1_score', "F1-score"), ('iou', "IoU")], None, (0, 1)),
             ("Score", [('precision', "Precision"), ('recall', "Recall")], None, (0, 1)),
             ("Area (km²)", [('intersecting_model_area_km2', "Modeled ice"), ('field_area_km2', "Mapped ice"),
                             ('tp_area_km2', "Overlap")], None, None)],
    'STPC': [("RMSE (m)", [('rmse_m', "RMSE")], None, None),
             ("Mean abs. diff. (m)", [('mae_m', "Mean absolute difference")], None, None),
             ("Pearson R²", [('r2_corr', "Pearson R²")], None, (0, 1))],
    'LALA': [("Lineations (%)", [('possible_pct', "Lineations that can form")], None, None),
             ("Mean ν score", [('mean_nu', "Mean ν score")], None, None)],
    'ATAT': [("Dates passed (%)", [('modeled_pct', "Model"), ('dated_pct', "Dates")], None, (0, 100)),
             ("RMSE (years)", [('rmse_years', "RMSE so far")], None, None),
             ("Within error (%)", [('within_pct', "Dates within error")], None, (0, 100))],
}

# Metric of the best match: (metric, is a larger value better, text)
BEST = {
    'APCA': ('mean_offset_m', False, "mean offset {:.1f} m"),
    'AFDA': ('vec_mean_deg', False, "vector mean {:.2f}°"),
    'APOA': ('f1_score', True, "F1-score {:.4f}"),
    'STPC': ('rmse_m', False, "RMSE {:.2f} m"),
    'LALA': None,
    'ATAT': None,
}


class LiveView:
    """Sends the results of the time steps. An error here never stops the analysis."""

    def __init__(self, send, log):
        self._send, self._log = send, log
        self._failed = False
        self._parts = {}
        self._chosen = None
        self._names = []
        self.n_groups = 0

    def run(self, function, *arguments):
        """Call function(self, *arguments), which prepares and sends something."""
        if self._failed:
            return
        try:
            function(self, *arguments)
        except Exception as error:
            self._failed = True
            self._log(f"Warning: the dashboard cannot show this analysis ({type(error).__name__}: {error})")

    def setup(self, tool, times, extent=None, shapes=(), points=None, point_groups=None, groups=None,
              value_label="", empty_label="", diverging=False, all_label="All features",
              time_labels=None):
        """
        extent        (west, east, south, north) of the model
        shapes        list of (group number, polygon or not, coordinates)
        points        x and y of the points or cells whose values change
        point_groups  group number of each point
        groups        names of the groups, or None
        value_label, empty_label  meaning of the values and of points without a value
        time_labels   {time step: text for the title, such as its age}
        """
        self.n_groups = len(groups) if groups is not None else 0
        self._names = [name for _, series, band, _ in PANELS[tool]
                       for name in [key for key, _ in series] + [band] if name]
        n_points = 0
        if points is not None:
            points = np.asarray(points, dtype=float).reshape(-1, 2)
            n_points = len(points)
            if n_points > MAX_POINTS:
                self._chosen = np.unique(np.linspace(0, n_points - 1, MAX_POINTS).astype(int))
                points = points[self._chosen]
                if point_groups is not None:
                    point_groups = np.asarray(point_groups)[self._chosen]
        self._send({'event': 'setup', 'tool': tool, 'times': [int(t) for t in times], 'extent': extent,
                    'shapes': list(shapes), 'points': points, 'point_groups': point_groups, 'n_points': n_points,
                    'groups': None if groups is None else [group_name(g) for g in groups],
                    'value_label': value_label, 'empty_label': empty_label, 'diverging': diverging, 'all_label': all_label,
                    'panels': PANELS[tool], 'best': BEST[tool], 'time_labels': time_labels or {}})

    def step(self, time_idx, ice, values, point_values=None):
        """
        ice           result of ice_map() or None
        values        {group number (None: all features): {metric: value}}
        point_values  value of each point (NaN: no value)
        """
        kept = {group: {name: float(v[name]) for name in self._names if name in v} for group, v in values.items()}
        if kept and None not in kept:       # mean of the groups
            kept[None] = {}
            for name in {name for v in kept.values() for name in v}:
                numbers = np.array([v[name] for v in kept.values() if name in v])
                if np.isfinite(numbers).any():
                    kept[None][name] = float(np.mean(numbers[np.isfinite(numbers)]))
        if point_values is not None:
            point_values = np.asarray(point_values, dtype=np.float32)
            if self._chosen is not None:
                point_values = point_values[self._chosen]
        self._send({'event': 'step', 'time': int(time_idx), 'ice': ice, 'values': kept,
                    'point_values': point_values})

    def part(self, time_idx, group, values):
        """Collect the metrics of one group; returns those of all groups when they are complete."""
        parts = self._parts.setdefault(time_idx, {})
        parts[group] = values or {}
        if len(parts) < max(1, self.n_groups):
            return None
        return self._parts.pop(time_idx)


def group_name(value):
    """Name of a group for the list (3.0 of a number field with gaps is 3)"""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def ice_map(mask, extent):
    """Ice cells (row 0 = north) in a compact form; read it with read_ice_map()."""
    mask = np.asarray(mask, dtype=bool)
    west, east, south, north = map(float, extent)
    height, width = mask.shape
    thin = -(-max(height, width) // MAX_CELLS)
    if thin > 1:
        dx, dy = (east - west) / width * thin, (north - south) / height * thin
        mask = mask[thin // 2::thin, thin // 2::thin]
        east, south = west + mask.shape[1] * dx, north - mask.shape[0] * dy
    return np.packbits(mask), mask.shape, (west, east, south, north)


def read_ice_map(ice):
    """Mask and extent of an ice map"""
    bits, shape, extent = ice
    return np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape).astype(bool), extent


def polygon_map(geometries, extent, shape):
    """Ice map of polygons; the shape is that of the model grid."""
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    west, east, south, north = map(float, extent)
    thin = -(-max(shape) // MAX_CELLS)
    if thin > 1:
        dx, dy = (east - west) / shape[1] * thin, (north - south) / shape[0] * thin
        shape = -(-shape[0] // thin), -(-shape[1] // thin)
        east, south = west + shape[1] * dx, north - shape[0] * dy
    geometries = [(g, 1) for g in geometries if g is not None and not g.is_empty]
    mask = np.zeros(shape, dtype=np.uint8)
    if geometries:
        mask = rasterize(geometries, out_shape=shape, transform=from_bounds(west, south, east, north, shape[1],
                                                                            shape[0]), dtype=np.uint8)
    return ice_map(mask, (west, east, south, north))


def map_shapes(gdf, codes=None, extent=None):
    """Lines and polygons of mapped features as (group number, polygon or not, coordinates)"""
    import shapely
    geometries = np.asarray(gdf.geometry.array, dtype=object)
    codes = np.zeros(len(geometries), dtype=int) if codes is None else np.asarray(codes)
    bounds = extent or [b for b in np.asarray(gdf.total_bounds)[[0, 2, 1, 3]]]
    detail = max(bounds[1] - bounds[0], bounds[3] - bounds[2]) / 5000     # less than a pixel
    result = []
    for code, geometry in zip(codes, geometries):
        if geometry is None or geometry.is_empty:
            continue
        if np.isfinite(detail) and detail > 0:
            geometry = shapely.simplify(geometry, detail)
        for part in shapely.get_parts(geometry):
            if part.geom_type == 'Polygon':
                rings = [part.exterior, *part.interiors]
            elif part.geom_type in ('LineString', 'LinearRing'):
                rings = [part]
            else:
                continue
            for number, ring in enumerate(rings):
                coordinates = shapely.get_coordinates(ring)
                if len(coordinates) > 1:
                    result.append((int(code), part.geom_type == 'Polygon' and number == 0, coordinates))
    return result


def group_codes(gdf, id_field):
    """Group number of each feature and the names of the groups (None without groups)"""
    if id_field is None or id_field not in gdf.columns:
        return None, None
    import pandas as pd
    codes, names = pd.factorize(gdf[id_field])
    return codes, list(names)
