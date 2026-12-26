"""
ATAT: Automated Timing Accordance Tool.

Compares the time when the modeled ice left (or reached) dated sites with the
ages of these sites, after:

    Ely, J.C., Clark, C.D., Small, D., Hindmarsh, R.C.A. (2019). ATAT 1.1, the
    Automated Timing Accordance Tool for comparing ice-sheet model output with
    geochronological data. Geoscientific Model Development 12, 933-953.
    https://doi.org/10.5194/gmd-12-933-2019

Original program (C) Jeremy C. Ely, University of Sheffield (GPL-3.0-or-later).
Revised by Yingkui Li, 07/01/2026, and adapted to GLIMAT.

This file is part of GLIMAT (GPL-3.0-or-later). Author: Yingkui Li.
"""

import re
from contextlib import contextmanager

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import xarray as xr
from pyproj import Transformer

from .glimat_utils import TimeStepReader, detect_xy_coords, drawing, grid_edges, save_figure
from .io import model_crs, rename_xy
from .live import ice_map

mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42

NETCDF_ENDINGS = '.nc', '.nc4', '.cdf', '.netcdf'
# Names of the variables in a NetCDF file with dates, as in ATAT
AGE_NAMES = 'deglacial_age', 'advance_age', 'age', 'ages'
ERROR_NAMES = 'error', 'err', 'uncertainty'
ELEVATION_NAMES = 'elevation', 'surface_elevation'
BED_NAMES = 'topg', 'topography', 'bedrock', 'bed'

NOT_COVERED, DISAGREE, AGREE, WITHIN_ERROR = 1, 2, 3, 4
CATEGORIES = {
    NOT_COVERED: ("Not covered by the model", '#a8a8a8', 'x'),
    DISAGREE: ("Disagreement", '#d62728', 's'),
    AGREE: ("Agreement", '#2ca02c', 'o'),
    WITHIN_ERROR: ("Agreement only within the dating error", '#1f77b4', '^'),
}
MANY_DATES = 3000       # more dates are drawn as cells, not as symbols


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def is_netcdf(path):
    return isinstance(path, xr.Dataset) or str(path).lower().endswith(NETCDF_ENDINGS)


@contextmanager
def _open_raw(source):
    """Dataset with the time as in the file; a file is closed again"""
    if isinstance(source, xr.Dataset):
        yield rename_xy(source)
    else:
        with xr.open_dataset(source, decode_times=False) as ds:
            yield rename_xy(ds)


def _time_variable(model):
    """Values and attributes of the time in the file, or None"""
    with _open_raw(model) as ds:
        if 'time' not in ds.variables or ds['time'].ndim != 1:
            return None
        try:
            return np.asarray(ds['time'].values, dtype=float), dict(ds['time'].attrs)
        except (TypeError, ValueError):
            return None


def _to_years(attrs, days=365.2425):
    """Factor from the unit of a time or an age to years, or None if the unit is not known"""
    unit = str(attrs.get('units', '')).strip().lower().split(' ')[0]
    calendar = str(attrs.get('calendar', '')).lower()
    days = 365.0 if calendar in ('365_day', 'noleap') else 360.0 if calendar == '360_day' else days
    for pattern, factor in ((r's|secs?|seconds?', 1 / (days * 86400)), (r'd|days?', 1 / days), (r'ka|kyrs?|kyears?', 1000.0),
                            (r'a|yrs?|years?|common_years?', 1.0)):
        if re.fullmatch(pattern, unit):
            return factor
    return None


def file_ages(model):
    """
    Ages (years before present) of the time steps from the time variable of a
    model, or None if the file does not tell them (time that starts at 0).

    Times before the present are negative, as in PISM, or positive and
    decreasing. Units of seconds, days or thousand years are converted.
    """
    time, attrs = _time_variable(model) or (np.empty(0), {})
    if time.size < 2 or not np.isfinite(time).all():
        return None
    time = time * (_to_years(attrs) or 1.0)
    steps = np.diff(time)
    if (steps > 0).all() and time[0] < 0:
        return -time
    if (steps < 0).all() and time[-1] >= 0:
        return time
    return None


def step_ages(model, n_times, first_age=None, last_age=None):
    """
    Ages (years before present) of all time steps of a model.

    first_age, last_age : ages of the first and the last time step in the file.
    The time steps between them are placed as in the time variable of the file.
    """
    if n_times < 2:
        raise ValueError("ATAT needs a model with at least two time steps.")
    known = file_ages(model)
    if known is not None and len(known) != n_times:
        known = None
    if first_age is None and last_age is None:
        if known is None:
            raise ValueError("The NetCDF file does not tell the ages of its time steps. Please enter the age of the first "
                             "and of the last time step (years before present).")
        return known
    if first_age is None or last_age is None:
        if known is None:
            raise ValueError("Please enter both the age of the first and of the last time step (years before present).")
        first_age = known[0] if first_age is None else first_age
        last_age = known[-1] if last_age is None else last_age
    if not first_age > last_age:
        raise ValueError(f"The first time step ({first_age:g} years BP) must be older than the last one "
                         f"({last_age:g} years BP). Ages are positive before the present.")
    place = np.arange(n_times) / (n_times - 1)
    time = (_time_variable(model) or (np.empty(0), {}))[0]
    if time.size == n_times:
        steps = np.diff(time)
        if np.isfinite(time).all() and ((steps > 0).all() or (steps < 0).all()):
            place = (time - time[0]) / (time[-1] - time[0])
    return first_age + place * (last_age - first_age)


def _same_cells(axis, model_axis):
    """True if the coordinates are those of the model, or continue them (a larger or smaller part of the same grid)"""
    axis, model_axis = np.asarray(axis, dtype=float), np.asarray(model_axis, dtype=float)
    if axis.size < 2 or model_axis.size < 2:
        return False
    cell = (model_axis[-1] - model_axis[0]) / (model_axis.size - 1)
    place = (axis - model_axis[0]) / cell
    return abs(abs(place[-1] - place[0]) - (axis.size - 1)) < 0.05 and np.abs(place - np.rint(place)).max() < 0.05


def read_date_grid(source, model=None, age_unit='years', crs=None, log=None):
    """
    Dates from a NetCDF file in the format of ATAT, one point for each dated cell.

    The variables are age (0 or no data: no date), error, elevation and topg.
    Dates are never interpolated: a date stays one date on every model grid.
    Latitudes and longitudes of the cells place the dates on another grid.

    Ages and errors are returned in years. age_unit is used if the file does not
    tell the unit (such as 'seconds since 1-1-1', years of 365 days as in PISM).
    crs : coordinate system of the model, if its file does not tell it
    """
    with _open_raw(source) as ds:
        return _read_date_grid(ds.load(), model, age_unit, crs, log or (lambda message: None))


def _read_date_grid(ds, model, age_unit, given_crs, log):
    def find(names):
        return next((ds[n] for name in names for n in ds.data_vars if str(n).lower() == name), None)

    age = find(AGE_NAMES)
    if age is None:
        raise ValueError(f"The NetCDF file with the dates has no variable '{AGE_NAMES[2]}'. Variables: "
                         f"{', '.join(map(str, ds.data_vars))}")
    others = {'error': find(ERROR_NAMES), 'elevation': find(ELEVATION_NAMES), 'topg': find(BED_NAMES)}

    def plane(var):
        var = var.squeeze(drop=True)
        if var.ndim != 2:
            raise ValueError(f"The variable '{var.name}' of the dates must be a grid with x and y.")
        first = str(var.dims[0]).lower()
        return var.transpose() if first.startswith(('x', 'lon', 'east')) else var

    def factor(var):
        return _to_years(var.attrs, 365.0) or (1000.0 if age_unit == 'ka' else 1.0)

    if others['error'] is not None:
        others['error'] = others['error'] * factor(others['error'])
    to_years, age = factor(age), plane(age)
    x, y = (ds[name].values if name in ds.variables and ds[name].ndim == 1 else None for name in age.dims[::-1])
    lon, lat = (next((ds[name] for name in ds.variables if str(name).lower() in names and set(ds[name].dims) == set(age.dims)),
                     None) for names in (('lon', 'longitude'), ('lat', 'latitude')))
    crs, same_grid, located = model_crs(ds), False, True
    if model is not None:                                   # the grid of the model, as ATAT expects
        with _open_raw(model) as grid:
            info, grid_crs = detect_xy_coords(grid), given_crs or model_crs(grid)
        located = grid_crs is not None or info['is_geographic']
        if info['kind'] == 'rectilinear':
            if (x is None or y is None) and (info['y'].size, info['x'].size) == age.shape:
                x, y = info['x'], info['y']
            if x is not None and y is not None:
                same_grid = _same_cells(x, info['x']) and _same_cells(y, info['y'])
                if same_grid and grid_crs is not None and lon is not None and lat is not None:
                    # another projection can have the same numbers
                    px, py = Transformer.from_crs(4326, grid_crs, always_xy=True).transform(plane(lon).values, plane(lat).values)
                    gx, gy = np.meshgrid(x, y)
                    same_grid = np.nanmedian(np.hypot(px - gx, py - gy)) < 2 * abs(info['x'][1] - info['x'][0])
            crs = grid_crs if same_grid else crs
    if not same_grid and lon is not None and lat is not None:
        if located or x is None or y is None:
            x, y, crs = plane(lon).values, plane(lat).values, 4326
        else:
            log("Warning: the NetCDF file of the model does not tell its coordinate system. The dates are placed with their "
                "x and y coordinates, which need the same coordinate system as the model.")
    if x is None or y is None:
        raise ValueError("The NetCDF file with the dates has no x and y coordinates, and its grid is not that of the model.")

    values = np.asarray(age.values, dtype=float) * to_years
    rows, columns = np.nonzero(np.isfinite(values) & (values != 0) & (np.abs(values) < 1e30))
    table = {'age': values[rows, columns]}
    for name, var in others.items():
        if var is not None:
            table[name] = np.asarray(plane(var).values, dtype=float)[rows, columns]
    if not len(rows):
        raise ValueError("The NetCDF file has no dates (all ages are 0 or missing).")
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    x, y = (x[rows, columns], y[rows, columns]) if x.ndim == 2 else (x[columns], y[rows])
    return gpd.GeoDataFrame(table, geometry=gpd.points_from_xy(x, y), crs=crs)


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
class TimingAnalyzer:
    """
    Compares modeled and dated ages.

    Inside, times are negative before the present (-12000 = 12,000 years BP), so
    that a later time is a larger number.
    """

    live = None

    def __init__(self, dataset, dates, ages, output_subdirs, prefix='', event='deglacial', extent='thickness',
                 thk_var='thk', mask_var='mask', grounded_ice=2, topg_var='topg', time_indices=None,
                 min_ice_thickness=0.0, margin_uncertainty=False, weighted=False, only_within_error=False,
                 progress_callback=None, cancel_checker=None):
        self.dataset, self.dates = dataset, dates.reset_index(drop=True)
        self.time = -np.asarray(ages, dtype=float)
        self.output_subdirs, self.prefix = output_subdirs, prefix
        self.event, self.extent = event, extent
        self.thk_var, self.mask_var, self.grounded_ice, self.topg_var = thk_var, mask_var, grounded_ice, topg_var
        self.time_indices = list(time_indices)
        self.min_ice_thickness = min_ice_thickness
        self.margin_uncertainty, self.weighted, self.only_within_error = margin_uncertainty, weighted, only_within_error
        self.progress_callback, self.cancel_checker = progress_callback, cancel_checker
        self.figures, self.last_figure = {}, None
        self.table = self.rmse = None

    def set_console(self, console):
        self._log = console

    def _log(self, message):
        print(message)

    def analyze(self):
        """Table of the metrics, or None if the analysis was stopped"""
        self._locate_dates()
        if not self._model_ages():
            return None
        self._compare()
        if self.live:
            self.live.run(self._show_steps)
        self._save()
        self._plot()
        return self.table

    # ----- dates on the grid -----

    def _locate_dates(self):
        info = detect_xy_coords(self.dataset)
        if info['kind'] != 'rectilinear':
            raise ValueError("ATAT needs a model grid with x and y coordinates.")
        x, y = np.asarray(info['x'], dtype=float), np.asarray(info['y'], dtype=float)
        if x.size < 2 or y.size < 2:
            raise ValueError("The model grid is too small.")
        self.x, self.y, self.crs = x, y, self.dates.crs or info['crs']
        self.grid_extent = grid_edges(x, y)
        self.geographic = info['is_geographic']
        self.upward, self.leftward = y[-1] > y[0], x[-1] < x[0]
        px, py = self.dates.geometry.x.to_numpy(), self.dates.geometry.y.to_numpy()
        west, east, south, north = self.grid_extent
        inside = (px >= west) & (px <= east) & (py >= south) & (py <= north)
        if not inside.all():
            self._log(f"Warning: {int((~inside).sum())} of {len(inside)} dates are outside the model grid and are not used")
        if not inside.any():
            raise ValueError("No date is on the model grid. Please check the coordinate systems of the dates and the model.")
        self.dates = self.dates[inside].reset_index(drop=True)
        px, py = px[inside], py[inside]

        def cell(position, axis):
            number = np.rint((position - axis[0]) / ((axis[-1] - axis[0]) / (axis.size - 1))).astype(int)
            return np.clip(number, 0, axis.size - 1)
        self.columns, self.rows = cell(px, x), cell(py, y)
        self.xy = np.column_stack([px, py])

        # Dates in the 10 x 10 cells around each date (Ely et al., 2019, section 3.2)
        count = np.zeros((y.size, x.size))
        np.add.at(count, (self.rows, self.columns), 1)
        self.weights = ndi.convolve(count, np.ones((10, 10)), mode='constant')[self.rows, self.columns]
        self.dated = -self.dates['age'].to_numpy(dtype=float)
        self.error = self.dates['error'].to_numpy(dtype=float)
        self.elevation = self.dates['elevation'].to_numpy(dtype=float)
        cells = len(set(zip(self.rows.tolist(), self.columns.tolist())))
        self._log(f"Dates on the model grid: {len(self.dates)} in {cells} cells")
        if cells < len(self.dates) and len(self.dates) <= MANY_DATES:
            self._log("  Several dates are in the same cell, and each of them counts. Ely et al. (2019) recommend to choose "
                      "the most reliable one.")

    # ----- ages of the model -----

    def _model_ages(self):
        """Time when the ice left (last time) or reached (first time) each date. False if the user stopped it."""
        steps = TimeStepReader(self.dataset)
        rows, columns, n = self.rows, self.columns, len(self.dates)
        has_thickness = self.thk_var in self.dataset
        high = np.isfinite(self.elevation) & (self.elevation != 0) & (self.event == 'deglacial')
        bed = self.dates['topg'].to_numpy(dtype=float) if 'topg' in self.dates else None
        model_bed = bed is None and self.topg_var in self.dataset
        if high.any() and not (has_thickness and (bed is not None or model_bed)):
            self._log("Warning: the elevations of the samples are not used, because this needs the ice thickness and the "
                      "bed elevation (topg)")
            high[:] = False
        self.uses_elevation = bool(high.any())
        if self.uses_elevation:
            self._log(f"Samples with an elevation: {int(high.sum())}. They are ice-free when the ice surface is below them.")

        modeled, with_margin = np.full(n, np.nan), np.full(n, np.nan)
        self.reached = np.full(n, -1)           # number of the time step when the map shows the modeled age
        self.reached_margin = np.full(n, -1)
        self.ice_maps, self.any_ice, before = {}, None, None
        for number, t in enumerate(self.time_indices):
            if self.cancel_checker and self.cancel_checker():
                return False
            if self.progress_callback:
                self.progress_callback(30 + int(50 * number / len(self.time_indices)), f"Reading time step {t}")
            thickness = steps.get(self.thk_var, t) if has_thickness else None
            if self.extent == 'mask':
                ice = np.asarray(steps.get(self.mask_var, t) == self.grounded_ice)
            else:
                ice = np.asarray(thickness > self.min_ice_thickness)
            self.any_ice = ice.copy() if self.any_ice is None else self.any_ice | ice
            if self.live:
                self.ice_maps[t] = ice_map(self._north_up(ice), self.grid_extent)
            covered = ice[rows, columns]
            covered_uncertain = covered
            if self.uses_elevation:
                base = steps.get(self.topg_var, t)[rows, columns] if model_bed else bed
                surface = base + np.nan_to_num(thickness[rows, columns])
                covered = covered & ~(high & (surface < self.elevation))
                uncertainty = np.abs(base - self.elevation)
                covered_uncertain = covered_uncertain & ~(high & (surface < self.elevation + uncertainty))
            if before is not None:
                old_ice, old_covered, old_uncertain = before
                earlier, now = self.time[self.time_indices[number - 1]], self.time[t]
                if self.event == 'deglacial':        # the last time counts
                    change = old_covered & ~covered
                    near = self._near(old_ice & ~ice) | (old_uncertain & ~covered_uncertain)
                    margin_time = now
                else:                               # the first time counts
                    change = ~old_covered & covered & np.isnan(modeled)
                    near = self._near(~old_ice & ice) & np.isnan(with_margin)
                    margin_time = earlier
                modeled[change], self.reached[change] = earlier, t
                with_margin[near], self.reached_margin[near] = margin_time, t
            before = ice, covered, covered_uncertain
        self.modeled = {False: modeled, True: with_margin}
        return True

    def _near(self, changed):
        """Dates with a change of the ice in their cell or in one of the 8 cells around it"""
        padded = np.pad(changed, 1)
        near = np.zeros(len(self.rows), dtype=bool)
        for dy in range(3):
            for dx in range(3):
                near |= padded[self.rows + dy, self.columns + dx]
        return near

    def _north_up(self, grid):
        grid = grid[::-1] if self.upward else grid
        return grid[:, ::-1] if self.leftward else grid

    # ----- comparison -----

    def _agree(self, modeled, error):
        """Deglacial dates are minimum ages of the retreat, dates of an advance maximum ages (Ely et al., 2019)"""
        with np.errstate(invalid='ignore'):
            if self.event == 'deglacial':
                return modeled <= self.dated + error
            return modeled >= self.dated - error

    def _compare(self):
        rows, self.results = [], {}
        for margin in (False, True):
            modeled = self.modeled[margin]
            covered = np.isfinite(modeled)
            agree = covered & self._agree(modeled, 0)
            within = covered & self._agree(modeled, self.error)
            category = np.where(~covered, NOT_COVERED, np.where(agree, AGREE, np.where(within, WITHIN_ERROR, DISAGREE)))
            difference = self.dated - modeled
            self.results[margin] = {'covered': covered, 'within': within, 'category': category, 'difference': difference}
            total = len(modeled)
            for name, chosen, of in (("Covered by the model", covered, total),
                                     ("Agreement without the dating error", agree, int(covered.sum())),
                                     ("Agreement within the dating error", within, int(covered.sum()))):
                rows.append({'dates': name, 'margin_uncertainty': margin, 'number': int(chosen.sum()), 'of': of,
                             'percent': 100 * chosen.sum() / of if of else np.nan,
                             'rmse_years': rmse(difference[chosen]),
                             'weighted_rmse_years': rmse(difference[chosen] / self.weights[chosen])})
        self.table = pd.DataFrame(rows)
        self.rmse = float(self.table['rmse_years'][3 if self.margin_uncertainty else 0])

        self._log("\n" + "=" * 80)
        self._log(f"ATAT: {'DEGLACIAL' if self.event == 'deglacial' else 'ADVANCE'} DATES ({len(self.dated)})")
        self._log("=" * 80)
        for row in rows:
            margin = ", with margin uncertainty" if row['margin_uncertainty'] else ""
            if row['number']:
                self._log(f"{row['dates']}{margin}: {row['number']} of {row['of']} ({row['percent']:.1f}%), RMSE = "
                          f"{row['rmse_years']:.1f} years, weighted RMSE = {row['weighted_rmse_years']:.1f} years")
            else:
                self._log(f"{row['dates']}{margin}: 0 of {row['of']}")
        if not self.results[self.margin_uncertainty]['covered'].any():
            change = "disappears from" if self.event == 'deglacial' else "advances over"
            self._log(f"Warning: the modeled ice never {change} a dated site in these time steps, so that no ages can be compared")

    # ----- output -----

    def _shown_difference(self):
        result = self.results[self.margin_uncertainty]
        shown = result['within'] if self.only_within_error else result['covered']
        values = np.where(shown, result['difference'], np.nan)
        return values / self.weights if self.weighted else values

    def _grid(self, values, combine):
        """Values of the dates on the model grid (north up)"""
        grid = np.full((self.y.size, self.x.size), np.nan)
        cells = pd.DataFrame({'row': self.rows, 'column': self.columns, 'value': values}).dropna()
        if len(cells):
            cells = getattr(cells.groupby(['row', 'column'])['value'], combine)().reset_index()
            grid[cells['row'], cells['column']] = cells['value']
        return self._north_up(grid)

    def _save(self):
        folders = self.output_subdirs
        path = folders['csv'] / f"{self.prefix}_metrics.csv"
        self.table.to_csv(path, index=False)
        self._log(f"\nMetrics saved to: {path}")

        table = pd.DataFrame({'x': self.xy[:, 0], 'y': self.xy[:, 1], 'age_bp': -self.dated, 'error': self.error})
        if self.uses_elevation:
            table['elevation'] = self.elevation
        table['weight'] = self.weights
        for margin, suffix in ((False, ''), (True, '_margin')):
            result = self.results[margin]
            table[f'model_age_bp{suffix}'] = 0.0 - self.modeled[margin]
            table[f'difference{suffix}'] = result['difference']
            table[f'category{suffix}'] = result['category']
        path = folders['csv'] / f"{self.prefix}_dates.csv"
        table.to_csv(path, index=False)
        self._log(f"Modeled age of each date saved to: {path}")
        layer = gpd.GeoDataFrame(table, geometry=gpd.points_from_xy(table['x'], table['y']), crs=self.crs)
        self.dates_file = folders['dates'] / f"{self.prefix}_dates.gpkg"
        layer.to_file(self.dates_file, driver='GPKG')

        import rasterio
        from rasterio.transform import from_bounds
        west, east, south, north = self.grid_extent
        # Several dates in a cell: lowest category (worst agreement) and mean difference
        for name, values, combine in (('category', self.results[self.margin_uncertainty]['category'], 'min'),
                                      ('difference', self._shown_difference(), 'mean')):
            grid = self._grid(values, combine)
            path = folders['rasters'] / f"{self.prefix}_{name}.tif"
            with rasterio.open(path, 'w', driver='GTiff', height=grid.shape[0], width=grid.shape[1], count=1,
                               dtype='float32', nodata=-9999, compress='deflate',
                               crs=self.crs.to_wkt() if self.crs is not None else None,
                               transform=from_bounds(west, south, east, north, grid.shape[1], grid.shape[0])) as file:
                file.write(np.nan_to_num(grid, nan=-9999).astype('float32'), 1)
            self._log(f"Raster saved to: {path}")

    @drawing
    def _plot(self):
        """Maps of the categories and differences, and modeled against dated ages"""
        result = self.results[self.margin_uncertainty]
        many = len(self.dated) > MANY_DATES
        west, east, south, north = self.grid_extent
        frame = (west, east, south, north)
        fig, axes = plt.subplots(1, 3, figsize=(19, 6.6), layout='constrained')
        for ax in axes[:2]:
            ax.imshow(np.where(self._north_up(self.any_ice), 1.0, np.nan), extent=frame, cmap='Blues', vmin=0, vmax=6,
                      interpolation='nearest')
            if self.geographic:
                ax.set_xlabel("Longitude")
                ax.set_ylabel("Latitude")
                continue
            for axis, name in ((ax.xaxis, "Easting"), (ax.yaxis, "Northing")):
                axis.set_major_locator(mpl.ticker.MaxNLocator(6))
                axis.set_major_formatter(mpl.ticker.FuncFormatter(lambda value, _: f"{value / 1000:,.10g}"))
                axis.set_label_text(f"{name} (km)")

        numbers = {key: int((result['category'] == key).sum()) for key in CATEGORIES}
        if many:
            colors = mpl.colors.ListedColormap([color for _, color, _ in CATEGORIES.values()])
            axes[0].imshow(self._grid(result['category'], 'min'), extent=frame, cmap=colors, vmin=0.5, vmax=4.5,
                           interpolation='nearest')
        handles = []
        for key, (label, color, marker) in CATEGORIES.items():
            chosen = result['category'] == key
            if not many:
                axes[0].scatter(*self.xy[chosen].T, c=color, marker=marker, s=32, linewidths=1.2 if marker == 'x' else 0.4,
                                **({} if marker == 'x' else {'edgecolors': 'white'}))
            handles.append(mpl.lines.Line2D([], [], ls='', marker='s' if many else marker, color=color,
                                            label=f"{label} ({numbers[key]})"))
        axes[0].legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0), ncol=2, borderaxespad=4.5, fontsize=9, frameon=False)
        axes[0].set_title("Agreement of the model with the dates")

        shown = self._shown_difference()
        known = np.isfinite(shown)
        limit = float(np.abs(shown[known]).max()) if known.any() else 1.0
        limit = limit or 1.0
        if many:
            picture = axes[1].imshow(self._grid(shown, 'mean'), extent=frame, cmap='seismic', vmin=-limit, vmax=limit,
                                     interpolation='nearest')
        else:
            axes[1].scatter(*self.xy[~known].T, facecolors='white', edgecolors='#888888', s=18, linewidths=0.7)
            picture = axes[1].scatter(*self.xy[known].T, c=shown[known], cmap='seismic', vmin=-limit, vmax=limit, s=36,
                                      edgecolors='#444444', linewidths=0.4)
        fig.colorbar(picture, ax=axes[1], shrink=0.8,
                     label="Date - model (years; positive: model is earlier)" + (" / weight" if self.weighted else ""))
        axes[1].set_title("Age difference" + (" of the dates within error" if self.only_within_error else "")
                          + (", weighted" if self.weighted else ""))

        ax, modeled = axes[2], -self.modeled[self.margin_uncertainty]
        covered = result['covered']
        if covered.any():
            ages = -self.dated
            if not many:
                ax.errorbar(ages[covered], modeled[covered], xerr=self.error[covered], fmt='none', ecolor='#bbbbbb', lw=0.8)
            for key in (DISAGREE, WITHIN_ERROR, AGREE):
                chosen = result['category'] == key
                _, color, marker = CATEGORIES[key]
                ax.scatter(ages[chosen], modeled[chosen], c=color, marker=marker, s=6 if many else 30, edgecolors='white',
                           linewidths=0 if many else 0.4, zorder=3)
            both = np.concatenate([ages[covered], modeled[covered]])
            low, high = both.min(), both.max()
            pad = 0.05 * (high - low) or 100.0
            ax.plot([low - pad, high + pad], [low - pad, high + pad], color='#444444', ls='--', lw=1, label="1:1 line")
            ax.set_xlim(high + pad, low - pad)      # younger to the right
            ax.set_ylim(high + pad, low - pad)
            ax.legend(loc='best', fontsize=9)
        else:
            ax.text(0.5, 0.5, "No dates are covered by the model", ha='center', va='center', transform=ax.transAxes)
        ax.set_xlabel("Dated age (years BP)")
        ax.set_ylabel("Modeled age (years BP)")
        ax.grid(True, alpha=0.3)
        ax.set_title("Modeled and dated ages")
        row = 3 if self.margin_uncertainty else 0
        percent = [self.table['percent'][row], self.table['percent'][row + 2]]
        text = f"{percent[0]:.1f}% of {len(self.dated)} dates covered"
        if covered.any():
            text += f", {percent[1]:.1f}% of these within error, RMSE {self.rmse:.0f} years"
        fig.suptitle(f"ATAT, {'deglacial' if self.event == 'deglacial' else 'advance'} dates"
                     + (" with margin uncertainty" if self.margin_uncertainty else "") + f": {text}", fontsize=13)
        path = self.output_subdirs['plots'] / f"{self.prefix}_atat.pdf"
        save_figure(self, fig, path, dpi=200)
        fig.savefig(path.with_suffix('.png'), dpi=150)
        plt.close(fig)
        self._log(f"Plot saved to: {path}")

    # ----- dashboard -----

    def _show_steps(self, live):
        result = self.results[self.margin_uncertainty]
        reached = self.reached_margin if self.margin_uncertainty else self.reached
        covered, difference = result['covered'], result['difference']
        total = len(self.dated)
        live.setup('ATAT', self.time_indices, self.grid_extent, points=self.xy,
                   value_label="Date - model (years; positive: model is earlier)", empty_label="No modeled age yet",
                   diverging=True, all_label="All dates",
                   time_labels={t: f"{0.0 - self.time[t]:,.0f} years BP" for t in self.time_indices})
        for t in self.time_indices:
            now = covered & (reached <= t)
            live.step(t, self.ice_maps[t], {None: {
                'modeled_pct': 100 * now.sum() / total, 'dated_pct': 100 * (self.dated <= self.time[t]).sum() / total,
                'rmse_years': rmse(difference[now]),
                'within_pct': 100 * result['within'][now].sum() / now.sum() if now.any() else np.nan}},
                np.where(now, difference, np.nan))
        self.ice_maps = {}


def rmse(values):
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else np.nan
