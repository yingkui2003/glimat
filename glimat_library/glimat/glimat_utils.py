"""
/*********************************************************************************
* Shared utilities for GLIMAT plugin                                             *
*                                                                                *
* Functions here are used by multiple analyzers (APCA, AFDA, LALA,               *
* polygon overlap, point comparison) and are safe to call from any of them.      *
*                                                                                *
* This file is part of GLIMAT Plugin.                                            *
*                                                                                *
* Author: Yingkui Li                                                             *
* Department of Geography & Sustainability                                       *
* University of Tennessee, Knoxville, TN 37996                                   *
* Email: yli32@utk.edu                                                           *
* Copyright(C): 2026 Yingkui Li                                                  *
*                                                                                *
* Version: 1.0.0                                                                 *
*********************************************************************************/
"""

import functools
import gc
import threading
import time
import numpy as np

import geopandas as gpd
from rasterio.features import shapes
from rasterio.transform import from_origin
from shapely.geometry import shape
from shapely.ops import unary_union

from pyproj import CRS, Transformer


def _quiet(message):
    """Logger for messages that would repeat at every time step."""


class DrawingLock:
    """
    Matplotlib must not be used by two threads at once. The analyses hold this
    lock while they draw their figures, and the dashboard while it draws.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._wanted = -1.0             # last time that the window had to wait

    def __enter__(self):
        # Let a waiting dashboard go first, so that it is updated in between
        end = time.monotonic() + 0.3
        while time.monotonic() - self._wanted < 0.15 and time.monotonic() < end:
            time.sleep(0.005)
        self._lock.acquire()

    def __exit__(self, *error):
        self._lock.release()

    def try_acquire(self):
        """For the window: never waits; if this returns False, try again soon."""
        ready = self._lock.acquire(blocking=False)
        self._wanted = -1.0 if ready else time.monotonic()
        return ready

    def release(self):
        self._lock.release()


DRAWING = DrawingLock()


def drawing(function):
    """Decorator of the functions that draw a figure with matplotlib"""
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with DRAWING:
            return function(*args, **kwargs)
    return wrapper


def save_figure(owner, fig, path, **options):
    """
    Save a figure of an analyzer.

    Summary figures are also kept in owner.figures (if the analyzer has this
    dict), so that notebooks can show them. The last figure is always
    available as owner.last_figure.
    """
    time_step_plot = path.parent == owner.output_subdirs.get('time_step_plots')
    if time_step_plot and path.suffix == '.png':
        # Less compression: the same picture, but faster to write
        options.setdefault('pil_kwargs', {'compress_level': 3})
    fig.savefig(path, **options)
    owner.last_figure = fig
    if time_step_plot:
        # Free the memory of the closed figures from time to time
        owner.n_step_plots = getattr(owner, 'n_step_plots', 0) + 1
        if owner.n_step_plots % 10 == 0:
            gc.collect()
    figures = getattr(owner, 'figures', None)
    if figures is not None and not time_step_plot:
        name = path.stem
        if owner.prefix and name.startswith(f"{owner.prefix}_"):
            name = name[len(owner.prefix) + 1:]
        figures[name] = fig

# --------------------------------------------------------------------------- #
# Coordinate-system detection
# --------------------------------------------------------------------------- #
_RECTILINEAR_PAIRS = [
    ('x', 'y'),
    ('easting', 'northing'),
    ('projection_x_coordinate', 'projection_y_coordinate'),
    ('xc', 'yc'),
    ('x_coord', 'y_coord'),
    ('E', 'N'),
    ('east', 'north'),
    ('lon', 'lat'),
    ('longitude', 'latitude'),
    ('rlon', 'rlat'),
]

_GEOGRAPHIC_PAIRS = {
    ('lon', 'lat'), ('longitude', 'latitude'),
    ('long', 'lat'), ('lng', 'lat'),
}


def infer_crs(ds):
    """Best-effort CRS from a dataset (rio.crs, attrs, grid_mapping var)."""
    try:
        if hasattr(ds, 'rio') and ds.rio.crs is not None:
            return CRS.from_user_input(ds.rio.crs)
    except Exception:
        pass
    for attr in ('crs_wkt', 'spatial_ref', 'crs', 'proj4'):
        if attr in ds.attrs:
            try:
                return CRS.from_user_input(ds.attrs[attr])
            except Exception:
                pass
    for var in ds.variables:
        attrs = ds[var].attrs
        for key in ('crs_wkt', 'spatial_ref'):
            if key in attrs:
                try:
                    return CRS.from_user_input(attrs[key])
                except Exception:
                    pass
    return None


def detect_xy_coords(ds):
    """
    Locate x/y coordinate arrays and classify the grid.

    Returns
    -------
    dict with keys:
        kind          : 'rectilinear' | 'curvilinear' | 'unstructured' | None
        x_name, y_name: str
        x, y          : np.ndarray (1D rectilinear, 2D curvilinear, else None)
        is_geographic : bool
        crs           : pyproj.CRS or None
    """
    for xname, yname in _RECTILINEAR_PAIRS:
        if xname in ds.coords and yname in ds.coords:
            x = np.asarray(ds[xname].values)
            y = np.asarray(ds[yname].values)
            if x.ndim == 1 and y.ndim == 1:
                kind = 'rectilinear'
            elif x.ndim == 2 and y.ndim == 2:
                kind = 'curvilinear'
            else:
                continue
            return {
                'kind': kind,
                'x_name': xname, 'y_name': yname,
                'x': x, 'y': y,
                'is_geographic': (xname.lower(), yname.lower())
                                 in _GEOGRAPHIC_PAIRS,
                'crs': infer_crs(ds),
            }

    x_hints = ('x', 'east', 'lon', 'rlon', 'column')
    y_hints = ('y', 'north', 'lat', 'rlat', 'row')
    xname = next((c for c in ds.coords
                  if any(h in c.lower() for h in x_hints)), None)
    yname = next((c for c in ds.coords
                  if any(h in c.lower() for h in y_hints)), None)
    if xname and yname:
        x = np.asarray(ds[xname].values)
        y = np.asarray(ds[yname].values)
        if x.ndim == 1 and y.ndim == 1:
            return {
                'kind': 'rectilinear',
                'x_name': xname, 'y_name': yname,
                'x': x, 'y': y,
                'is_geographic': (xname.lower(), yname.lower())
                                 in _GEOGRAPHIC_PAIRS,
                'crs': infer_crs(ds),
            }

    if 'ncol' in ds.dims:
        return {'kind': 'unstructured',
                'x_name': None, 'y_name': None, 'x': None, 'y': None,
                'is_geographic': False, 'crs': infer_crs(ds)}

    return {'kind': None,
            'x_name': None, 'y_name': None, 'x': None, 'y': None,
            'is_geographic': False, 'crs': infer_crs(ds)}


# --------------------------------------------------------------------------- #
# Reprojection helpers
# --------------------------------------------------------------------------- #
def reproject_regular_grid(x, y, ice_mask, ice_thickness, src_crs, dst_crs):
    """
    Reproject a regular lon/lat grid to a regular grid in dst_crs.

    Returns (x_new, y_new, mask_new, thick_new).
    """
    if src_crs is None:
        raise ValueError(
            "Cannot reproject: source CRS unknown. The dataset is lon/lat "
            "but carries no CRS metadata (crs_wkt / spatial_ref / rio.crs)."
        )
    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)

    xx, yy = np.meshgrid(x, y)
    xp, yp = transformer.transform(xx, yy)
    xmin, xmax = float(np.nanmin(xp)), float(np.nanmax(xp))
    ymin, ymax = float(np.nanmin(yp)), float(np.nanmax(yp))

    dx_proj = float(np.nanmedian(np.abs(np.diff(xp, axis=1))))
    dy_proj = float(np.nanmedian(np.abs(np.diff(yp, axis=0))))
    nx = max(2, int(np.ceil((xmax - xmin) / dx_proj)) + 1)
    ny = max(2, int(np.ceil((ymax - ymin) / dy_proj)) + 1)
    x_new = np.linspace(xmin, xmax, nx)
    y_new = np.linspace(ymin, ymax, ny)

    xn, yn = np.meshgrid(x_new, y_new)
    lon_i, lat_i = transformer.transform(xn, yn, direction='INVERSE')
    pts = np.column_stack([lat_i.ravel(), lon_i.ravel()])

    from scipy.interpolate import RegularGridInterpolator
    interp_mask = RegularGridInterpolator(
        (y, x), ice_mask.astype(float),
        method='nearest', bounds_error=False, fill_value=0.0,
    )
    mask_new = (interp_mask(pts).reshape(ny, nx) >= 0.5)

    if ice_thickness is not None:
        interp_thk = RegularGridInterpolator(
            (y, x), ice_thickness.astype(float),
            method='linear', bounds_error=False, fill_value=np.nan,
        )
        thick_new = interp_thk(pts).reshape(ny, nx)
    else:
        thick_new = None

    return x_new, y_new, mask_new, thick_new


def regrid_curvilinear_to_rectilinear(x2d, y2d, mask2d, thickness2d,
                                      src_crs, dst_crs, target_resolution):
    """Regrid a 2D curvilinear grid to a rectilinear grid in dst_crs."""
    if src_crs is None or dst_crs is None:
        raise ValueError(
            "Curvilinear regridding requires both source and target CRS."
        )
    from scipy.interpolate import griddata

    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    xp, yp = transformer.transform(x2d, y2d)

    xmin, xmax = float(np.nanmin(xp)), float(np.nanmax(xp))
    ymin, ymax = float(np.nanmin(yp)), float(np.nanmax(yp))
    x_new = np.arange(xmin, xmax + target_resolution, target_resolution)
    y_new = np.arange(ymin, ymax + target_resolution, target_resolution)
    xn, yn = np.meshgrid(x_new, y_new)

    pts_src = np.column_stack([xp.ravel(), yp.ravel()])

    mask_new = (griddata(pts_src, mask2d.astype(float).ravel(),
                         (xn, yn), method='nearest', fill_value=0.0) >= 0.5)

    if thickness2d is not None:
        thick_new = griddata(pts_src, thickness2d.astype(float).ravel(),
                             (xn, yn), method='linear',
                             fill_value=np.nan)
    else:
        thick_new = None

    return x_new, y_new, mask_new, thick_new


# --------------------------------------------------------------------------- #
# Native-resolution and extent detection
# --------------------------------------------------------------------------- #
def detect_native_cell_size(ds, coord_info=None, logger=None):
    """Return the native grid spacing in map units, or None if not derivable."""
    logger = logger or (lambda msg: None)
    info = coord_info if coord_info is not None else detect_xy_coords(ds)

    if info['kind'] == 'rectilinear':
        if info['is_geographic']:
            logger("  Dataset is geographic; supply cell_size in "
                   "target-CRS metres if auto-detection is needed.")
            return None
        x = np.asarray(info['x'], dtype=float)
        y = np.asarray(info['y'], dtype=float)
        if x.size < 2 or y.size < 2:
            return None
        dx = float(np.abs(np.diff(x)).mean())
        dy = float(np.abs(np.diff(y)).mean())
        native = (dx + dy) / 2.0
        if native < 1.0:
            logger(f"  Warning: detected cell size {native:.6f} — "
                   f"likely degrees, not metres")
        return native

    if info['kind'] in ('curvilinear', 'unstructured'):
        logger(f"  Cannot auto-detect cell size for {info['kind']} grid; "
               f"supply cell_size explicitly.")
    return None


def grid_edges(x, y):
    """
    Outer edges (xmin, xmax, ymin, ymax) of a regular grid.

    x and y are the coordinates of the cell centers, so that the grid reaches
    half a cell further on each side.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    half_x = abs(x[1] - x[0]) / 2 if x.size > 1 else 0.0
    half_y = abs(y[1] - y[0]) / 2 if y.size > 1 else 0.0
    return (float(x.min() - half_x), float(x.max() + half_x),
            float(y.min() - half_y), float(y.max() + half_y))


def model_cells(n_cells, cell_size, native_size, n_native):
    """Model rows (or columns) at the centers of n_cells cells of another size, both from the same edge."""
    cells = np.floor((np.arange(n_cells) + 0.5) * cell_size / native_size).astype(int)
    return np.clip(cells, 0, n_native - 1)


def get_dataset_extent(ds, coord_info=None, logger=None):
    """Return (xmin, xmax, ymin, ymax) for a rectilinear grid, or None."""
    logger = logger or (lambda msg: None)
    info = coord_info if coord_info is not None else detect_xy_coords(ds)

    if info['kind'] == 'rectilinear':
        if info['is_geographic']:
            logger("  Geographic dataset — plot extent will be "
                   "per-step in target CRS")
            return None
        x = np.asarray(info['x'], dtype=float)
        y = np.asarray(info['y'], dtype=float)
        extent = grid_edges(x, y)
        logger(f"  Dataset extent: "
               f"X[{extent[0]:.0f}, {extent[1]:.0f}], "
               f"Y[{extent[2]:.0f}, {extent[3]:.0f}]")
        logger(f"  Grid dimensions: {len(x)} x {len(y)} cells")
        return extent

    logger(f"  Warning: no rectilinear x/y for extent (kind={info['kind']})")
    return None


# --------------------------------------------------------------------------- #
# Ice-variable handling
# --------------------------------------------------------------------------- #
def get_ice_variable(ds, ice_variable='thk', logger=None):
    """Find the ice variable in the dataset, falling back to common names."""
    logger = logger or print

    if ice_variable in ds.data_vars:
        logger(f"Using ice variable: {ice_variable}")
        return ds[ice_variable]

    for var in ('thk', 'land_ice_thickness', 'ice_thickness',
                'usurf', 'topg'):
        if var in ds.data_vars:
            logger(f"Using ice variable: {var}")
            return ds[var]

    logger(f"Available variables: {list(ds.data_vars.keys())}")
    for var in ds.data_vars:
        if var not in ('time_bounds', 'mapping', 'pism_config',
                       'run_stats', 'timestamp'):
            logger(f"Using variable: {var}")
            return ds[var]

    raise ValueError(
        f"No ice thickness variable found. Tried: {ice_variable} and "
        f"common names"
    )


def detect_ice_type(ice_values, logger=None):
    """
    Classify an ice variable as 'thickness', 'fraction', or 'mask'.

    Rules:
    - integer dtype, unique values subset of {0, 1}  → 'mask'
    - integer dtype, more than two values            → 'mask' (+ warning)
    - float dtype, all values within [0, 1]          → 'fraction'
    - float dtype, any value outside [0, 1]          → 'thickness'
    """
    logger = logger or print
    arr = (ice_values.values if hasattr(ice_values, 'values')
           else np.asarray(ice_values))

    flat = arr.ravel()
    if flat.size > 500_000:
        rng = np.random.RandomState(42)
        sample = flat[rng.choice(flat.size, 500_000, replace=False)]
    else:
        sample = flat

    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        raise ValueError(
            "Ice variable contains no finite values; cannot auto-detect "
            "ice type."
        )

    is_integer = np.issubdtype(arr.dtype, np.integer)
    vmin, vmax = float(finite.min()), float(finite.max())
    unique = np.unique(finite)

    if is_integer:
        if set(unique.tolist()) <= {0, 1}:
            logger("  Auto-detected ice type: MASK "
                   "(integer, values {0, 1})")
            return 'mask'
        logger(
            f"  Auto-detected ice type: MASK "
            f"(integer, {len(unique)} values {unique[:10].tolist()}...); "
            f"treating any value >= 1 as ice. If this is a PISM-style mask "
            f"(0=ocean, 1=land, 2=grounded, 3=floating), pre-process it to a "
            f"binary ice mask first."
        )
        return 'mask'

    if vmin >= 0.0 and vmax <= 1.0:
        logger(f"  Auto-detected ice type: FRACTION "
               f"(float, range [{vmin:.3f}, {vmax:.3f}])")
        return 'fraction'

    logger(f"  Auto-detected ice type: THICKNESS "
           f"(float, range [{vmin:.2f}, {vmax:.2f}])")
    return 'thickness'


def get_ice_threshold(ice_type, min_ice_thickness=1.0):
    """Effective 'ice present' threshold for the given ice type."""
    if ice_type == 'mask':
        return 1.0
    if ice_type == 'fraction':
        return 0.5
    return min_ice_thickness


# --------------------------------------------------------------------------- #
# Reading time steps
# --------------------------------------------------------------------------- #
class TimeStepReader:
    """
    Reads the variables of a model for single time steps.

    A few time steps are read together and kept for a short time. A moving
    time window then reads each time step only once, and compressed files with
    several time steps in one chunk are not unpacked again for every step.
    The arrays are shared: copy them before changing values.
    """

    def __init__(self, dataset, window_size=1, max_mb=32):
        self.dataset = dataset
        self.window_size = max(1, int(window_size))
        self.max_bytes = max_mb * 1e6
        self._blocks = {}       # variable -> {block number: array (time first)}
        self._sizes = {}        # variable -> time steps in one block
        self._lock = threading.Lock()

    def block_size(self, name):
        """Number of time steps of a variable that are read together."""
        if name not in self._sizes:
            da = self.dataset[name]
            n_times = da.sizes['time']
            step = max(1, da.size // max(1, n_times)) * da.dtype.itemsize
            size = max(1, min(16, int(self.max_bytes // step)))
            chunks = da.encoding.get('chunksizes')
            if chunks and len(chunks) == da.ndim:
                chunk = int(chunks[da.dims.index('time')])
                if chunk > 1 and chunk * step <= 8 * self.max_bytes:
                    size = chunk * max(1, size // chunk)
            self._sizes[name] = max(1, min(size, n_times))
        return self._sizes[name]

    def get(self, name, time_idx):
        """Values of a variable at one time step (numpy array)."""
        da = self.dataset[name]
        if 'time' not in da.dims:
            return da.values
        with self._lock:
            size = self.block_size(name)
            number, position = divmod(int(time_idx), size)
            blocks = self._blocks.setdefault(name, {})
            if number not in blocks:
                needed = -(-(self.window_size - 1) // size) + 1
                while len(blocks) >= needed:
                    del blocks[next(iter(blocks))]
                values = da.isel(time=slice(number * size,
                                            (number + 1) * size)).values
                blocks[number] = np.moveaxis(values, da.dims.index('time'), 0)
            return blocks[number][position]


# --------------------------------------------------------------------------- #
# Ice mask builder (window or single step)
# --------------------------------------------------------------------------- #
def get_ice_mask_window(dataset, time_indices, min_ice_thickness=1.0,
                        ice_variable='thk', ice_type=None,
                        use_accumulative=True, logger=None, steps=None):
    """
    Build an ice mask over a time window, plus the mean ice variable value.

    Parameters
    ----------
    dataset : xarray.Dataset
    time_indices : list of int
        Must be non-empty.
    min_ice_thickness : float
        Used only when ice_type == 'thickness'.
    ice_variable : str
        Preferred ice variable name; falls back to common names.
    ice_type : str or None
        'thickness', 'fraction', 'mask', or None to auto-detect from
        the first time step.
    use_accumulative : bool
        True: union (ice present if ANY step). False: intersection
        (ice present if ALL steps).
    logger : callable, optional
    steps : TimeStepReader, optional
        Reader of the dataset (keeps the time steps of the last window).

    Returns
    -------
    ice_mask : np.ndarray of bool
    ice_value_mean : np.ndarray
        Mean of the ice variable over the window (thickness / fraction /
        mask); same shape as ice_mask.
    ice_type : str
        The resolved ice type.
    """
    if not time_indices:
        raise ValueError("time_indices cannot be empty")

    if ice_type is None:
        ds_first = dataset.isel(time=time_indices[0])
        ice_vals = get_ice_variable(ds_first, ice_variable, logger=logger)
        ice_type = detect_ice_type(ice_vals, logger=logger)

    threshold = get_ice_threshold(ice_type, min_ice_thickness)

    ice_mask_total = None
    ice_value_sum = None
    count = 0
    steps = steps or TimeStepReader(dataset, len(time_indices))
    ice_name = get_ice_variable(dataset, ice_variable, logger=logger).name

    for t_idx in time_indices:
        ice_vals = steps.get(ice_name, t_idx)

        ice_present_step = ice_vals >= threshold

        if ice_mask_total is None:
            ice_mask_total = ice_present_step.copy()
            ice_value_sum = ice_vals.astype(float).copy()
        else:
            if use_accumulative:
                ice_mask_total = ice_mask_total | ice_present_step
            else:
                ice_mask_total = ice_mask_total & ice_present_step
            ice_value_sum += ice_vals
        count += 1

    ice_value_mean = ice_value_sum / count if count > 0 else None
    return ice_mask_total, ice_value_mean, ice_type

# --------------------------------------------------------------------------- #
# Ice-outline extraction for one time step
# --------------------------------------------------------------------------- #
def extract_ice_outline(dataset, time_idx, min_ice_thickness=1.0,
                       cell_size=500, crs=None, ice_variable='thk',
                       use_time_window=False, window_size=5,
                       use_accumulative_ice=True,
                       coord_info=None, ice_type=None,
                       logger=None, steps=None):
    """
    Extract a modeled ice outline for one time step (or a moving window).

    Returns
    -------
    outline_gdf : geopandas.GeoDataFrame or None
    ice_area_km2 : float
    ice_thickness : numpy.ndarray or None
        Values of the ice variable (thickness / fraction / mask), aligned
        with `extent`.
    extent : list or None
        [xmin, xmax, ymin, ymax] in map units.
    """
    logger = logger or print
    # ---- 1. Build ice mask --------------------------------------------
    if use_time_window and window_size > 1:
        half_window = window_size // 2
        start_idx = max(0, time_idx - half_window)
        end_idx = min(len(dataset.time), time_idx + half_window + 1)
        time_indices = list(range(start_idx, end_idx))

        logger(f"    Time window: indices {start_idx} to {end_idx - 1} "
               f"({len(time_indices)} steps)")

        ice_mask, ice_thickness, ice_type = get_ice_mask_window(
            dataset, time_indices, min_ice_thickness,
            ice_variable, ice_type=ice_type,
            use_accumulative=use_accumulative_ice, logger=_quiet,
            steps=steps,
        )
    else:
        steps = steps or TimeStepReader(dataset)
        ice_name = get_ice_variable(dataset, ice_variable, logger=_quiet).name
        ice_thickness = steps.get(ice_name, time_idx)

        if ice_type is None:
            ice_type = detect_ice_type(ice_thickness, logger=logger)

        threshold = get_ice_threshold(ice_type, min_ice_thickness)
        ice_mask = ice_thickness >= threshold

    if not np.any(ice_mask):
        return None, 0, None, None, ice_type     # ← extra return value

    # ---- 2. Resolve coordinates / CRS -------------------------------------
    info = coord_info if coord_info is not None else detect_xy_coords(dataset)

    if info['kind'] == 'rectilinear':
        x = np.asarray(info['x'], dtype=float)
        y = np.asarray(info['y'], dtype=float)
        if info['is_geographic']:
            if crs is None:
                raise ValueError(
                    "Dataset is geographic (lon/lat) but no target CRS was "
                    "provided. Pass the shapefile's CRS as `crs`."
                )
            x, y, ice_mask, ice_thickness = reproject_regular_grid(
                x, y, ice_mask, ice_thickness, info['crs'], crs,
            )
            outline_crs = crs
        else:
            outline_crs = info['crs'] if info['crs'] is not None else crs
            if (info['crs'] is not None and crs is not None
                    and not info['crs'].equals(crs)):
                logger(f"  Note: the outline has the CRS of the dataset "
                       f"({info['crs'].name}), the field data {crs.name}.")
        extent = list(grid_edges(x, y))
        transform = from_origin(
            west=extent[0],
            north=extent[3],
            xsize=float(abs(x[1] - x[0])),
            ysize=float(abs(y[1] - y[0])),
        )

    elif info['kind'] == 'curvilinear':
        x, y, ice_mask, ice_thickness = regrid_curvilinear_to_rectilinear(
            info['x'], info['y'], ice_mask, ice_thickness,
            src_crs=info['crs'], dst_crs=crs,
            target_resolution=cell_size,
        )
        outline_crs = crs
        extent = list(grid_edges(x, y))
        transform = from_origin(
            west=extent[0], north=extent[3],
            xsize=float(abs(x[1] - x[0])),
            ysize=float(abs(y[1] - y[0])),
        )

    elif info['kind'] == 'unstructured':
        raise ValueError(
            "Unstructured grids (dim 'ncol') are not supported by APCA. "
            "Regrid the dataset to a rectilinear grid first "
            "(e.g. with xESMF or cdo remapbil)."
        )
    else:
        raise ValueError(
            "Could not identify x/y coordinates. Found dims: "
            f"{list(dataset.dims)}, coords: {list(dataset.coords)}. "
            "Supported: 1D rectilinear (x/y, easting/northing, "
            "projection_x_coordinate/projection_y_coordinate, lon/lat with "
            "target CRS), or 2D curvilinear lon/lat."
        )

    # ---- 3. Vectorise and filter ------------------------------------------
    y_ascending = (len(y) < 2) or (y[1] >= y[0])
    ice_int = (np.flipud(ice_mask.astype(np.uint8))
               if y_ascending else ice_mask.astype(np.uint8))

    try:
        results = shapes(ice_int, mask=ice_int == 1, transform=transform)
        polygons = [shape(geom) for geom, value in results if value == 1]

        if polygons:
            px_area = abs(transform.a * transform.e)
            min_area = px_area * 4
            polygons = [p for p in polygons if p.area >= min_area]

            if polygons:
                ice_polygon = unary_union(polygons)
                ice_area_km2 = ice_polygon.area / 1e6
                outline_gdf = gpd.GeoDataFrame(
                    {'time_idx': [time_idx], 'area_km2': [ice_area_km2]},
                    geometry=[ice_polygon],
                    crs=outline_crs,
                )
                return outline_gdf, ice_area_km2, ice_thickness, extent, ice_type

    except Exception as e:
        logger(f"  Error converting to polygons: {e}")

    return None, 0, None, None, ice_type     # ← extra return value

# --------------------------------------------------------------------------- #
# Time-coordinate repair
# --------------------------------------------------------------------------- #
def fix_time_coordinates(ds, logger=None):
    """
    Replace corrupted time coordinates with a simple integer index.

    Many PISM and ice-sheet model outputs write broken or ambiguous time
    values. Forcing time to a 0..N-1 integer axis lets the analyzers index
    time steps directly.

    Returns a NEW dataset (does not mutate the input).
    """
    logger = logger or print
    logger("=" * 60)
    logger("FIXING TIME COORDINATES")
    logger("=" * 60)

    n_times = len(ds.time)
    if n_times > 0:
        logger(f"Original time range: "
               f"{ds.time.values[0]} to {ds.time.values[-1]}")

    ds = ds.assign_coords(time=np.arange(n_times))
    ds.time.attrs['long_name'] = 'time'
    ds.time.attrs['units'] = 'years since simulation start'

    if n_times > 0:
        logger(f"Fixed time range: "
               f"{ds.time.values[0]} to {ds.time.values[-1]}")
    logger(f"Number of time steps: {n_times}")

    return ds