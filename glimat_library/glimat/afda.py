"""
/*********************************************************************************
* AFDA (Ice Flow Direction Analysis) with Moving Time Window:                    * 
* ============================================================                   *
* Compares modeled ice flow directions with field observations                   *
*                                                                                * 
* Features:                                                                      *
* - Derive flow direction based on start and end points of the lineations        *
* - Moving time window for smoothing U and V velocities                          *
* - Accumulative ice mask for the time window                                    *
* - Ice-free and fozen bed conditions                                            *
*                                                                                * 
* Developed based on the original AML code by Li et al (2007)                    *
* Enhanced with moving time window support                                       *
*                                                                                * 
* This file is part of GLIMAT Plugin.                                            *
*                                                                                *
* Author: Yingkui Li                                                             *
* Department of Geography & Sustainability                                       *
* University of Tennessee, Knoxville, TN 37996                                   * 
* Email: yli32@utk.edu                                                           *
* Start date: 06/01/2026                                                         *
* Finalized date: 09/17/2026                                                     *
* Copyright(C): 2026 Yingkui Li                                                  * 
*                                                                                *
* Version: 1.0.0                                                                 *
*********************************************************************************/
"""

import gc

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from scipy import stats
from shapely.geometry import box

# Shared utilities
from .io import read_vector
from .glimat_utils import (
    drawing,
    TimeStepReader,
    save_figure,
    get_ice_variable,
    detect_ice_type,
    get_ice_threshold,
    get_ice_mask_window,
    detect_xy_coords,
    infer_crs,
    detect_native_cell_size,
    grid_edges,
    model_cells,
)
from .live import ice_map, map_shapes

mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42


# --------------------------------------------------------------------------- #
# Constants (following the original AML code by Li et al. 2007)
# --------------------------------------------------------------------------- #
ICE_FREE_VALUE = 9999.0      # Ice-free areas (AML uses 9999)
FROZEN_BED_VALUE = 888.0     # Frozen-bed areas (AML uses 888)
NO_DATA_VALUE = -9999.0      # No-data value

# Angular-difference classification thresholds (degrees)
FROZEN_BED_MIN_DIFF = 360.0    # diff > 360° and <= 2000° -> frozen bed
FROZEN_BED_MAX_DIFF = 2000.0   # diff > 2000°              -> ice-free

def compute_velocity_window(dataset, time_indices,
                            u_var='uvelbase', v_var='vvelbase', steps=None):
    """
    Compute average velocity components over a time window.

    Returns
    -------
    u_mean, v_mean : numpy.ndarray or (None, None)
        Mean U/V velocity over the window, or (None, None) if no data found.
    """
    u_sum = None
    v_sum = None
    count = 0

    u_name = next((name for name in (u_var, 'uvelbase', 'uvelsurf', 'uvel', 'ubar')
                   if name in dataset), None)
    v_name = next((name for name in (v_var, 'vvelbase', 'vvelsurf', 'vvel', 'vbar')
                   if name in dataset), None)
    steps = steps or TimeStepReader(dataset, len(time_indices))

    for t_idx in time_indices:
        u = steps.get(u_name, t_idx) if u_name else None
        v = steps.get(v_name, t_idx) if v_name else None

        if u is not None and v is not None:
            if u_sum is None:
                u_sum = u.copy()
                v_sum = v.copy()
            else:
                u_sum += u
                v_sum += v
            count += 1

    if count > 0:
        return u_sum / count, v_sum / count
    return None, None

def compute_model_flow_direction_window(dataset, center_idx, window_size,
                                        min_ice_thickness=1.0,
                                        velocity_threshold=1.0,
                                        u_var='uvelbase', v_var='vvelbase',
                                        ice_var='thk', ice_type=None,
                                        use_accumulative_ice=True,
                                        logger=None, steps=None):
    """
    Compute ice flow direction using a moving time window.

    Returns
    -------
    model_raster : numpy.ndarray
        Raster with flow directions (ICE_FREE_VALUE, FROZEN_BED_VALUE, or deg).
    ice_present : numpy.ndarray of bool
        Boolean mask where ice is present.
    """
    logger = logger or print

    half_window = window_size // 2
    start_idx = max(0, center_idx - half_window)
    end_idx = min(len(dataset.time), center_idx + half_window + 1)
    time_indices = list(range(start_idx, end_idx))

    logger(f"    Time window: indices {start_idx} to {end_idx - 1} "
           f"({len(time_indices)} steps)")

    u_mean, v_mean = compute_velocity_window(
        dataset, time_indices, u_var, v_var, steps=steps)

    ice_present, _, _ = get_ice_mask_window(
        dataset, time_indices, min_ice_thickness,
        ice_var, ice_type,
        use_accumulative_ice,
        logger=logger, steps=steps,
    )

    model_raster = np.full(ice_present.shape, ICE_FREE_VALUE, dtype=np.float32)

    if not np.any(ice_present):
        logger("    No ice present in this time window")
        return model_raster, ice_present

    if u_mean is None or v_mean is None:
        logger("    Warning: No velocity data found. "
               "All ice classified as frozen.")
        model_raster[ice_present] = FROZEN_BED_VALUE
        return model_raster, ice_present

    velocity_mag = np.sqrt(u_mean ** 2 + v_mean ** 2)
    active_ice = ice_present & (velocity_mag >= velocity_threshold)
    frozen_ice = ice_present & (velocity_mag < velocity_threshold)

    model_raster[frozen_ice] = FROZEN_BED_VALUE
    logger(f"    Frozen ice cells: {int(np.sum(frozen_ice)):,}")

    if np.any(active_ice):
        direction_rad = np.arctan2(v_mean, u_mean)
        direction_deg = (90 - np.degrees(direction_rad)) % 360
        model_raster[active_ice] = direction_deg[active_ice]
        logger(f"    Active ice cells: {int(np.sum(active_ice)):,}")
        logger(f"    Max velocity: "
               f"{float(np.max(velocity_mag[active_ice])):.2f} m/a")
    else:
        logger("    No active ice (all frozen)")

    return model_raster, ice_present

# --------------------------------------------------------------------------- #
# Main analyzer
# --------------------------------------------------------------------------- #
class PISMAFDA:
    """PISM Ice Flow Direction Analysis with moving time window."""

    def __init__(self, pism_dataset, shapefile_path, output_subdirs,
                prefix="", time_indices=None, min_ice_thickness=1.0,
                velocity_threshold=1.0, cell_size=None,
                use_basal_velocity=True, save_rasters=False,
                u_var='uvelbase', v_var='vvelbase', ice_var='thk',
                ice_type=None, use_time_window=False,
                window_size=10, use_accumulative_ice=True,
                progress_callback=None, cancel_checker=None,
                logger=None):                     # ← new parameter        

        # 1. logger first — _log() is used below
        self.console = logger

        # 2. dataset reference
        self.pism_dataset = pism_dataset

        # 3. coordinate info — MUST exist before the next call
        self._coord_info = detect_xy_coords(pism_dataset)

        # 4. now pass it
        # ---- Native-resolution detection ----------------------------------
        detected = detect_native_cell_size(
            pism_dataset, self._coord_info, logger=self._log
        )
        if cell_size is None:
            if detected is None:
                raise ValueError(
                    "Could not detect native cell size from dataset; "
                    "please supply cell_size explicitly."
                )
            cell_size = detected
            self._log(f"  Auto-detected native cell size: {cell_size:.1f} m")
        elif detected is not None and abs(cell_size - detected) > 1e-6:
            self._log(
                f"  Note: user cell_size={cell_size:.1f} m differs from "
                f"native {detected:.1f} m"
            )

        self.cell_size = cell_size

        self.velocity_threshold = velocity_threshold
        self.output_subdirs = output_subdirs
        self.use_basal_velocity = use_basal_velocity
        self.save_rasters = save_rasters
        self.prefix = prefix

        self.u_var = u_var
        self.v_var = v_var
        self.ice_var = ice_var
        self.min_ice_thickness = min_ice_thickness

        # ---- Ice type: auto-detect unless explicitly given ------------------
        if ice_type is None:
            ds_first = (pism_dataset.isel(time=0)
                        if 'time' in pism_dataset.dims else pism_dataset)
            ice_vals = None
            if ice_var in ds_first:
                ice_vals = ds_first[ice_var].values
            else:
                for var in ('thk', 'land_ice_thickness', 'mask',
                            'land_ice_area_fraction'):
                    if var in ds_first:
                        ice_vals = ds_first[var].values
                        break
            if ice_vals is None:
                raise ValueError(
                    f"Cannot auto-detect ice type: variable '{ice_var}' not found "
                    f"and none of the common names exist either."
                )
            self.ice_type = detect_ice_type(ice_vals, logger=self._log)
        else:
            self.ice_type = ice_type
            self._log(f"  Ice type explicitly set: {ice_type.upper()}")

        # Effective threshold used internally for the mask
        self.ice_threshold = get_ice_threshold(self.ice_type, min_ice_thickness)

        self.use_time_window = use_time_window
        # Ensure odd window size
        self.window_size = window_size if window_size % 2 == 1 else window_size + 1
        self._steps = TimeStepReader(
            pism_dataset, self.window_size if use_time_window else 1)
        self.use_accumulative_ice = use_accumulative_ice

        self.progress_callback = progress_callback
        self.cancel_checker = cancel_checker
        self._is_cancelled = False

        self.ICE_FREE = ICE_FREE_VALUE
        self.FROZEN_BED = FROZEN_BED_VALUE
        self.NO_DATA = NO_DATA_VALUE
        self.crs = None

        # ---- Grid / transform -------------------------------------------- #
        if 'x' in pism_dataset.dims and 'y' in pism_dataset.dims:
            self.x = pism_dataset.x.values
            self.y = pism_dataset.y.values
            # Outer edges of the grid (x and y are the cell centers)
            west, east, south, north = grid_edges(self.x, self.y)
            self.netcdf_bounds = [west, south, east, north]
            self.transform = from_origin(
                west=west,
                north=north,
                xsize=abs(self.x[1] - self.x[0]),
                ysize=abs(self.y[1] - self.y[0]),
            )
            self.model_shape = (len(self.y), len(self.x))
        else:
            first_var = list(pism_dataset.data_vars.values())[0]
            self.model_shape = first_var.shape[-2:]
            self.netcdf_bounds = [0, 0, self.model_shape[1], self.model_shape[0]]
            self.transform = from_origin(0, self.model_shape[0],
                                         cell_size, cell_size)

        self.model_crs = self._coord_info.get('crs') or infer_crs(pism_dataset)

        self._log(f"\nNetCDF bounds: {self.netcdf_bounds}")
        self._log(f"Model shape: {self.model_shape}")

        # ---- Load & rasterize field observations (once) ------------------ #
        self._log("\nLoading and rasterizing field observations (one time)...")
        self.field_gdf = self.load_field_observations(shapefile_path)

        # Prefer shapefile CRS if present, otherwise fall back to NetCDF CRS
        self.crs = self.field_gdf.crs if self.field_gdf.crs is not None else self.model_crs

        valid_geoms = self.field_gdf[
            self.field_gdf.geometry.notna() & ~self.field_gdf.geometry.is_empty
        ]
        geom_types = set(valid_geoms.geom_type.unique())

        self._log(f"The input field lineation is: {geom_types}")

        if geom_types <= {"LineString", "MultiLineString"} and geom_types:
            (self.field_raster,
             self.field_transform,
             self.field_confidence) = self.rasterize_flow_lines(
                self.field_gdf, self.netcdf_bounds, self.cell_size,
                min_confidence=0.5,
            )
        elif geom_types <= {"Point", "MultiPoint"} and geom_types:
            (self.field_raster,
             self.field_transform,
             self.field_confidence) = self.rasterize_flow_points(
                self.field_gdf, self.netcdf_bounds, self.cell_size,
                direction_col=None, min_confidence=0.5,
            )
        else:
            raise ValueError(
                f"Unsupported or mixed geometry types in field_gdf: {geom_types}"
            )

        # Save static field raster (always; independent of save_rasters)
        field_path = (self.output_subdirs['rasters']
                      / f"{self.prefix}_field_flow_static.tif")
        field_transform_gis = from_origin(
            self.netcdf_bounds[0], self.netcdf_bounds[3],
            self.cell_size, self.cell_size,
        )
        with rasterio.open(
            field_path, 'w',
            driver='GTiff',
            height=self.field_raster.shape[0],
            width=self.field_raster.shape[1],
            count=1,
            dtype=self.field_raster.dtype,
            crs=self.crs,
            transform=field_transform_gis,
            nodata=self.NO_DATA,
        ) as dst:
            dst.write(self.field_raster, 1)
        self._log(f"    Static field raster saved to: {field_path}")

        # Static field confidence raster (resultant length in [0, 1])
        conf_path = (self.output_subdirs['rasters']
                    / f"{self.prefix}_field_confidence_static.tif")
        with rasterio.open(
            conf_path, 'w',
            driver='GTiff',
            height=self.field_confidence.shape[0],
            width=self.field_confidence.shape[1],
            count=1,
            dtype=self.field_confidence.dtype,
            crs=self.crs,
            transform=field_transform_gis,       # same transform as field_raster
            nodata=0.0,
        ) as dst:
            dst.write(self.field_confidence, 1)
        self._log(f"    Static field confidence raster saved to: {conf_path}")

        # Precompute valid field mask
        self.valid_field_mask = (
            (self.field_raster != self.NO_DATA)
            & (self.field_raster >= 0)
            & (self.field_raster <= 360)
        )
        self._log(f"    Field cells with direction: "
                  f"{int(np.sum(self.valid_field_mask))}")

        # ---- Time indices ------------------------------------------------- #
        if 'time' in pism_dataset.dims:
            if time_indices is None:
                if self.use_time_window:
                    half_win = self.window_size // 2
                    self.time_indices = list(
                        range(half_win, len(pism_dataset.time) - half_win)
                    )
                else:
                    self.time_indices = list(range(len(pism_dataset.time)))
            else:
                self.time_indices = [i for i in time_indices
                                     if i < len(pism_dataset.time)]
            self._log(f"\nTime steps available: {len(pism_dataset.time)}")
            self._log(f"Analyzing {len(self.time_indices)} time indices")
            if self.use_time_window:
                self._log(f"Using moving time window "
                          f"(size={self.window_size}, "
                          f"accumulative_ice={self.use_accumulative_ice})")
        else:
            self.time_indices = [0]

        # ---- Results placeholders ---------------------------------------- #
        self.results = []
        self.time_series = None

        # Best-match placeholders (populated by analyze_time_series)
        self.best_match_time = None
        self.best_match_vec_mean = None
        self.best_match_result = None

        self._log("\nAFDA Analysis initialized")
        self._log(f"  Time steps to analyze: {len(self.time_indices)}")
        self._log(f"  Cell size: {self.cell_size} m")
        self._log(f"  Velocity variables: U='{self.u_var}', V='{self.v_var}'")
        self._log(f"  Ice variable: '{self.ice_var}' (type: {self.ice_type})")
        if self.ice_type == 'thickness':
            self._log(f"  Ice threshold: min thickness = "
                    f"{min_ice_thickness} m")
        elif self.ice_type == 'fraction':
            self._log(f"  Ice threshold: fraction >= 0.5 "
                    f"(min_ice_thickness is ignored)")
        else:
            self._log(f"  Ice threshold: mask >= 1 "
                    f"(min_ice_thickness is ignored)")

        self._log(f"  Velocity threshold: {self.velocity_threshold} m/a")
        window_status = (f"Enabled (size={self.window_size})"
                         if self.use_time_window else "Disabled")
        self._log(f"  Moving time window: {window_status}")
        self._log(f"  Field raster shape: {self.field_raster.shape}")
        self._log(f"  Valid field cells: {int(np.sum(self.valid_field_mask))}")

    # ------------------------------------------------------------------ #
    # Logging / cancellation
    # ------------------------------------------------------------------ #
    def set_console(self, console_callback):
        """Set a console callback for debug messages."""
        self.console = console_callback

    def _log(self, message):
        if self.console:
            self.console(message)
        else:
            print(message)

    def cancel(self):
        """Cancel the analysis."""
        self._is_cancelled = True
        self._log("\n  Cancellation requested for AFDA analysis...")

    def is_cancelled(self):
        """Check whether the analysis has been cancelled."""
        if self.cancel_checker:
            return self.cancel_checker()
        return self._is_cancelled

    # ------------------------------------------------------------------ #
    # Field observations
    # ------------------------------------------------------------------ #
    def load_field_observations(self, shapefile_path):
        """Load field observations from line features."""
        gdf = read_vector(shapefile_path, log=self._log)

        self._log(f"  Original CRS: {gdf.crs}")
        self._log(f"  Original bounds: {gdf.total_bounds}")
        self._log(f"  Number of features: {len(gdf)}")

        if self.crs is not None and gdf.crs != self.crs:
            self._log("  Reprojecting shapefile to target CRS")
            gdf = gdf.to_crs(self.crs)

        clip_box = box(*self.netcdf_bounds)
        original_count = len(gdf)
        gdf = gdf.clip(clip_box)
        self._log(f"  Features before clipping: {original_count}, "
                  f"after clipping: {len(gdf)}")

        return gdf

    def rasterize_flow_lines(self, gdf, bounds, cell_size,
                            min_confidence=0.5):
        """
        Rasterize flow-direction lines to their center points.

        Each line contributes its start->end chord bearing to exactly one
        cell (the cell containing its midpoint). Where several lines'
        midpoints fall in the same cell:

        - If exactly one point is present: cell direction = that point's
        direction, confidence = 1.0.
        - If two or more points are present: cell direction = circular mean,
        confidence = resultant length R in [0, 1]. Points that all agree
        give R = 1; anti-parallel points give R = 0.

        Cells with confidence < `min_confidence` are marked NO_DATA.

        Returns
        -------
        direction_raster : np.ndarray of float32
            Flow direction in degrees [0, 360); NO_DATA_VALUE where absent
            or unreliable.
        transform : rasterio.Affine
        confidence_raster : np.ndarray of float32
            Resultant length in [0, 1]; 0 where NO_DATA.
        """
        # New (bounds now span outer cell edges, so no + 1 is needed):
        width = max(1, int(round((bounds[2] - bounds[0]) / cell_size)))
        height = max(1, int(round((bounds[3] - bounds[1]) / cell_size)))
        transform = from_origin(bounds[0], bounds[3], cell_size, cell_size)

        self._log(f"    Rasterizing lines to center points: "
                f"{width} x {height} cells, cell size {cell_size} m")

        sin_sum = np.zeros((height, width), dtype=np.float64)
        cos_sum = np.zeros((height, width), dtype=np.float64)
        sample_counts = np.zeros((height, width), dtype=np.int32)

        line_count = 0
        point_count = 0
        skipped_outside = 0
        skipped_degenerate = 0

        midpoint_records = []

        for _, row in gdf.iterrows():
            geom = row.geometry
            if geom.geom_type == 'LineString':
                lines = [geom]
            elif geom.geom_type == 'MultiLineString':
                lines = list(geom.geoms)
            else:
                continue

            for line in lines:
                if line.length == 0:
                    skipped_degenerate += 1
                    continue

                line_count += 1
                coords = list(line.coords)
                start, end = coords[0], coords[-1]
                dx = end[0] - start[0]
                dy = end[1] - start[1]
                if dx == 0 and dy == 0:
                    skipped_degenerate += 1
                    continue

                angle_deg = np.degrees(np.arctan2(dx, dy)) % 360
                s = np.sin(np.deg2rad(angle_deg))
                c = np.cos(np.deg2rad(angle_deg))

                center = line.interpolate(0.5, normalized=True)
                col = int(np.floor((center.x - bounds[0]) / cell_size))
                row_idx = int(np.floor((bounds[3] - center.y) / cell_size))

                if not (0 <= col < width and 0 <= row_idx < height):
                    skipped_outside += 1
                    continue

                sin_sum[row_idx, col] += s
                cos_sum[row_idx, col] += c
                sample_counts[row_idx, col] += 1
                point_count += 1

                midpoint_records.append({
                    "x": float(center.x),
                    "y": float(center.y),
                    "direction": float(angle_deg),
                    "col_idx": int(col),
                    "row_idx": int(row_idx),
                    "geometry": center,
                })

        # ------------------------------------------------------------------ #
        # Convert accumulators -> direction + confidence
        # ------------------------------------------------------------------ #
        direction_raster = np.full((height, width), NO_DATA_VALUE,
                                dtype=np.float32)
        confidence_raster = np.zeros((height, width), dtype=np.float32)

        single_mask = (sample_counts == 1)
        multi_mask = (sample_counts > 1)

        n_single = int(np.sum(single_mask))
        n_multi = int(np.sum(multi_mask))

        # ---- Single-point cells: direction = the point, confidence = 1 ----
        if n_single > 0:
            single_rad = np.arctan2(sin_sum[single_mask], cos_sum[single_mask])
            single_deg = (np.degrees(single_rad) + 360) % 360
            direction_raster[single_mask] = single_deg.astype(np.float32)
            confidence_raster[single_mask] = 1.0

        # ---- Multi-point cells: circular mean, confidence = resultant ----
        if n_multi > 0:
            multi_rad = np.arctan2(sin_sum[multi_mask], cos_sum[multi_mask])
            multi_deg = (np.degrees(multi_rad) + 360) % 360

            R = (np.sqrt(sin_sum[multi_mask] ** 2 + cos_sum[multi_mask] ** 2)
                / sample_counts[multi_mask])

            confident = R >= min_confidence

            # Assign direction only to confident multi-point cells
            multi_deg_out = np.full(multi_deg.shape, NO_DATA_VALUE,
                                    dtype=np.float32)
            multi_deg_out[confident] = multi_deg[confident].astype(np.float32)
            direction_raster[multi_mask] = multi_deg_out

            R_out = np.zeros(multi_deg.shape, dtype=np.float32)
            R_out[confident] = R[confident].astype(np.float32)
            confidence_raster[multi_mask] = R_out

        # ------------------------------------------------------------------ #
        # Reporting
        # ------------------------------------------------------------------ #
        n_occupied = n_single + n_multi
        n_confident = int(np.sum(direction_raster != NO_DATA_VALUE))
        n_conflict = n_occupied - n_confident

        self._log(f"    Processed {line_count} line segments")
        self._log(f"    Placed {point_count} center points into cells")
        if skipped_outside > 0:
            self._log(f"    Skipped {skipped_outside} lines whose center "
                    f"fell outside bounds")
        if skipped_degenerate > 0:
            self._log(f"    Skipped {skipped_degenerate} degenerate "
                    f"(zero-length) lines")

        self._log(f"    Occupied cells: {n_occupied}")
        self._log(f"      Single-point cells (confidence 1.0): {n_single}")
        self._log(f"      Multi-point cells: {n_multi}")

        if n_multi > 0:
            multi_conf = confidence_raster[multi_mask]
            multi_conf_valid = multi_conf[multi_conf > 0]
            if multi_conf_valid.size > 0:
                self._log(f"      Multi-point confidence: "
                        f"min={multi_conf_valid.min():.3f}, "
                        f"mean={multi_conf_valid.mean():.3f}, "
                        f"max={multi_conf_valid.max():.3f}")

        if n_conflict > 0:
            self._log(f"    Excluded due to conflicting evidence "
                    f"(R < {min_confidence}): {n_conflict}")

        # Save derived line midpoints & directions to shapefile
        if midpoint_records and "shape_files" in self.output_subdirs:
            shp_dir = self.output_subdirs["shape_files"]
            shp_dir.mkdir(parents=True, exist_ok=True)
            midpoints_path = shp_dir / f"{self.prefix}_lineation_midpoints.shp"

            midpoints_gdf = gpd.GeoDataFrame(midpoint_records, crs=self.crs)
            midpoints_gdf.to_file(midpoints_path)
            self._log(f"    Derived lineation midpoints saved to: {midpoints_path}")

        return direction_raster, transform, confidence_raster

    def _detect_direction_col(self, gdf):
        """
        Find a numeric column whose valid values fall within.
        Prioritizes common direction-related column names if multiple match.
        """
        # Ignore geometry, standard coordinate/index names, and ID columns
        ignore_exact = {"x", "y", "z", "lat", "lon", "latitude", "longitude", "id", "fid", "oid", "objectid", "index"}
        preferred_names = ("direction", "dir", "azimuth", "az", "bearing", "angle", "heading", "flow_dir")

        candidates = []
        for col in gdf.columns:
            if col == gdf.geometry.name:
                continue
            col_lower = col.lower()
            if col_lower in ignore_exact or col_lower.endswith("_id"):
                continue

            # Must be a numeric dtype (exclude booleans)
            if not pd.api.types.is_numeric_dtype(gdf[col]) or pd.api.types.is_bool_dtype(gdf[col]):
                continue

            # Drop NaNs and NO_DATA_VALUE before checking range
            valid_vals = gdf[col].dropna()
            valid_vals = valid_vals[valid_vals != NO_DATA_VALUE]

            if valid_vals.empty:
                continue

            if (valid_vals >= 0).all() and (valid_vals <= 360).all():
                candidates.append(col)

        if not candidates:
            raise ValueError(
                "Could not auto-detect a direction column with values in [0, 360]."
            )

        # If multiple columns fit, prefer one with a direction-like name
        for col in candidates:
            if any(key in col.lower() for key in preferred_names):
                return col

        if len(candidates) > 1:
            self._log(
                f"    Multiple columns match [0, 360] {candidates}; "
                f"defaulting to '{candidates[0]}'"
            )

        return candidates[0]

    def rasterize_flow_points(self, gdf, bounds, cell_size,
                              direction_col=None, min_confidence=0.5):
        """
        Rasterize flow-direction points using a direction attribute field.

        Each point contributes its direction bearing (in degrees) to the cell
        containing its coordinates. Where several points fall in the same cell:

        - If exactly one point is present: cell direction = that point's
          direction, confidence = 1.0.
        - If two or more points are present: cell direction = circular mean,
          confidence = resultant length R in. Points that all agree
          give R = 1; anti-parallel points give R = 0.

        Cells with confidence < `min_confidence` are marked NO_DATA.

        Parameters
        ----------
        gdf : gpd.GeoDataFrame
            Point or MultiPoint GeoDataFrame.
        bounds : tuple of float
            (minx, miny, maxx, maxy) spatial extent.
        cell_size : float
            Grid resolution in map units.
        direction_col : str, default "direction"
            Column name containing flow direction in degrees.
        min_confidence : float, default 0.5
            Minimum resultant length R required to retain multi-point cells.

        Returns
        -------
        direction_raster : np.ndarray of float32
            Flow direction in degrees [0, 360); NO_DATA_VALUE where absent
            or unreliable.
        transform : rasterio.Affine
        confidence_raster : np.ndarray of float32
            Resultant length in; 0 where NO_DATA.
        """
        if direction_col is None:
            direction_col = self._detect_direction_col(gdf)
        elif direction_col not in gdf.columns:
            raise ValueError(f"Direction column '{direction_col}' not found in GeoDataFrame.")        

        # New (bounds now span outer cell edges, so no + 1 is needed):
        width = max(1, int(round((bounds[2] - bounds[0]) / cell_size)))
        height = max(1, int(round((bounds[3] - bounds[1]) / cell_size)))
        transform = from_origin(bounds[0], bounds[3], cell_size, cell_size)

        self._log(f"    Rasterizing points using '{direction_col}' field: "
                  f"{width} x {height} cells, cell size {cell_size} m")

        sin_sum = np.zeros((height, width), dtype=np.float64)
        cos_sum = np.zeros((height, width), dtype=np.float64)
        sample_counts = np.zeros((height, width), dtype=np.int32)

        point_count = 0
        skipped_outside = 0
        skipped_invalid = 0

        for _, row in gdf.iterrows():
            geom = row.geometry
            val = row[direction_col]

            # Skip null/empty geometries or NaN/NoData direction values
            if geom is None or geom.is_empty or pd.isna(val) or val == NO_DATA_VALUE:
                skipped_invalid += 1
                continue

            if geom.geom_type == 'Point':
                points = [geom]
            elif geom.geom_type == 'MultiPoint':
                points = list(geom.geoms)
            else:
                skipped_invalid += 1
                continue

            angle_deg = float(val) % 360
            s = np.sin(np.deg2rad(angle_deg))
            c = np.cos(np.deg2rad(angle_deg))

            for pt in points:
                col = int(np.floor((pt.x - bounds[0]) / cell_size))
                row_idx = int(np.floor((bounds[3] - pt.y) / cell_size))

                if not (0 <= col < width and 0 <= row_idx < height):
                    skipped_outside += 1
                    continue

                sin_sum[row_idx, col] += s
                cos_sum[row_idx, col] += c
                sample_counts[row_idx, col] += 1
                point_count += 1

        # ------------------------------------------------------------------ #
        # Convert accumulators -> direction + confidence
        # ------------------------------------------------------------------ #
        direction_raster = np.full((height, width), NO_DATA_VALUE,
                                   dtype=np.float32)
        confidence_raster = np.zeros((height, width), dtype=np.float32)

        single_mask = (sample_counts == 1)
        multi_mask = (sample_counts > 1)

        n_single = int(np.sum(single_mask))
        n_multi = int(np.sum(multi_mask))

        # ---- Single-point cells: direction = the point, confidence = 1 ----
        if n_single > 0:
            single_rad = np.arctan2(sin_sum[single_mask], cos_sum[single_mask])
            single_deg = (np.degrees(single_rad) + 360) % 360
            direction_raster[single_mask] = single_deg.astype(np.float32)
            confidence_raster[single_mask] = 1.0

        # ---- Multi-point cells: circular mean, confidence = resultant ----
        if n_multi > 0:
            multi_rad = np.arctan2(sin_sum[multi_mask], cos_sum[multi_mask])
            multi_deg = (np.degrees(multi_rad) + 360) % 360

            R = (np.sqrt(sin_sum[multi_mask] ** 2 + cos_sum[multi_mask] ** 2)
                 / sample_counts[multi_mask])

            confident = R >= min_confidence

            multi_deg_out = np.full(multi_deg.shape, NO_DATA_VALUE,
                                    dtype=np.float32)
            multi_deg_out[confident] = multi_deg[confident].astype(np.float32)
            direction_raster[multi_mask] = multi_deg_out

            R_out = np.zeros(multi_deg.shape, dtype=np.float32)
            R_out[confident] = R[confident].astype(np.float32)
            confidence_raster[multi_mask] = R_out

        # ------------------------------------------------------------------ #
        # Reporting
        # ------------------------------------------------------------------ #
        n_occupied = n_single + n_multi
        n_confident = int(np.sum(direction_raster != NO_DATA_VALUE))
        n_conflict = n_occupied - n_confident

        self._log(f"    Placed {point_count} points into cells")
        if skipped_outside > 0:
            self._log(f"    Skipped {skipped_outside} points outside bounds")
        if skipped_invalid > 0:
            self._log(f"    Skipped {skipped_invalid} invalid/null records")

        self._log(f"    Occupied cells: {n_occupied}")
        self._log(f"      Single-point cells (confidence 1.0): {n_single}")
        self._log(f"      Multi-point cells: {n_multi}")

        if n_multi > 0:
            multi_conf = confidence_raster[multi_mask]
            multi_conf_valid = multi_conf[multi_conf > 0]
            if multi_conf_valid.size > 0:
                self._log(f"      Multi-point confidence: "
                          f"min={multi_conf_valid.min():.3f}, "
                          f"mean={multi_conf_valid.mean():.3f}, "
                          f"max={multi_conf_valid.max():.3f}")

        if n_conflict > 0:
            self._log(f"    Excluded due to conflicting evidence "
                      f"(R < {min_confidence}): {n_conflict}")

        return direction_raster, transform, confidence_raster


    # ------------------------------------------------------------------ #
    # Per-time-step analysis
    # ------------------------------------------------------------------ #
    def analyze_time_step(self, time_idx):
        """Analyze flow direction for a single time step."""
        time_label = f"t{time_idx:04d}"
        self._log(f"\n  Processing time step {time_label}")

        if self.use_time_window:
            model_raster, ice_present = compute_model_flow_direction_window(
                self.pism_dataset,
                time_idx,
                self.window_size,
                min_ice_thickness=self.min_ice_thickness,
                velocity_threshold=self.velocity_threshold,
                u_var=self.u_var,
                v_var=self.v_var,
                ice_var=self.ice_var,
                ice_type=self.ice_type,
                use_accumulative_ice=self.use_accumulative_ice,
                logger=self._log, steps=self._steps,
            )
        else:
            model_raster, ice_present = self.compute_single_time_step(time_idx)

        ice_free_count = int(np.sum(model_raster == self.ICE_FREE))
        frozen_count = int(np.sum(model_raster == self.FROZEN_BED))
        active_count = int(np.sum((model_raster >= 0)
                                  & (model_raster <= 360)))

        self._log(f"    Active ice cells: {active_count}")
        self._log(f"    Frozen bed cells: {frozen_count}")
        self._log(f"    Ice-free cells: {ice_free_count}")

        # Flip Y axis once so the model raster matches the field raster
        # (row 0 = north), which is the convention used by rasterize_flow_lines.
        model_raster = np.flipud(model_raster)

        # Optionally save the flipped model raster
        if self.save_rasters:
            model_path = (self.output_subdirs['rasters']
                          / f"{self.prefix}_model_flow_t{time_idx:04d}.tif")
            with rasterio.open(
                model_path, 'w',
                driver='GTiff',
                height=model_raster.shape[0],
                width=model_raster.shape[1],
                count=1,
                dtype=model_raster.dtype,
                crs=self.crs,
                transform=self.transform,
                nodata=self.NO_DATA,
            ) as dst:
                dst.write(model_raster, 1)

        # Resample model to match field raster if needed
        if model_raster.shape != self.field_raster.shape:
            # Model cell at the center of each comparison cell
            rows = model_cells(self.field_raster.shape[0], self.cell_size,
                               abs(self.transform.e), model_raster.shape[0])
            cols = model_cells(self.field_raster.shape[1], self.cell_size,
                               abs(self.transform.a), model_raster.shape[1])
            model_resampled = model_raster[np.ix_(rows, cols)]
        else:
            model_resampled = model_raster

        if self.live:
            self._live_step = np.flipud(ice_present), model_resampled[self.valid_field_mask]

        valid_mask = self.valid_field_mask & (model_resampled != self.NO_DATA)
        self._log(f"    Valid comparison cells: {int(np.sum(valid_mask))}")

        if not np.any(valid_mask):
            self._log(f"    Warning: No valid overlapping cells for "
                      f"time {time_label}")
            return None

        (mean_angle, vec_strength,
         normal_pct, frozen_pct, ice_free_pct) = \
            self._calculate_angular_statistics(
                model_resampled, self.field_raster, valid_mask
            )

        return {
            'time_idx': time_idx,
            'time_label': time_label,
            'vec_mean_deg': mean_angle,
            'vec_strength': vec_strength,
            'normal_alignment_pct': normal_pct,
            'frozen_bed_pct': frozen_pct,
            'ice_free_pct': ice_free_pct,
            'active_ice_cells': active_count,
            'frozen_bed_cells': frozen_count,
            'ice_free_cells': ice_free_count,
            'total_valid_cells': int(np.sum(valid_mask)),
        }

    def _step_values(self, time_idx, names):
        """Values of the first of these variables that the model has, or None."""
        for name in names:
            if name in self.pism_dataset:
                return self._steps.get(name, time_idx)
        return None

    def compute_single_time_step(self, time_idx):
        """Original single-time-step computation."""
        u = self._step_values(time_idx, (self.u_var, 'uvelbase', 'uvelsurf', 'uvel'))
        v = self._step_values(time_idx, (self.v_var, 'vvelbase', 'vvelsurf', 'vvel'))

        ice_present = self.get_ice_mask_single(time_idx)
        model_raster = np.full(ice_present.shape,
                               ICE_FREE_VALUE, dtype=np.float32)

        if np.any(ice_present) and u is not None and v is not None:
            velocity_mag = np.sqrt(u ** 2 + v ** 2)
            active_ice = ice_present & (velocity_mag >= self.velocity_threshold)
            frozen_ice = ice_present & (velocity_mag < self.velocity_threshold)

            model_raster[frozen_ice] = FROZEN_BED_VALUE

            if np.any(active_ice):
                direction_rad = np.arctan2(v, u)
                direction_deg = (90 - np.degrees(direction_rad)) % 360
                model_raster[active_ice] = direction_deg[active_ice]
                self._log(f"    Active ice cells: "
                          f"{int(np.sum(active_ice)):,}")
                self._log(f"    Frozen ice cells: "
                          f"{int(np.sum(frozen_ice)):,}")
            else:
                self._log("    No active ice (all frozen)")
        elif np.any(ice_present):
            self._log("    No velocity data. All ice classified as frozen.")
            model_raster[ice_present] = FROZEN_BED_VALUE

        return model_raster, ice_present

    def get_ice_mask_single(self, time_idx):
        """Single-time-step ice mask."""
        ice_data = self._step_values(
            time_idx, (self.ice_var, 'thk', 'land_ice_thickness', 'mask',
                       'land_ice_area_fraction'))
        if ice_data is None:
            return np.zeros(self.model_shape, dtype=bool)
        return ice_data >= self.ice_threshold


    def _calculate_angular_statistics(self, model_raster, field_raster,
                                      valid_mask):
        """Compute angular statistics following the original AML logic."""
        model_vals = model_raster[valid_mask]
        field_vals = field_raster[valid_mask]

        diff = np.abs(model_vals - field_vals)

        normal_mask = diff <= FROZEN_BED_MIN_DIFF
        frozen_mask = ((diff > FROZEN_BED_MIN_DIFF)
                       & (diff <= FROZEN_BED_MAX_DIFF))
        ice_free_mask = diff > FROZEN_BED_MAX_DIFF

        normal_count = int(np.sum(normal_mask))
        frozen_count = int(np.sum(frozen_mask))
        ice_free_count = int(np.sum(ice_free_mask))
        total_valid = normal_count + frozen_count + ice_free_count

        self._log(f"    The number of normal cells: {normal_count}")
        self._log(f"    The number of frozen cells: {frozen_count}")
        self._log(f"    The number of ice-free cells: {ice_free_count}")

        if total_valid == 0:
            return 180, 100, 0, 0, 0

        adjusted_diff = np.zeros_like(diff)
        normal_angles = diff[normal_mask]
        normal_adjusted = np.where(normal_angles > 180,
                                   360 - normal_angles, normal_angles)
        adjusted_diff[normal_mask] = normal_adjusted
        adjusted_diff[frozen_mask] = 180.0
        adjusted_diff[ice_free_mask] = 180.0

        angles_rad = np.deg2rad(adjusted_diff)
        mean_angle_deg = np.rad2deg(stats.circmean(angles_rad))
        if mean_angle_deg < 0:
            mean_angle_deg += 360

        # Vector strength uses only the "normal" cells
        valid_diff = adjusted_diff[normal_mask]
        if len(valid_diff) > 0:
            vec_strength = 1.0 - stats.circvar(np.deg2rad(valid_diff))
        else:
            vec_strength = 0

        normal_pct = (normal_count / total_valid) * 100
        frozen_pct = (frozen_count / total_valid) * 100
        ice_free_pct = (ice_free_count / total_valid) * 100

        return mean_angle_deg, vec_strength, normal_pct, frozen_pct, ice_free_pct

    # ------------------------------------------------------------------ #
    # Results for the dashboard while the analysis runs
    # ------------------------------------------------------------------ #
    live = None

    def _start_live(self, live):
        west, south, east, north = self.netcdf_bounds
        rows, cols = np.nonzero(self.valid_field_mask)
        x, y = rasterio.transform.xy(self.field_transform, rows, cols, offset='center')
        live.setup('AFDA', self.time_indices, (west, east, south, north),
                   map_shapes(self.field_gdf, extent=(west, east, south, north)),
                   points=np.column_stack([x, y]), value_label="Angle between ice flow and lineation (°)",
                   empty_label="No active ice",
                   all_label="All lineations")

    def _show_step(self, live, time_idx, result):
        west, south, east, north = self.netcdf_bounds
        ice, flow = self._live_step
        flow = np.where((flow >= 0) & (flow <= 360), flow, np.nan)      # only active ice
        angle = np.abs(flow - self.field_raster[self.valid_field_mask])
        values = {None: {}}
        if result:
            values[None] = dict(result)
            for name in ('active_ice_cells', 'frozen_bed_cells', 'ice_free_cells'):
                values[None][name] = result[name] / 1000
        live.step(time_idx, ice_map(ice, (west, east, south, north)), values,
                  np.where(angle > 180, 360 - angle, angle))

    # ------------------------------------------------------------------ #
    # Full time-series driver
    # ------------------------------------------------------------------ #
    def analyze_time_series(self):
        """Analyze flow direction for all time steps and identify best match."""
        self._log("\n" + "=" * 80)
        self._log("AFDA TIME SERIES ANALYSIS")
        self._log("=" * 80)
        self._log(f"Number of time steps: {len(self.time_indices)}")
        if self.use_time_window:
            self._log(f"Moving time window: size={self.window_size}")
            self._log(f"Accumulative ice mask: {self.use_accumulative_ice}")
        self._log("=" * 80)

        all_results = []
        total_steps = len(self.time_indices)

        # Best-match tracking (minimum vector mean)
        best_vec_mean = float('inf')
        best_idx = None
        best_result = None

        if self.live:
            self.live.run(self._start_live)

        for time_idx in self.time_indices:
            if self.is_cancelled():
                self._log("\n  Analysis cancelled by user.")
                if self.progress_callback:
                    self.progress_callback(100, "Analysis cancelled")
                return None

            if self.progress_callback:
                progress = 30 + int(len(all_results) / total_steps * 60)
                self.progress_callback(
                    progress, f"Processing AFDA time step: {time_idx}"
                )

            result = self.analyze_time_step(time_idx)
            if self.live:
                self.live.run(self._show_step, time_idx, result)
            if result:
                all_results.append(result)
                self._log(f"    Vector mean: {result['vec_mean_deg']:.2f}°")
                self._log(f"    Normal: {result['normal_alignment_pct']:.1f}%, "
                        f"Frozen: {result['frozen_bed_pct']:.1f}%, "
                        f"Ice-Free: {result['ice_free_pct']:.1f}%")

                vm = result['vec_mean_deg']
                if np.isfinite(vm) and vm < best_vec_mean:
                    best_vec_mean = vm
                    best_idx = time_idx
                    best_result = result
                    self._log(f"    *** New best match! "
                            f"Vector mean: {best_vec_mean:.2f}° ***")

        if not all_results:
            self._log("\nNo results generated!")
            return None

        self.results = all_results
        self.time_series = pd.DataFrame(all_results)

        # Store best match for the summary, plot, and callers
        self.best_match_time = best_idx
        self.best_match_vec_mean = best_vec_mean
        self.best_match_result = best_result

        self._save_results()

        # Report best match
        self._log("\n" + "=" * 80)
        self._log("BEST MATCH IDENTIFIED")
        self._log("=" * 80)
        self._log(f"Best match time step: t{best_idx:04d}")
        self._log(f"Vector mean: {best_vec_mean:.2f}°")
        self._log(f"Vector strength: {best_result['vec_strength']:.4f}")
        self._log(f"Normal alignment: "
                f"{best_result['normal_alignment_pct']:.1f}%")
        self._log(f"Valid cells: {best_result['total_valid_cells']:,}")

        if best_vec_mean > 90:
            self._log("  Warning: best-match vector mean > 90° — no time step "
                    "aligns well with field observations")
        elif best_result['vec_strength'] < 0.1:
            self._log("  Warning: best-match vector strength < 0.1 — model "
                    "alignment is essentially random at this time step")

        self._log("=" * 80)

        return self.time_series

    # ------------------------------------------------------------------ #
    # Saving / plotting
    # ------------------------------------------------------------------ #
    def _save_results(self):
        """Save results to CSV, best-match CSV, summary plot, and text summary."""
        csv_file = (self.output_subdirs['csv']
                    / f"{self.prefix}_afda_time_series.csv")
        self.time_series.to_csv(csv_file, index=False)
        self._log(f"\nTime series saved to: {csv_file}")

        # Best-match CSV (one row) for quick inspection
        if self.best_match_result is not None:
            best_dir = self.output_subdirs.get('best_match')
            if best_dir is None:
                best_dir = self.output_subdirs['csv'].parent / 'best_match'
            best_dir.mkdir(parents=True, exist_ok=True)

            best_csv = best_dir / f"{self.prefix}_afda_best_match.csv"
            pd.DataFrame([self.best_match_result]).to_csv(
                best_csv, index=False
            )
            self._log(f"Best match result saved to: {best_csv}")

        self._create_summary_plot()

        summary_file = (self.output_subdirs['csv']
                        / f"{self.prefix}_afda_summary.txt")
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("AFDA ANALYSIS SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"ICE-FREE VALUE: {self.ICE_FREE}\n")
            f.write(f"FROZEN BED VALUE: {self.FROZEN_BED}\n\n")
            f.write("CLASSIFICATION:\n")
            f.write("  diff <= 360°: Normal ice movement\n")
            f.write("  360° < diff <= 2000°: Frozen bed\n")
            f.write("  diff > 2000°: Ice-free\n\n")
            if self.use_time_window:
                f.write(f"MOVING TIME WINDOW: Enabled "
                        f"(size={self.window_size})\n")
                f.write(f"ACCUMULATIVE ICE MASK: "
                        f"{self.use_accumulative_ice}\n\n")

            if self.best_match_result is not None:
                f.write("BEST MATCH:\n")
                f.write("-" * 40 + "\n")
                f.write(f"Time step: t{self.best_match_time:04d}\n")
                f.write(f"Vector mean: {self.best_match_vec_mean:.2f}°\n")
                f.write(f"Vector strength: "
                        f"{self.best_match_result['vec_strength']:.4f}\n")
                f.write(f"Normal alignment: "
                        f"{self.best_match_result['normal_alignment_pct']:.1f}%\n")
                f.write(f"Frozen bed: "
                        f"{self.best_match_result['frozen_bed_pct']:.1f}%\n")
                f.write(f"Ice-free: "
                        f"{self.best_match_result['ice_free_pct']:.1f}%\n")
                f.write(f"Valid cells: "
                        f"{self.best_match_result['total_valid_cells']:,}\n\n")

            f.write("TIME SERIES RESULTS:\n")
            f.write("-" * 40 + "\n")
            f.write(self.time_series.to_string())

        self._log(f"Summary saved to: {summary_file}")

    @drawing
    def _create_summary_plot(self):
        """Create a 4-panel summary visualization with best-match annotation."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        ts = self.time_series
        has_best = self.best_match_time is not None

        # ---- Panel 1: vector mean with best-match marker -------------------
        ax1 = axes[0, 0]
        ax1.plot(ts['time_idx'], ts['vec_mean_deg'], 'o-',
                linewidth=2, markersize=8, color='darkblue')
        if has_best:
            ax1.axvline(x=self.best_match_time, color='red', linestyle='--',
                        linewidth=2, alpha=0.7)
            #ax1.plot(self.best_match_time, self.best_match_vec_mean, 'r*',
            #        markersize=20,
            #        label=f'Best: t{self.best_match_time:04d} '
            #            f'({self.best_match_vec_mean:.2f}°)')
            ax1.legend(loc='upper right')
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Vector Mean (degrees)')
        ax1.set_title('Mean Angular Difference')
        ax1.grid(True, alpha=0.3)

        # ---- Panel 2: classification percentages --------------------------
        ax2 = axes[0, 1]
        ax2.plot(ts['time_idx'], ts['normal_alignment_pct'], 'g-o',
                label='Normal (<=360°)', linewidth=2)
        ax2.plot(ts['time_idx'], ts['frozen_bed_pct'], 'orange',
                label='Frozen (360–2000°)', linewidth=2)
        ax2.plot(ts['time_idx'], ts['ice_free_pct'], 'r-^',
                label='Ice-Free (>2000°)', linewidth=2)
        if has_best:
            ax2.axvline(x=self.best_match_time, color='red', linestyle='--',
                        linewidth=2, alpha=0.7)
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Percentage (%)')
        ax2.set_title('Flow Direction Classification')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # ---- Panel 3: cell counts -----------------------------------------
        ax4 = axes[1, 0]
        ax4.plot(ts['time_idx'], ts['active_ice_cells'] / 1000, 'b-',
                label='Active Ice', linewidth=2)
        ax4.plot(ts['time_idx'], ts['frozen_bed_cells'] / 1000, 'c--',
                label='Frozen Bed', linewidth=2)
        ax4.plot(ts['time_idx'], ts['ice_free_cells'] / 1000, 'gray',
                label='Ice-Free', linewidth=2)
        if has_best:
            ax4.axvline(x=self.best_match_time, color='red', linestyle='--',
                        linewidth=2, alpha=0.7)
        ax4.set_xlabel('Time Step')
        ax4.set_ylabel('Cell Count (thousands)')
        ax4.set_title('Ice Conditions Over Time')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # ---- Panel 4: vector strength -------------------------------------
        ax3 = axes[1, 1]
        ax3.plot(ts['time_idx'], ts['vec_strength'], 's-',
                linewidth=2, markersize=8, color='purple')
        if has_best:
            ax3.axvline(x=self.best_match_time, color='red', linestyle='--',
                        linewidth=2, alpha=0.7)
        ax3.set_xlabel('Time Step')
        ax3.set_ylabel('Vector Strength')
        ax3.set_title('Vector Strength')
        ax3.grid(True, alpha=0.3)

        window_text = (f"Moving Window: {self.window_size} steps"
                    if self.use_time_window else "No time window")
        best_text = (
            f"Best Match: t{self.best_match_time:04d} "
            f"(Vector Mean: {self.best_match_vec_mean:.2f}°)"
            if has_best else "No best match identified"
        )
        plt.suptitle(
            f'AFDA Time Series Analysis\n{best_text} | {window_text}',
            fontsize=14, fontweight='bold',
        )
        plt.tight_layout()

        plot_path = (self.output_subdirs['plots']
                    / f"{self.prefix}_afda_time_series.pdf")
        save_figure(self, plt.gcf(), plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        gc.collect()

        self._log(f"Summary plot saved to: {plot_path}")

