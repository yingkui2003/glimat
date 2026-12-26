"""
/*********************************************************************************
* Automated Proximity and Conformity Analysis (APCA) for ice margin comparison  *
* ============================================================================= *
* Time Series APCA Analysis for NetCDF Data                                     *
* Enhanced with moving time window support for ice mask extraction              *
*                                                                               *
* Features:                                                                     *
* - Handles corrupted time coordinates in NetCDF files                          *
* - Detects and matches projections between NetCDF and shapefile                *
* - Supports x/y, easting/northing, projection_x/y_coordinate, lon/lat,         *
*   and curvilinear coordinate systems                                          *
* - Auto-detects native cell size from dataset coordinates                      *
* - Calculates mean and standard deviation offsets between modeled and          *
*   field-mapped ice margins (line feature)                                     *
* - Identifies best match time (smallest offset)                                *
* - Generates ice cover map for the best match time with field overlay          *
* - Saves plots and shapefiles for each time step                               *
* - Exports all results to organized output directory                           *
*                                                                               *
* Developed based on the original APCA code by Li et al. (2008)                 *
* This file is part of GLIMAT Plugin.                                           *
*                                                                               *
* Author: Yingkui Li                                                            *
* Department of Geography & Sustainability                                      *
* University of Tennessee, Knoxville, TN 37996                                  *
* Email: yli32@utk.edu                                                          *
* Copyright(C): 2026 Yingkui Li                                                 *
*                                                                               *
* Version: 1.0.0                                                                *
*********************************************************************************/
"""

import gc
import multiprocessing
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin
from scipy import stats
from scipy.spatial import cKDTree
from shapely.geometry import shape
from shapely.ops import unary_union
from pyproj import CRS, Transformer

# Shared utilities (new module)
from .glimat_utils import (
    drawing,
    TimeStepReader,
    save_figure,
    detect_xy_coords,
    infer_crs,
    reproject_regular_grid,
    regrid_curvilinear_to_rectilinear,
    detect_native_cell_size,
    get_dataset_extent,
    grid_edges,
    get_ice_variable,
    detect_ice_type,
    get_ice_threshold,
    get_ice_mask_window,
    extract_ice_outline,
    fix_time_coordinates,
)
from .live import group_codes, map_shapes, polygon_map

mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42


# --------------------------------------------------------------------------- #
# Main analyzer
# --------------------------------------------------------------------------- #
class TimeSeriesAPCA:
    """Time-series analysis of APCA metrics from PISM NetCDF data."""

    def __init__(self, pism_dataset, target_features, output_subdirs,
                 prefix='', time_indices=None,
                 min_ice_thickness=1.0, cell_size=None, crs=None,
                 ice_variable='thk', ice_type=None, use_time_window=False, window_size=5,
                 use_accumulative_ice=True,
                 progress_callback=None, cancel_checker=None,
                 use_dataset_extent=True, margin_factor=0.1):

        # Must be set before ANY call that can log
        self.console = None

        self.pism_dataset = pism_dataset
        self._coord_info = detect_xy_coords(pism_dataset)

        # Native-resolution detection
        detected = self._detect_native_cell_size()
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
        self._feature_cells = None      # cells of the mapped features (made once)

        self.min_ice_thickness = min_ice_thickness
        self.prefix = prefix
        self.crs = crs
        self.output_subdirs = output_subdirs
        self.ice_variable = ice_variable

        # Auto-detect (or accept explicit) ice type
        if ice_type is None:
            ds_first = (pism_dataset.isel(time=0)
                        if 'time' in pism_dataset.dims else pism_dataset)
            ice_vals = get_ice_variable(ds_first, ice_variable, logger=self._log)
            self.ice_type = detect_ice_type(ice_vals, logger=self._log)
        else:
            self.ice_type = ice_type
            self._log(f"  Ice type explicitly set: {ice_type.upper()}")

        if self.ice_type == 'thickness':
            self._log(f"  Ice threshold: min thickness = "
                    f"{min_ice_thickness} m")
        elif self.ice_type == 'fraction':
            self._log(f"  Ice threshold: fraction >= 0.5 "
                    f"(min_ice_thickness is ignored)")
        else:
            self._log(f"  Ice threshold: mask >= 1 "
                    f"(min_ice_thickness is ignored)")

        # Moving-window parameters
        self.use_time_window = use_time_window
        self.window_size = (window_size if window_size % 2 == 1
                            else window_size + 1)
        self.use_accumulative_ice = use_accumulative_ice
        self._steps = TimeStepReader(
            pism_dataset, self.window_size if use_time_window else 1)

        self.progress_callback = progress_callback
        self.cancel_checker = cancel_checker
        self._is_cancelled = False

        self.use_dataset_extent = use_dataset_extent
        self.margin_factor = margin_factor

        # Cached dataset extent
        self.dataset_extent = None
        self.global_extent = None
        if use_dataset_extent:
            self.dataset_extent = self._get_dataset_extent()
            if self.dataset_extent is not None:
                width = self.dataset_extent[1] - self.dataset_extent[0]
                height = self.dataset_extent[3] - self.dataset_extent[2]
                mx = width * margin_factor
                my = height * margin_factor
                self.global_extent = (
                    self.dataset_extent[0] - mx,
                    self.dataset_extent[1] + mx,
                    self.dataset_extent[2] - my,
                    self.dataset_extent[3] + my,
                )
                self._log(f"Using dataset extent with "
                          f"{margin_factor * 100}% margin")
                self._log(f"  Final plot extent: "
                          f"X[{self.global_extent[0]:.0f}, "
                          f"{self.global_extent[1]:.0f}], "
                          f"Y[{self.global_extent[2]:.0f}, "
                          f"{self.global_extent[3]:.0f}]")

        # Target features
        if isinstance(target_features, str):
            self._log(f"Loading shapefile: {target_features}")
            self.target_gdf = gpd.read_file(target_features)
        else:
            self.target_gdf = target_features.copy()

        if self.target_gdf.crs is None and crs is not None:
            self.target_gdf.set_crs(crs, inplace=True)

        self.target_type = self._determine_feature_type()

        # Time indices
        if 'time' in pism_dataset.dims:
            self.n_times = len(pism_dataset.time)
            if time_indices is None:
                if self.use_time_window and self.window_size > 1:
                    half_win = self.window_size // 2
                    self.time_indices = list(
                        range(half_win, self.n_times - half_win)
                    )
                else:
                    self.time_indices = list(range(self.n_times))
            else:
                self.time_indices = [i for i in time_indices
                                     if i < self.n_times]
            self.time_values = self.time_indices
            self._log(f"\nTotal time steps: {self.n_times}")
            self._log(f"Analyzing {len(self.time_indices)} time steps")
            if self.time_indices:
                self._log(f"Time range: {self.time_indices[0]} "
                          f"to {self.time_indices[-1]}")
            if self.use_time_window:
                self._log(f"Moving time window: size={self.window_size}, "
                          f"accumulative={self.use_accumulative_ice}")
        else:
            self.n_times = 1
            self.time_indices = ([0] if time_indices is None
                                 else [time_indices[0]] if time_indices
                                 else [0])
            self.time_values = [0]

        # Results
        self.results = []
        self.time_series = None
        self.best_match_time = None
        self.best_match_offset = None
        self.best_match_outline = None
        self.best_match_apca_results = None
        self.best_match_ice_data = None

        # Trend stats
        self.trend_slope = 0
        self.trend_pvalue = 1
        self.trend_r2 = 0
        self.rate_of_change = 0


    def _ice_threshold(self):
        """Effective threshold for ice presence, based on type."""
        return get_ice_threshold(self.ice_type, self.min_ice_thickness)

    def _extract_ice_outline(self, time_idx):
        return extract_ice_outline(
            self.pism_dataset, time_idx, self.min_ice_thickness,
            self.cell_size, self.crs, self.ice_variable,
            self.use_time_window, self.window_size, self.use_accumulative_ice,
            coord_info=self._coord_info, ice_type=self.ice_type,
            logger=self._log, steps=self._steps,
        )

    # ------------------------------------------------------------------ #
    # Logging / cancellation
    # ------------------------------------------------------------------ #
    def set_console(self, console_callback):
        self.console = console_callback

    def _log(self, message):
        if self.console:
            self.console(message)
        else:
            print(message)

    def cancel(self):
        self._is_cancelled = True
        self._log("\n  Cancellation requested for APCA analysis...")

    def is_cancelled(self):
        if self.cancel_checker:
            return self.cancel_checker()
        return self._is_cancelled

    # ------------------------------------------------------------------ #
    # Dataset helpers
    # ------------------------------------------------------------------ #
    def _detect_native_cell_size(self):
        """Return native grid spacing in map units, or None if not derivable."""
        info = self._coord_info
        if info['kind'] == 'rectilinear':
            if info['is_geographic']:
                self._log("  Dataset is geographic; supply cell_size in "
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
                self._log(f"  Warning: detected cell size {native:.6f} — "
                          f"likely degrees, not metres")
            return native
        if info['kind'] in ('curvilinear', 'unstructured'):
            self._log(f"  Cannot auto-detect cell size for {info['kind']} "
                      f"grid; supply cell_size explicitly.")
        return None

    def _get_dataset_extent(self):
        """Return (xmin, xmax, ymin, ymax) for the full model domain."""
        info = self._coord_info
        if info['kind'] == 'rectilinear':
            if info['is_geographic']:
                self._log("  Geographic dataset — plot extent will be "
                          "per-step in target CRS")
                return None
            x = np.asarray(info['x'], dtype=float)
            y = np.asarray(info['y'], dtype=float)
            extent = grid_edges(x, y)
            self._log(f"  Dataset extent: "
                      f"X[{extent[0]:.0f}, {extent[1]:.0f}], "
                      f"Y[{extent[2]:.0f}, {extent[3]:.0f}]")
            self._log(f"  Grid dimensions: {len(x)} x {len(y)} cells")
            return extent
        self._log(f"  Warning: no rectilinear x/y for extent "
                  f"(kind={info['kind']})")
        return None

    def _determine_feature_type(self):
        first_geom = self.target_gdf.geometry.iloc[0]
        geom_type = first_geom.geom_type
        self._log(f"Target feature type: {geom_type}")

        if geom_type in ('LineString', 'MultiLineString'):
            return 'line'
        if geom_type in ('Polygon', 'MultiPolygon'):
            return 'polygon'
        self._log(f"  Warning: Unsupported geometry type {geom_type}, "
                  f"treating as line")
        return 'line'

    # ------------------------------------------------------------------ #
    # APCA calculation for one time step
    # ------------------------------------------------------------------ #
    def _touched_cells(self, geometry, anchor):
        """
        Raster cells that a geometry touches: (row, column) numbers on the
        comparison grid. The modeled margin and the mapped features are both
        converted with this function (whole cells, not only cell centers).
        """
        size = self.cell_size
        minx, miny, maxx, maxy = geometry.bounds
        col = int(np.floor((minx - anchor[0]) / size)) - 1
        row = int(np.floor((anchor[1] - maxy) / size)) - 1
        width = int(np.floor((maxx - anchor[0]) / size)) + 2 - col
        height = int(np.floor((anchor[1] - miny) / size)) + 2 - row
        cells = rasterize(
            [(geometry, 1)],
            out_shape=(height, width),
            transform=from_origin(anchor[0] + col * size,
                                  anchor[1] - row * size, size, size),
            fill=0, dtype=np.uint8, all_touched=True,
        )
        rows, cols = np.nonzero(cells)
        return rows + row, cols + col

    def _calculate_apca_for_time(self, modeled_outline_gdf, time_idx):
        modeled_line = modeled_outline_gdf.geometry.iloc[0].boundary

        if self._feature_cells is None:
            # The modeled margin follows the edges of the model cells. The
            # comparison grid is half a cell off these edges, so that the
            # margin runs through the middle of its cells.
            if self.dataset_extent is not None:
                west, north = self.dataset_extent[0], self.dataset_extent[3]
            else:
                west, north = modeled_line.bounds[0], modeled_line.bounds[3]
            self._anchor = (west - self.cell_size / 2,
                            north + self.cell_size / 2)
            self._prepare_features()

        if self._feature_table is None:
            return None

        try:
            # Distance from each feature cell to the nearest margin cell
            margin = cKDTree(np.column_stack(
                self._touched_cells(modeled_line, self._anchor)),
                balanced_tree=False, compact_nodes=False)
            distances = margin.query(self._feature_cells)[0] * self.cell_size
        except Exception as e:
            self._log(f"  Error calculating distances: {e}")
            return None

        n_features = len(self._feature_parts)
        mean, std, median = (np.empty(n_features) for _ in range(3))
        for k, part in enumerate(self._feature_parts):
            values = distances[part]
            n = values.size
            mean[k] = np.add.reduce(values) / n
            deviation = values - mean[k]
            std[k] = np.sqrt(np.add.reduce(deviation * deviation) / n)
            half = n // 2
            if n % 2:
                median[k] = np.partition(values, half)[half]
            else:
                ordered = np.partition(values, (half - 1, half))
                median[k] = (ordered[half - 1] + ordered[half]) / 2

        table = self._feature_table.copy()
        table['mean_offset_m'] = mean
        table['std_offset_m'] = std
        table['median_offset_m'] = median
        return table

    def _prepare_features(self):
        """
        Cells and attributes of the mapped features (the same for all time
        steps): self._feature_cells has the different cells of all features,
        self._feature_parts the positions of the cells of each feature.
        """
        rows, cells = [], []
        for idx, row in self.target_gdf.iterrows():
            geom = row[self.target_gdf.geometry.name]
            if geom is None or geom.is_empty:
                continue
            touched = np.column_stack(self._touched_cells(geom, self._anchor))
            if not len(touched):
                continue
            result = {
                'feature_id': row.get('id', idx),
                'mean_offset_m': 0.0,
                'std_offset_m': 0.0,
                'median_offset_m': 0.0,
                'num_samples': len(touched),
            }
            for col in self.target_gdf.columns:
                if col not in result and col != 'geometry':
                    result[col] = row[col]
            rows.append(result)
            cells.append(touched)

        self._feature_table = pd.DataFrame(rows) if rows else None
        self._feature_parts = []
        self._feature_cells = np.empty((0, 2))
        if cells:
            self._feature_cells, positions = np.unique(
                np.concatenate(cells), axis=0, return_inverse=True)
            self._feature_parts = np.split(
                positions.ravel(), np.cumsum([len(c) for c in cells])[:-1])

    # ------------------------------------------------------------------ #
    # Results for the dashboard while the analysis runs
    # ------------------------------------------------------------------ #
    live = None

    def _start_live(self, live, id_field):
        codes, groups = group_codes(self.target_gdf, id_field)
        self._live_groups = id_field, groups
        live.setup('APCA', self.time_indices, self.dataset_extent,
                   map_shapes(self.target_gdf, codes, self.dataset_extent), groups=groups)

    def _show_step(self, live, time_idx, outline_gdf, table, ice_area):
        ice = None
        if outline_gdf is not None:
            if self.dataset_extent is not None:
                extent, shape = self.dataset_extent, (len(self._coord_info['y']), len(self._coord_info['x']))
            else:                       # model grid in another coordinate system
                west, south, east, north = outline_gdf.total_bounds
                extent, size = (west, east, south, north), max(east - west, north - south) / 500
                shape = max(1, round((north - south) / size)), max(1, round((east - west) / size))
            ice = polygon_map(outline_gdf.geometry, extent, shape)

        values = {None: {'ice_area_km2': ice_area}}
        if table is not None and not table.empty:
            id_field, groups = self._live_groups
            values[None] = self._live_values(table, ice_area)
            if groups is not None:
                codes = pd.Index(groups).get_indexer(table[id_field])
                for code in np.unique(codes[codes >= 0]):
                    values[int(code)] = self._live_values(table[codes == code], ice_area)
        live.step(time_idx, ice, values)

    @staticmethod
    def _live_values(table, ice_area):
        """The same numbers as in the summary (mean of the features)"""
        return {'ice_area_km2': ice_area,
                'mean_offset_m': table['mean_offset_m'].mean(), 'mean_offset_spread': table['mean_offset_m'].std(),
                'std_offset_m': table['std_offset_m'].mean(), 'std_offset_spread': table['std_offset_m'].std()}

    # ------------------------------------------------------------------ #
    # Sequential driver
    # ------------------------------------------------------------------ #
    def analyze_time_series(self, id_field=None, save_plots=True,
                            save_shapefiles=True):
        self._log("\n" + "=" * 80)
        self._log("TIME SERIES APCA ANALYSIS")
        self._log("=" * 80)
        self._log(f"Number of time steps: {len(self.time_indices)}")
        self._log(f"Target feature type: {self.target_type}")
        self._log(f"Cell size: {self.cell_size} m")
        if self.use_time_window:
            self._log(f"Moving time window: size={self.window_size}, "
                      f"accumulative={self.use_accumulative_ice}")
        if self.use_dataset_extent and self.dataset_extent is not None:
            self._log("Plot extent: Using FIXED dataset extent")
            self._log(f"  Extent: X[{self.global_extent[0]:.0f}, "
                      f"{self.global_extent[1]:.0f}], "
                      f"Y[{self.global_extent[2]:.0f}, "
                      f"{self.global_extent[3]:.0f}]")
        else:
            self._log("Plot extent: Auto-extent per time step")
        self._log("=" * 80)

        all_results = []
        best_offset = float('inf')
        best_idx = None
        best_outline = None
        best_apca = None
        best_ice_data = None

        total_steps = len(self.time_indices)
        if self.live:
            self.live.run(self._start_live, id_field)

        for i, time_idx in enumerate(self.time_indices):
            if self.is_cancelled():
                self._log("\n  Analysis cancelled by user.")
                if self.progress_callback:
                    self.progress_callback(100, "Analysis cancelled")
                return None

            if self.progress_callback:
                progress = 30 + int((i + 1) / total_steps * 60)
                self.progress_callback(
                    progress, f"Processing APCA time step {time_idx}"
                )

            time_label = f"t{time_idx:04d}"
            self._log(f"\nProcessing time step {i + 1}/{total_steps}: "
                      f"{time_label}")

            outline_gdf, ice_area, ice_thickness, extent, ice_type = \
                self._extract_ice_outline(time_idx)

            if outline_gdf is None:
                self._log(f"  Warning: No ice outline found for "
                          f"time {time_label}")
                if self.live:
                    self.live.run(self._show_step, time_idx, None, None, 0.0)
                continue

            if save_shapefiles:
                outline_shp = (self.output_subdirs['ice_outlines']
                               / f"{self.prefix}_ice_outline_{time_label}.shp")
                outline_gdf.to_file(outline_shp)

            apca_results = self._calculate_apca_for_time(outline_gdf, time_idx)
            if self.live:
                self.live.run(self._show_step, time_idx, outline_gdf, apca_results, ice_area)

            if apca_results is None or apca_results.empty:
                self._log(f"  Ice area: {ice_area:.2f} km²")
                self._log("  No APCA results (no overlap with target features)")
                continue

            apca_results['time_idx'] = time_idx
            apca_results['ice_area_km2'] = ice_area
            all_results.append(apca_results)

            mean_offset = apca_results['mean_offset_m'].mean()
            std_offset = apca_results['std_offset_m'].mean()
            self._log(f"  Ice area: {ice_area:.2f} km²")
            self._log(f"  Mean offset: {mean_offset:.2f} ± {std_offset:.2f} m")
            self._log(f"  Number of samples: {len(apca_results)}")

            if save_plots:
                if self.use_dataset_extent and self.dataset_extent is not None:
                    plot_file = self._save_time_step_plot_with_fixed_extent(
                        time_idx, outline_gdf, ice_thickness, extent, mean_offset
                    )
                else:
                    plot_file = self._save_time_step_plot(
                        time_idx, outline_gdf, ice_thickness, extent, mean_offset
                    )
                self._log(f"  Saved plot: {plot_file}")

            apca_csv = (self.output_subdirs['csv']
                        / f"{self.prefix}_apca_results_{time_label}.csv")
            apca_results.to_csv(apca_csv, index=False)

            if mean_offset < best_offset:
                best_offset = mean_offset
                best_idx = time_idx
                best_outline = outline_gdf
                best_apca = apca_results
                best_ice_data = {'thickness': ice_thickness, 'extent': extent}
                self._log(f"  *** New best match! "
                          f"Offset: {best_offset:.2f} m ***")

        self.best_match_time = best_idx
        self.best_match_offset = best_offset
        self.best_match_outline = best_outline
        self.best_match_apca_results = best_apca
        self.best_match_ice_data = best_ice_data

        if not all_results:
            self._log("\nNo results generated!")
            return None

        self.results = all_results
        self._aggregate_time_series(id_field)

        if self.best_match_outline is not None:
            best_shp = (self.output_subdirs['best_match']
                        / f"{self.prefix}_best_match_ice_outline_"
                          f"t{best_idx:04d}.shp")
            self.best_match_outline.to_file(best_shp)
            self._log(f"\nBest match outline saved to: {best_shp}")

        self._log("\n" + "=" * 80)
        self._log("BEST MATCH IDENTIFIED")
        self._log("=" * 80)
        self._log(f"Best match time step: {self.best_match_time}")
        self._log(f"Mean offset: {self.best_match_offset:.2f} m")
        if self.best_match_apca_results is not None:
            self._log(f"Standard deviation: "
                      f"{self.best_match_apca_results['std_offset_m'].mean():.2f} m")
            self._log(f"Number of samples: "
                      f"{len(self.best_match_apca_results)}")

        return self.time_series

    # ------------------------------------------------------------------ #
    # Parallel driver
    # ------------------------------------------------------------------ #
    def analyze_time_series_parallel(self, id_field=None, save_shapefiles=True,
                                     save_plots=True, max_workers=None):
        """Parallel calculation; plots generated sequentially afterward."""
        if max_workers is None:
            max_workers = multiprocessing.cpu_count()

        self._log("\n" + "=" * 80)
        self._log("TIME SERIES APCA ANALYSIS (PARALLEL - CALCULATIONS ONLY)")
        self._log("=" * 80)
        self._log(f"Number of time steps: {len(self.time_indices)}")
        self._log(f"Parallel workers: {max_workers}")
        self._log(f"Target feature type: {self.target_type}")
        self._log(f"Cell size: {self.cell_size} m")
        if self.use_time_window:
            self._log(f"Moving time window: size={self.window_size}, "
                      f"accumulative={self.use_accumulative_ice}")
        if self.use_dataset_extent and self.dataset_extent is not None:
            self._log("Plot extent: Using FIXED dataset extent")

        calc_progress = 30 if save_plots else 60
        if save_plots:
            self._log("NOTE: Plots will be generated SEQUENTIALLY "
                      "after calculations")
        self._log("=" * 80)

        all_results = []
        best_offset = float('inf')
        best_idx = None
        best_outline = None
        best_apca = None
        best_ice_data = None

        total_steps = len(self.time_indices)
        completed = 0
        lock = threading.Lock()

        def process_step(t_idx):
            return self.analyze_single_time_step(
                t_idx, save_plots=False, save_shapefiles=save_shapefiles
            )

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {executor.submit(process_step, idx): idx
                             for idx in self.time_indices}

            for future in as_completed(future_to_idx):
                time_idx = future_to_idx[future]
                try:
                    result = future.result(timeout=300)
                except Exception as e:
                    self._log(f"  Error processing time step {time_idx}: {e}")
                    continue

                if not result:
                    continue

                with lock:
                    all_results.append(result)
                    completed += 1

                    if self.progress_callback:
                        percent = 30 + int(completed / total_steps
                                           * calc_progress)
                        self.progress_callback(
                            percent,
                            f"Processed {completed}/{total_steps} time steps"
                        )

                    self._log(f"  Completed time step {time_idx}")

                    if result.get('mean_offset') is not None:
                        mean_offset = result['mean_offset']
                        self._log(f"    Offset: {mean_offset:.2f} m")
                        if mean_offset < best_offset:
                            best_offset = mean_offset
                            best_idx = result['time_idx']
                            best_outline = result['outline_gdf']
                            best_apca = result['apca_results']
                            best_ice_data = {
                                'thickness': result['ice_thickness'],
                                'extent': result['extent'],
                            }
                            self._log(f"    *** New best match! "
                                      f"Offset: {best_offset:.2f} m ***")
                    else:
                        self._log(f"    Ice area: "
                                  f"{result['ice_area']:.2f} km² "
                                  f"(no APCA results)")

        if not all_results:
            self._log("\nNo results generated!")
            return None

        self.results = [r['apca_results'] for r in all_results
                        if r.get('apca_results') is not None]

        self.best_match_time = best_idx
        self.best_match_offset = best_offset
        self.best_match_outline = best_outline
        self.best_match_apca_results = best_apca
        self.best_match_ice_data = best_ice_data

        if self.results:
            self._aggregate_time_series(id_field)

        if self.best_match_outline is not None:
            best_shp = (self.output_subdirs['best_match']
                        / f"{self.prefix}_best_match_ice_outline_"
                          f"t{best_idx:04d}.shp")
            self.best_match_outline.to_file(best_shp)
            self._log(f"\nBest match outline saved to: {best_shp}")

        self._log("\n" + "=" * 80)
        self._log("BEST MATCH IDENTIFIED")
        self._log("=" * 80)
        self._log(f"Best match time step: {self.best_match_time}")
        self._log(f"Mean offset: {self.best_match_offset:.2f} m")
        if self.best_match_apca_results is not None:
            self._log(f"Standard deviation: "
                      f"{self.best_match_apca_results['std_offset_m'].mean():.2f} m")
            self._log(f"Number of samples: "
                      f"{len(self.best_match_apca_results)}")

        if save_plots and self.results:
            self.generate_all_plots()

        return self.time_series

    def analyze_single_time_step(self, time_idx, save_plots=False,
                                 save_shapefiles=True):
        """Thread-safe single-step analysis; plots produced separately."""
        if self.is_cancelled():
            return None

        time_label = f"t{time_idx:04d}"

        outline_gdf, ice_area, ice_thickness, extent, ice_type = \
            self._extract_ice_outline(time_idx)

        if outline_gdf is None:
            return None

        if save_shapefiles:
            try:
                outline_shp = (self.output_subdirs['ice_outlines']
                               / f"{self.prefix}_ice_outline_{time_label}.shp")
                outline_gdf.to_file(outline_shp)
            except Exception:
                pass

        apca_results = self._calculate_apca_for_time(outline_gdf, time_idx)

        if apca_results is None or apca_results.empty:
            return {
                'time_idx': time_idx,
                'time_label': time_label,
                'ice_area': ice_area,
                'outline_gdf': outline_gdf,
                'ice_thickness': ice_thickness,
                'extent': extent,
                'apca_results': None,
                'mean_offset': None,
                'std_offset': None,
            }

        apca_results['time_idx'] = time_idx
        apca_results['ice_area_km2'] = ice_area
        mean_offset = apca_results['mean_offset_m'].mean()
        std_offset = apca_results['std_offset_m'].mean()

        try:
            apca_csv = (self.output_subdirs['csv']
                        / f"{self.prefix}_apca_results_{time_label}.csv")
            apca_results.to_csv(apca_csv, index=False)
        except Exception:
            pass

        return {
            'time_idx': time_idx,
            'time_label': time_label,
            'apca_results': apca_results,
            'ice_area': ice_area,
            'mean_offset': mean_offset,
            'std_offset': std_offset,
            'outline_gdf': outline_gdf,
            'ice_thickness': ice_thickness,
            'extent': extent,
        }

    # ------------------------------------------------------------------ #
    # Time-series aggregation
    # ------------------------------------------------------------------ #
    def _aggregate_time_series(self, id_field=None):
        time_series_list = []

        for df in self.results:
            if id_field and id_field in df.columns:
                grouped = df.groupby(['time_idx', 'ice_area_km2']).agg({
                    'mean_offset_m': ['mean', 'std', 'median'],
                    'std_offset_m': ['mean', 'std'],
                    'num_samples': 'sum',
                }).reset_index()
                grouped.columns = [
                    'time_idx', 'ice_area_km2',
                    'mean_offset_mean', 'mean_offset_std',
                    'mean_offset_median',
                    'std_offset_mean', 'std_offset_std', 'total_samples',
                ]
            else:
                summary = {
                    'time_idx': df['time_idx'].iloc[0],
                    'ice_area_km2': df['ice_area_km2'].iloc[0],
                    'mean_offset_mean': df['mean_offset_m'].mean(),
                    'mean_offset_std': df['mean_offset_m'].std(),
                    'mean_offset_median': df['mean_offset_m'].median(),
                    'std_offset_mean': df['std_offset_m'].mean(),
                    'std_offset_std': df['std_offset_m'].std(),
                    'total_samples': df['num_samples'].sum(),
                    'num_features': len(df),
                }
                grouped = pd.DataFrame([summary])

            time_series_list.append(grouped)

        self.time_series = pd.concat(time_series_list, ignore_index=True)
        self.time_series = self.time_series.sort_values('time_idx')

        if len(self.time_series) > 1 and 'mean_offset_mean' in self.time_series.columns:
            x = np.arange(len(self.time_series))
            slope, _, r_value, p_value, _ = stats.linregress(
                x, self.time_series['mean_offset_mean']
            )
            self.trend_slope = slope
            self.trend_pvalue = p_value
            self.trend_r2 = r_value ** 2

            time_span = (self.time_series['time_idx'].max()
                         - self.time_series['time_idx'].min())
            self.rate_of_change = (slope / time_span * len(self.time_series)
                                   if time_span > 0 else 0)

    # ------------------------------------------------------------------ #
    # Plotting
    # ------------------------------------------------------------------ #
    @drawing
    def _save_time_step_plot(self, time_idx, outline_gdf, ice_thickness,
                             extent, mean_offset):
        fig, ax = plt.subplots(figsize=(10, 8))

        if ice_thickness is not None:
            thickness_masked = np.ma.masked_where(
                ice_thickness < self._ice_threshold(), ice_thickness
            )            
            im = ax.imshow(thickness_masked, extent=extent, origin='lower',
                           cmap='Blues', alpha=0.8, aspect='auto')
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            _label = {
                'thickness': 'Ice Thickness (m)',
                'fraction': 'Ice Fraction',
                'mask': 'Ice Mask',
            }[self.ice_type]
            cbar.set_label(_label, fontsize=10)

        if outline_gdf is not None:
            outline_gdf.boundary.plot(
                ax=ax, edgecolor='blue', linewidth=2,
                label=f'Modeled Ice (Area: '
                      f'{outline_gdf.area.iloc[0] / 1e6:.1f} km²)',
            )

        self.target_gdf.plot(ax=ax, edgecolor='red', facecolor='none',
                             linewidth=1.5, linestyle='--',
                             label='Field-Mapped Outline')

        ax.set_xlabel('Easting (m)', fontsize=10)
        ax.set_ylabel('Northing (m)', fontsize=10)
        window_text = (f"Window={self.window_size}"
                       if self.use_time_window else "Single step")
        ax.set_title(f'Time Step {time_idx} | Mean Offset: '
                     f'{mean_offset:.2f}m | {window_text}', fontsize=12)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)

        plot_filename = (self.output_subdirs['time_step_plots']
                         / f"{self.prefix}_time_step_{time_idx:04d}.png")
        save_figure(self, plt.gcf(), plot_filename, dpi=150, bbox_inches='tight')
        plt.close(fig)
        return plot_filename

    @drawing
    def _save_time_step_plot_with_fixed_extent(self, time_idx, outline_gdf,
                                                ice_thickness, extent,
                                                mean_offset):
        fig, ax = plt.subplots(figsize=(10, 8))

        plot_extent = (self.global_extent if self.global_extent is not None
                       else extent)

        if ice_thickness is not None:
            thickness_masked = np.ma.masked_where(
                ice_thickness < self._ice_threshold(), ice_thickness
            )            
            im = ax.imshow(thickness_masked, extent=extent, origin='lower',
                           cmap='Blues', alpha=0.8, aspect='auto')
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            _label = {
                'thickness': 'Ice Thickness (m)',
                'fraction': 'Ice Fraction',
                'mask': 'Ice Mask',
            }[self.ice_type]
            cbar.set_label(_label, fontsize=10)

        if outline_gdf is not None and not outline_gdf.empty:
            outline_gdf.boundary.plot(
                ax=ax, edgecolor='blue', linewidth=2,
                label=f'Modeled Ice (Area: '
                      f'{outline_gdf.area.iloc[0] / 1e6:.1f} km²)',
            )

        if self.target_gdf is not None:
            self.target_gdf.plot(ax=ax, edgecolor='red', facecolor='none',
                                 linewidth=1.5, linestyle='--',
                                 label='Field-Mapped Outline')

        ax.set_xlim(plot_extent[0], plot_extent[1])
        ax.set_ylim(plot_extent[2], plot_extent[3])

        ax.set_xlabel('Easting (m)', fontsize=10)
        ax.set_ylabel('Northing (m)', fontsize=10)
        window_text = (f"Window={self.window_size}"
                       if self.use_time_window else "Single step")
        ax.set_title(f'Time Step {time_idx} | Mean Offset: '
                     f'{mean_offset:.2f}m | {window_text}', fontsize=12)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)

        plot_filename = (self.output_subdirs['time_step_plots']
                         / f"{self.prefix}_time_step_{time_idx:04d}.png")
        save_figure(self, plt.gcf(), plot_filename, dpi=150, bbox_inches='tight')
        plt.close(fig)
        return plot_filename

    def generate_all_plots(self):
        if not getattr(self, 'results', None):
            self._log("No results available. Run analyze_time_series() first.")
            return

        self._log("\n" + "=" * 80)
        self._log("GENERATING TIME STEP PLOTS (SEQUENTIAL)")
        self._log("=" * 80)

        total = len(self.results)
        for i, result in enumerate(self.results):
            if self.is_cancelled():
                self._log("Plot generation cancelled")
                return

            time_idx = (result['time_idx'].iloc[0]
                        if hasattr(result['time_idx'], 'iloc')
                        else result['time_idx'])
            time_label = f"t{time_idx:04d}"

            outline_shp = (self.output_subdirs['ice_outlines']
                           / f"{self.prefix}_ice_outline_{time_label}.shp")
            if outline_shp.exists():
                outline_gdf = gpd.read_file(outline_shp)
            else:
                outline_gdf = self._get_outline_for_time(time_idx)
                if outline_gdf is None:
                    self._log(f"  Warning: No outline found for "
                              f"time step {time_idx}")
                    continue

            ice_thickness = None
            extent = None
            mean_offset = (result['mean_offset_m'].mean()
                           if 'mean_offset_m' in result else 0)

            if self.use_dataset_extent and self.dataset_extent is not None:
                plot_file = self._save_time_step_plot_with_fixed_extent(
                    time_idx, outline_gdf, ice_thickness, extent, mean_offset
                )
            else:
                plot_file = self._save_time_step_plot(
                    time_idx, outline_gdf, ice_thickness, extent, mean_offset
                )

            if self.progress_callback:
                percent = 60 + int((i + 1) / total * 40)
                self.progress_callback(percent,
                                       f"Generating plot {i + 1}/{total}")

            self._log(f"  Generated plot {i + 1}/{total}: {plot_file.name}")

        self._log("=" * 80)
        self._log("All plots generated successfully!")
        self._log("=" * 80)

    def _get_outline_for_time(self, time_idx):
        time_label = f"t{time_idx:04d}"
        outline_shp = (self.output_subdirs['ice_outlines']
                       / f"{self.prefix}_ice_outline_{time_label}.shp")
        return gpd.read_file(outline_shp) if outline_shp.exists() else None

    # ------------------------------------------------------------------ #
    # Best-match map
    # ------------------------------------------------------------------ #
    @drawing
    def generate_best_match_map(self):
        if self.best_match_outline is None:
            self._log("No best match found. Run analyze_time_series() first.")
            return

        self._log("\n" + "=" * 80)
        self._log("GENERATING BEST MATCH ICE COVER MAP")
        self._log("=" * 80)

        fig = plt.figure(figsize=(16, 12))
        ax1 = plt.subplot2grid((3, 3), (0, 0), colspan=2, rowspan=3)

        if self.best_match_ice_data and \
                self.best_match_ice_data['thickness'] is not None:
            extent = self.best_match_ice_data['extent']
            ice_thickness = self.best_match_ice_data['thickness']
            thickness_masked = np.ma.masked_where(
                ice_thickness < self._ice_threshold(), ice_thickness
            )            

            im = ax1.imshow(thickness_masked, extent=extent, origin='lower',
                            cmap='Blues', alpha=0.8, aspect='auto')
            cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
            _label = {
                'thickness': 'Ice Thickness (m)',
                'fraction': 'Ice Fraction',
                'mask': 'Ice Mask',
            }[self.ice_type]
            cbar.set_label(_label, fontsize=10)
   
        if self.best_match_outline is not None:
            self.best_match_outline.boundary.plot(
                ax=ax1, edgecolor='blue', linewidth=3,
                label='Modeled Ice Margin',
            )

        self.target_gdf.plot(ax=ax1, edgecolor='red', facecolor='none',
                             linewidth=2, linestyle='--',
                             label='Field-Mapped Outline')

        ax1.set_xlabel('Easting (m)', fontsize=12)
        ax1.set_ylabel('Northing (m)', fontsize=12)
        ax1.set_title(f'Ice Cover at Best Match Time '
                      f'(Step {self.best_match_time})',
                      fontsize=14, fontweight='bold')

        legend_elements = [
            Line2D([0], [0], color='blue', linewidth=3,
                   label='Modeled Ice Margin'),
            Line2D([0], [0], color='red', linewidth=2, linestyle='--',
                   label='Field-Mapped Outline'),
            Patch(facecolor='lightblue', alpha=0.5, label='Ice Thickness'),
        ]
        ax1.legend(handles=legend_elements, loc='upper right', fontsize=9)
        ax1.grid(True, alpha=0.3)

        ax2 = plt.subplot2grid((3, 3), (0, 2))
        if self.time_series is not None:
            ax2.plot(self.time_series['time_idx'],
                     self.time_series['ice_area_km2'],
                     's-', linewidth=2, markersize=6, color='green',
                     label='Ice Area')
            ax2.axvline(x=self.best_match_time, color='red', linestyle='--',
                        linewidth=2, label='Best Match')
            ax2.set_xlabel('Time Step')
            ax2.set_ylabel('Ice Area (km²)')
            ax2.set_title('Ice Area Over Time')
            ax2.legend()
            ax2.grid(True, alpha=0.3)

        ax3 = plt.subplot2grid((3, 3), (1, 2))
        if self.time_series is not None and \
                'mean_offset_mean' in self.time_series.columns:
            ax3.plot(self.time_series['time_idx'],
                     self.time_series['mean_offset_mean'],
                     'o-', linewidth=2, markersize=6, color='darkblue',
                     label='Mean Offset')
            ax3.axvline(x=self.best_match_time, color='red', linestyle='--',
                        linewidth=2, label='Best Match')
            ax3.fill_between(
                self.time_series['time_idx'],
                self.time_series['mean_offset_mean']
                - self.time_series['mean_offset_std'],
                self.time_series['mean_offset_mean']
                + self.time_series['mean_offset_std'],
                alpha=0.3, color='orange',
            )
            ax3.set_xlabel('Time Step')
            ax3.set_ylabel('Mean Offset (m)')
            ax3.set_title('Mean Offset Change Over Time')
            ax3.legend()
            ax3.grid(True, alpha=0.3)

        ax4 = plt.subplot2grid((3, 3), (2, 2))
        if self.time_series is not None and \
                'std_offset_mean' in self.time_series.columns:
            ax4.plot(self.time_series['time_idx'],
                     self.time_series['std_offset_mean'],
                     'o-', linewidth=2, markersize=6, color='darkblue',
                     label='Standard Deviation')
            ax4.axvline(x=self.best_match_time, color='red', linestyle='--',
                        linewidth=2, label='Best Match')
            ax4.set_xlabel('Time Step')
            ax4.set_ylabel('Standard Deviation (m)')
            ax4.set_title('Standard Deviation Change Over Time')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        output_image = (self.output_subdirs['best_match']
                        / f"{self.prefix}_best_match_ice_map.pdf")
        save_figure(self, plt.gcf(), output_image, dpi=300, bbox_inches='tight')
        self._log(f"Best match ice map saved to: {output_image}")
        plt.close(fig)
        gc.collect()

        return output_image

    # ------------------------------------------------------------------ #
    # Summary plots
    # ------------------------------------------------------------------ #
    @drawing
    def plot_time_series(self):
        if self.time_series is None:
            self._log("No time series data to plot. "
                      "Run analyze_time_series() first.")
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        ax1 = axes[0, 0]
        ax1.fill_between(self.time_series['time_idx'], 0,
                         self.time_series['ice_area_km2'],
                         alpha=0.3, color='lightblue')
        ax1.plot(self.time_series['time_idx'],
                 self.time_series['ice_area_km2'],
                 'o-', linewidth=2, markersize=6, color='steelblue')
        if self.best_match_time is not None:
            ax1.axvline(x=self.best_match_time, color='red', linestyle='--',
                        linewidth=2, alpha=0.7, label='Best Match')
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Ice Area (km²)')
        ax1.set_title('Modeled Ice Area Over Time')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2 = axes[0, 1]
        if 'mean_offset_mean' in self.time_series.columns:
            ax2.errorbar(self.time_series['time_idx'],
                         self.time_series['mean_offset_mean'],
                         yerr=self.time_series['mean_offset_std'],
                         fmt='o-', capsize=5, capthick=2, elinewidth=2,
                         markersize=6, linewidth=2, color='darkblue',
                         ecolor='lightblue')

            if self.best_match_time is not None:
                ax2.axvline(x=self.best_match_time, color='red',
                            linestyle='--', linewidth=2, alpha=0.7,
                            label=f'Best Match: '
                                  f'{self.best_match_offset:.1f}m')
                ax2.plot(self.best_match_time, self.best_match_offset, 'r*',
                         markersize=15, label='Minimum Offset')

            if len(self.time_series) > 1:
                x = np.arange(len(self.time_series))
                z = np.polyfit(x, self.time_series['mean_offset_mean'], 1)
                p = np.poly1d(z)
                ax2.plot(self.time_series['time_idx'], p(x), 'g--',
                         linewidth=2, alpha=0.7,
                         label=f'Trend: {self.rate_of_change:.2f} m/step')
                ax2.legend()

        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Mean Offset (m)')
        ax2.set_title('Mean Distance to Ice Margin')
        ax2.grid(True, alpha=0.3)

        ax3 = axes[1, 0]
        if 'std_offset_mean' in self.time_series.columns:
            ax3.fill_between(
                self.time_series['time_idx'],
                self.time_series['std_offset_mean']
                - self.time_series['std_offset_std'],
                self.time_series['std_offset_mean']
                + self.time_series['std_offset_std'],
                alpha=0.3, color='orange',
            )
            ax3.plot(self.time_series['time_idx'],
                     self.time_series['std_offset_mean'],
                     's-', linewidth=2, markersize=6, color='darkorange')
            if self.best_match_time is not None:
                ax3.axvline(x=self.best_match_time, color='red',
                            linestyle='--', linewidth=2, alpha=0.7)
        ax3.set_xlabel('Time Step')
        ax3.set_ylabel('Standard Deviation (m)')
        ax3.set_title('Offset Variance')
        ax3.grid(True, alpha=0.3)

        ax4 = axes[1, 1]
        if 'mean_offset_mean' in self.time_series.columns:
            scatter = ax4.scatter(
                self.time_series['ice_area_km2'],
                self.time_series['mean_offset_mean'],
                c=self.time_series['time_idx'], cmap='viridis',
                s=80, alpha=0.7, edgecolor='black', linewidth=1,
            )
            if self.best_match_time is not None:
                best_row = self.time_series[
                    self.time_series['time_idx'] == self.best_match_time
                ]
                if len(best_row) > 0:
                    ax4.scatter(best_row['ice_area_km2'],
                                best_row['mean_offset_mean'],
                                c='red', s=200, marker='*',
                                label='Best Match', zorder=5)
            ax4.set_xlabel('Ice Area (km²)')
            ax4.set_ylabel('Mean Offset (m)')
            ax4.set_title('Offset vs Ice Area')
            plt.colorbar(scatter, ax=ax4, label='Time Step')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

            if len(self.time_series) > 2:
                corr = (self.time_series['ice_area_km2']
                        .corr(self.time_series['mean_offset_mean']))
                ax4.annotate(
                    f'Correlation: {corr:.3f}', xy=(0.05, 0.95),
                    xycoords='axes fraction', fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.3",
                              facecolor="white", alpha=0.8),
                )

        window_text = (f"Time Window: {self.window_size} steps"
                       if self.use_time_window else "Single step")
        plt.suptitle(
            f'Time Series APCA Analysis\n'
            f'Best Match at Time Step {self.best_match_time} '
            f'(Offset: {self.best_match_offset:.2f}m) | {window_text}',
            fontsize=14, fontweight='bold',
        )
        plt.tight_layout()

        output_image = (self.output_subdirs['plots']
                        / f"{self.prefix}_apca_time_series_results.png")
        save_figure(self, plt.gcf(), output_image, dpi=150, bbox_inches='tight')
        self._log(f"\nTime series plot saved to: {output_image}")
        plt.close(fig)
        gc.collect()

    # ------------------------------------------------------------------ #
    # Summary / export
    # ------------------------------------------------------------------ #
    def print_summary(self):
        if self.time_series is None:
            self._log("No results to summarize. "
                      "Run analyze_time_series() first.")
            return

        self._log("\n" + "=" * 80)
        self._log("TIME SERIES APCA ANALYSIS SUMMARY")
        self._log("=" * 80)
        self._log(f"Analysis period: time steps "
                  f"{self.time_series['time_idx'].min()} to "
                  f"{self.time_series['time_idx'].max()}")
        self._log(f"Number of time steps: {len(self.time_series)}")
        self._log(f"Target feature type: {self.target_type}")
        self._log(f"Cell size: {self.cell_size} m")
        if self.use_time_window:
            self._log(f"Moving time window: size={self.window_size}, "
                      f"accumulative={self.use_accumulative_ice}")

        self._log("\n" + "-" * 40)
        self._log("BEST MATCH RESULTS")
        self._log("-" * 40)
        self._log(f"Best match time step: {self.best_match_time}")
        self._log(f"Mean offset: {self.best_match_offset:.2f} m")
        if self.best_match_apca_results is not None:
            self._log(f"Standard deviation: "
                      f"{self.best_match_apca_results['std_offset_m'].mean():.2f} m")
            self._log(f"Median offset: "
                      f"{self.best_match_apca_results['mean_offset_m'].median():.2f} m")
            self._log(f"Offset range: "
                      f"{self.best_match_apca_results['mean_offset_m'].min():.2f} - "
                      f"{self.best_match_apca_results['mean_offset_m'].max():.2f} m")

        if 'mean_offset_mean' in self.time_series.columns:
            self._log("\n" + "-" * 40)
            self._log("OFFSET STATISTICS")
            self._log("-" * 40)
            mo = self.time_series['mean_offset_mean']
            self._log(f"  Initial mean offset: {mo.iloc[0]:.2f} m")
            self._log(f"  Final mean offset: {mo.iloc[-1]:.2f} m")
            self._log(f"  Change: {mo.iloc[-1] - mo.iloc[0]:.2f} m")
            self._log(f"  Mean offset range: {mo.min():.2f} - {mo.max():.2f} m")

        self._log("\n" + "-" * 40)
        self._log("ICE AREA STATISTICS")
        self._log("-" * 40)
        ia = self.time_series['ice_area_km2']
        self._log(f"  Initial ice area: {ia.iloc[0]:.2f} km²")
        self._log(f"  Final ice area: {ia.iloc[-1]:.2f} km²")
        self._log(f"  Area change: {ia.iloc[-1] - ia.iloc[0]:.2f} km²")

        if 'mean_offset_mean' in self.time_series.columns:
            self._log("\n" + "-" * 40)
            self._log("TREND ANALYSIS")
            self._log("-" * 40)
            self._log(f"  Rate of change: {self.rate_of_change:.3f} m per time step")
            self._log(f"  Trend significance: p = {self.trend_pvalue:.4f}")
            self._log(f"  R² value: {self.trend_r2:.3f}")
            if self.trend_pvalue < 0.05:
                if self.rate_of_change > 0:
                    self._log("  → Model is increasingly overestimating "
                              "ice extent (positive trend)")
                elif self.rate_of_change < 0:
                    self._log("  → Model is increasingly underestimating "
                              "ice extent (negative trend)")
                else:
                    self._log("  → No significant trend detected")
            else:
                self._log("  → No statistically significant trend")

        self._log("=" * 80)

    def export_results(self):
        if self.time_series is None:
            self._log("No results to export. "
                      "Run analyze_time_series() first.")
            return

        output_csv = (self.output_subdirs['csv']
                      / f"{self.prefix}_apca_time_series_results.csv")
        self.time_series.to_csv(output_csv, index=False)
        self._log(f"Time series results saved to: {output_csv}")

        if self.best_match_apca_results is not None:
            best_csv = (self.output_subdirs['best_match']
                        / f"{self.prefix}_best_match_apca_results.csv")
            self.best_match_apca_results.to_csv(best_csv, index=False)
            self._log(f"Best match APCA results saved to: {best_csv}")

        summary_file = (self.output_subdirs['csv']
                        / f"{self.prefix}_analysis_summary.txt")
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("APCA ANALYSIS SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Analysis date: "
                    f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Cell size: {self.cell_size} m\n")
            #f.write(f"Min ice thickness: {self.min_ice_thickness} m\n")
            f.write(f"Ice variable: {self.ice_variable} ({self.ice_type})\n")
            f.write(f"Min ice thickness: {self.min_ice_thickness} m"
                    f"{' (ignored for ' + self.ice_type + ')' if self.ice_type != 'thickness' else ''}\n")
            if self.use_time_window:
                f.write(f"Moving time window: size={self.window_size}, "
                        f"accumulative={self.use_accumulative_ice}\n\n")
            f.write(f"Best match time step: {self.best_match_time}\n")
            f.write(f"Best match offset: {self.best_match_offset:.2f} m\n")
            if self.best_match_apca_results is not None:
                f.write(f"Std deviation: "
                        f"{self.best_match_apca_results['std_offset_m'].mean():.2f} m\n")
            f.write(f"Initial offset: "
                    f"{self.time_series['mean_offset_mean'].iloc[0]:.2f} m\n")
            f.write(f"Final offset: "
                    f"{self.time_series['mean_offset_mean'].iloc[-1]:.2f} m\n")
            f.write(f"Trend rate: {self.rate_of_change:.3f} m/step\n")
            f.write(f"Trend p-value: {self.trend_pvalue:.4f}\n")
            f.write(f"R²: {self.trend_r2:.3f}\n")


        self._log(f"Summary saved to: {summary_file}")