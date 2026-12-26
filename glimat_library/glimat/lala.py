"""
/*********************************************************************************
* LALA - Likelihood of Accordant Lineations Analysis                             * 
* ===================================================                            *
* LALA provides a statistically rigorous measure of the log-likelihood of a      * 
* supplied simulation through comparison of simulation output with both the      *
* location and direction of observed lineations.                                 *
*                                                                                * 
* Revised based on:                                                              *
*    Archer et al. (2023). Assessing ice sheet models against the landform       *
*    record: The Likelihood of Accordant Lineations Analysis (LALA) tool.        * 
*    Earth Surface Processes and Landforms 48, 2754-2771.                        *
*    https://doi.org/10.1002/esp.5658                                            *
*                                                                                *   
* This file is part of GLIMAT Plugin.                                            *
*                                                                                *
* Author: Yingkui Li                                                             *
* Department of Geography & Sustainability                                       *
* University of Tennessee, Knoxville, TN 37996                                   * 
* Email: yli32@utk.edu                                                           *
* Start date: 06/26/2026                                                         *
* Finalized date: 09/17/2026                                                     *
* Copyright(C): 2026 Yingkui Li                                                  * 
*                                                                                *
* Version: 1.0.0                                                                 *
*********************************************************************************/
"""
import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import vonmises as vm
from shapely.geometry import Point, box

import rasterio
from rasterio.transform import from_origin
from rasterio.transform import xy
from scipy import stats

# Shared utilities
from .io import read_vector
from .glimat_utils import (
    drawing,
    save_figure,
    get_ice_variable,
    detect_ice_type,
    get_ice_threshold,
    get_ice_mask_window,
    infer_crs,
    detect_xy_coords,
    detect_native_cell_size,
    model_cells,
)
from .live import ice_map, map_shapes

import matplotlib.pyplot as plt


NO_DATA_VALUE = -9999.0      # No-data value

class LALA_Analyzer:
    """
    Likelihood of Accordant Lineations Analysis (LALA).

    Compares simulated ice-flow direction and extent against mapped
    lineations using a marked inhomogeneous Poisson point process model.
    """
    def __init__(self, pism_dataset, shapefile_path, output_subdirs, prefix="",
                 time_indices=None, thk_threshold=10.0,
                 velocity_threshold=10.0,
                 grounded_ice=2, cell_size=None,
                 kappa=10, p_value=0.01,
                 u_var='uvelbase', v_var='vvelbase',
                 thk_var='thk', mask_var='mask',
                 progress_callback=None, cancel_checker=None,
                 logger=None):

        # 1. logger first — _log() is used below
        self.console = logger
        # 2. dataset reference
        self.pism_dataset = pism_dataset

        # 3. coordinate info — MUST exist before the next call
        self._coord_info = detect_xy_coords(pism_dataset)

        # 4. Native-resolution detection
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

        self.thk_threshold = thk_threshold
        self.velocity_threshold = velocity_threshold
        self.grounded_ice = grounded_ice
        self.output_subdirs = output_subdirs
        self.shapefile_path = shapefile_path
        self.prefix = prefix
        self.time_indices = time_indices
        self.crs = None
        self.NO_DATA = NO_DATA_VALUE

        self.u_var = u_var
        self.v_var = v_var
        self.thk_var = thk_var
        self.mask_var = mask_var
        self.kappa = kappa
        self.p_value = p_value

        self.progress_callback = progress_callback
        self.cancel_checker = cancel_checker
        self._is_cancelled = False

        # ---- Grid / transform (outer cell edges + orientation tracking) -- #
        if self._coord_info['kind'] == 'rectilinear':
            self.x = np.asarray(self._coord_info['x'], dtype=float)
            self.y = np.asarray(self._coord_info['y'], dtype=float)

            native_dx = abs(float(self.x[1] - self.x[0])) if len(self.x) > 1 else float(cell_size)
            native_dy = abs(float(self.y[1] - self.y[0])) if len(self.y) > 1 else float(cell_size)

            self._y_ascending = bool(len(self.y) > 1 and self.y[-1] > self.y[0])

            self.netcdf_bounds = [
                float(self.x.min()) - native_dx / 2.0,
                float(self.y.min()) - native_dy / 2.0,
                float(self.x.max()) + native_dx / 2.0,
                float(self.y.max()) + native_dy / 2.0,
            ]
            self.transform = from_origin(
                west=self.netcdf_bounds[0],
                north=self.netcdf_bounds[3],
                xsize=native_dx,
                ysize=native_dy,
            )
            self.model_shape = (len(self.y), len(self.x))
        else:
            first_var = list(pism_dataset.data_vars.values())[0]
            self.model_shape = first_var.shape[-2:]
            self._y_ascending = True
            self.netcdf_bounds = [
                0.0, 0.0,
                float(self.model_shape * cell_size),
                float(self.model_shape * cell_size),
            ]
            self.transform = from_origin(
                0.0, self.netcdf_bounds, cell_size, cell_size
            )

        self.model_crs = self._coord_info.get('crs') or infer_crs(pism_dataset)

        self._log(f"\nNetCDF bounds: {self.netcdf_bounds}")
        self._log(f"Model shape: {self.model_shape}")
        self._log(f"Model crs: {self.model_crs}")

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

        # Save static field raster using self.field_transform directly
        field_path = (self.output_subdirs['rasters']
                      / f"{self.prefix}_field_flow_static.tif")
        with rasterio.open(
            field_path, 'w',
            driver='GTiff',
            height=self.field_raster.shape[0],
            width=self.field_raster.shape[1],
            count=1,
            dtype=self.field_raster.dtype,
            crs=self.crs,
            transform=self.field_transform,
            nodata=self.NO_DATA,
        ) as dst:
            dst.write(self.field_raster, 1)


        self._log(f"    Static field raster saved to: {field_path}")


        # Static field confidence raster (resultant length in)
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
            transform=self.field_transform,
            nodata=self.NO_DATA,
        ) as dst:
            dst.write(self.field_confidence, 1)


        self._log(f"    Static field confidence raster saved to: {conf_path}")

        self._log("\n")
        self._log("LALA Analysis initialized")
        self._log(f"  Cell size: {self.cell_size} m")
        self._log(f"  Velocity variables: U='{self.u_var}', V='{self.v_var}'")
        self._log(f"  Thickness variable: '{self.thk_var}', Mask variable: '{self.mask_var}'")
        self._log(f"  Thickness threshold: {self.thk_threshold} m")
        self._log(f"  Velocity threshold: {self.velocity_threshold} m/a")

    # ====================================================================== #
    # Logging / cancellation / progress
    # ====================================================================== #
    def set_console(self, console_callback):
        """Set a console callback for debug messages."""
        self.console = console_callback

    def _log(self, message):
        if self.console:
            self.console(message)
        else:
            print(message)

    def _progress(self, percent, message):
        """Safe progress callback (no-op if no callback was supplied)."""
        if self.progress_callback:
            self.progress_callback(percent, message)

    def cancel(self):
        """Cancel the analysis."""
        self._is_cancelled = True
        self._log("\n  Cancellation requested for LALA analysis...")

    def is_cancelled(self):
        """Check whether the analysis has been cancelled."""
        if self.cancel_checker:
            return self.cancel_checker()
        return self._is_cancelled

    # ====================================================================== #
    # Core LALA primitives
    # ====================================================================== #
    def calc_angles(self, uvel, vvel):
        """Calculate the modeled angles."""
        return np.arctan2(vvel, uvel)

    def possible_formation(self, thickness_condition, velocity_condition,
                           grounded_ice, thickness, velocity, mask):
        """Find the locations that meet the lineation formation criteria."""
        thickness_binary = thickness > thickness_condition
        velocity_binary = velocity > velocity_condition
        mask_binary = mask == grounded_ice
        formation_possible_study = (thickness_binary
                                    & velocity_binary
                                    & mask_binary)
        #A = np.sum(formation_possible_study)
        A = int(np.sum(formation_possible_study))
        return formation_possible_study, A

    def likelihood_location(self, lam, A, lam_star, formation_possible_pre):
        """Likelihood of lineation formation at a given location."""
        return lam * A + lam_star * formation_possible_pre

    def nu_t(self, t, row_idx, col_idx, lam, direction,
             lineation_direction, flow, kappa):
        """
        Directional likelihood at a (row, col) point for one time step, or
        for several (t: numbers or a True/False array of the time steps).

        Notes
        -----
        `row_idx` and `col_idx` correspond to the y- and x-indices of the
        model grid (NumPy array order). The direction is evaluated
        symmetrically to account for the ±180° ambiguity of lineations.
        """
        difference = (np.asarray(direction[t, row_idx, col_idx], dtype=float)
                      - lineation_direction[flow])
        return lam * (0.5 * vm.pdf(difference, kappa)
                      + 0.5 * vm.pdf(difference + np.pi, kappa))

    # ====================================================================== #
    # Data loading / coordinate conversion
    # ====================================================================== #
    def load_field_observations(self, shapefile_path, target_bounds=None):
        """Load field observations from line features."""
        gdf = read_vector(shapefile_path, log=self._log)

        self._log(f"  Original CRS: {gdf.crs}")
        self._log(f"  Original bounds: {gdf.total_bounds}")
        self._log(f"  Number of features: {len(gdf)}")

        if self.crs is not None and gdf.crs != self.crs:
            self._log("  Reprojecting shapefile to target CRS")
            gdf = gdf.to_crs(self.crs)

        if target_bounds is not None:
            clip_box = box(*target_bounds)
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

    def extract_valid_cells(self, direction_raster, no_data_value=NO_DATA_VALUE, transform=None):
        """
        Extract column (x_index), row (y_index), map coordinates (x_coord, y_coord),
        and direction (z_value) for all valid cells in direction_raster.
        """
        if transform is None:
            transform = self.field_transform

        if np.isnan(no_data_value):
            valid_mask = ~np.isnan(direction_raster)
        else:
            valid_mask = (direction_raster != no_data_value) & (~np.isnan(direction_raster))

        # np.where returns (row_indices, col_indices) -> (y_index, x_index)
        y_index, x_index = np.where(valid_mask)
        z_value = direction_raster[y_index, x_index]

        x_coord, y_coord = rasterio.transform.xy(transform, y_index, x_index, offset="center")
        x_coord = np.asarray(x_coord, dtype=float)
        y_coord = np.asarray(y_coord, dtype=float)

        return x_index, y_index, x_coord, y_coord, z_value

    # ====================================================================== #
    # Main analysis
    # ====================================================================== #
    def runLALA(self):
        """Run the LALA analysis."""
        try:
            self._log("  LALA Analysis...")

            uvel, vvel, velocity, thickness, mask = self._load_model_data()

            self._progress(40, "Calculating directions...")
            direction = self.calc_angles(uvel, vvel)

            (lineation_x_idx, lineation_y_idx, self.lineation_x, self.lineation_y, self.lineation_direction) = self.extract_valid_cells(self.field_raster)

            # Convert compass azimuth degrees (0=N, 90=E) -> mathematical radians (0=E, pi/2=N)
            self.lineation_direction = np.deg2rad((90.0 - self.lineation_direction) % 360.0)

            # Cells of the model grid, if the comparison has another cell size
            if self.field_raster.shape != self.model_shape:
                lineation_x_idx = model_cells(
                    self.field_raster.shape[1], self.cell_size,
                    abs(self.transform.a), self.model_shape[1])[lineation_x_idx]
                lineation_y_idx = model_cells(
                    self.field_raster.shape[0], self.cell_size,
                    abs(self.transform.e), self.model_shape[0])[lineation_y_idx]

            number_lineations = len(lineation_x_idx)
            self._log(f"  The number of lineations: {number_lineations}")


            (lam, lam_star,
                likelihood_location,
                formation_possible_study,
                A) = self._calculate_lambdas_and_possible(thickness, velocity, mask)

            # Export model mask & plausible formation GeoTIFFs for GIS comparison
            self._export_mask_raster(mask, formation_possible_study)

            if np.isinf(lam) or np.isnan(lam):
                self._log("WARNING: lambda is invalid. Setting to 0.")
                lam = 0.0

            (nu, nu_by_time,
                times_possible, time_counts) = self._calculate_nu_scores(
                direction, lineation_x_idx, lineation_y_idx,
                lam, lam_star, formation_possible_study,
            )

            if nu is None:  # cancellation
                return None

            if self.live:
                self.live.run(self._show_steps, thickness, nu_by_time, times_possible)

            results = self._compile_results(
                nu, lineation_x_idx, lineation_y_idx,
                lam, lam_star, likelihood_location, A,
                time_counts, nu_by_time, times_possible,
                direction.shape[0],
            )

            self._save_results(
                nu, nu_by_time, times_possible, time_counts,
                lineation_x_idx, lineation_y_idx,
                lam, lam_star, likelihood_location, A,
            )

            valid_lineations = np.where(time_counts > 0)[0]
            if len(valid_lineations) > 0:
                self._generate_visualizations(
                    nu_by_time, times_possible, time_counts,
                    lineation_x_idx, lineation_y_idx,
                )
            else:
                self._log("\nWARNING: No valid lineations with "
                            "possible formation times.")
                self._log("Skipping visualizations.")

            self._progress(100, "Analysis complete!")
            self._log("Analysis complete!")
            return results
        except Exception as e:
            import traceback
            self._log(f"Error: {e}\n\n{traceback.format_exc()}")
            self.error = e
            return None
    
    def _load_model_data(self):
        """Load model variables from the dataset (3D time/y/x arrays)."""
        self._progress(30, "Loading model data...")

        def _load_3d(var_name):
            """Load a variable as (time, y, x), handling extra axes and (time, x, y) files."""
            da = self.pism_dataset[var_name]
            # Lowest level of a 4D variable (only this level is read)
            if da.ndim == 4:
                da = da.isel({da.dims[3]: 0})
            arr = np.asarray(da.values)
            if arr.ndim < 3:
                arr = arr[np.newaxis, ...]

            # Swap last two axes if NetCDF stores (time, x, y) instead of (time, y, x)
            spatial_dims = [d.lower() for d in da.dims if 'time' not in d.lower() and 't' != d.lower()][:2]
            if len(spatial_dims) == 2 and spatial_dims[0].startswith('x') and spatial_dims[1].startswith('y'):
                arr = np.swapaxes(arr, -1, -2)

            # Flip y-axis so row 0 is at the North (matching top-down field_raster)
            if getattr(self, '_y_ascending', False):
                arr = np.flip(arr, axis=1)

            return arr

        uvel = _load_3d(self.u_var)
        vvel = _load_3d(self.v_var)
        thickness = _load_3d(self.thk_var)
        mask = _load_3d(self.mask_var)

        if (uvel.shape != thickness.shape or
                vvel.shape != thickness.shape or
                mask.shape != thickness.shape):
            raise ValueError(
                f"Model variable shapes are inconsistent after loading:\n"
                f"  uvel:      {uvel.shape}\n"
                f"  vvel:      {vvel.shape}\n"
                f"  thickness: {thickness.shape}\n"
                f"  mask:      {mask.shape}\n"
                f"Check the NetCDF structure — all four must be (time, y, x)."
            )

        velocity = np.sqrt(uvel ** 2 + vvel ** 2)
        self._progress(35, "Model data loaded")
        return uvel, vvel, velocity, thickness, mask

    def _calculate_lambdas_and_possible(self, thickness, velocity, mask):
        """Compute lambda, lambda_star, and formation-possible areas."""
        self._progress(45, "Calculating formation possible...")

        formation_possible_study, A = self.possible_formation(
            self.thk_threshold, self.velocity_threshold, self.grounded_ice,
            thickness, velocity, mask,
        )

        formation_possible_pre = velocity.shape[1] * velocity.shape[2]

        if A == 0:
            self._log("\nWARNING: No areas meet the formation conditions!")
            self._log(f"  Thickness threshold: {self.thk_threshold}")
            self._log(f"  Velocity threshold: {self.velocity_threshold}")
            self._log(f"  Grounded ice mask value: {self.grounded_ice}")
            self._log("  This could mean:")
            self._log("    1. The thresholds are too strict")
            self._log("    2. The mask values don't match (check mask values)")
            self._log("    3. The model data has no grounded ice")
            A = 1e-10
            self._log(f"  Setting A to {A} to avoid division by zero")

        # LALA mixing weights
        lam_star = (self.p_value * 1) / formation_possible_pre
        lam = (1 - formation_possible_pre * lam_star) / A

        if np.isinf(lam) or np.isnan(lam):
            self._log(f"WARNING: lambda is {lam}, setting to 0")
            lam = 0.0

        likelihood_location = self.likelihood_location(
            lam, A, lam_star, formation_possible_pre
        )

        self._log(f"A: {A}, formation_possible_pre: {formation_possible_pre}")
        self._log(f"lambda: {lam}, lambda_star: {lam_star}")
        self._log(f"Likelihood location: {likelihood_location:.6f}")

        return lam, lam_star, likelihood_location, formation_possible_study, A

    def _calculate_nu_scores(self, direction, lineation_x_idx,
                             lineation_y_idx, lam, lam_star,
                             formation_possible_study):
        """Compute nu scores for all lineations across all times."""
        self._progress(50, "Calculating nu scores...")

        n_lineations = len(lineation_x_idx)
        n_times = direction.shape[0]

        nu = np.zeros(n_lineations, dtype=float)
        nu_by_time = np.full((n_times, n_lineations), np.nan, dtype=float)
        times_possible = np.zeros((n_times, n_lineations), dtype=bool)
        time_counts = np.zeros(n_lineations, dtype=int)

        for i in range(n_lineations):
            if self.is_cancelled():
                self._log("\n  Analysis cancelled by user.")
                return None, None, None, None

            xi = lineation_x_idx[i]
            yi = lineation_y_idx[i]

            possible = formation_possible_study[:, yi, xi]
            times_possible[:, i] = possible
            time_counts[i] = np.sum(possible)

            nu_i = 0.0
            if time_counts[i]:
                # All possible time steps together
                values = self.nu_t(
                    possible, yi, xi, lam, direction,
                    self.lineation_direction, i, self.kappa,
                )
                nu_by_time[possible, i] = values
                nu_i = np.cumsum(values)[-1]
            nu[i] = nu_i + lam_star / (2 * np.pi)           # works for both cases

            if i % 10 == 0:
                progress = 50 + int((i / n_lineations) * 30)
                self._progress(progress,
                               f"Processing lineation {i + 1}/{n_lineations}")

        return nu, nu_by_time, times_possible, time_counts

    def _calculate_final_nu(self, nu, time_counts, nu_by_time, lam_star):
        n_lineations = len(nu)
        nu_total = np.zeros(n_lineations, dtype=float)
        for i in range(n_lineations):
            if time_counts[i] > 0:
                nu_total[i] = (np.nansum(nu_by_time[:, i])
                            + lam_star / (2 * np.pi))       # ← add
            else:
                nu_total[i] = lam_star / (2 * np.pi)

        return nu_total

    # ====================================================================== #
    # Saving
    # ====================================================================== #
    def _save_results(self, nu, nu_by_time, times_possible, time_counts,
                      lineation_x_idx, lineation_y_idx,
                      lam, lam_star, likelihood_location, A):
        """Save all results to CSV files."""
        self._progress(80, "Saving results...")

        n_lineations = len(self.lineation_x)

        # 1. Main scores
        df_scores = pd.DataFrame({
            'Flowset': np.arange(n_lineations),
            'Score': nu,
            'Direction_Field': self.lineation_direction,
            'X_Index': lineation_x_idx,
            'Y_Index': lineation_y_idx,
            'X_Coord': self.lineation_x,
            'Y_Coord': self.lineation_y,
        })
        csv_path = self.output_subdirs['csv'] / f"{self.prefix}_flowset_scores.csv"
        df_scores.to_csv(csv_path, index=False)

        # 2. Nu by time
        df_nu_time = pd.DataFrame(nu_by_time)
        df_nu_time.columns = [f'Lineation_{i}' for i in range(n_lineations)]
        csv_path = self.output_subdirs['csv'] / f"{self.prefix}_nu_by_time.csv"
        df_nu_time.to_csv(csv_path, index_label='Time_Step')

        # 3. Summary
        valid_lineations_mask = time_counts > 0
        nu_time_avg = np.full(n_lineations, np.nan, dtype=float)
        max_time_indices = np.full(n_lineations, -1, dtype=int)
        max_nu_values = np.full(n_lineations, np.nan, dtype=float)

        for i in range(n_lineations):
            if time_counts[i] > 0:
                nu_time_avg[i] = np.nanmean(nu_by_time[:, i])
                max_idx = np.nanargmax(nu_by_time[:, i])
                max_time_indices[i] = max_idx
                max_nu_values[i] = nu_by_time[max_idx, i]

        summary_df = pd.DataFrame({
            'Lineation_ID': np.arange(n_lineations),
            'Time_Count': time_counts,
            'Time_Avg_Nu': nu_time_avg,
            'Max_Nu': max_nu_values,
            'Max_Time_Index': max_time_indices,
            'X_Index': lineation_x_idx,
            'Y_Index': lineation_y_idx,
            'Direction': self.lineation_direction,
        })
        csv_path = (self.output_subdirs['csv']
                    / f"{self.prefix}_lineation_summary.csv")
        summary_df.to_csv(csv_path, index=False)

        # 4. Final scores
        nu_total = self._calculate_final_nu(nu, time_counts, nu_by_time, lam_star)

        final_likelihood = np.sum(np.log(nu_total)) - likelihood_location
        self._log(f"final_likelihood: {final_likelihood}")

        flowset_final = pd.DataFrame({
            'Flowset': np.arange(n_lineations),
            'Score': nu_total,
            'Has_Possible_Times': valid_lineations_mask,
            'Time_Count': time_counts,
            'Direction_Field': self.lineation_direction,
            'X_Index': lineation_x_idx,
            'Y_Index': lineation_y_idx,
            'X_Coord': self.lineation_x,
            'Y_Coord': self.lineation_y,
        })
        csv_path = (self.output_subdirs['csv']
                    / f"{self.prefix}_flowset_scores_final.csv")
        flowset_final.to_csv(csv_path, index=False)

        self._log(f"Results saved to: {csv_path}")
        self._progress(85, "Results saved")

    def _export_mask_raster(self, mask, formation_possible_study=None):
        """
        Export a 2D summary GeoTIFF of the model ice mask (and optional
        plausible formation step count) aligned with self.transform.
        """
        rasters_dir = self.output_subdirs['rasters']
        rasters_dir.mkdir(parents=True, exist_ok=True)

        # 1. Export max ice mask across all time steps (already North-up from _load_model_data)
        mask_2d = np.max(mask, axis=0).astype(np.float32)
        mask_path = rasters_dir / f"{self.prefix}_model_mask_max.tif"

        with rasterio.open(
            mask_path,
            'w',
            driver='GTiff',
            height=mask_2d.shape[0],
            width=mask_2d.shape[1],
            count=1,
            dtype=mask_2d.dtype,
            crs=self.crs,
            transform=self.transform,
            nodata=self.NO_DATA,
        ) as dst:
            dst.write(mask_2d, 1)
        self._log(f"    Model max mask raster saved to: {mask_path}")

        # 2. Optional: export count of plausible formation time steps per cell
        if formation_possible_study is not None:
            possible_2d = np.sum(formation_possible_study, axis=0).astype(np.int32)
            possible_path = rasters_dir / f"{self.prefix}_plausible_formation_steps.tif"

            with rasterio.open(
                possible_path,
                'w',
                driver='GTiff',
                height=possible_2d.shape[0],
                width=possible_2d.shape[1],
                count=1,
                dtype=possible_2d.dtype,
                crs=self.crs,
                transform=self.transform,
                nodata=-9999,
            ) as dst:
                dst.write(possible_2d, 1)
            self._log(f"    Plausible formation steps raster saved to: {possible_path}")

    # ====================================================================== #
    # Results for the dashboard
    # ====================================================================== #
    live = None

    def _show_steps(self, live, thickness, nu_by_time, times_possible):
        """
        LALA calculates each lineation for all time steps together, so the
        time steps can only be shown after this calculation.
        """
        west, south, east, north = self.netcdf_bounds
        extent = west, east, south, north
        n_times = len(times_possible)
        live.setup('LALA', range(n_times), extent, map_shapes(self.field_gdf, extent=extent),
                   points=np.column_stack([self.lineation_x, self.lineation_y]),
                   value_label="ν score", empty_label="Cannot form", all_label="All lineations")
        for t in range(n_times):
            if self.is_cancelled():
                return
            possible = times_possible[t]
            values = {'possible_pct': 100 * possible.mean() if possible.size else np.nan}
            if possible.any():
                values['mean_nu'] = nu_by_time[t, possible].mean()
            live.step(t, ice_map(thickness[t] >= 1, extent), {None: values}, nu_by_time[t])

    # ====================================================================== #
    # Visualizations
    # ====================================================================== #
    def _generate_visualizations(self, nu_by_time, times_possible,
                                 time_counts, lineation_x_idx, lineation_y_idx):
        """Generate all visualizations."""
        self._progress(90, "Generating visualizations...")

        self._log("=" * 60)
        self._log("GENERATING VISUALIZATIONS")
        self._log("=" * 60)
        self._log(f"nu_by_time shape: {nu_by_time.shape}")
        self._log(f"times_possible shape: {times_possible.shape}")
        self._log(f"time_counts shape: {time_counts.shape}")

        n_times = nu_by_time.shape[0]
        n_lineations = len(time_counts)
        valid_lineations = np.where(time_counts > 0)[0]

        self._log(f"Valid lineations: {len(valid_lineations)} "
                  f"out of {n_lineations}")

        plots_dir = self.output_subdirs['plots']
        self._log(f"Plots directory: {plots_dir}")
        if not plots_dir.exists():
            self._log("Creating plots directory...")
            plots_dir.mkdir(parents=True, exist_ok=True)

        if len(valid_lineations) == 0:
            self._log("No lineations have valid formation times. "
                      "Cannot create visualizations.")
            self._log("=" * 60 + "\n")
            return

        saved_files = []

        self._log("Creating heatmap...")
        path = self._create_heatmap(nu_by_time, valid_lineations)
        if path:
            saved_files.append(path)

        self._log("Creating time series plot...")
        path = self._create_time_series_plot(
            nu_by_time, times_possible, valid_lineations, n_times
        )
        if path:
            saved_files.append(path)

        self._log("Creating histogram...")
        path = self._create_time_count_histogram(time_counts, valid_lineations)
        if path:
            saved_files.append(path)

        self._log("Creating spatial distribution plot...")
        path = self._create_spatial_distribution_plot(
            self.lineation_x, self.lineation_y, valid_lineations
        )
        if path:
            saved_files.append(path)

        if saved_files:
            self._log(f"Saved {len(saved_files)} visualization files:")
            for f in saved_files:
                self._log(f"  - {f}")
        else:
            self._log("\nNo visualization files were saved.")

        self._log("=" * 60)
        self._progress(95, "Visualizations generated")

    def _save_figure(self, fig, path):
        """Save a figure and return the path (or None on failure)."""
        self._log(f"    Saving to: {path}")
        save_figure(self, fig, path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        if path.exists():
            self._log(f"    Saved: {path.name} "
                      f"({path.stat().st_size / 1024:.1f} KB)")
            return str(path)
        else:
            self._log(f"    File was not created: {path}")
            return None

    @drawing
    def _create_heatmap(self, nu_by_time, valid_lineations):
        """Heatmap of nu scores over time."""
        try:
            self._log(f"  Creating heatmap with "
                      f"{len(valid_lineations)} valid lineations...")

            plot_data = nu_by_time[:, valid_lineations]
            if np.all(np.isnan(plot_data)):
                self._log("    All data is NaN, skipping heatmap")
                return None

            fig, ax = plt.subplots(figsize=(14, 8))
            im = ax.imshow(plot_data.T, aspect='auto', cmap='viridis',
                           origin='lower', interpolation='nearest')
            ax.set_xlabel('Time Step')
            ax.set_ylabel('Lineation ID (subset)')
            ax.set_title(f'Nu Scores by Time and Lineation '
                         f'({len(valid_lineations)} valid lineations)')
            plt.colorbar(im, ax=ax, label='Nu Score')
            plt.tight_layout()

            plt_path = (self.output_subdirs['plots']
                        / f"{self.prefix}_nu_heatmap.png")
            return self._save_figure(fig, plt_path)

        except Exception as e:
            self._log(f"    Error creating heatmap: {e}")
            return None

    @drawing
    def _create_time_series_plot(self, nu_by_time, times_possible,
                                 valid_lineations, n_times):
        """Time-series plot for valid lineations."""
        try:
            n_plot = len(valid_lineations)
            if n_plot == 0:
                return None

            self._log(f"  Creating time series plot for "
                      f"{n_plot} lineations...")

            fig, ax = plt.subplots(figsize=(12, 6))
            plotted = False

            for idx in range(n_plot):
                i = valid_lineations[idx]
                valid_mask = times_possible[:, i]
                if np.sum(valid_mask) > 0:
                    ax.scatter(np.arange(n_times)[valid_mask],
                               nu_by_time[valid_mask, i], marker='o')
                    plotted = True

            if not plotted:
                self._log("    No valid data points to plot")
                plt.close(fig)
                return None

            ax.set_xlabel('Time Step')
            ax.set_ylabel('Nu Score')
            ax.set_title(f'Nu Time Series for {n_plot} Valid Lineations')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()

            plt_path = (self.output_subdirs['plots']
                        / f"{self.prefix}_nu_time_series_subset.png")
            return self._save_figure(fig, plt_path)

        except Exception as e:
            self._log(f"    Error creating time series: {e}")
            return None

    @drawing
    def _create_time_count_histogram(self, time_counts, valid_lineations):
        """Histogram of time counts."""
        try:
            if len(valid_lineations) == 0:
                return None

            self._log("  Creating time count histogram...")

            valid_counts = time_counts[valid_lineations]
            if len(valid_counts) == 0 or np.all(valid_counts == 0):
                self._log("    No valid time counts to plot")
                return None

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(valid_counts,
                    bins=min(30, len(np.unique(valid_counts))),
                    edgecolor='black', alpha=0.7)
            ax.set_xlabel('Number of Possible Time Steps per Lineation')
            ax.set_ylabel('Frequency')
            ax.set_title('Distribution of Lineations by Time Count')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()

            plt_path = (self.output_subdirs['plots']
                        / f"{self.prefix}_time_count_distribution.png")
            return self._save_figure(fig, plt_path)

        except Exception as e:
            self._log(f"    Error creating histogram: {e}")
            return None

    @drawing
    def _create_spatial_distribution_plot(self, lineation_x, lineation_y,
                                          valid_lineations, background_grid=None):
        """Spatial distribution of valid vs. invalid lineations."""
        try:
            self._log("  Creating spatial distribution plot...")

            fig, ax = plt.subplots(figsize=(10, 8))

            # Optional background raster (top-down orientation matching netcdf_bounds)
            if background_grid is not None:
                left, bottom, right, top = self.netcdf_bounds
                im = ax.imshow(
                    background_grid,
                    extent=[left, right, bottom, top],
                    origin='upper',
                    cmap='Greys',
                    alpha=0.4,
                    interpolation='nearest',
                )
                plt.colorbar(im, ax=ax, label='Plausible Formation Time Steps')

            n_lineations = len(lineation_x)
            invalid_mask = np.ones(n_lineations, dtype=bool)
            invalid_mask[valid_lineations] = False

            invalid_x = lineation_x[invalid_mask]
            invalid_y = lineation_y[invalid_mask]
            if len(invalid_x) > 0:
                ax.scatter(invalid_x, invalid_y, c='red', s=12,
                           alpha=0.5, label='No possible times')

            if len(valid_lineations) > 0:
                valid_x = lineation_x[valid_lineations]
                valid_y = lineation_y[valid_lineations]
                ax.scatter(valid_x, valid_y, c='blue', s=15,
                           alpha=0.8, label='Has possible times')

            ax.set_aspect('equal')
            ax.set_xlabel('X (meters)')
            ax.set_ylabel('Y (meters)')
            ax.set_title('Spatial Distribution of Lineations')
            ax.legend(loc='upper right')
            plt.tight_layout()

            plt_path = (self.output_subdirs['plots']
                        / f"{self.prefix}_spatial_distribution.png")
            return self._save_figure(fig, plt_path)

        except Exception as e:
            self._log(f"    Error creating spatial distribution plot: {e}")
            return None

    # ====================================================================== #
    # Final result compilation
    # ====================================================================== #
    def _compile_results(self, nu, lineation_x_idx, lineation_y_idx,
                         lam, lam_star, likelihood_location, A,
                         time_counts, nu_by_time, times_possible, n_times):
        """Compile the final results dictionary."""
        n_lineations = len(nu)
        valid_lineations_mask = time_counts > 0
        valid_indices = np.where(valid_lineations_mask)[0]

        nu_total = self._calculate_final_nu(nu, time_counts, nu_by_time, lam_star)
        final_likelihood = np.sum(np.log(nu_total)) - likelihood_location


        self._log("=" * 60)
        self._log(f"Final_likelihood is: {final_likelihood}")
        self._log("=" * 60)

        lineations_with_no_times = np.where(time_counts == 0)[0]

        self._log("=" * 60)
        self._log("DIAGNOSTIC SUMMARY")
        self._log("=" * 60)
        self._log(f"Total lineations: {n_lineations}")
        self._log(f"Lineations with possible formation times: "
                  f"{len(valid_indices)}")
        self._log(f"Lineations with NO possible formation times: "
                  f"{len(lineations_with_no_times)}")
        self._log(f"Total possible lineation-time pairs: "
                  f"{int(np.sum(times_possible)):,}")

        if len(lineations_with_no_times) > 0:
            self._log(f"{len(lineations_with_no_times)} lineations have "
                      f"no possible formation times.")
            self._log("This could mean:")
            self._log("  1. The lineations are outside the model domain")
            self._log("  2. The thickness/velocity conditions are too strict")
            self._log("  3. The mask value for grounded ice doesn't match")
            self._log("  4. The lineations are in areas that never meet "
                      "the conditions")

        return {
            'final_likelihood': final_likelihood,
            'nu': nu,
            'lineation_x': self.lineation_x,
            'lineation_y': self.lineation_y,
            'lineation_direction': self.lineation_direction,
            'lineation_x_idx': lineation_x_idx,
            'lineation_y_idx': lineation_y_idx,
            'number_lineations': n_lineations,
            'A': A,
            'lam': lam,
            'lam_star': lam_star,
            'likelihood_location': likelihood_location,
            'time_steps': n_times,
        }