"""
GLIMAT - Glacier Lineation and Ice Margin Analysis Toolkit.

Compares the output of glacier and ice sheet models with field data:

    run_apca            mapped ice margins (distance)
    run_afda            lineations (flow direction)
    run_lala            lineations (likelihood)
    run_apoa            mapped ice extent (area overlap)
    run_stpc            elevation or thickness at points
    run_atat            timing of the ice at dated sites
    rasters_to_netcdf   combine rasters of a model into a NetCDF file
    plot_map            map of the model with field data
    plot_maps           maps of several time steps
    plot_ice_history    ice area and volume over time
    plot_scores         metrics of several analyses over time
    animate_map         map through time, as a player for notebooks, GIF or MP4
    make_example        synthetic model run and field data to try the tools

The results of the tools have plot(), animate() and save_animation() to show the
time steps like the dashboard in QGIS.

Copyright (C) 2026 Yingkui Li, University of Tennessee, Knoxville.
License: GNU General Public License, version 3 or later.
"""

__version__ = "1.1.0"

from .example import make_example
from .io import (NETCDF_FILTER, RASTER_EXTENSIONS, VECTOR_FILTER, list_layers, match_crs, open_model,
                 read_vector)
from .plots import animate_map, plot_ice_history, plot_maps, plot_scores
from .tools import (GlimatError, GlimatStopped, Result, plot_map, rasters_to_netcdf, run_afda, run_apca,
                    run_apoa, run_atat, run_lala, run_stpc)

__all__ = ["run_apca", "run_afda", "run_lala", "run_apoa", "run_stpc", "run_atat", "rasters_to_netcdf", "plot_map",
           "plot_maps", "plot_ice_history", "plot_scores", "animate_map", "make_example",
           "open_model", "read_vector", "list_layers", "match_crs", "Result", "GlimatError", "GlimatStopped",
           "VECTOR_FILTER", "NETCDF_FILTER", "RASTER_EXTENSIONS"]
