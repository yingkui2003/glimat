"""
The tools of GLIMAT as functions.

The QGIS dialog, the Processing Toolbox and the Python package all run these
functions, so that they give the same results.

This file is part of GLIMAT (GPL-3.0-or-later). Author: Yingkui Li.
"""

import sys
import tempfile
import threading
import warnings
from collections import deque
from pathlib import Path

import numpy as np

from .glimat_utils import detect_xy_coords, grid_edges
from .io import match_crs, open_model, read_vector, select_times
from .live import LiveView
from .view import Recording


class GlimatError(RuntimeError):
    """An analysis gave no results."""


class GlimatStopped(GlimatError):
    """The user stopped the analysis."""


class Result:
    """
    Results of an analysis.

    table         pandas.DataFrame with one row per time step (and group);
                  for LALA one row per lineation, for ATAT one row per kind
                  of agreement
    best_time     number of the best time step (None for LALA and ATAT)
    best_value    APCA: mean offset (m); AFDA: vector mean (degrees);
                  APOA: F1-score; STPC: RMSE (m); LALA: final log-likelihood;
                  ATAT: RMSE of the covered dates (years)
    figures       dict of the summary figures (matplotlib)
    folder        pathlib.Path of the output folder
    analyzer      the analyzer object, with everything else

    plot, animate and save_animation show the results of the time steps like the
    dashboard in QGIS.
    """

    def __init__(self, tool, analyzer, folder, table, best_time, best_value, measure, keep=None):
        self.tool, self.analyzer, self.folder = tool, analyzer, Path(folder)
        self.table, self.best_time, self.best_value, self.measure = table, best_time, best_value, measure
        self.figures = analyzer.figures
        self._keep = keep               # temporary folder, deleted together with the result

    @property
    def files(self):
        """All files in the output folder"""
        return sorted(p for p in self.folder.rglob('*') if p.is_file())

    def show(self, *names):
        """Show the summary figures in a Jupyter notebook (all of them, or those with these names)."""
        from IPython.display import display
        for name in names or self.figures:
            display(self.figures[name])

    def plot_time_step(self, time_step, group=None):
        """
        Figure of one time step (APCA, APOA and STPC).

        group : value of the id field, if the features are grouped
        """
        a = self.analyzer
        a.last_figure = None
        if self.tool == 'APCA':
            outline, area, ice, extent, _ = a._extract_ice_outline(time_step)
            if outline is None:
                raise GlimatError(f"There is no ice at time step {time_step}.")
            offsets = a._calculate_apca_for_time(outline, time_step)
            offset = np.nan if offsets is None else offsets['mean_offset_m'].mean()
            fixed = a.use_dataset_extent and a.dataset_extent is not None
            (a._save_time_step_plot_with_fixed_extent if fixed else a._save_time_step_plot)(
                time_step, outline, ice, extent, offset)
        elif self.tool == 'APOA':
            a.analyze_time_step_for_id(time_step, group if group is not None else a.unique_ids[0], True, False)
        elif self.tool == 'STPC':
            group = group if group is not None else a.unique_ids[0]
            for row in a.results:
                if row['time_idx'] == time_step and row['id'] == group and row['count']:
                    a._save_time_step_plot(time_step, group, row['modeled_values'], row['observed_values'],
                                           row['metrics'])
        else:
            raise GlimatError(f"{self.tool} has no plots of single time steps.")
        if a.last_figure is None:
            raise GlimatError(f"There are no results for time step {time_step}.")
        return a.last_figure

    def _group(self, group):
        """Number of a group from its name in the id field"""
        if group is None:
            return None
        from .live import group_name
        names = self.analyzer.recording.setup['groups'] or []
        if group_name(group) not in names:
            raise ValueError(f"There is no group {group!r}. Groups: {', '.join(names) or 'none (use id_field)'}")
        return names.index(group_name(group))

    def _film(self, group, show_best, zoom, **options):
        from .animation import StepsFilm
        recording = self.analyzer.recording
        if recording.setup is None or not recording.order:
            raise GlimatError("There are no results of single time steps.")
        return StepsFilm(recording, self._group(group), show_best, zoom, **options)

    def plot(self, time_step=None, group=None, show_best=True, zoom=False, size=(9.6, 5.4), dpi=100):
        """
        Figure of one time step like the dashboard in QGIS: the modeled ice with
        the mapped features, and the metrics over time.

        time_step   the best match (or the last one) if it is None
        group       value of the id field, if the features are grouped
        show_best   mark the best match
        zoom        show only the area of the mapped features
        size, dpi   size of the figure (inches) and its resolution
        """
        film = self._film(group, show_best, zoom, size=size, dpi=dpi)
        if time_step is None:
            time_step = film.times[-1] if film.best_time is None else film.best_time
        if time_step not in film.steps:
            raise GlimatError(f"There are no results for time step {time_step}.")
        return film.draw(time_step, complete=True)

    def animate(self, group=None, show_best=True, zoom=False, fps=5, every=None, dpi=100):
        """
        Player for a Jupyter notebook with the results of all time steps.

        group, show_best, zoom   see plot
        fps                      time steps per second
        every                    use every n-th time step (None: at most 120 pictures)
        dpi                      100 gives 960 x 540 pixels
        """
        from .animation import Player, chosen_steps, every_for
        film = self._film(group, show_best, zoom, dpi=dpi)
        times = chosen_steps(film.times, every or every_for(len(film.times)))
        return Player(film.picture, times, [f"Time step {t}" for t in times], fps)

    def save_animation(self, path, group=None, show_best=True, zoom=False, fps=10, every=1, dpi=400 / 3,
                       end_with_best=True, progress=None):
        """
        Save the results of all time steps as a GIF file, or as an MP4 file if the
        program ffmpeg is on this computer (pip install imageio-ffmpeg).

        group, show_best, zoom   see plot
        fps, every               time steps per second; use every n-th time step
        dpi                      100 gives 960 x 540 pixels, 200 gives 1920 x 1080
        progress                 function(done, total) that returns False to cancel
        """
        from .animation import save_film
        return save_film(self._film(group, show_best, zoom, dpi=dpi), path, fps, every, end_with_best, progress)

    def __repr__(self):
        best = "" if self.best_time is None else f"best match at time step {self.best_time}, "
        folder = "in a temporary folder" if self._keep else f"in {self.folder}"
        return f"<GLIMAT {self.tool}: {best}{self.measure} = {self.best_value:.4g}, files {folder}>"


# --------------------------------------------------------------------------- #
# Common steps
# --------------------------------------------------------------------------- #
def _folders(output_folder, names):
    keep = None
    if output_folder is None:
        options = {'ignore_cleanup_errors': True} if sys.version_info >= (3, 10) else {}
        keep = tempfile.TemporaryDirectory(prefix='glimat_', **options)
        output_folder = keep.name
    main = Path(output_folder)
    folders = {'main': main, **{name: main / sub for name, sub in names.items()}}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    return folders, keep


class _Run:
    """
    Messages, progress and stopping of a run.

    Messages from other threads wait until the thread of the run sends or
    reports something: QGIS can crash if several threads write to its log.
    """

    def __init__(self, log, progress, should_stop, verbose, on_step=None):
        self._log = log or (print if verbose else (lambda message: None))
        self._progress = progress or (lambda percent, message="": None)
        self._thread = threading.get_ident()
        self._waiting = deque()
        self.should_stop = should_stop or (lambda: False)
        self.recording = Recording()
        self._on_step = on_step
        self.live = LiveView(lambda data: self._send(self._step, data), self.log)

    def _send(self, function, *arguments):
        self._waiting.append((function, arguments))
        if threading.get_ident() == self._thread:
            self.flush()

    def flush(self):
        """Send the waiting messages (only in the thread of the run)."""
        while self._waiting:
            function, arguments = self._waiting.popleft()
            function(*arguments)

    def _step(self, data):
        self.recording.add(data)
        if self._on_step:
            self._on_step(data)

    def log(self, message):
        self._send(self._log, message)

    def progress(self, percent, message=""):
        self._send(self._progress, percent, message)

    def callbacks(self):
        return {'progress_callback': self.progress, 'cancel_checker': self.should_stop}

    def attach(self, analyzer):
        analyzer.set_console(self.log)
        analyzer.figures = {}
        analyzer.last_figure = None
        analyzer.live = self.live
        analyzer.recording = self.recording
        self.progress(30, "Running the analysis...")
        return analyzer

    def check(self, results, analyzer=None):
        self.flush()
        if self.should_stop():
            raise GlimatStopped("The analysis was stopped.")
        if results is None:
            error = getattr(analyzer, 'error', None)
            raise GlimatError(str(error) if error else "No results generated: please check that the field data and "
                                                       "the model overlap.") from error


def _inputs(run, model, field, crs, projected=False):
    """Model output and field data in the same coordinate system"""
    run.progress(5, "Loading the model output...")
    ds = open_model(model, run.log)
    run.log(f"Time steps of the model: {len(ds.time)}")
    run.progress(15, "Loading the field data...")
    gdf = read_vector(field, log=run.log)
    run.log(f"Features: {len(gdf)} ({', '.join(sorted(gdf.geom_type.unique()))})")
    if detect_xy_coords(ds)['is_geographic']:
        if projected:                   # APCA brings the model grid into the system of the field data
            if gdf.crs is None or gdf.crs.is_geographic:
                raise ValueError("The model grid is in longitude/latitude. For this grid, please save the field "
                                 "data in a projected coordinate system in metres, such as UTM.")
            return ds, gdf
        run.log("Warning: the model grid is in longitude/latitude. Areas and cell sizes need a grid in metres.")
    return ds, match_crs(gdf, ds, crs, run.log)


def _variable(ds, *names):
    """Check that the model output has these variables"""
    for name in names:
        if name not in ds.data_vars:
            raise ValueError(f"The model output has no variable '{name}'. Variables: {', '.join(map(str, ds.data_vars))}")


def _quiet_warnings(function):
    from functools import wraps

    @wraps(function)
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return function(*args, **kwargs)
    return wrapper


COMMON = """
    model          NetCDF file of the model, or an xarray.Dataset
    {field}
    output_folder  folder for tables, plots and maps. Without it, the files are
                   in a temporary folder that is deleted with the result.
    {more}
    model_crs      coordinate system of the model (such as 'EPSG:32645'), only
                   needed if the NetCDF file does not tell it and the field data
                   have another one
    log            function for messages; verbose=True prints them
    progress       function(percent, message)
    should_stop    function that returns True to stop the analysis
    on_step        function that gets the results of each time step (a dict)
                   while the analysis runs

    Returns a Result.
    """
_TIMES = """start, end, step
                   time steps to analyze, from 0; without end up to the last one
    {window}min_ice_thickness  thinner ice (m) is not counted"""
_WINDOW = """use_time_window, window_size, accumulative
                   combine the time steps in a moving window (odd size)
    """


def _document(field, more):
    def decorate(function):
        function.__doc__ = f"{function.__doc__.rstrip()}\n{COMMON.format(field=field, more=more)}"
        return function
    return decorate


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@_document("margins        lines or polygons of the mapped ice margins (file or GeoDataFrame)",
           "ice_var        variable with the ice thickness, ice fraction or ice mask\n"
           "    cell_size      cell size of the distances (m; None: that of the model)\n    "
           + _TIMES.format(window=_WINDOW))
@_quiet_warnings
def run_apca(model, margins, output_folder=None, ice_var='thk', start=0, end=None, step=1, cell_size=None,
             min_ice_thickness=1.0, use_time_window=False, window_size=9, accumulative=True, id_field=None,
             save_plots=False, save_shapefiles=False, model_crs=None,
             log=None, progress=None, should_stop=None, on_step=None, verbose=False):
    """APCA: distances between the modeled ice margin and mapped ice margins."""
    from .apca import TimeSeriesAPCA
    run = _Run(log, progress, should_stop, verbose, on_step)
    ds, gdf = _inputs(run, model, margins, model_crs, projected=True)
    _variable(ds, ice_var)
    folders, keep = _folders(output_folder, {
        'plots': 'plots', 'time_step_plots': 'plots/time_steps', 'best_match': 'best_match', 'csv': 'csv',
        'ice_outlines': 'ice_outlines'})
    analyzer = _create(run, TimeSeriesAPCA, pism_dataset=ds, target_features=gdf, output_subdirs=folders,
                       prefix=folders['main'].name, time_indices=select_times(len(ds.time), start, end, step),
                       min_ice_thickness=min_ice_thickness, cell_size=cell_size, crs=gdf.crs, ice_variable=ice_var,
                       use_time_window=use_time_window, window_size=window_size, use_accumulative_ice=accumulative)
    table = analyzer.analyze_time_series(id_field=id_field, save_plots=save_plots, save_shapefiles=save_shapefiles)
    run.check(table, analyzer)
    run.progress(90, "Generating outputs...")
    analyzer.generate_best_match_map()
    analyzer.plot_time_series()
    analyzer.export_results()
    return Result('APCA', analyzer, folders['main'], table, analyzer.best_match_time, analyzer.best_match_offset,
                  'mean offset (m)', keep)


def _create(run, kind, logger=False, **arguments):
    """Create an analyzer whose messages go to the log from the start"""
    run.progress(20, "Preparing the analysis...")
    if logger:
        arguments['logger'] = run.log
        return run.attach(kind(**arguments, **run.callbacks()))

    class Analyzer(kind):               # these analyzers print until they get a console
        def _log(self, message):
            run.log(message)
    Analyzer.__name__ = kind.__name__
    return run.attach(Analyzer(**arguments, **run.callbacks()))


@_document("lineations     lines of the lineations, or points with a field for the direction\n"
           "                   (0-360 degrees) (file or GeoDataFrame)",
           "u_var, v_var   variables with the ice velocity (m/a)\n"
           "    ice_var        variable with the ice thickness, ice fraction or ice mask\n"
           "    velocity_threshold  slower ice (m/a) counts as frozen to the bed\n"
           "    cell_size      cell size of the comparison (m; None: that of the model)\n    "
           + _TIMES.format(window=_WINDOW))
@_quiet_warnings
def run_afda(model, lineations, output_folder=None, u_var='uvelbase', v_var='vvelbase', ice_var='thk',
             start=0, end=None, step=1, cell_size=None, min_ice_thickness=1.0, velocity_threshold=0.1,
             use_time_window=False, window_size=9, accumulative=True, save_rasters=False, model_crs=None,
             log=None, progress=None, should_stop=None, on_step=None, verbose=False):
    """AFDA: angles between the modeled ice flow and mapped lineations."""
    from .afda import PISMAFDA
    run = _Run(log, progress, should_stop, verbose, on_step)
    ds, gdf = _inputs(run, model, lineations, model_crs)
    _variable(ds, u_var, v_var, ice_var)
    folders, keep = _folders(output_folder, {
        'plots': 'plots', 'csv': 'csv', 'rasters': 'rasters', 'best_match': 'best_match',
        'shape_files': 'shape_files'})
    analyzer = _create(run, PISMAFDA, logger=True, pism_dataset=ds, shapefile_path=gdf, output_subdirs=folders,
                       prefix=folders['main'].name, time_indices=select_times(len(ds.time), start, end, step),
                       min_ice_thickness=min_ice_thickness, velocity_threshold=velocity_threshold,
                       cell_size=cell_size, save_rasters=save_rasters, u_var=u_var, v_var=v_var, ice_var=ice_var,
                       use_time_window=use_time_window, window_size=window_size, use_accumulative_ice=accumulative)
    table = analyzer.analyze_time_series()
    run.check(table, analyzer)
    return Result('AFDA', analyzer, folders['main'], table, analyzer.best_match_time, analyzer.best_match_vec_mean,
                  'vector mean (degrees)', keep)


@_document("lineations     lines of the lineations, or points with a field for the direction\n"
           "                   (0-360 degrees) (file or GeoDataFrame)",
           "u_var, v_var, thk_var, mask_var\n"
           "                   variables with the ice velocity (m/a), ice thickness and mask\n"
           "    thk_threshold, velocity_threshold\n"
           "                   lineations can form under thicker (m) and faster (m/a) ice\n"
           "    grounded_ice   value of grounded ice in the mask\n"
           "    kappa          concentration of the von Mises distribution\n"
           "    p_value        probability of lineations where they cannot form\n"
           "    cell_size      cell size of the comparison (m; None: that of the model)")
@_quiet_warnings
def run_lala(model, lineations, output_folder=None, u_var='uvelbase', v_var='vvelbase', thk_var='thk',
             mask_var='mask', thk_threshold=10.0, velocity_threshold=10.0, grounded_ice=2, cell_size=None,
             kappa=10, p_value=0.01, model_crs=None,
             log=None, progress=None, should_stop=None, on_step=None, verbose=False):
    """LALA: likelihood of the mapped lineations (Archer et al., 2023, https://doi.org/10.1002/esp.5658)."""
    import pandas as pd
    from .lala import LALA_Analyzer
    run = _Run(log, progress, should_stop, verbose, on_step)
    ds, gdf = _inputs(run, model, lineations, model_crs)
    _variable(ds, u_var, v_var, thk_var, mask_var)
    folders, keep = _folders(output_folder, {
        'plots': 'plots', 'csv': 'csv', 'rasters': 'rasters', 'shape_files': 'shape_files'})
    analyzer = _create(run, LALA_Analyzer, logger=True, pism_dataset=ds, shapefile_path=gdf, output_subdirs=folders,
                       prefix=folders['main'].name, thk_threshold=thk_threshold,
                       velocity_threshold=velocity_threshold, u_var=u_var, v_var=v_var, thk_var=thk_var,
                       mask_var=mask_var, grounded_ice=float(grounded_ice), cell_size=cell_size, kappa=kappa,
                       p_value=p_value)
    results = analyzer.runLALA()
    run.check(results, analyzer)
    analyzer.lala_results = results
    table = pd.read_csv(folders['csv'] / f"{folders['main'].name}_flowset_scores_final.csv")
    return Result('LALA', analyzer, folders['main'], table, None, float(results['final_likelihood']),
                  'log-likelihood', keep)


@_document("outlines       polygons of the mapped ice extent (file or GeoDataFrame)",
           "ice_var        variable with the ice thickness\n    "
           + _TIMES.format(window=_WINDOW) +
           "\n    min_polygon_area_km2  smaller polygons of modeled ice are not counted\n"
           "    id_field       field to analyze groups of polygons separately")
@_quiet_warnings
def run_apoa(model, outlines, output_folder=None, ice_var='thk', start=0, end=None, step=1, min_ice_thickness=1.0,
             min_polygon_area_km2=0.01, use_time_window=False, window_size=9, accumulative=True, id_field=None,
             save_plots=False, save_shapefiles=False, model_crs=None,
             log=None, progress=None, should_stop=None, on_step=None, verbose=False):
    """APOA: overlap of the modeled and the mapped ice extent (F1-score, IoU, precision, recall)."""
    from .overlap_polygon import PolygonOverlapAnalyzer
    run = _Run(log, progress, should_stop, verbose, on_step)
    ds, gdf = _inputs(run, model, outlines, model_crs)
    _variable(ds, ice_var)
    if not gdf.geom_type.isin(['Polygon', 'MultiPolygon']).any():
        raise ValueError("The field data have no polygons.")
    folders, keep = _folders(output_folder, {
        'plots': 'plots', 'time_step_plots': 'plots/time_steps', 'best_match': 'best_match', 'csv': 'csv',
        'shapefiles': 'shapefiles'})
    analyzer = _create(run, PolygonOverlapAnalyzer, pism_dataset=ds, field_gdf=gdf, output_subdirs=folders,
                       prefix=folders['main'].name, time_indices=select_times(len(ds.time), start, end, step),
                       min_ice_thickness=min_ice_thickness, ice_variable=ice_var, use_time_window=use_time_window,
                       window_size=window_size, use_accumulative_ice=accumulative, id_field=id_field,
                       min_polygon_area_km2=min_polygon_area_km2)
    table = analyzer.analyze_time_series(save_plots=save_plots, save_shapefiles=save_shapefiles)
    run.check(table, analyzer)
    return Result('APOA', analyzer, folders['main'], table, analyzer.best_match_time, analyzer.best_match_f1,
                  'F1-score', keep)


@_document("points         points with observed elevation or thickness (file or GeoDataFrame)\n"
           "    value_field    field with the observed values (m)",
           "var_name       variable to compare: ice surface elevation or ice thickness\n"
           "    thk_var        variable with the ice thickness, to find the points with ice\n    "
           + _TIMES.format(window=_WINDOW.replace("window (odd size)", "window (odd size):\n                   "
                                                                       "maximum if accumulative, otherwise mean"))
           + "\n    id_field       field to analyze groups of points separately")
@_quiet_warnings
def run_stpc(model, points, value_field, output_folder=None, var_name='usurf', thk_var='thk', start=0, end=None,
             step=1, min_ice_thickness=1.0, use_time_window=False, window_size=9, accumulative=True, id_field=None,
             save_plots=False, model_crs=None,
             log=None, progress=None, should_stop=None, on_step=None, verbose=False):
    """STPC: comparison of the modeled ice surface or thickness with observations at points."""
    from .point_compare import PointCompareAnalyzer
    run = _Run(log, progress, should_stop, verbose, on_step)
    ds, gdf = _inputs(run, model, points, model_crs)
    _variable(ds, var_name)
    if gdf.geom_type.eq('MultiPoint').any():
        gdf = gdf.explode(index_parts=False).reset_index(drop=True)
    if not gdf.geom_type.eq('Point').any():
        raise ValueError("The field data have no points.")
    folders, keep = _folders(output_folder, {
        'plots': 'plots', 'time_step_plots': 'plots/time_steps', 'best_match': 'best_match', 'csv': 'csv'})
    analyzer = _create(run, PointCompareAnalyzer, pism_dataset=ds, points_gdf=gdf, output_subdirs=folders,
                       prefix=folders['main'].name, time_indices=select_times(len(ds.time), start, end, step),
                       var_name=var_name, use_time_window=use_time_window, window_size=window_size,
                       value_field=value_field, id_field=id_field, thickness_var=thk_var,
                       min_ice_thickness=min_ice_thickness, use_accumulative=accumulative, save_plots=save_plots)
    # More threads are not faster, but would slow down the window of QGIS
    table = analyzer.analyze_time_series(use_parallel=True, max_workers=2)
    run.check(table, analyzer)
    return Result('STPC', analyzer, folders['main'], table, analyzer.best_match_time, analyzer.best_match_rmse,
                  'RMSE (m)', keep)


@_document("dates          points with ages (file or GeoDataFrame), or a NetCDF file in the format\n"
           "                   of ATAT with the variables age, error, elevation and topg",
           "kind           'deglacial': dates after the retreat of the ice (minimum ages)\n"
           "                   'advance': dates before the advance of the ice (maximum ages)\n"
           "    first_age, last_age\n"
           "                   ages (years BP) of the first and the last time step in the file,\n"
           "                   needed if the time of the model is not negative before the present\n"
           "    age_field, error_field, elevation_field\n"
           "                   fields of the points: age, its error, and elevation of the sample (m).\n"
           "                   Samples with an elevation are ice-free when the ice surface is below them.\n"
           "                   The bed elevation is that of the model, or a field 'topg' of the points.\n"
           "    age_unit       'years' or 'ka' (thousand years), before present\n"
           "    extent         ice from the 'thickness' or from the 'mask'\n"
           "    thk_var, mask_var, topg_var\n"
           "                   variables with the ice thickness, ice mask and bed elevation\n"
           "    grounded_ice   value of the ice in the mask\n"
           "    start, end, step  time steps to use, from 0; without end up to the last one\n"
           "    min_ice_thickness  thinner ice (m) is not counted\n"
           "    margin_uncertainty  maps, plot and best_value use the last retreat (or first advance) in\n"
           "                   the 3 x 3 cells around the date. The table always has both.\n"
           "    weighted, only_within_error\n"
           "                   difference map: divide by the number of dates nearby; only the\n"
           "                   dates within error")
@_quiet_warnings
def run_atat(model, dates, output_folder=None, kind='deglacial', first_age=None, last_age=None, age_field='age',
             error_field='error', elevation_field=None, age_unit='years', extent='thickness', thk_var='thk',
             mask_var='mask', grounded_ice=2, topg_var='topg', start=0, end=None, step=1, min_ice_thickness=0.0,
             margin_uncertainty=False, weighted=False, only_within_error=False, model_crs=None,
             log=None, progress=None, should_stop=None, on_step=None, verbose=False):
    """ATAT: timing of the modeled ice and dated sites (Ely et al., 2019, https://doi.org/10.5194/gmd-12-933-2019)."""
    import geopandas as gpd
    import pandas as pd
    from .atat import TimingAnalyzer, is_netcdf, read_date_grid, step_ages
    for name, value, allowed in (('kind', kind, ('deglacial', 'advance')), ('extent', extent, ('thickness', 'mask')),
                                 ('age_unit', age_unit, ('years', 'ka'))):
        if value not in allowed:
            raise ValueError(f"{name} must be '{allowed[0]}' or '{allowed[1]}', not {value!r}.")
    run = _Run(log, progress, should_stop, verbose, on_step)
    grid = not isinstance(dates, gpd.GeoDataFrame) and is_netcdf(dates)
    ds, gdf = _inputs(run, model, read_date_grid(dates, model, age_unit, model_crs, run.log) if grid else dates, model_crs)
    _variable(ds, mask_var if extent == 'mask' else thk_var)
    ages = step_ages(model, len(ds.time), first_age, last_age)
    run.log(f"Ages of the time steps: {ages[0]:,.0f} to {ages[-1]:,.0f} years BP")

    if gdf.geom_type.eq('MultiPoint').any():
        gdf = gdf.explode(index_parts=False).reset_index(drop=True)
    gdf = gdf[gdf.geom_type.eq('Point')]
    if gdf.empty:
        raise ValueError("The dates have no points.")
    fields = dict(age='age', error='error', elevation='elevation') if grid else dict(
        age=age_field, error=error_field, elevation=elevation_field)
    points = gpd.GeoDataFrame(geometry=gdf.geometry)
    for name, field in fields.items():
        if field and field in gdf.columns:
            points[name] = pd.to_numeric(gdf[field], errors='coerce').astype(float)
        elif name == 'age' or field and not grid:
            raise ValueError(f"The dates have no field '{field}'. Fields: "
                             f"{', '.join(str(c) for c in gdf.columns if c != gdf.geometry.name)}")
        else:
            points[name] = 0.0 if name == 'error' else np.nan
            if name == 'error':
                run.log("Warning: the dates have no errors, so that agreement within error is the same as without error")
    if 'topg' in gdf and pd.api.types.is_numeric_dtype(gdf['topg']):
        points['topg'] = gdf['topg'].astype(float)
    known = points['age'].notna() & (points['age'] != 0)
    if not known.all():
        run.log(f"{int((~known).sum())} points without an age are not used")
    points = points[known]
    if points.empty:
        raise ValueError(f"The field '{fields['age']}' has no ages.")
    if points['age'].mean() < 0:            # negative before the present
        points['age'] = -points['age']
    points['error'] = points['error'].abs().fillna(0.0)
    if age_unit == 'ka' and not grid:
        points[['age', 'error']] *= 1000.0

    folders, keep = _folders(output_folder, {'plots': 'plots', 'csv': 'csv', 'rasters': 'rasters', 'dates': 'dates'})
    analyzer = _create(run, TimingAnalyzer, dataset=ds, dates=points, ages=ages, output_subdirs=folders,
                       prefix=folders['main'].name, event=kind, extent=extent, thk_var=thk_var, mask_var=mask_var,
                       grounded_ice=grounded_ice, topg_var=topg_var,
                       time_indices=select_times(len(ds.time), start, end, step), min_ice_thickness=min_ice_thickness,
                       margin_uncertainty=margin_uncertainty, weighted=weighted, only_within_error=only_within_error)
    if len(analyzer.time_indices) < 2:
        raise ValueError("ATAT needs at least two time steps.")
    table = analyzer.analyze()
    run.check(table, analyzer)
    return Result('ATAT', analyzer, folders['main'], table, None, analyzer.rmse, 'RMSE of the covered dates (years)', keep)


@_quiet_warnings
def rasters_to_netcdf(thickness_folder, output_nc, surface_folder=None, uvel_folder=None, vvel_folder=None,
                      start=None, end=None, step=None, use_compression=True, crs=None,
                      log=None, progress=None, should_stop=None, verbose=False):
    """
    Combine rasters of a model into one NetCDF file for the other tools.

    Each folder has the rasters of one variable, with the time in the file names
    (such as thk_0010.tif). The formats are GeoTIFF, ASCII Grid, Erdas Imagine
    (.img), VRT, BIL, FLT, SAGA, IDRISI, DEM, GRD, JPEG 2000 and Esri grids. The variables
    of the NetCDF file are thk, surf, uvel and vvel.

    start, end, step  times to use; without them they come from the file names
    crs               coordinate system, if the rasters do not have one

    Returns the path of the NetCDF file.
    """
    from .raster_to_nc import RasterToNetCDFConverter
    run = _Run(log, progress, should_stop, verbose)
    Path(output_nc).parent.mkdir(parents=True, exist_ok=True)
    converter = RasterToNetCDFConverter(
        thick_folder=str(thickness_folder), output_nc=str(output_nc),
        surface_folder=surface_folder and str(surface_folder), uvel_folder=uvel_folder and str(uvel_folder),
        vvel_folder=vvel_folder and str(vvel_folder), start_idx=start, end_idx=end, step=step,
        use_compression=use_compression, fill_value=-9999.0, crs=crs, **run.callbacks())
    converter.set_console(run.log)
    try:
        path = converter.convert()
        run.flush()
        return path
    except InterruptedError as e:
        raise GlimatStopped("The conversion was stopped.") from e


# --------------------------------------------------------------------------- #
# Map
# --------------------------------------------------------------------------- #
def plot_map(model, time_step=-1, variable='thk', field=None, u_var=None, v_var=None, ax=None, cmap='Blues',
             min_value=None, field_color='red', arrows=25, title=None, model_crs=None, limits=None, colorbar=True):
    """
    Map of a model variable at a time step, with field data on it.

    field         file or GeoDataFrame to draw on the map
    u_var, v_var  variables with the ice velocity, to draw the flow directions
    min_value     lower values are transparent (such as 1 for the ice thickness)
    arrows        number of arrows along the longer side of the map
    ax            matplotlib axes; a new figure is made without it
    limits        lowest and highest value of the colors

    Returns the matplotlib axes.
    """
    import matplotlib.pyplot as plt
    ds = open_model(model)
    _variable(ds, *[name for name in (variable, u_var, v_var) if name])
    now = ds.isel(time=time_step)
    values = now[variable].values.astype(float)
    if min_value is not None:
        values = np.where(values >= min_value, values, np.nan)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 7), layout='constrained')
    info = detect_xy_coords(ds)
    if info['kind'] != 'rectilinear':
        raise ValueError("The map needs a model grid with x and y coordinates.")
    x, y = info['x'], info['y']
    low, high = limits or (None, None)
    mesh = ax.pcolormesh(x, y, values, cmap=cmap, shading='nearest', vmin=low, vmax=high)
    attrs = ds[variable].attrs
    label = attrs.get('long_name', variable) + (f" ({attrs['units']})" if attrs.get('units') else "")
    if colorbar:
        ax.figure.colorbar(mesh, ax=ax, label=label, shrink=0.8)
    if u_var and v_var:
        n = max(1, max(len(x), len(y)) // arrows)
        u, v = (now[name].values.astype(float)[::n, ::n] for name in (u_var, v_var))
        speed = np.hypot(u, v)
        moving = np.isfinite(speed) & (speed > 0)
        if min_value is not None:
            moving &= np.isfinite(values[::n, ::n])
        xx, yy = np.meshgrid(x[::n], y[::n])
        ax.quiver(xx[moving], yy[moving], (u[moving] / speed[moving]), (v[moving] / speed[moving]),
                  color='0.25', scale=arrows * 1.3, width=0.002)
    if field is not None:
        gdf = match_crs(read_vector(field), ds, model_crs)
        polygons = gdf.geom_type.isin(['Polygon', 'MultiPolygon'])
        if polygons.any():
            gdf[polygons].boundary.plot(ax=ax, color=field_color, linewidth=1.5)
        if (~polygons).any():
            gdf[~polygons].plot(ax=ax, color=field_color, linewidth=1.5, markersize=12)
    west, east, south, north = grid_edges(x, y)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_aspect('equal')
    ax.set_xlabel('Easting (m)' if not info['is_geographic'] else 'Longitude')
    ax.set_ylabel('Northing (m)' if not info['is_geographic'] else 'Latitude')
    ax.set_title(title if title is not None else f"{variable}, time step {int(now.time)}")
    return ax
