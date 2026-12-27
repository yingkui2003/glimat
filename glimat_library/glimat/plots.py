"""
More plots and animations of model output and results, for notebooks and scripts.

This file is part of GLIMAT (GPL-3.0-or-later). Author: Yingkui Li.
"""

import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .animation import Player, chosen_steps, every_for, save_pictures
from .glimat_utils import DRAWING, detect_xy_coords
from .io import match_crs, open_model, read_vector
from .live import BEST
from .tools import _variable, plot_map
from .view import GRID, INK, MUTED, SERIES

LABELS = {'APCA': "APCA\nmean offset (m)", 'AFDA': "AFDA\nvector mean (°)", 'APOA': "APOA\nF1-score",
          'STPC': "STPC\nRMSE (m)"}


def _times(ds, time_steps):
    """Numbers of the time steps, counted from 0; negative numbers count from the end"""
    count = len(ds.time)
    if time_steps is None:
        return list(range(count))
    if isinstance(time_steps, (int, np.integer)):
        return sorted({int(round(t)) for t in np.linspace(0, count - 1, min(int(time_steps), count))})
    result = [int(t) + (count if t < 0 else 0) for t in time_steps]
    wrong = [t for t in result if not 0 <= t < count]
    if wrong:
        raise ValueError(f"The model has the time steps 0 to {count - 1}, not {wrong[0]}.")
    return result


def _limits(ds, variable, times, min_value):
    """Lowest and highest value of all time steps, for one color scale"""
    low, high = np.inf, -np.inf
    for t in times:
        values = ds[variable].isel(time=t).values.astype(float)
        values = values[np.isfinite(values)]
        if min_value is not None:
            values = values[values >= min_value]
        if values.size:
            low, high = min(low, values.min()), max(high, values.max())
    if low > high:
        raise ValueError(f"The variable '{variable}' has no values" + (
            "." if min_value is None else f" of at least {min_value}."))
    return (0.0 if 0 < low < 0.1 * high else low), high


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def plot_maps(model, time_steps=6, variable='thk', field=None, columns=3, min_value=1, cmap='Blues', field_color='red',
              u_var=None, v_var=None, model_crs=None):
    """
    Maps of several time steps with the same colors, and field data on them.

    time_steps    list of time steps, or how many (spread over the whole run)
    min_value     lower values are transparent (None: show all)
    The other arguments are those of plot_map. Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt
    ds = open_model(model)
    _variable(ds, variable)
    times = _times(ds, time_steps)
    limits = _limits(ds, variable, times, min_value)
    if field is not None:
        field = match_crs(read_vector(field), ds, model_crs)
    columns = max(1, min(columns, len(times)))
    rows = -(-len(times) // columns)
    info = detect_xy_coords(ds)
    shape = np.ptp(info['y']) / (np.ptp(info['x']) or 1)
    width = 3.6 * columns + 0.8
    fig, axes = plt.subplots(rows, columns, figsize=(width, min(3.4 * max(shape, 0.3) * rows + 0.6 * rows, 16)),
                             layout='constrained', sharex=True, sharey=True, squeeze=False)
    for ax, t in zip(axes.flat, times):
        plot_map(ds, t, variable, field, u_var, v_var, ax, cmap, min_value, field_color, title=f"Time step {t}",
                 model_crs=model_crs, limits=limits, colorbar=False)
    for ax in axes.flat[len(times):]:
        ax.set_visible(False)
    for ax in axes.flat:
        ax.label_outer()
        if not info['is_geographic']:
            for axis, name in ((ax.xaxis, "Easting (km)"), (ax.yaxis, "Northing (km)")):
                axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:,.10g}"))
                axis.set_major_locator(MaxNLocator(4))
                if axis.label.get_text():
                    axis.set_label_text(name)
    fig.colorbar(axes[0, 0].collections[0], ax=axes, label=variable_label(ds, variable), shrink=0.8)
    return fig


def variable_label(ds, variable):
    attrs = ds[variable].attrs
    return attrs.get('long_name', variable) + (f" ({attrs['units']})" if attrs.get('units') else "")


def plot_ice_history(model, ice_var='thk', min_ice_thickness=1.0, x='step', ax=None):
    """
    Ice area and ice volume of the model over time.

    x    'step' for the number of the time step, or 'time' for the time in the file

    The model grid must be in metres. Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt
    ds = open_model(model)
    _variable(ds, ice_var)
    info = detect_xy_coords(ds)
    if info['is_geographic'] or info['kind'] != 'rectilinear':
        raise ValueError("The areas need a model grid in metres with x and y coordinates.")
    cell = abs(np.diff(info['x']).mean() * np.diff(info['y']).mean())
    area, volume = [], []
    for t in range(len(ds.time)):
        ice = np.nan_to_num(ds[ice_var].isel(time=t).values.astype(float))
        ice = np.where(ice >= min_ice_thickness, ice, 0)
        area.append((ice > 0).sum() * cell / 1e6)
        volume.append(ice.sum() * cell / 1e9)
    steps = np.arange(len(area))
    if x == 'time':
        from .atat import _time_variable
        time = _time_variable(model)
        if time is None or len(time[0]) != len(area):
            raise ValueError("The file does not tell the time of its time steps. Please use x='step'.")
        steps = time[0]
    elif x != 'step':
        raise ValueError("x must be 'step' or 'time'.")
    fig, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True, layout='constrained')
    for ax, values, label in zip(axes, (area, volume), ("Ice area (km²)", "Ice volume (km³)")):
        ax.plot(steps, values, color=SERIES[0], lw=2, marker='o' if len(values) <= 40 else None, markersize=4)
        ax.set_ylabel(label, color=INK)
        ax.set_ylim(0, 1.08 * (max(values) or 1))
        _style(ax)
    axes[-1].set_xlabel("Time step" if x == 'step' else "Time in the file", color=INK)
    return fig


def plot_scores(*results, labels=None):
    """
    The main metric of several analyses over time, one below the other, with the
    best match of each. It shows if the different field data agree on the time.

    results   results of run_apca, run_afda, run_apoa or run_stpc for the same model
    labels    text of the axes, one for each result

    Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt
    if not results:
        raise ValueError("Please give one or more results.")
    wrong = [r.tool for r in results if not BEST.get(r.tool)]
    if wrong:
        raise ValueError(f"{wrong[0]} has no metric of each time step to compare.")
    if labels is not None and len(labels) != len(results):
        raise ValueError("labels must have one text for each result.")
    fig, axes = plt.subplots(len(results), 1, figsize=(7.5, 0.6 + 1.9 * len(results)), sharex=True, squeeze=False,
                             layout='constrained')
    for k, (ax, result) in enumerate(zip(axes[:, 0], results)):
        name, larger, text = BEST[result.tool]
        recording = result.analyzer.recording
        values = [recording.steps[t]['values'].get(None, {}).get(name, np.nan) for t in recording.order]
        ax.plot(recording.order, values, color=SERIES[0], lw=2, marker='o' if len(values) <= 40 else None, markersize=4)
        if np.isfinite(values).any():
            best = int(np.nanargmax(values) if larger else np.nanargmin(values))
            time = recording.order[best]
            ax.axvline(time, color=INK, lw=1, ls='--')
            ax.set_title(f"Best match: time step {time}, {text.format(values[best])}", loc='left', fontsize='medium',
                         color=INK)
        ax.set_ylabel(LABELS[result.tool] if labels is None else labels[k], color=INK)
        _style(ax)
    axes[-1, 0].set_xlabel("Time step", color=INK)
    return fig


class _MapFilm:
    """Pictures of plot_map for each time step"""

    def __init__(self, model, variable, field, min_value, cmap, field_color, u_var, v_var, size, dpi, model_crs):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        self.ds = open_model(model)
        _variable(self.ds, variable)
        self.times = list(range(len(self.ds.time)))
        if field is not None:
            field = match_crs(read_vector(field), self.ds, model_crs)
        self.options = dict(variable=variable, field=field, u_var=u_var, v_var=v_var, cmap=cmap, min_value=min_value,
                            field_color=field_color, model_crs=model_crs,
                            limits=_limits(self.ds, variable, self.times, min_value))
        self.figure = Figure(figsize=size, dpi=dpi, facecolor='white', layout='constrained')
        self.canvas = FigureCanvasAgg(self.figure)

    def picture(self, t):
        with DRAWING:
            self.figure.clear()
            plot_map(self.ds, t, ax=self.figure.add_subplot(), title=f"Time step {t}", **self.options)
            self.canvas.draw()
            return np.asarray(self.canvas.buffer_rgba())[..., :3].copy()


def animate_map(model, variable='thk', field=None, path=None, min_value=1, cmap='Blues', field_color='red', u_var=None,
                v_var=None, fps=5, every=None, size=(8, 6), dpi=100, model_crs=None):
    """
    Map of a model variable through time, with field data on it.

    path   GIF or MP4 file to write (MP4 needs ffmpeg: pip install imageio-ffmpeg).
           Without it, the function returns a player for a Jupyter notebook.
    fps    time steps per second; every: use every n-th time step
    The other arguments are those of plot_map.
    """
    film = _MapFilm(model, variable, field, min_value, cmap, field_color, u_var, v_var, size, dpi, model_crs)
    if path is not None:
        return save_pictures(path, film.picture, chosen_steps(film.times, every or 1), fps)
    times = chosen_steps(film.times, every or every_for(len(film.times)))
    return Player(film.picture, times, [f"Time step {t}" for t in times], fps)
