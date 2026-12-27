"""
The figure of the dashboard: the modeled ice with the mapped features (left) and
the metrics over time (right).

The dashboard in QGIS, the animations, and Result.plot() of the Python package
draw it with this file, which does not need QGIS.

This file is part of GLIMAT (GPL-3.0-or-later). Author: Yingkui Li.
"""

from bisect import insort

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

from .live import group_name, read_ice_map

INK, MUTED, GRID = '#191919', '#666666', '#e3e3e3'
ICE, MARGIN, FEATURE, OTHER = '#d9e9fb', '#1757ac', '#f47230', '#a8a8a8'
SERIES = ['#257de0', '#f47230', '#00b894']
ANGLES = LinearSegmentedColormap.from_list('angles', ['#fbd3bd', '#f47230', '#6e2503'])
DIFFERENCES = LinearSegmentedColormap.from_list('differences', ['#0e3d7e', '#519ced', '#efefef', '#ec6a5e', '#8c1717'])
FONT = 8        # points, in the figure (the title has 9, the numbers of the axes 7)
TITLE_FONT = 9  # points


class Recording:
    """The results of all time steps of an analysis, as sent by the LiveView (see live.py)"""

    def __init__(self):
        self.setup, self.steps, self.order, self.limit = None, {}, [], 0.0

    def add(self, data):
        if data['event'] == 'setup':
            self.__init__()
            self.setup = data
        elif self.setup is not None:
            if data['time'] not in self.steps:
                insort(self.order, data['time'])
            self.steps[data['time']] = data
            self.limit = value_limit(self.limit, data['point_values'])


def value_limit(limit, values):
    """End of the color scale of the points, with the values of one more time step"""
    if values is None or not np.isfinite(values).any():
        return limit
    return max(limit, float(np.percentile(np.abs(values[np.isfinite(values)]), 98)))


class StepsView:
    """
    Draws the results of an analysis on self.figure.

    setup, steps, order, limit   the results, as in Recording
    group                        number of the group (ID) to show, or None for all features
    show_best, zoomed            mark the best match; show only the area of the mapped features
    state                        "running", "finished" or "stopped" (for the subtitle)
    """
    figure = setup = group = bounds = play_limits = _drawn = None
    show_best, zoomed, state, limit, panels = True, False, "", 0.0, ()

    def _set_view(self):
        """The part of the map that is shown"""
        bounds = self._feature_bounds() if self.zoomed else None
        if bounds is None:
            bounds = self.bounds
        if bounds is not None:
            west, east, south, north = bounds
            space = 0.02 if bounds is self.bounds else 0.15
            pad = space * max(east - west, north - south) or 1.0
            self.map.set_xlim(west - pad, east + pad)
            self.map.set_ylim(south - pad, north + pad)
            self._place()

    def _widen(self, extent):
        """Model area on the map, if the analysis does not know it from the start.  Returns True if it changed."""
        old = self.bounds
        self.bounds = tuple(extent) if old is None else (min(old[0], extent[0]), max(old[1], extent[1]),
                                                         min(old[2], extent[2]), max(old[3], extent[3]))
        return self.bounds != old

    def _feature_bounds(self):
        parts = [xy for group, _, xy in self.setup['shapes'] if self.group in (None, group)]
        if self.setup['points'] is not None:
            parts.append(self.setup['points'][self._chosen_points()])
        parts = [p for p in parts if len(p)]
        if not parts:
            return None
        xy = np.concatenate(parts)
        xy = xy[np.isfinite(xy).all(axis=1)]
        if not len(xy):
            return None
        (west, south), (east, north) = xy.min(axis=0), xy.max(axis=0)
        return west, east, south, north

    def _build(self):
        """The parts of the figure that stay the same during the analysis"""
        setup = self.setup
        self.figure.clear()
        self.title = self.figure.text(0, 0, "", fontsize=TITLE_FONT, fontfamily=title_fonts(), color=INK, fontweight='bold', va='top')
        self.subtitle = self.figure.text(0, 0, "", fontsize=FONT, color=MUTED, va='top')

        # Map
        ax = self.map = self.figure.add_axes([0.1, 0.1, 0.35, 0.8])
        ax.set_aspect('equal', adjustable='box', anchor='NW')
        ax.tick_params(labelsize=FONT - 1, colors=MUTED, length=2)
        for side in ax.spines.values():
            side.set_color('#bbbbbb')
        extent = setup['extent']
        size = abs(extent[1] - extent[0]) if extent else 1e6
        if size > 2000:
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:,.10g}"))
                axis.set_major_locator(MaxNLocator(5))
        unit = " (km)" if size > 2000 else ""
        ax.set_xlabel(f"Easting{unit}", fontsize=FONT, color=MUTED, labelpad=1)
        ax.set_ylabel(f"Northing{unit}", fontsize=FONT, color=MUTED, labelpad=1)
        self.ice = ax.imshow(np.zeros((1, 1)), extent=extent or (0, 1, 0, 1), cmap=ListedColormap(['white', ICE]),
                             vmin=0, vmax=1, interpolation='nearest', origin='upper', aspect='equal', zorder=1)
        self.margin = ax.add_collection(LineCollection([], colors=MARGIN, linewidths=1.0, zorder=2), autolim=False)
        self.best = ax.add_collection(LineCollection([], colors=INK, linewidths=1.0, linestyles='--', zorder=3),
                                      autolim=False)
        self.features, self.dots, self.empty_dots = [], None, None

        entries = [Patch(facecolor=ICE, edgecolor=MARGIN, label="Modeled ice")]
        if setup['points'] is not None:
            self.empty_dots = ax.scatter([], [], s=12, facecolors='white', edgecolors='#888888', linewidths=0.7, zorder=5)
            self.dots = ax.scatter([], [], c=[], s=18, cmap=DIFFERENCES if setup['diverging'] else ANGLES,
                                   edgecolors='#777777' if setup['diverging'] else 'white', linewidths=0.4, zorder=6)
            n, shown = setup['n_points'], len(setup['points'])
            label = "Mapped features" if shown == n else f"Mapped features ({shown:,} of {n:,})"
            entries.append(Line2D([], [], marker='o', ls='', color=MUTED if setup['diverging'] else FEATURE,
                                  markersize=4, label=label))
            entries.append(Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor='#888888',
                                  markersize=4, label=setup['empty_label']))
            self.scale = self.figure.add_axes([0.1, 0.05, 0.3, 0.02])
            self.colorbar = self.figure.colorbar(self.dots, cax=self.scale, orientation='horizontal')
            self.colorbar.outline.set_visible(False)
            self.colorbar.set_label(setup['value_label'], fontsize=FONT, color=MUTED, labelpad=1)
            self.scale.tick_params(labelsize=FONT - 1, colors=MUTED, length=2)
        else:
            entries.append(Line2D([], [], color=FEATURE, lw=1.8, label="Mapped features"))
        if setup['best']:
            entries.append(Line2D([], [], color=INK, lw=1, ls='--', label="Best match"))
        ax.legend(handles=entries, loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=FONT - 1,
                  frameon=False, borderaxespad=0.2, handlelength=1.6, columnspacing=1.2, labelspacing=0.3)

        # Metrics
        times = setup['times']
        self.single_legend = []
        self.panels, self.lines, self.bands, self.now, self.best_lines, self.now_dots = [], [], [], [], [], []
        for number, (label, series, band, limits) in enumerate(setup['panels']):
            ax = self.figure.add_axes([0.6, 0.1, 0.35, 0.2], sharex=self.panels[0] if self.panels else None)
            ax.set_ylabel(label, fontsize=FONT, color=INK)
            ax.tick_params(labelsize=FONT - 1, colors=MUTED, length=2)
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            for side in ('left', 'bottom'):
                ax.spines[side].set_color('#bbbbbb')
            ax.yaxis.set_major_locator(FixedLocator(np.linspace(*limits, 5)) if limits else MaxNLocator(4))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.6g}"))
            ax.xaxis.set_major_locator(MaxNLocator(8, integer=True))
            if number < len(setup['panels']) - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Time step", fontsize=FONT, color=INK, labelpad=1)
            marker = dict(marker='o', markersize=3) if len(times) <= 40 else {}
            self.lines.append([ax.plot([], [], color=SERIES[k], lw=1.6, label=text, zorder=4, **marker)[0]
                               for k, (_, text) in enumerate(series)])
            self.bands.append(ax.add_collection(PolyCollection([], facecolors=SERIES[0], alpha=0.15, zorder=2),
                                                autolim=False) if band else None)
            self.now.append(ax.axvline(times[0] if times else 0, color='#999999', lw=1, zorder=3))
            self.best_lines.append(ax.axvline(0, color=INK, lw=1, ls='--', visible=False, zorder=3))
            self.now_dots.append(ax.scatter([], [], s=22, edgecolors='white', linewidths=0.8, zorder=6))
            handles = list(self.lines[-1])
            if band:
                handles.append(Patch(facecolor=SERIES[0], alpha=0.15, label="± std. deviation between features"))
            if number == 0 and setup['groups']:
                handles.append(Line2D([], [], color='#c4c4c4', lw=1, label="Single IDs"))
            if len(handles) > 1:
                legend = ax.legend(handles=handles, loc='lower right', bbox_to_anchor=(1.0, 0.97), ncol=4,
                                   fontsize=FONT - 1, frameon=False, borderaxespad=0, handlelength=1.4,
                                   columnspacing=1.0)
                if number == 0 and setup['groups']:
                    self.single_legend = [legend.get_lines()[-1], legend.get_texts()[-1]]
            self.panels.append(ax)
        self.single = self.panels[0].add_collection(LineCollection([], colors='#c4c4c4', linewidths=0.7, zorder=1),
                                                    autolim=False)
        if times:
            pad = max(0.5, 0.02 * (times[-1] - times[0]))
            self.panels[0].set_xlim(times[0] - pad, times[-1] + pad)

        self.bounds = tuple(extent) if extent else self._feature_bounds()
        self._draw_features()
        self._set_view()

    def _place(self, *_):
        """Positions with fixed margins (in inches), for every size of the window"""
        if not self.panels:
            return
        width, height = self.figure.get_size_inches()
        if width < 1 or height < 1:
            return
        left, right = 0.62, width - 0.12
        bottom, top = 0.42, height - 0.42
        self.title.set_position((0.1 / width, 1 - 0.06 / height))
        self.subtitle.set_position((0.1 / width, 1 - 0.23 / height))
        colorbar = 0.5 if self.dots is not None else 0.0
        legend = 0.36
        # A tall model area needs less width: the metrics get the rest
        (west, east), (south, north) = self.map.get_xlim(), self.map.get_ylim()
        needed = (top - legend - bottom - colorbar) * abs((east - west) / (north - south))
        middle = left + 0.15 + min(max(needed, 2.6), 0.55 * width - left)

        def box(x0, y0, x1, y1):
            return [x0 / width, y0 / height, max(0.1, x1 - x0) / width, max(0.1, y1 - y0) / height]

        self.map.set_position(box(left, bottom + colorbar, middle - 0.15, top - legend))
        if self.dots is not None:
            space = 0.15 * (middle - left)
            self.scale.set_position(box(left + space, bottom - 0.02, middle - 0.15 - space, bottom + 0.07))
        n = len(self.panels)
        gap = 0.2
        each = (top - 0.12 - bottom - (n - 1) * gap) / n
        for k, ax in enumerate(self.panels):
            upper = top - 0.12 - k * (each + gap)
            ax.set_position(box(middle + 0.62, upper - each, right, upper))

    def _chosen_points(self):
        groups = self.setup['point_groups']
        if self.group is None or groups is None:
            return np.ones(len(self.setup['points']), dtype=bool)
        return np.asarray(groups) == self.group

    def _draw_features(self):
        """Mapped lines and polygons, the chosen ID in color"""
        for artist in self.features:
            artist.remove()
        chosen, others = [], []
        for group, polygon, xy in self.setup['shapes']:
            (chosen if self.group in (None, group) else others).append((polygon, xy))
        values_on_points = self.dots is not None
        self.features = [
            LineCollection([xy for _, xy in others], colors=OTHER, linewidths=0.6, zorder=3.5),
            PolyCollection([xy for polygon, xy in chosen if polygon], facecolors=FEATURE, edgecolors='none', alpha=0.18,
                           zorder=3.6),
            LineCollection([xy for _, xy in chosen], colors=MUTED if values_on_points else FEATURE,
                           linewidths=0.8 if values_on_points else 1.5, zorder=4)]
        for artist in self.features:
            self.map.add_collection(artist, autolim=False)

    def _best_time(self, group):
        """First time step with the best value, like in the results"""
        if not self.setup['best']:
            return None
        name, larger, _ = self.setup['best']
        best = best_time = None
        for t in self.order:
            value = self.steps[t]['values'].get(group, {}).get(name, np.nan)
            if np.isfinite(value) and (best is None or (value > best if larger else value < best)):
                best, best_time = value, t
        return best_time

    def _series(self, group, name):
        return np.array([self.steps[t]['values'].get(group, {}).get(name, np.nan) for t in self.order], dtype=float)

    def _draw_step(self, t):
        best = self._best_time(self.group)
        self._draw_map(t, best)
        self._draw_metrics(t, best)
        self._draw_text(t, best)
        self._drawn = len(self.order), self.group

    def _draw_playing(self, t):
        """The results until time step t, on the axes of the complete time series"""
        order, state = self.order, self.state
        if self.play_limits is None or self.play_limits[0] != (self.group, len(order)):
            self._drawn = None
            self._draw_metrics(t, None)
            self.play_limits = (self.group, len(order)), [ax.get_ylim() for ax in self.panels]
            self._drawn = None
        try:
            self.order, self.state = order[:order.index(t) + 1], "film"
            self._draw_step(t)
        finally:
            self.order, self.state = order, state
        for ax, limits in zip(self.panels, self.play_limits[1]):
            ax.set_ylim(limits)

    def _draw_map(self, t, best):
        step = self.steps[t]
        if step['ice'] is None:
            self.ice.set_visible(False)
            self.margin.set_segments([])
        else:
            mask, extent = read_ice_map(step['ice'])
            self.ice.set_visible(True)
            self.ice.set_data(mask)
            limits = self.map.get_xlim(), self.map.get_ylim()
            self.ice.set_extent(extent)
            self.map.set_xlim(limits[0])
            self.map.set_ylim(limits[1])
            self.margin.set_segments(margin_lines(mask, extent))
        show = self.show_best and best is not None and best != t and self.steps[best]['ice'] is not None
        self.best.set_segments(margin_lines(*read_ice_map(self.steps[best]['ice'])) if show else [])

        if self.dots is not None:
            chosen = self._chosen_points()
            values = step['point_values']
            if values is None:
                values = np.full(len(chosen), np.nan)
            known = np.isfinite(values)
            xy = self.setup['points']
            self.dots.set_offsets(xy[chosen & known])
            self.dots.set_array(np.asarray(values[chosen & known], dtype=float))
            self.empty_dots.set_offsets(xy[chosen & ~known])
            limit = self.limit or 1.0
            norm = Normalize(-limit if self.setup['diverging'] else 0, limit)
            if (self.dots.norm.vmin, self.dots.norm.vmax) != (norm.vmin, norm.vmax):
                self.dots.set_norm(norm)
                self.colorbar.locator = MaxNLocator(5)
                self.colorbar.update_normal(self.dots)
                self.scale.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.6g}"))

    def _draw_metrics(self, t, best):
        x = np.array(self.order, dtype=float)
        new = self._drawn != (len(self.order), self.group)
        position = self.order.index(t)
        for k, (_, series, band, limits) in enumerate(self.setup['panels']):
            shown = []
            dots = []
            for j, (line, (name, _)) in enumerate(zip(self.lines[k], series)):
                y = self._series(self.group, name)
                if new:
                    line.set_data(x, y)
                shown.append(y)
                if np.isfinite(y[position]):
                    dots.append((t, y[position], SERIES[j]))
            self.now_dots[k].set_offsets([d[:2] for d in dots] if dots else np.empty((0, 2)))
            self.now_dots[k].set_facecolors([d[2] for d in dots])
            self.now[k].set_xdata([t, t])
            show = best is not None and self.show_best
            self.best_lines[k].set_visible(show)
            if show:
                self.best_lines[k].set_xdata([best, best])
            if not new:
                continue

            if band:
                spread = self._series(self.group, band)
                known = np.isfinite(spread) & np.isfinite(shown[0])
                low, high = shown[0][known] - spread[known], shown[0][known] + spread[known]
                self.bands[k].set_verts([np.column_stack([np.r_[x[known], x[known][::-1]], np.r_[high, low[::-1]]])]
                                        if known.sum() > 1 else [])
                shown += [low, high]
            if k == 0:
                for artist in self.single_legend:
                    artist.set_visible(self.group is None)
                others = []
                if self.group is None and self.setup['groups']:
                    others = [self._series(g, series[0][0]) for g in range(len(self.setup['groups']))]
                    shown += others
                self.single.set_segments([np.column_stack([x, y]) for y in others])
            if limits:
                self.panels[k].set_ylim(limits[0] - 0.03 * (limits[1] - limits[0]),
                                        limits[1] + 0.03 * (limits[1] - limits[0]))
            else:
                values = np.concatenate(shown)
                values = values[np.isfinite(values)]
                if values.size:
                    low, high = values.min(), values.max()
                    pad = 0.08 * (high - low) or 0.05 * abs(high) or 1.0
                    self.panels[k].set_ylim(low - pad, high + pad)

    def _draw_text(self, t, best):
        """The state is "running", "finished" or "stopped", or "film" for a time step of an animation."""
        setup = self.setup
        done, total = len(self.order), len(setup['times'])
        group = "" if self.group is None else f", ID {group_name(setup['groups'][self.group])}"
        name = setup.get('time_labels', {}).get(t)
        self.title.set_text(f"{setup['tool']}{group}: time step {t}" + (f" ({name})" if name else ""))
        state = f"{done} of {total} time steps" + (f", {self.state}" if self.state not in ('', 'film') else "")
        if best is not None:
            name, _, text = setup['best']
            value = self.steps[t]['values'].get(self.group, {}).get(name, np.nan)
            now = text.format(value) if np.isfinite(value) else "no value"
            best_value = self.steps[best]['values'][self.group][name]
            state = (f"This step: {now}.   Best match {'so far' if self.state in ('running', 'film') else ''}".rstrip()
                     + f": time step {best}, {text.format(best_value)}.   {state}")
        self.subtitle.set_text(state)


def title_fonts():
    """Fonts for names of IDs in all languages (those that this computer has)"""
    known = {font.name for font in fontManager.ttflist}
    return ['DejaVu Sans'] + [name for name in ('Microsoft YaHei', 'PingFang SC', 'Hiragino Sans GB', 'Noto Sans CJK SC',
                                                'Noto Sans CJK JP', 'Arial Unicode MS', 'Segoe UI') if name in known]


def margin_lines(mask, extent):
    """Edges of the ice cells as line segments"""
    west, east, south, north = extent
    height, width = mask.shape
    padded = np.zeros((height + 2, width + 2), dtype=bool)
    padded[1:-1, 1:-1] = mask
    dx, dy = (east - west) / width, (north - south) / height
    segments = []
    for along_rows in (True, False):
        grid = padded if along_rows else padded.T
        row, column = np.nonzero(grid[1:-1, 1:] != grid[1:-1, :-1])
        if not len(row):
            continue
        # Join the edges of neighboring cells to longer lines
        order = np.lexsort((row, column))
        row, column = row[order], column[order]
        first = np.r_[True, (np.diff(row) != 1) | (np.diff(column) != 0)]
        start, end = row[first], row[np.r_[first[1:], True]] + 1
        column = column[first]
        if along_rows:                  # vertical edges
            x = west + column * dx
            ends = [np.column_stack([x, north - start * dy]), np.column_stack([x, north - end * dy])]
        else:                           # horizontal edges
            y = north - column * dy
            ends = [np.column_stack([west + start * dx, y]), np.column_stack([west + end * dx, y])]
        segments.append(np.stack(ends, axis=1))
    return np.concatenate(segments) if segments else []
