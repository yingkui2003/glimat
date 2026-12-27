"""
Animations of the results through time: GIF or MP4 files, and a player for
Jupyter notebooks. MP4 needs the program ffmpeg (pip install imageio-ffmpeg).

This file is part of GLIMAT (GPL-3.0-or-later). Author: Yingkui Li.
"""

import base64
import io
import json
import os
import shutil
import subprocess
import tempfile
import uuid

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from .glimat_utils import DRAWING
from .view import StepsView

INCHES = 9.6, 5.4                       # size of the figure; its fonts keep their size in it
END = 3.0                               # seconds that the last picture stays
MOST_PICTURES = 120                     # in the player of a notebook, if the user does not choose more


class Canceled(Exception):
    pass


# ---------------------------------------------------------------------- #
# Pictures
# ---------------------------------------------------------------------- #
class StepsFilm(StepsView):
    """
    Figures of the results of an analysis for each time step

    recording    Recording or another object with setup, steps, order and limit
    limits       ((x0, x1), (y0, y1)) for a part of the map
    """

    def __init__(self, recording, group=None, show_best=True, zoom=False, limits=None, size=INCHES, dpi=100,
                 end_state=""):
        self.setup, self.steps, self.limit = recording.setup, recording.steps, recording.limit
        self.group, self.show_best, self.zoomed = group, show_best, zoom
        self.times = self.order = list(recording.order)
        self.end_state = self.state = end_state
        self.figure = Figure(figsize=size, dpi=dpi, facecolor='white')
        self.canvas = FigureCanvasAgg(self.figure)
        with DRAWING:
            self._build()
            if self.setup['extent'] is None:
                for t in self.times:
                    if self.steps[t]['ice'] is not None:
                        self._widen(self.steps[t]['ice'][2])
                self._set_view()
            if limits is not None:
                self.map.set_xlim(limits[0])
                self.map.set_ylim(limits[1])
                self._place()
            self._draw_metrics(self.times[-1], None)            # the same axes from the start to the end
            self.panel_limits = [ax.get_ylim() for ax in self.panels]
        self.best_time = self._best_time(group)

    def draw(self, t, complete=False):
        """The figure as it was at time step t, or with the complete time series"""
        self.order = self.times if complete else self.times[:self.times.index(t) + 1]
        self.state = self.end_state if complete else "film"
        self._drawn = None
        with DRAWING:
            self._draw_step(t)
            for ax, limits in zip(self.panels, self.panel_limits):
                ax.set_ylim(limits)
            self.canvas.draw()
        return self.figure

    def picture(self, t, complete=False):
        self.draw(t, complete)
        return np.asarray(self.canvas.buffer_rgba())[..., :3].copy()


def chosen_steps(times, every=1):
    """Every n-th time step, always with the last one"""
    times = list(times)
    steps = times[::every]
    return steps if steps[-1] == times[-1] else steps + [times[-1]]


# ---------------------------------------------------------------------- #
# Files
# ---------------------------------------------------------------------- #
def find_ffmpeg():
    """Path of ffmpeg, or None"""
    path = shutil.which('ffmpeg')
    if path is None:
        try:
            import imageio_ffmpeg
            path = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:                   # not installed, or without the program
            path = None
    return path


class Palette:
    """
    One palette with 256 colors for all pictures, so that colors do not flicker.
    Pillow finds the nearest color only roughly (white becomes gray); this is exact.
    """

    def __init__(self, pictures):
        colors, counts = np.unique(np.concatenate([self._codes(p).ravel() for p in pictures]), return_counts=True)
        main = self._rgb(colors[np.argsort(-counts)[:64]])
        rest = Image.fromarray(self._rgb(colors)[None].astype(np.uint8)).quantize(190, method=Image.Quantize.MEDIANCUT)
        rest = np.array(rest.getpalette()[:3 * 190]).reshape(-1, 3)
        kept = []                           # the frequent colors, and others that are not almost the same
        for color in np.concatenate([main, rest]).astype(int):
            if not kept or np.abs(np.array(kept) - color).max(axis=1).min() > 4:
                kept.append(color)
        self.colors = np.array(kept)
        self.number = np.zeros(1 << 24, dtype=np.uint8)     # of the nearest color
        self.known = np.zeros(1 << 24, dtype=bool)

    @staticmethod
    def _codes(picture):
        r, g, b = np.moveaxis(picture.astype(np.int32), -1, 0)
        return (r << 16) | (g << 8) | b

    @staticmethod
    def _rgb(codes):
        return np.stack([codes >> 16, (codes >> 8) & 255, codes & 255], axis=-1)

    def image(self, picture):
        codes = self._codes(picture)
        new = np.unique(codes[~self.known[codes]])
        for part in np.array_split(new, len(new) // 20000 + 1):
            distance = ((self._rgb(part)[:, None] - self.colors[None]) ** 2).sum(axis=2)
            self.number[part] = distance.argmin(axis=1)
        self.known[new] = True
        image = Image.frombytes('P', (picture.shape[1], picture.shape[0]), self.number[codes].tobytes())
        image.putpalette(self.colors.astype(np.uint8).tobytes())
        return image


def write_gif(path, pictures, seconds, samples):
    palette = Palette(samples)
    frames = (palette.image(p) for p in pictures)
    first = next(frames)
    # The times in GIF files have steps of 10 ms
    first.save(path, format='GIF', save_all=True, append_images=frames, loop=0, optimize=False,
               duration=[max(20, 10 * round(100 * s)) for s in seconds])


def write_mp4(path, pictures, seconds, fps, ffmpeg):
    hidden = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
    encoders = subprocess.run([ffmpeg, '-hide_banner', '-encoders'], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, **hidden).stdout
    quality = ['-c:v', 'libx264', '-crf', '18'] if b' libx264 ' in encoders else ['-b:v', '8M']
    process = None
    with tempfile.TemporaryFile() as messages:
        try:
            for picture, length in zip(pictures, seconds):
                if process is None:
                    height, width = picture.shape[:2]
                    process = subprocess.Popen(
                        [ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                         '-s', f'{width}x{height}', '-r', str(fps), '-i', '-', '-an', *quality,
                         '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-f', 'mp4', path],
                        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=messages, **hidden)
                for _ in range(max(1, round(length * fps))):
                    process.stdin.write(picture.tobytes())
            process.stdin.close()
            code = process.wait()
        except OSError:                     # ffmpeg ended early
            code = process.wait() if process else 1
        except BaseException:
            if process is not None:
                process.kill()
                process.wait()
            raise
        if code:
            messages.seek(0)
            raise RuntimeError("ffmpeg could not write the video. " + messages.read().decode(errors='replace')[-500:])


def save_pictures(path, picture, names, fps=10, progress=None, last=None):
    """
    Write an animation as a GIF or MP4 file. An existing file is replaced only
    at the end.

    picture   function that returns the picture of a name (RGB array)
    names     what to show, such as the time steps
    last      function that returns another picture for the end
    progress  function(done, total) that returns False to cancel
    """
    path = os.fspath(path)
    kind = os.path.splitext(path)[1].lower()
    if kind not in ('.gif', '.mp4'):
        raise ValueError("The name of the animation must end with .gif or .mp4")
    ffmpeg = find_ffmpeg() if kind == '.mp4' else None
    if kind == '.mp4' and ffmpeg is None:
        raise RuntimeError("MP4 needs the program ffmpeg, which was not found. Please save a GIF file, or install "
                           "ffmpeg (pip install imageio-ffmpeg).")
    names = list(names)
    total = len(names) + (last is not None)
    seconds = [1 / fps] * (total - 1) + [END]

    def pictures():
        for k in range(total):
            if progress is not None and progress(k, total) is False:
                raise Canceled
            yield picture(names[k]) if k < len(names) else last()

    partial = path + '.part'
    try:
        if ffmpeg:
            write_mp4(partial, pictures(), seconds, fps, ffmpeg)
        else:
            write_gif(partial, pictures(), seconds, _samples(picture, names) + ([last()] if last else []))
        os.replace(partial, path)
    finally:
        if os.path.exists(partial):
            os.remove(partial)
    return path


def _samples(picture, names):
    """Pictures for the choice of the colors"""
    return [picture(names[k]) for k in sorted({k * (len(names) - 1) // 3 for k in range(4)})]


def save_film(film, path, fps=10, every=1, end_with_best=True, progress=None):
    """Write a StepsFilm. It ends with the best match and the complete time series."""
    last = film.best_time if end_with_best and film.best_time is not None else film.times[-1]
    return save_pictures(path, film.picture, chosen_steps(film.times, every), fps, progress,
                         lambda: film.picture(last, complete=True))


# ---------------------------------------------------------------------- #
# Player
# ---------------------------------------------------------------------- #
class Player:
    """
    Pictures with buttons to play them, for Jupyter notebooks. It needs no other
    package and also works in a notebook that was saved, or exported to HTML.
    """

    def __init__(self, picture, names, labels=None, fps=5, start=0):
        names = list(names)
        palette = Palette(_samples(picture, names))
        self.labels = [str(label) for label in (names if labels is None else labels)]
        self.fps, self.start, self.pictures = fps, start, []
        for name in names:
            file = io.BytesIO()
            image = palette.image(picture(name))
            image.save(file, format='PNG', optimize=False)
            self.pictures.append(base64.b64encode(file.getvalue()).decode('ascii'))
        self.width = image.width

    def __len__(self):
        return len(self.pictures)

    def __repr__(self):
        return (f"<Animation with {len(self)} pictures. It plays in a Jupyter notebook; save('animation.html') writes a "
                "page for the web browser>")

    def _repr_html_(self):
        name = 'player' + uuid.uuid4().hex
        speeds = ''.join(f'<option value="{s}"{" selected" if s == self.fps else ""}>{s} / s</option>'
                         for s in sorted({1, 2, 5, 10, 20, self.fps}))
        pictures = ','.join(f'"{p}"' for p in self.pictures)
        labels = json.dumps(self.labels).replace('<', '\\u003c')
        return f"""<div id="{name}" style="max-width:{self.width}px;font:13px sans-serif">
<img style="width:100%;display:block" alt="Animation" src="data:image/png;base64,{self.pictures[self.start]}">
<div style="display:flex;align-items:center;gap:8px;padding:4px 0">
<button type="button" style="min-width:64px">Play</button><select title="Pictures per second">{speeds}</select>
<input type="range" min="0" max="{len(self) - 1}" value="{self.start}" style="flex:1" aria-label="Picture">
<span style="min-width:90px"></span></div></div>
<script>(function(){{
const box=document.getElementById("{name}"),pictures=[{pictures}],labels={labels};
const img=box.querySelector("img"),button=box.querySelector("button"),speed=box.querySelector("select");
const slider=box.querySelector("input"),label=box.querySelector("span");let timer=null;
function show(k){{slider.value=k;img.src="data:image/png;base64,"+pictures[k];label.textContent=labels[k];}}
function stop(){{clearInterval(timer);timer=null;button.textContent="Play";}}
function next(){{const k=Number(slider.value)+1;if(k>=pictures.length||!box.isConnected)stop();else show(k);}}
function play(){{if(Number(slider.value)>=pictures.length-1)show(0);timer=setInterval(next,1000/Number(speed.value));
button.textContent="Pause";}}
button.onclick=function(){{timer?stop():play();}};
speed.onchange=function(){{if(timer){{clearInterval(timer);timer=setInterval(next,1000/Number(speed.value));}}}};
slider.oninput=function(){{stop();show(Number(slider.value));}};
label.textContent=labels[{self.start}];
}})();</script>"""

    def save(self, path):
        """Save the player as a web page (.html), which needs no other files."""
        with open(path, 'w', encoding='utf-8') as file:
            file.write(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Animation</title></head>'
                       f'<body>{self._repr_html_()}</body></html>')
        return os.fspath(path)


def every_for(count):
    """Which time steps the player of a notebook shows, so that the notebook stays small"""
    return max(1, -(-count // MOST_PICTURES))
