import geopandas as gpd
import matplotlib
import numpy as np
import pytest
import shapely
import xarray as xr

matplotlib.use("Agg")
import glimat  # noqa: E402


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    return glimat.make_example(tmp_path_factory.mktemp("example"))


@pytest.fixture(params=["south to north", "north to south", "x before y"])
def model(request, data):
    ds = xr.open_dataset(data["model"], decode_times=False)
    if request.param == "north to south":
        return ds.isel(y=slice(None, None, -1))
    return ds.transpose("time", "x", "y") if request.param == "x before y" else ds


def test_apca(model, data):
    result = glimat.run_apca(model, data["margins"], start=3, end=7)
    assert result.best_time == 5 and result.best_value < 500        # one cell
    assert result.figures and result.plot_time_step(5)


def test_apca_same_conversion(model, data):
    """The modeled margin has no offset from itself, and narrow or short features are used too"""
    margin = glimat.run_apca(model, data["margins"], start=5, end=5).analyzer.best_match_outline
    line = margin.boundary.iloc[0]
    x, y = line.interpolate(0.3, normalized=True).coords[0]
    lines = [line, shapely.LineString([(x, y), (x + 1, y)])]
    polygons = [line.buffer(1), shapely.box(x - 5, y - 5, x + 5, y + 5)]
    for features in (lines, polygons):
        result = glimat.run_apca(model, gpd.GeoDataFrame(geometry=features, crs=margin.crs), start=5, end=5)
        assert result.table["num_features"].tolist() == [2] and result.best_value == 0


def test_afda(model, data):
    result = glimat.run_afda(model, data["lineations"])
    assert result.best_time == 6 and result.best_value < 10


def test_lala(model, data):
    assert glimat.run_lala(model, data["lineations"]).best_value == pytest.approx(-965.33, abs=0.1)


def test_apoa(model, data):
    result = glimat.run_apoa(model, data["outlines"], start=3, end=7)
    assert result.best_time == 5 and result.best_value > 0.95
    assert result.plot_time_step(5)


def test_atat(model, data):
    result = glimat.run_atat(model, data["dates"], first_age=2000, last_age=1000)
    assert result.table["percent"].iloc[0] == 100 and result.table["percent"].iloc[2] > 90
    assert result.best_value == pytest.approx(79.91, abs=0.1) and result.figures
    with pytest.raises(ValueError, match="age of the first"):
        glimat.run_atat(model, data["dates"])


def test_atat_original_format(data):
    """Dates as in Ely et al. (2019): a grid with ages in seconds and lon/lat, and a model with CF projection parameters"""
    from pyproj import Transformer
    ds = xr.open_dataset(data["model"], decode_times=False).load()
    ds = ds.drop_vars([n for n in ds.variables if "crs_wkt" in ds[n].attrs or "spatial_ref" in ds[n].attrs])
    ds.attrs = {}
    ds["mapping"] = 0
    ds["mapping"].attrs = {"grid_mapping_name": "lambert_azimuthal_equal_area", "latitude_of_projection_origin": 90.0,
                           "longitude_of_central_meridian": 30.0, "false_easting": 0.0, "false_northing": 0.0}
    dates = gpd.read_file(data["dates"])
    expected = glimat.run_atat(ds, dates.set_crs(None, allow_override=True), first_age=2000, last_age=1000).table

    lonlat = Transformer.from_crs("+proj=laea +lat_0=90 +lon_0=30 +datum=WGS84", 4326, always_xy=True)
    second = -365.0 * 86400
    rows = np.searchsorted(ds.y.values, dates.geometry.y - 1)
    columns = np.searchsorted(ds.x.values, dates.geometry.x - 1)
    for shift in (0.0, 1000.0):                 # on the grid of the model, and on another one
        x, y = ds.x.values + shift, ds.y.values
        columns_here = columns - int(round(shift / (x[1] - x[0])))
        age, error = np.zeros((y.size, x.size)), np.zeros((y.size, x.size))
        age[rows, columns_here], error[rows, columns_here] = dates.age * second, dates.error * second
        lon, lat = lonlat.transform(*np.meshgrid(x, y))
        numbers = {"x": x, "y": y} if not shift else {"x": x * 2, "y": y * 2}
        grid = xr.Dataset({"deglacial_age": (("y", "x"), age, {"units": "seconds since 1-1-1"}),
                           "error": (("y", "x"), error, {"units": "second"}),
                           "lon": (("y", "x"), lon), "lat": (("y", "x"), lat)}, coords=numbers)
        table = glimat.run_atat(ds, grid, first_age=2000, last_age=1000).table
        assert np.allclose(table["percent"], expected["percent"]) and np.allclose(table["rmse_years"], expected["rmse_years"])


def test_grid_position(model, data):
    """The ice cells, and only these, are inside the modeled ice margin"""
    result = glimat.run_apca(model, data["margins"], start=5, end=5)
    ds = xr.open_dataset(data["model"], decode_times=False)
    x, y = np.meshgrid(ds.x, ds.y)
    inside = shapely.contains_xy(result.analyzer.best_match_outline.geometry.iloc[0], x, y)
    ice = ds.thk.isel(time=5).values >= 1
    assert (inside == ice).all()

    result = glimat.run_apoa(model, data["outlines"], start=5, end=5)
    polygons = shapely.union_all(result.analyzer.get_model_polygons(5))
    assert (shapely.contains_xy(polygons, x, y) == ice).all()
    west, south, east, north = result.analyzer.netcdf_bounds
    assert west < float(ds.x.min()) and north > float(ds.y.max())


def test_cell_size(data):
    """Smaller cells find the same model cells"""
    ds = xr.open_dataset(data["model"], decode_times=False)
    points = gpd.read_file(data["lineations"])[:1]
    size = abs(float(ds.x[1] - ds.x[0]))
    for run in (glimat.run_afda, glimat.run_lala):
        native, fine = (run(ds, points, cell_size=s).best_value for s in (size, size / 4))
        assert fine == pytest.approx(native, rel=1e-5)


def test_stpc(model, data):
    result = glimat.run_stpc(model, data["points"], "elevation", start=3, end=7)
    assert result.best_time == 5 and result.best_value < 10
    assert result.plot_time_step(5)


def test_output_folder(data, tmp_path):
    result = glimat.run_apoa(data["model"], data["outlines"], tmp_path / "run", start=5, end=5, id_field="lobe")
    assert set(result.table["id"]) == {"west", "east"}
    assert result.files and all((tmp_path / "run") in path.parents for path in result.files)


def test_errors(data):
    with pytest.raises(ValueError, match="no variable"):
        glimat.run_apoa(data["model"], data["outlines"], ice_var="nothere")
    with pytest.raises(ValueError, match="no polygons"):
        glimat.run_apoa(data["model"], data["points"])
    with pytest.raises(ValueError, match="coordinate system"):
        ds = xr.open_dataset(data["model"], decode_times=False)
        ds.attrs = {}
        glimat.run_apoa(ds, gpd.read_file(data["outlines"]).to_crs(4326))
    with pytest.raises(glimat.GlimatStopped):
        glimat.run_afda(data["model"], data["lineations"], should_stop=lambda: True)


def test_map(data):
    assert glimat.plot_map(data["model"], 5, field=data["margins"], u_var="uvelbase", v_var="vvelbase").has_data()


def test_time_step_reader(data, tmp_path):
    """Time steps are read correctly, also from files with several steps in one chunk"""
    from glimat.glimat_utils import TimeStepReader

    ds = xr.open_dataset(data["model"], decode_times=False)
    n, ny, nx = ds.thk.transpose("time", "y", "x").shape
    path = tmp_path / "chunks.nc"
    chunked = ds[["thk"]].transpose("time", "y", "x").drop_encoding()
    chunked.to_netcdf(path, encoding={"thk": {"zlib": True, "chunksizes": (4, ny, nx)}})
    with xr.open_dataset(path, decode_times=False) as chunks:
        assert TimeStepReader(chunks, max_mb=0.11).block_size("thk") == 4
        for source in (ds, chunks):
            for max_mb in (0.001, 32):
                steps = TimeStepReader(source, window_size=3, max_mb=max_mb)
                for t in [*range(n), 0, n - 1, 2]:
                    np.testing.assert_array_equal(steps.get("thk", t), source.thk.isel(time=t).values)


def test_apoa_window(data):
    """Joining the cells or the polygons of a time window gives the same area"""
    analyzer = glimat.run_apoa(data["model"], data["outlines"], start=3, end=7,
                               use_time_window=True, window_size=3).analyzer
    assert analyzer.use_accumulative_ice
    cells = shapely.union_all(analyzer.get_model_polygons_window(5))
    polygons = shapely.union_all([p for t in (4, 5, 6) for p in analyzer.get_model_polygons(t)])
    assert cells.symmetric_difference(polygons).area == pytest.approx(0, abs=1)


def test_stpc_groups(data):
    """Each group of points gets the same result as these points alone"""
    points = gpd.read_file(data["points"])
    field = next(c for c in points.columns if c != "geometry" and points[c].dtype.kind == "f")
    points["group"] = np.arange(len(points)) % 2
    table = glimat.run_stpc(data["model"], points, field, id_field="group", start=4, end=6).table
    assert len(table) == 6
    for group in (0, 1):
        alone = glimat.run_stpc(data["model"], points[points.group == group], field, start=4, end=6).table
        np.testing.assert_allclose(table[table["id"] == group]["rmse_m"], alone["rmse_m"])


def test_messages_of_threads(data):
    """Messages and progress come from the thread that started the run (QGIS needs this)"""
    import threading

    threads, messages = set(), []

    def log(message):
        threads.add(threading.get_ident())
        messages.append(message)

    result = glimat.run_stpc(data["model"], data["points"], "elevation", log=log,
                             progress=lambda percent, message="": threads.add(threading.get_ident()))
    assert threads == {threading.get_ident()}
    assert result.best_time == result.table["rmse_m"].idxmin()      # the first of equal time steps
    assert sum("Valid points" in message for message in messages) == 11


def test_lala_time_steps(data):
    """All time steps together give the same likelihood as one after another"""
    analyzer = glimat.run_lala(data["model"], data["lineations"]).analyzer
    direction = np.linspace(-3, 3, 7, dtype="float32").reshape(7, 1, 1)
    together = analyzer.nu_t(np.ones(7, dtype=bool), 0, 0, 0.5, direction, [0.3], 0, 4)
    single = [analyzer.nu_t(t, 0, 0, 0.5, direction, [0.3], 0, 4) for t in range(7)]
    np.testing.assert_allclose(together, single)


def collect(run, *inputs, **options):
    """Result of a tool, and what it sends to the dashboard"""
    events = []
    result = run(*inputs, on_step=events.append, **options)
    setup, *steps = events
    assert setup["event"] == "setup" and {step["event"] for step in steps} == {"step"}
    assert sorted(step["time"] for step in steps) == setup["times"]
    return result, setup, sorted(steps, key=lambda step: step["time"])


@pytest.mark.parametrize("tool", ["apca", "afda", "apoa", "stpc"])
def test_dashboard_values(model, data, tool):
    """The dashboard gets the metrics of the results and the right ice cells"""
    from glimat.live import read_ice_map

    inputs = {"apca": ["margins"], "afda": ["lineations"], "apoa": ["outlines"], "stpc": ["points"]}[tool]
    options = {"value_field": "elevation"} if tool == "stpc" else {}
    result, setup, steps = collect(getattr(glimat, "run_" + tool), model, data[inputs[0]], start=2, end=8, **options)
    columns = {"mean_offset_m": "mean_offset_mean", "mean_offset_spread": "mean_offset_std",
               "std_offset_m": "std_offset_mean", "std_offset_spread": "std_offset_std"} if tool == "apca" else {}
    table = result.table.sort_values("time_idx")
    for name in steps[0]["values"][None]:
        factor = 1000 if name.endswith("_cells") else 1
        np.testing.assert_allclose([step["values"][None][name] * factor for step in steps],
                                   table[columns.get(name, name)], err_msg=name)
    ds = xr.open_dataset(data["model"], decode_times=False).sortby("y", ascending=False).transpose("time", "y", "x")
    for step in steps:
        ice, extent = read_ice_map(step["ice"])
        np.testing.assert_array_equal(ice, ds.thk.values[step["time"]] >= 1)
        assert extent[0] < ds.x.min() < ds.x.max() < extent[1] and extent[2] < ds.y.min() < ds.y.max() < extent[3]
    if setup["best"]:
        name, larger, _ = setup["best"]
        values = [step["values"][None][name] for step in steps]
        assert steps[int(np.argmax(values) if larger else np.argmin(values))]["time"] == result.best_time


def test_dashboard_groups(data):
    """The groups have their own metrics; features without an ID are no group"""
    points = gpd.read_file(data["points"])
    points["group"] = [None, *(["b", "a"] * len(points))[:len(points) - 1]]
    result, setup, steps = collect(glimat.run_stpc, data["model"], points, "elevation", id_field="group")
    assert setup["groups"] == ["b", "a"]
    for number, group in enumerate(["b", "a"]):
        table = result.table[result.table["id"] == group].sort_values("time_idx")
        np.testing.assert_allclose([step["values"][number]["rmse_m"] for step in steps], table["rmse_m"])

    outlines = gpd.read_file(data["outlines"])
    outlines["group"] = range(len(outlines))
    result, setup, steps = collect(glimat.run_apoa, data["model"], outlines, id_field="group")
    for group in range(len(outlines)):
        table = result.table[result.table["id"] == group].sort_values("time_idx")
        np.testing.assert_allclose([step["values"][group]["f1_score"] for step in steps], table["f1_score"])

    margins = gpd.read_file(data["margins"])
    margins["group"] = np.arange(len(margins), dtype=float)
    result, setup, steps = collect(glimat.run_apca, data["model"], margins, id_field="group", start=5, end=5)
    assert setup["groups"] == [str(n) for n in range(len(margins))]
    one = result.analyzer.best_match_apca_results
    assert [steps[0]["values"][n]["mean_offset_m"] for n in range(len(margins))] == one["mean_offset_m"].tolist()


def test_dashboard_lala(data):
    result, setup, steps = collect(glimat.run_lala, data["model"], data["lineations"])
    assert len(steps) == 11 and len(setup["points"]) == len(steps[0]["point_values"]) == len(result.table)


def test_dashboard_error(data):
    """A problem of the dashboard does not stop the analysis"""
    def broken(step):
        raise ValueError("no window")

    messages = []
    result = glimat.run_apoa(data["model"], data["outlines"], on_step=broken, log=messages.append)
    assert result.best_time == 5 and sum("dashboard" in message for message in messages) == 1


def test_large_ice_map():
    """Large grids are thinned out, at the same place"""
    from glimat.live import ice_map, polygon_map, read_ice_map

    mask = np.zeros((900, 2500), dtype=bool)
    mask[300:600, 1000:2000] = True
    extent = (0, 250000, 0, 90000)
    for ice in (ice_map(mask, extent), polygon_map([shapely.box(100000, 30000, 200000, 60000)], extent, mask.shape)):
        small, (west, east, south, north) = read_ice_map(ice)
        assert max(small.shape) <= 1000
        dx, dy = (east - west) / small.shape[1], (north - south) / small.shape[0]
        rows, columns = np.nonzero(small)
        assert west + columns.min() * dx == pytest.approx(100000, abs=300)
        assert west + (columns.max() + 1) * dx == pytest.approx(200000, abs=300)
        assert north - rows.min() * dy == pytest.approx(60000, abs=300)
        assert north - (rows.max() + 1) * dy == pytest.approx(30000, abs=300)


def test_drawing_lock(data, tmp_path):
    """The window can only draw while the analysis does not draw, and it gets its turn"""
    import threading
    import time
    from matplotlib.figure import Figure
    from glimat.glimat_utils import DRAWING

    drawing, wrong, turns = [], [], []
    savefig = Figure.savefig

    def watched(self, *args, **kwargs):
        drawing.append(1)
        savefig(self, *args, **kwargs)
        drawing.pop()

    analysis = threading.Thread(target=lambda: glimat.run_apca(data["model"], data["margins"], tmp_path,
                                                               save_plots=True))
    Figure.savefig = watched
    try:
        analysis.start()
        while analysis.is_alive():
            if DRAWING.try_acquire():
                if drawing:
                    wrong.append(1)
                turns.append(1)
                DRAWING.release()
            time.sleep(0.02)
    finally:
        Figure.savefig = savefig
        analysis.join()
    assert not wrong and len(turns) > 5


@pytest.fixture(scope="session")
def results(data):
    model = data["model"]
    return [glimat.run_apca(model, data["margins"]), glimat.run_afda(model, data["lineations"]),
            glimat.run_apoa(model, data["outlines"], id_field="lobe"),
            glimat.run_stpc(model, data["points"], "elevation"), glimat.run_lala(model, data["lineations"]),
            glimat.run_atat(model, data["dates"], first_age=2000, last_age=1000)]


def test_dashboard_figures(results):
    """The dashboard of each tool has the best match of the result"""
    for result in results:
        film = result._film(None, True, False)
        assert film.best_time == result.best_time or result.tool == "APOA" and film.best_time is not None
        assert result.plot().axes and result.plot(3).axes


def test_player_and_animations(results, tmp_path):
    from PIL import Image
    apoa = results[2]
    player = apoa.animate(group="west", zoom=True)
    assert len(player) == 11 and player._repr_html_().count("iVBOR") >= 11
    assert "Play" in open(player.save(tmp_path / "a.html"), encoding="utf-8").read()
    with Image.open(apoa.save_animation(tmp_path / "a.gif", every=5, dpi=50)) as image:
        assert image.n_frames >= 4 and image.size == (480, 270)
    with pytest.raises(ValueError, match="no group"):
        apoa.plot(group="north")
    with pytest.raises(ValueError, match="gif or .mp4"):
        apoa.save_animation(tmp_path / "a.avi")


def test_model_plots(results, data, tmp_path):
    figure = glimat.plot_maps(data["model"], [0, 5, -1], field=data["outlines"])
    assert [ax.get_title() for ax in figure.axes[:3]] == ["Time step 0", "Time step 5", "Time step 10"]
    assert max(glimat.plot_ice_history(data["model"], x="time").axes[0].lines[0].get_xdata()) == 1000
    assert "time step 5" in glimat.plot_scores(*results[:4]).axes[0].get_title("left")
    with pytest.raises(ValueError):
        glimat.plot_scores(results[4])
    assert (tmp_path / "m.gif").samefile(glimat.animate_map(data["model"], path=tmp_path / "m.gif", every=5, dpi=40))
