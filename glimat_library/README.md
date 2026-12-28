# glimat: the GLIMAT tools for Python and Jupyter notebooks

The tools and plots of the QGIS plugin GLIMAT as a Python package. It does not need QGIS and gives the same results as the plugin.

| Function | Tool | Compares the model with |
|---|---|---|
| `run_apca` | Automated Proximity and Conformity Analysis | mapped ice margins (distance) |
| `run_afda` | Automated Flow Direction Analysis | lineations (flow direction) |
| `run_lala` | Likelihood of Accordant Lineations Analysis | lineations (likelihood) |
| `run_apoa` | Automated Polygon Overlap Analysis | mapped ice extent (F1-score, IoU, precision, recall) |
| `run_stpc` | Surface/Thickness Point Comparison | elevation or thickness at points |
| `run_atat` | Automated Timing Accordance Tool ([Ely et al., 2019](https://doi.org/10.5194/gmd-12-933-2019)) | ages of dated sites |
| `rasters_to_netcdf` | Raster converter | |
| `plot_map` | Map of the model with field data | |
| `plot_maps` | Maps of several time steps | |
| `plot_ice_history` | Ice area and volume over time | |
| `plot_scores` | Main metric of several tools over time | |
| `animate_map` | Map through time, as a player, GIF or MP4 | |

## Installation

```bash
pip install "glimat @ git+https://github.com/openglaciertools/glimat#subdirectory=glimat_library"
```

or, from a copy of this folder:

```bash
pip install .
```

## Use

```python
import glimat

data = glimat.make_example("example_data")      # synthetic data, or use your own files

result = glimat.run_apca(data["model"], data["margins"])
print(result)               # best time step and mean offset
result.table                # pandas.DataFrame with all time steps
result.show()               # summary figures in a notebook
result.plot_time_step(5)    # figure of one time step

glimat.plot_map(data["model"], 5, field=data["margins"], u_var="uvelbase", v_var="vvelbase", min_value=1)
```

## Plots and animations

Every result can show its time steps like the dashboard in QGIS: the modeled ice with the mapped features, and the metrics over time.

```python
result.plot()                          # figure of the dashboard, for the best match
result.animate()                       # all time steps, with Play and a slider in a notebook
result.save_animation("apca.gif")      # or .mp4 (pip install imageio-ffmpeg)
result.plot(3, group="west", zoom=True) # one time step and one group (id_field), only the mapped area

glimat.plot_maps(data["model"], 6, field=data["outlines"])                  # six time steps with the same colors
glimat.plot_ice_history(data["model"])                                      # ice area and volume
glimat.plot_scores(apca, afda, apoa, stpc)                                  # do the field data agree on the time?
glimat.animate_map(data["model"], field=data["margins"])                    # player in a notebook
glimat.animate_map(data["model"], field=data["margins"], path="ice.gif")    # file
```

`result.animate().save("apca.html")` writes the player as a page for any web browser.

`examples/glimat_example.ipynb` shows all tools. `help(glimat.run_apca)` lists the arguments.

- **Model:** a NetCDF file, or an `xarray.Dataset`, with a grid in metres (x, y) and a time dimension. Time steps are numbered from 0.
- **Field data:** Shapefile, GeoPackage, GeoJSON, KML, GML, GPX, FlatGeobuf or SQLite, or a `geopandas.GeoDataFrame`. `"file.gpkg|layername=outlines"` selects a layer. Data in another coordinate system are reprojected to that of the model. If the NetCDF file does not tell its coordinate system, use `model_crs="EPSG:..."`.
- **Files:** with `output_folder="..."` the tables, plots and maps are kept. Otherwise they are in a temporary folder that is deleted with the result.
- **Figures** are matplotlib figures: `result.figures["name"].savefig("figure.pdf")`.
- Figures appear twice in a notebook? End the cell with `;` or call `plt.close("all")`.

## Citation

Li, Y., Fu, P., 2027. Glacier Lineation and Ice Margin Analysis Toolkit (GLIMAT): A QGIS plugin for glacier and ice sheet model validation using geomorphological data. Computers & Geosciences 219, 106331. https://doi.org/10.1016/j.cageo.2026.106331

### Original publications of the tools

Four of the tools in GLIMAT are based on methods published earlier. Please also cite the original publications of the tools that you use:

- **APCA:**
  - Napieralski, J., Li, Y., Harbor, J., 2006. Comparing predicted and observed spatial boundaries of geologic phenomena: Automated Proximity and Conformity Analysis applied to ice sheet reconstructions. Computers & Geosciences 32, 124-134. https://doi.org/10.1016/j.cageo.2005.05.011
  - Li, Y., Napieralski, J., Harbor, J., 2008. A revised automated proximity and conformity analysis method to compare predicted and observed spatial boundaries of geologic phenomena. Computers & Geosciences 34, 1806-1814. https://doi.org/10.1016/j.cageo.2008.01.003
- **AFDA:** Li, Y., Napieralski, J., Harbor, J., Hubbard, A., 2007. Identifying patterns of correspondence between modeled flow directions and field evidence: An automated flow direction analysis. Computers & Geosciences 33, 141-150. https://doi.org/10.1016/j.cageo.2006.06.016
- **LALA:** Archer, R.E., Ely, J.C., Heaton, T.J., Butcher, F.E.G., Hughes, A.L.C., Clark, C.D., 2023. Assessing ice sheet models against the landform record: The Likelihood of Accordant Lineations Analysis (LALA) tool. Earth Surface Processes and Landforms 48, 2754-2771. https://doi.org/10.1002/esp.5658
- **ATAT:** Ely, J.C., Clark, C.D., Small, D., Hindmarsh, R.C.A., 2019. ATAT 1.1, the Automated Timing Accordance Tool for comparing ice-sheet model output with geochronological data. Geoscientific Model Development 12, 933-953. https://doi.org/10.5194/gmd-12-933-2019

License: GPL-3.0-or-later
