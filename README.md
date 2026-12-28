# GLIMAT: a QGIS plugin for glacier lineation and ice margin analysis
> GLIMAT moved from yingkui2003 to openglaciertools in December 2026. This is the official version of the plugin described in [Li and Fu (2027)](https://doi.org/10.1016/j.cageo.2026.106331).

GLIMAT (Glacier Lineation and Ice Margin Analysis Toolkit) is a comprehensive QGIS plugin that integrates six complementary validation tools into a single, user-friendly interface: (1) APCA (Automated Proximity and Conformity Analysis; [Napieralski et al., 2006](https://doi.org/10.1016/j.cageo.2005.05.011); [Li et al., 2008](https://doi.org/10.1016/j.cageo.2008.01.003)) for ice margin offset comparison; (2) AFDA (Automated Flow Direction Analysis; [Li et al., 2007](https://doi.org/10.1016/j.cageo.2006.06.016)) for comparing modeled and observed flow directions; (3) LALA (Likelihood of Accordant Lineations Analysis; [Archer et al., 2023](https://doi.org/10.1002/esp.5658)) to quantify the likelihood of a glacier or ice sheet simulation aligning with the location and direction of observed glacial lineations; (4) APOA (Automated Polygon Overlap Analysis) for calculating F1‑score, IoU (Intersection over Union), precision, and recall between modeled ice extent and field‑mapped ice extent polygons; (5) STPC (Surface/Thickness Point Comparison) for validating modeled ice surface elevation or thickness against field measurements at specific point locations; and (6) ATAT (Automated Timing Accordance Tool; [Ely et al., 2019](https://doi.org/10.5194/gmd-12-933-2019)) for comparing the modeled retreat or advance of the ice with geochronological ages. GLIMAT natively handles NetCDF files (one of the most common glacial model output formats), supports moving time windows for temporal smoothing, offers parallel processing for computational efficiency, and generates publication-ready visualizations. 

A test dataset for this plugin can be downloaded from https://zenodo.org/records/22836601.

A published paper related to this QGIS plugin can be downloaded from https://doi.org/10.1016/j.cageo.2026.106331.

**Contents:** [Video tutorials](#video-tutorials) | [What is new](#what-is-new-in-version-110) | [Install the QGIS plugin](#installation-instructions) | [Use the QGIS plugin](#use-the-plugin-in-qgis) | [Use the Python library without QGIS](#use-the-python-library-without-qgis) | [Cite this work](#cite-this-work) | [Original publications](#original-publications-of-the-tools)

# Video tutorials
Click a picture to watch the video on the [video page](https://openglaciertools.github.io/glimat/). The videos have a computer voice and captions. You can also download them there; the MP4 and subtitle files are in the folder [`videos`](videos).

| | | |
|---|---|---|
| [![Video: Ice margins and extent](videos/previews/GLIMAT_QGIS_1_Ice_margins_and_extent.jpg)](https://openglaciertools.github.io/glimat/#margins) | [![Video: Flow, thickness and dates](videos/previews/GLIMAT_QGIS_2_Flow_thickness_and_dates.jpg)](https://openglaciertools.github.io/glimat/#flow) | [![Video: Jupyter Notebook](videos/previews/GLIMAT_Jupyter_Notebook.jpg)](https://openglaciertools.github.io/glimat/#notebook) |
| **QGIS 1: [Ice margins and extent](https://openglaciertools.github.io/glimat/#margins)** (1:59)<br>Install the plugin, APCA, APOA and the dashboard | **QGIS 2: [Flow, thickness and dates](https://openglaciertools.github.io/glimat/#flow)** (1:53)<br>AFDA, LALA, STPC and ATAT | **Python: [Jupyter Notebook](https://openglaciertools.github.io/glimat/#notebook)** (2:06)<br>Tools, plots and animations of the library, in the [example notebook](glimat_library/examples/glimat_example.ipynb) |

# What is new in version 1.1.0
Version 1.1.0 has all changes since version 1.0.0, the version of the [published paper](https://doi.org/10.1016/j.cageo.2026.106331).

**New**
- New tool [ATAT](#timing-of-dated-sites-atat) (Automated Timing Accordance Tool, after Ely et al., 2019): compares when the modeled ice left or reached dated sites with the ages of the sites.
- New [Dashboard](#dashboard) tab: see how the model matches the mapped features while an analysis runs, with the ice extent of each time step and the metrics over time. *Play* shows the simulation again, and *Save animation* saves it as a GIF or MP4 file for presentations.
- All tools are in the Processing Toolbox (group GLIMAT), for models and batch processing. After you choose a NetCDF file, they list its variables and fill in the time steps and the cell size.
- The Python package [glimat](glimat_library) has the same tools and plots for scripts and Jupyter notebooks, without QGIS ([instructions](#use-the-python-library-without-qgis)). It also has the figures of the dashboard, plays them in a notebook and saves them as animations.
- Field data can be Shapefile, GeoPackage, GeoJSON, KML, GML, GPX, FlatGeobuf or SQLite files. Field data in another coordinate system are reprojected to that of the model.
- The raster to NetCDF converter also reads IMG, VRT, BIL, FLT, SAGA, IDRISI, DEM, GRD, JPEG 2000 and Esri grids.
- New Folder button to create the output folder in the tool, a new icon of GLIMAT, and an icon for each tool.

**Faster**
- APCA, STPC, and all tools with a moving time window are much faster for large simulations, and APOA is faster with several field polygons. LALA needs much less memory for models with 3D velocities.
- Tip: a map for every time step takes most of the time of an analysis. Turn off these maps for long simulations if you do not need them.

**Fixed: some results differ from those of version 1.0.0**
- AFDA and APOA used model grids upside down if the y coordinates run from north to south, as in the NetCDF files of the raster converter. **Please repeat AFDA and APOA analyses of such files.** Grids with y from south to north were not affected.
- APCA, AFDA and APOA placed the model grid half a cell off, as they used the cell centers as the edges of the grid. Offsets, angles and scores differ slightly.
- APCA converts the modeled and the mapped ice margins to raster cells in the same way: all cells that they touch. Before, a mapped feature counted only the cells with their center inside the feature, and small or narrow features, such as many moraines, were left out. The mean offsets differ.
- AFDA and LALA compared wrong cells if the cell size was not that of the model.
- The moving time window of APCA and the thickness variable of STPC had no effect.
- STPC chose any of several time steps with the same RMSE. Now it is the first one.
- LALA overwrote the raster of the field directions with that of the confidence.
- APOA stopped if a mapped edge was exactly on a modeled one, such as at the edge of the model grid.

# Installation Instructions
These instructions are for the QGIS plugin. To use GLIMAT in Python or Jupyter Notebook only, see [Use the Python library without QGIS](#use-the-python-library-without-qgis).

## In Windows:

### 1. Install QGIS (3.40 or newer)
Download and install QGIS from the official website: https://qgis.org/download/

GLIMAT was checked with QGIS 3.40, 4.0 and 4.2. The library versions below need Python 3.11 or newer, so they cannot be installed in older QGIS versions that have Python 3.9.

### 2. Open OSGeo4W Shell
#### Option A (Run as Administrator):
- Right-click on OSGeo4W Shell (from the QGIS installation folder)
- Select "Run as administrator"

If you cannot see the "Run as administrator" option directly in the Start Menu:
- Right-click on "OSGeo4W Shell" and select "Open file location".
- In the folder that opens, right-click the "OSGeo4W Shell" shortcut again and select "Run as administrator"

#### Option B:
If your account has administrator privileges, simply open OSGeo4W Shell from the Start Menu

**Note: Running as administrator is required to install Python packages.**

### 3. Install Python Libraries
Use one of these options in the OSGeo4W Shell.

#### Option A (Recommended): Install only the missing libraries
QGIS 3.40 and newer already include numpy, scipy, pandas, geopandas, shapely, matplotlib and pyproj. Only four libraries need to be added. This keeps the libraries of QGIS as they are:

```bash
python -m pip install "rasterio==1.4.3" "xarray==2025.10.1" "netCDF4==1.7.3" "cftime==1.6.5"
```

#### Option B: Use requirements.txt
This installs the tested version of every library, and may replace the versions that come with QGIS. Use it if GLIMAT does not work after Option A. Download [requirements.txt](requirements.txt) from this GitHub site, navigate (cd) to its folder, and run:

```bash
python -m pip install -r requirements.txt
```

Or specify the full path directly (example):

```bash
python -m pip install -r "D:\Tools\GLIMAT\requirements.txt"
```

Note: replace D:\Tools\GLIMAT with your own folder name.

**Note: Please download requirements.txt again if you have a copy from before version 1.1.0. The old file installed the QGIS 3 versions of the libraries in QGIS 4.**

**Note: If you have other QGIS plugins installed, pip may report conflicts between library versions. GLIMAT will run correctly as long as its own dependencies are satisfied.**

### 4. Library Versions
The plugin has been tested with the following library versions (saved in requirements.txt):

For QGIS 3 (Python version lower than 3.12.13):
```text
numpy==1.26.4
rasterio==1.4.3
scipy==1.13.0
pandas==2.2.2
geopandas==1.0.0
shapely==2.0.6
xarray==2025.10.1
matplotlib==3.8.4
pyproj==3.7.0
netCDF4==1.7.3
cftime==1.6.5
```
For QGIS 4 (Python version 3.12.13 or higher):
```text
numpy==2.4.6
rasterio==1.4.3
scipy==1.17.1
pandas==3.0.3
geopandas==1.1.3
shapely==2.1.2
xarray==2025.10.1
matplotlib==3.10.9
pyproj==3.7.2
netCDF4==1.7.3
cftime==1.6.5
```

### 5. Troubleshooting Common Issues

#### Rasterio version issues
In QGIS on Windows, this plugin requires rasterio 1.4.3 or lower for reading TIF and ASC files. If you encounter errors related to rasterio, install this version:

```bash
python -m pip install "rasterio==1.4.3"
```

#### NumPy version conflicts or compatibility issues
QGIS 3 needs a numpy version lower than 2.0. If you see errors related to numpy in QGIS 3, install numpy 1.26.4:

```bash
python -m pip install "numpy==1.26.4"
```

QGIS 4 comes with numpy 2. **Do not install a numpy version lower than 2.0 in QGIS 4.** If another plugin changed it, install the tested version:

```bash
python -m pip install "numpy==2.4.6"
```

#### Check installed versions
To check which library versions you have installed (and compare them with the versions listed above for QGIS 3 and QGIS 4):

```bash
python -m pip list
```

#### Force reinstall
If a library is damaged, reinstall it with the version listed above for your QGIS version (example):
```bash
python -m pip install --force-reinstall --no-deps "rasterio==1.4.3"
```

#### Existing Libraries 
If you already installed some of these libraries for other QGIS plugins, the plugin may encounter errors due to **version conflicts**. Reinstall the libraries with the specified versions if needed.

#### QGIS Crashes 
If QGIS keeps crashing when running this plugin, you may need to uninstall QGIS from your computer and reinstall it.

## In MacOS

### 1. Open Terminal on Mac. The bash window will show up.

Install Conda: If you haven't already, download and install Miniconda or Anaconda for macOS: https://www.anaconda.com/docs/getting-started/miniconda/install/mac-cli-install.

### 2. Create a new environment with QGIS and the Python libraries
Open your terminal and create an environment specifically for QGIS. This command installs QGIS and all libraries together from the community-maintained conda-forge channel, so that their versions fit together:

```bash
conda create --name qgis_env --override-channels -c conda-forge python=3.12 qgis numpy scipy pandas geopandas shapely rasterio xarray matplotlib pyproj netCDF4 cftime
```

**Note**: You can replace qgis_env with any name you prefer. The installation can take several minutes.

### 3. Activate the environment
```bash
conda activate qgis_env
```

### 4. Run QGIS
```bash
qgis
```

**Note: If errors arise due to version conflicts (most commonly with numpy or rasterio), please create a new environment with the command above. Do not mix libraries installed with pip and conda.**

## Install the GLIMAT plugin in QGIS
- Open QGIS
- Click the "Plugins" menu and click "Manage and Install Plugins..."
- In the Plugins dialog, click Install from ZIP on the left panel. 
- Browse to the [GLIMAT_plugin.zip](GLIMAT_plugin.zip) file (download it from this GitHub site; do not unzip it) and install the plugin. 

The GLIMAT plugin will be added to the "Plugins" menu, the Toolbar and the Processing Toolbox.

The screenshot below shows how to install the plugin from the ZIP file: 1) click "Install from ZIP" on the left panel; 2) select the ZIP file; and 3) install the plugin and wait for the installation to complete.
<img width="1077" height="726" alt="image" src="https://github.com/user-attachments/assets/75472e6f-3b3e-4dd6-985a-19cece01a57f" />


If the installation is successful, run the GLIMAT plugin and you will see the interface below: 
<img width="975" height="951" alt="image" src="https://github.com/user-attachments/assets/2c0e4d46-3a41-46fd-9209-422197f6ac38" />

## Troubleshooting: QGIS Freezes or Displays "Not Responding" during ZIP Installation

If QGIS freezes when clicking "Install from ZIP", it can be due to a permission issue in Windows. Versions before 1.1.0 could also freeze if a Python library was missing; since version 1.1.0, GLIMAT shows a message with the name of the missing library when you open it.

#### Solution A (Recommended):
- Close QGIS forcefully via Task Manager (Ctrl + Shift + Esc).
- Open OSGeo4W Shell (as Administrator if possible).
- Make sure all required libraries are installed (see previous steps).
- Reopen QGIS as Administrator and try "Install from ZIP" again.

#### Solution B (Manual Installation):
- Extract (unzip) GLIMAT_plugin.zip.
- Copy the unzipped "GLIMAT_plugin" folder directly into your QGIS plugins directory:
  - Windows: `%APPDATA%\QGIS\QGIS3\profiles\default\python\plugins\` or `%APPDATA%\QGIS\QGIS4\profiles\default\python\plugins\`, depending on your QGIS version
  - macOS: in QGIS, click Settings -> User Profiles -> Open Active Profile Folder, and open the folder python/plugins (create it if it does not exist)
- Open QGIS, go to Plugins → Manage and Install Plugins → Installed, and enable GLIMAT.

#### Verify Installation
To verify the installation, open QGIS and:
- Go to Plugins → Manage and Install Plugins
- Select Installed tab
- Find GLIMAT in the list
- Click the GLIMAT icon on the Toolbar. If the GLIMAT window opens, the plugin and all libraries are installed correctly. If a library is missing, a message shows its name

# Use the plugin in QGIS
Click the GLIMAT icon on the Toolbar (or Plugins -> GLIMAT Toolkit). The window has one tab for each tool:

| Tab | Compares the model with | Field data | Main variables of the model |
|---|---|---|---|
| APCA | mapped ice margins, such as moraines (distance) | lines or polygons | ice thickness, ice fraction or ice mask |
| AFDA | lineations (flow direction) | lines (from the start to the end point), or points with a field for the direction (0-360 degrees) | ice velocity in x and y direction, ice thickness |
| LALA | lineations (likelihood) | same as AFDA | ice velocity in x and y direction, ice thickness, mask |
| APOA | mapped ice extent (area overlap) | polygons | ice thickness |
| STPC | observed surface elevation or ice thickness | points with a field for the observed value | ice surface elevation or ice thickness |
| ATAT | ages of dated sites (timing of the retreat or advance) | points with fields for the age and its error, or a NetCDF file in the format of ATAT | ice thickness or ice mask |
| Raster to NC | converts rasters to a NetCDF file for the other tools | - | folders with rasters; the file names need the time (such as thk_0010.tif) |

1. Select the NetCDF file of the model, the file with the field data and the output folder. *New Folder* creates a folder for the results; you can also type the path of a new folder. The model grid needs to be in metres.
2. Check the variables that GLIMAT found in the NetCDF file, and the time steps (they start from 0).
3. Run the analysis. The messages show the best-match time step. The tables, plots and maps are in the output folder.

### Timing of dated sites (ATAT)
ATAT finds the time when the modeled ice left each dated site (deglaciation, the last time) or reached it (ice advance, the first time), and compares it with the age of the site, after [Ely et al. (2019)](https://doi.org/10.5194/gmd-12-933-2019).

- **Ages of the model:** GLIMAT reads them from the NetCDF file if its time is negative before the present, as in many PISM files. Otherwise, enter the ages of the first and last time step in years before present (BP).
- **Dates:** points with fields for the age, its error (optional) and the elevation of the sample (optional), in years or thousand years BP. A NetCDF file in the format of ATAT works too: a grid with the variables `age` (0 = no date), `error`, `elevation` and `topg`. The unit of the ages is read from the file (such as seconds, as in PISM), and the grid can differ from that of the model if it has latitudes and longitudes. The [test dates of Ely et al. (2019)](https://doi.org/10.15131/shef.data.7172243) can be used directly. If a cell of the model has several dates, each of them counts; Ely et al. (2019) recommend to keep the most reliable one.
- **Elevation of the sample:** such a site, for example on a nunatak, is ice-free when the modeled ice surface (`topg` + ice thickness) is below the sample. The bed elevation `topg` comes from the dates (a field or variable `topg`), or else from the model.
- **Covered:** the model has a retreat (or an advance) at the site. The percentages of the dates that agree are percentages of the covered dates.
- **Agreement:** a deglacial date is a minimum age: the ice must have left the site before the date, or within its error after it. A date of an advance is a maximum age: the ice must have reached the site after the date, or within its error before it.
- **Weighted RMSE:** each age difference is divided by the number of dates in the 10 x 10 cells around it, so that areas with many dates do not dominate.
- **Margin uncertainty:** uses the last retreat (or first advance) in the 3 x 3 cells around the date, and for samples with an elevation also the difference between sample and bed elevation. The table has the metrics with and without it.

The files are: `csv/..._metrics.csv`, `csv/..._dates.csv` and `dates/..._dates.gpkg` (modeled age, difference and category of each date), `rasters` with the category (1 = not covered, 2 = disagreement, 3 = agreement, 4 = agreement only within the dating error) and the difference (date - model in years; positive = the model is earlier), and `plots`.

### Dashboard
The Dashboard tab opens when an analysis starts, and is updated while it runs:

- **Map (left):** modeled ice extent of the time step, with the mapped features. The dashed line is the ice margin of the best match so far. For AFDA, LALA, STPC and ATAT, the colors of the points show the angle, the likelihood or the difference at each lineation, point or date.
- **Time series (right):** the metrics of the summary plots, such as mean offset, standard deviation and ice area (APCA), or F1-score, IoU, precision, recall and areas (APOA). The gray line is the time step of the map, the dashed line the best match.
- **Show ID:** if you selected an ID field (APCA, APOA and STPC), choose one ID to see its features and metrics, also while the analysis runs. The first entry shows the mean of all features or IDs.
- **Time step:** move the slider, or click on a time series, to look at another time step. At the right end, the map follows the analysis. At the end of the analysis, the map shows the best match.
- **Play** (after the analysis) plays the time steps: the ice extent changes and the time series grow. *Pause* stops, and *Play* continues from there, or from the time step that you choose with the slider. At the end, the map shows the best match. The list next to it sets the speed in time steps per second; if the drawing is slower, some time steps are left out.
- **Zoom to features** shows the area of the chosen features. The buttons above the map zoom, move and save the figure.
- **Save animation** (after the analysis) saves the map and the growing time series of all time steps as one file, for talks and demonstrations. It shows the chosen ID and the same part of the map as the window. Choose the size, the speed, and whether to use every time step; the animation ends with the best match. GIF always works. MP4 (smaller and sharper) is in the list of file types if [ffmpeg](https://ffmpeg.org) is installed and on the PATH.

STPC calculates its time steps very fast, and LALA and ATAT calculate all of them together. The Dashboard therefore plays their time steps one after another as soon as they are available, at the speed that you choose, and continues after the end of the analysis. The analysis does not wait for it. *Run Analysis* on the Dashboard tab runs the last tool again.

The same tools are in the Processing Toolbox (group GLIMAT), for the graphical modeler and batch processing. Choose the NetCDF file first: the variables, time steps and cell size are then filled in, also in each row of a batch. In the graphical modeler, enter them yourself.

# Use the Python library without QGIS
The Python library `glimat` has the same tools and plots as the plugin, for Python scripts and Jupyter Notebook on Windows, macOS and Linux. QGIS is not needed.

### 1. Install the library
Install [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install). In a terminal (Anaconda Prompt in Windows), create a new environment with Python and Git, and install the library with Jupyter:

```bash
conda create --name glimat_env --override-channels -c conda-forge python=3.12 git
conda activate glimat_env
python -m pip install "glimat @ git+https://github.com/openglaciertools/glimat#subdirectory=glimat_library" jupyterlab
```

This also installs all required libraries. Please do not install it into the Python of QGIS.

Without Git: click Code -> Download ZIP on this GitHub site, unzip it, and run this command in the unzipped folder:

```bash
python -m pip install ./glimat_library jupyterlab
```

To update the library later:

```bash
python -m pip install --force-reinstall --no-deps "glimat @ git+https://github.com/openglaciertools/glimat#subdirectory=glimat_library"
```

### 2. Try it with the example data
Start Jupyter with `jupyter lab`, open a new notebook and run:

```python
import glimat

data = glimat.make_example("example_data")      # small synthetic ice cap with field data
result = glimat.run_apca(data["model"], data["margins"], verbose=True)
print(result)                                   # best time step and mean offset
```

```python
result.show()                                   # summary figures
```

```python
result.table                                    # table with all time steps
```

The [example notebook](glimat_library/examples/glimat_example.ipynb) shows all tools and their figures.

### 3. Use your own data
Replace the file and variable names with your own:

```python
import glimat

model = "D:/data/model.nc"

# Ice margin: distance to mapped moraines or ice margins
apca = glimat.run_apca(model, "D:/data/moraines.shp", ice_var="thk", output_folder="D:/results/apca")

# Flow direction and likelihood of lineations
afda = glimat.run_afda(model, "D:/data/lineations.shp", u_var="uvelbase", v_var="vvelbase", ice_var="thk")
lala = glimat.run_lala(model, "D:/data/lineations.shp", u_var="uvelbase", v_var="vvelbase", thk_var="thk", mask_var="mask")

# Overlap with the mapped ice extent
apoa = glimat.run_apoa(model, "D:/data/ice_extent.gpkg", ice_var="thk")

# Ice thickness (or surface elevation) at points; "Thick" is the field with the observed values
stpc = glimat.run_stpc(model, "D:/data/points.shp", "Thick", var_name="thk")

# Timing of the retreat at dated sites; ages in years before present
atat = glimat.run_atat(model, "D:/data/dates.shp", age_field="age", error_field="error", first_age=30000, last_age=0)

# Map of one time step with field data
glimat.plot_map(model, apca.best_time, "thk", field="D:/data/moraines.shp", min_value=1)
```

To convert rasters to a NetCDF file first (one folder for each variable, with the time in the file names):

```python
glimat.rasters_to_netcdf("D:/data/thickness", "D:/data/model.nc", surface_folder="D:/data/surface")
```

- **Results:** each result has `best_time`, `best_value`, `table` (a pandas table), `figures` (matplotlib figures), `files` and `folder`. `result.plot_time_step(5)` plots one time step (APCA, APOA and STPC).
- **Output files:** with `output_folder`, the tables, plots and maps are kept. Without it, they are deleted together with the result.
- **Time steps:** they start from 0. Use `start`, `end` and `step` to analyze some of them.
- **Python scripts:** save a figure with `result.figures["name"].savefig("figure.pdf")`. `list(result.figures)` gives the names.
- **Results during the analysis:** `on_step` is a function that gets the ice cells and metrics of each time step (a dict), for your own live plots.
- **Dashboard in Python:** `result.plot()` draws the dashboard for the best match or any time step, `result.animate()` plays all time steps in a notebook, and `result.save_animation("apca.gif")` saves them. `glimat.plot_maps`, `glimat.plot_ice_history`, `glimat.plot_scores` and `glimat.animate_map` show the model and compare the tools.
- **Help:** `help(glimat.run_apca)` lists all options. See also the [README of the library](glimat_library/README.md).

# Cite this work
Li, Y., Fu, P., 2027. Glacier Lineation and Ice Margin Analysis Toolkit (GLIMAT): A QGIS plugin for glacier and ice sheet model validation using geomorphological data. Computers & Geosciences 219, 106331. https://doi.org/10.1016/j.cageo.2026.106331.

## Original publications of the tools
Four of the tools in GLIMAT are based on methods published earlier. Please also cite the original publications of the tools that you use:

- **APCA:**
  - Napieralski, J., Li, Y., Harbor, J., 2006. Comparing predicted and observed spatial boundaries of geologic phenomena: Automated Proximity and Conformity Analysis applied to ice sheet reconstructions. Computers & Geosciences 32, 124-134. https://doi.org/10.1016/j.cageo.2005.05.011
  - Li, Y., Napieralski, J., Harbor, J., 2008. A revised automated proximity and conformity analysis method to compare predicted and observed spatial boundaries of geologic phenomena. Computers & Geosciences 34, 1806-1814. https://doi.org/10.1016/j.cageo.2008.01.003
- **AFDA:** Li, Y., Napieralski, J., Harbor, J., Hubbard, A., 2007. Identifying patterns of correspondence between modeled flow directions and field evidence: An automated flow direction analysis. Computers & Geosciences 33, 141-150. https://doi.org/10.1016/j.cageo.2006.06.016
- **LALA:** Archer, R.E., Ely, J.C., Heaton, T.J., Butcher, F.E.G., Hughes, A.L.C., Clark, C.D., 2023. Assessing ice sheet models against the landform record: The Likelihood of Accordant Lineations Analysis (LALA) tool. Earth Surface Processes and Landforms 48, 2754-2771. https://doi.org/10.1002/esp.5658
- **ATAT:** Ely, J.C., Clark, C.D., Small, D., Hindmarsh, R.C.A., 2019. ATAT 1.1, the Automated Timing Accordance Tool for comparing ice-sheet model output with geochronological data. Geoscientific Model Development 12, 933-953. https://doi.org/10.5194/gmd-12-933-2019

# Contact info
Yingkui Li

Department of Geography & Sustainability

University of Tennessee

Knoxville, TN 37996

Email: yli32@utk.edu

Website: [https://geography.utk.edu/about-us/faculty/dr-yingkui-li/](https://geography.utk.edu/people/instructional-faculty/li-yingkui/)

Google Scholar: https://scholar.google.com/citations?user=JoNuyCMAAAAJ&hl=en&oi=ao
