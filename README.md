# Lisflood2FIM <img src="doc/Logo_CWE.png" align="right" alt="lisflood2fim agency" height="80"> <br> <br>
## <i>Lisflood2FIM - Flood Inundation Mapping using LISFLOOD-FP</i>

<img src="/doc/lisflood2fim-logo-20260209.png" align="right"
     alt="lisflood2fim logo" width="160" height="160">

**Description**:  LISFLOOD2FIM creates Flood Inundation Maps (FIMs) indexed to various excess rainfall rates for a given catchment (watershed). The initial routine determines the stream network on which to apply the excess precipitation. This requires hydro-enforcement through dams and roadways. Input data needed for LISFLOOD-FP is then created, including parameters, terrain, boundary conditions, and stream-centric rainfall..<br><br>
Simulations are run using LISFLOOD-FP v8.1.0 to a point of “stability,” where inflow rainfall equals the outflow rate. This process is repeated for various excess rainfall intensities. The resulting “stable” flood depths for each intensity are aggregated into a single data cube (NetCDF), representing flood depth across multiple intensities over the watershed. <br><br>
These scripts were developed in support of the National Weather Service (Research Project NA22NWS4320003 / A25-0366-S018).

<p align="center">
  <img src="/doc/lisflood2fim.gif" alt="sample cross section" width="55%">
</p>

  - **Technology stack**: Scripts were all developed in Python 3.11<br>
  - **Status**:  Version 0.3- NextGen hydrofabric catchments, with the stability checks, upscaling and PMTiles of the HUC-12 variant (`huc_12` branch). (2026.11.22)<br>
  - **Related Projects**: Flood Inundation Maps from HEC-RAS 2D models  https://github.com/andycarter-pe/ras2fim-2d<br>
  
## Dockerfile
To build a container from this repository, clone to your local drive and build with the following command
```
docker build -t lisflood2fim .
```

## Docker Container
For convience, a container has been pre-built and pushed to DockerHub.  To pull this container to your machine...
```
docker pull civileng127/lisflood2fim:20261224_main
```

Run the containers demo: Note '/mnt/e/lisflood_dump' is the local directory where output will be saved
```
docker run -it \
-v /mnt/e/lisflood_dump:/mnt \
civileng127/lisflood2fim:20261224_main \
bash -c "source /opt/miniconda/etc/profile.d/conda.sh && conda activate geo && cd /mnt && python /app/lisflood2fim/src/lisflood2fim_00.py"
```

## Workflow
`lisflood2fim_00.py` runs each step in order for one NextGen catchment (`catchment = cat-XXXXXXX` in the local config). Every step can also be run on its own with the same `-g` / `-c` / `-r` arguments. Output goes to `<out_root_folder>/<catchment>/`.

| Step | Script | Output folder |
|---|---|---|
| 01 | `prepare_input_layers_01.py` -- NextGen divide plus lateral watersheds, terrain conditioning (WhiteboxTools, with retry), Manning's n, `num_steps` log-spaced Atlas-14 intensities, LISFLOOD inputs | `01_stream_delineation`, `02_lisflood_input` |
| 02 | `run_lisflood_02.py` -- runs LISFLOOD-FP from lowest to highest intensity with steady-state (stability) checks, startfile retry, run time limits and a per-intensity run log | `02_lisflood_input` |
| 03 | `build_netcdf_03.py` -- depth stack netCDF, with the stability of each layer | `03_depth_nc` |
| 04 | `heal_netcdf_04.py` -- removes road / stream burning from the terrain and depths, removes shallow depths and small disconnected clusters | `04_healed_depth_nc` |
| 05 | `upscale_netcdf_05.py` -- rebuilds the depths on the high resolution terrain | `05_upscaled_depth_nc` |
| 06 | `build_pmtiles_06.py` -- one Terrarium raster PMTiles per intensity, plus `catalog.json` | `06_pmtiles` |

Step 01 deletes folders `02` to `06` from any earlier run of the same catchment.

## Viewers
Two browser map viewers are in `src/viewers`. Both have a slider through every rainfall intensity, the depth under the cursor, a rating curve (depth vs. rainfall intensity, with a log option) at any clicked point, a flag on unstable runs, and an optional FEMA NFHL flood zone overlay. Both need internet access for the basemap and the map libraries.

| Viewer | Opens | How to start it |
|---|---|---|
| `view_netcdf.html` | depth netCDFs of steps 03, 04 and 05 | open the file in a browser, then drag and drop one or more `.nc` files |
| `view_pmtiles.py` | PMTiles of step 06 | run with Python (requires the `pmtiles` package) |

### NetCDF viewer
Open `src/viewers/view_netcdf.html` in a browser; no Python or server is needed. The files are read on your computer and are not uploaded. Drop several files to switch between them, such as the healed and the upscaled depths of one catchment.

### PMTiles viewer
```
pip install pmtiles
python src/viewers/view_pmtiles.py -i <out_root_folder>/<catchment>/06_pmtiles
```
The viewer opens at http://localhost:8080/ (use `-p` for another port). Use `-i <out_root_folder>` to list every catchment in that folder.
