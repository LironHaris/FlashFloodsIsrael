# Basin-average rain from a gridded rain surface: code, examples and data

*Prepared by Omri Porat, December 2026, for Liron.*

This folder contains everything needed to average a gridded rain surface over the Israeli basins: the code from my 2025 work, two example rain surfaces, the basin polygons, and the expected output for both examples.

The 2025 rain surfaces were built by interpolating the IMS rain gauges (IDW) to a 1 km grid every 10 minutes. The same averaging step applies to any gridded surface, including the IMS radar grids. See `reference/process_note_for_Liron_IMS_radar.md` for how the radar grids differ.

## Contents

| Path | What it is |
|---|---|
| `code/extract_basins_avg_rain_from_netcdf.py` | **The extraction script.** Takes the basin polygons and the rain-surface netCDF files, and writes one CSV per basin. |
| `code/extract_basins_avg_rain_from_netcdf.sh` | The Slurm job that ran it on Moriah for all years (95 CPUs, 48 h). The paths in it are Moriah paths. |
| `code/extract_basins_avg_rain_from_netcdf_no_chunks.py` | An older, slower version that works one time step at a time. For reference only. |
| `code/Check_rain_grid.py`, `code/Check_average_basin_rain.py` | Plotting and checking helpers: maps and animations of the surface with the basins on top, and grid statistics. They contain hard-coded local paths. |
| `code/requirements.txt` | Incomplete. The extraction also needs `xarray`, `netCDF4`, `rasterio` and `rasterstats`. |
| `data/basins/il_basin_shapes.*` | 95 basin polygons in WGS84 (EPSG:4326). The id column is `gauge_id`, for example `il_17110`. |
| `data/rain_surfaces_examples/<event>/rain_grid.nc` | Two example cuts of the 10-min rain surface: 3–10 January 2020 and 12–14 January 2023. |
| `data/basin_average_examples/<event>/<gauge_id>.csv` | The 2025 basin averages for the same two windows: the expected output. |
| `reference/process_note_for_Liron_IMS_radar.md` | My note on the IMS radar grids: coordinates, time stamps, missing data and checks. |
| `reference/weights_area_weighted_US_example.py` | The area-weighted basin averaging from my US pipeline, for reference. It is written for US grids and will not run as-is. |

## Rain-surface file format

Each `rain_grid.nc` has these dimensions:
- `time`: 10-min steps;
- `y`: 471 rows;
- `x`: 158 columns.

The variables are:
- `rain` (float32): mm per 10 min, NaN where there is no value.
- `gauge_count` (int16): how many gauges informed each cell.

`x` and `y` are the centres of 1 km cells in the Israeli TM grid (EPSG:2039). The script reprojects the basins to EPSG:2039 before averaging.

The full yearly files cover 1999–2023 at about 0.4–0.6 GB per year. They are not copied here. They are at:
- My PC: `C:\PhD\Data\IMS\Data_by_station\Data_by_station_formatted\output\year_YYYY\rain_grid.nc`
- Moriah: `/sci/labs/efratmorin/omripo/PhD/Data/IMS/Data_by_station/Data_by_station_formatted/output_with_dec_31/`. This is the version with the 31 December fix.

## How to run on the examples

```
python code/extract_basins_avg_rain_from_netcdf.py --basins data/basins/il_basin_shapes.shp --netcdf data/rain_surfaces_examples --out_dir test_output --log_dir test_logs
```

`--netcdf` takes either one file or a folder of subfolders that each contain a `rain_grid.nc`. Add `--parallel --workers N` to run several basins at once.

Each output CSV has these columns:
- `date`: day-first, `dd/mm/YYYY HH:MM`;
- `mean_rain`;
- `max_rain`;
- `min_gauges`;
- `max_gauges`.

**Checked on 14 December 2026.** Running the command above reproduces the 95 example CSVs in `data/basin_average_examples/`. Every time stamp matches, and `mean_rain` differs by at most 0.001 mm.

## Known weaknesses of this code (worth fixing in a new version)

1. **Half-cell grid offset.** The script builds its grid transform from the minimum and maximum cell centres (`from_bounds(xmin, ymin, xmax, ymax, ...)`), as if they were the grid's outer edges. As a result:
   - the cell size comes out as about 994 m instead of 1000 m;
   - the grid is shifted by up to half a cell at its edges.

   The correct transform is `Affine(1000, 0, xmin - 500, 0, -1000, ymax + 500)`.
2. **Edge cells over-weighted.** The basin mask uses `all_touched=True`, so every cell the basin touches counts fully, even when only a sliver of it is inside. This over-weights the edges of small basins. Area weights (each cell's share inside the basin), computed once per basin, are better; `reference/weights_area_weighted_US_example.py` shows the idea.
3. **Time zone.** The 2025 series start at 22:00 on 30 September 1999, not 00:00 on 1 October. This looks like a local-time-to-UTC shift in the gauge data. Keep everything in UTC and check the first and last step of every year.
4. **Missing 31 December.** In the local yearly files, a year ends at 00:00 on 31 December; for example, `year_2020` ends at 2020-12-31 00:00. The Moriah `output_with_dec_31` run fixed this. Count the steps in every year.
5. **Date parsing.** Dates are written day-first. Parse them with an explicit format such as `%d/%m/%Y %H:%M`.
