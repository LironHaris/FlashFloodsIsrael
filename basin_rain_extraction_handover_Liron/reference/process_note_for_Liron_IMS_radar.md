# Hourly basin-average rain from the IMS radar grids: process note for Liron

*Omri Porat, December 2026. Draft for Efrat and Liron. The facts below come from the IMS reading tools and from my checks of one rainy day, 8 January 2020. Points still waiting for the IMS answer are marked "open".*

## What the data are

The tools are on h2o at `/data42/hydrolab/Data/DataFromIMSApril2026/TOOLS_FOR_READING_INCA_2026/`.

**The INCA files contain no rain.** They hold temperature, humidity, wind and HS only. The rain grids that the IMS tools call "INCA precipitation" are the radar products:
- RainMaps level 85, 2010–2022;
- COMPOSITE_ALL, 2019–2026.

**Which variable to use.** Each product has three variables, PA, RR and RM. The IMS's own code uses RM, the rain depth in mm over the 10 minutes ending at the file's time stamp. Use RM until the IMS says otherwise. What PA and RR mean is open.

**The two products are not the same.** On 8 January 2020 their hourly values correlate only about 0.7 in space, and COMPOSITE is 30–50 % wetter. Which one to use, and how to join them into one series, is open.

**The 5-min netCDF files (`disagr_..._5min.nc`) are not radar data.** They are ICON weather-model forecasts: 5-min precipitation for 78 hours from 00 UTC, on a 0.025° lat/lon grid. Do not use them as observed rain.

Unlike my 2025 work, there are no gauges and no interpolation. The rain surface already exists, so the work is reading the grid correctly and averaging it over each basin. My old code is in `Experiments\Calculate_mean_basin_rain_from_gauges\calculate_basin_average_rain\src\` (my PC; I can copy it to h2o). Its basin-averaging step, `extract_basins_avg_rain_from_netcdf.py`, is a useful starting point.

## Coordinates: the main thing to get right

The radar files are bare 561×561 text matrices with no header. The IMS also provides `RADlat.asc.gz` and `RADlon.asc.gz`, which give the lat/lon of every cell centre.

**Do not treat the grid as a regular lat/lon raster.** The IMS made those lat/lon files from a regular 1 km grid in the Israeli TM grid (ITM, EPSG:2039); see `INCA_PRECIPITATION_COORDS/radar_lonlat.py`. In lat/lon that grid is slanted. Along a single row, latitude changes by up to 0.05° (about 5 km), and along the left column, longitude changes by 0.18°. A regular lat/lon grid placed over it misplaces cells by kilometres.

**Work in ITM instead, where the grid is exact:**
- Grid centre: transform the radar location (32.007 N, 34.81456 E) to EPSG:2039 with pyproj. This gives `Xcenter, Ycenter`, about (182 616, 657 166) m.
- Row 0 is north, column 0 is west. The centre of cell (row i, column j) is `X = Xcenter + (j − 280)·1000` and `Y = Ycenter + (280 − i)·1000`.
- As a rasterio transform: `Affine(1000, 0, Xcenter − 280500, 0, −1000, Ycenter + 280500)`.
- Check it: converting your cell centres back to lat/lon should match `RADlat`/`RADlon` to within a few metres. They are rounded to four decimals.
- Before computing anything, also plot one rainy hour with the basin outlines on top. A flipped row order or a shift shows up at once on a map and is invisible in the numbers.

**Then:**
- Reproject the basin polygons (`il_basin_shapes.shp`, in WGS84) to EPSG:2039.
- Weight each cell by the share of its area inside the basin, rather than using my old `all_touched=True` mask, which over-weights the edges of small basins. Compute the weights once per basin and reuse them for every hour; the US Flash-NH pipeline does this in `src/pipeline/weights.py`.
- Whether the same grid holds for COMPOSITE and for all years is open, so repeat the map check on one COMPOSITE file and on one early RainMaps year.

## Time, missing data, and two lessons from the old run

**Time stamps.** All times are UTC, and each file covers the interval that ends at its time stamp. I checked that each 60-min file is the sum of the six 10-min files ending at its stamp, but the two products stamp their hours differently:
- RainMaps 60-min files are stamped HH:10;
- COMPOSITE 60-min files are stamped HH:00.

So build the hours yourself from the 10-min files, summing the six files from HH−50 to HH:00. Both products then end at HH:00 UTC.

**Missing files.** The IMS script counts a missing 10-min file as zero rain. Instead, flag an hour that has missing steps, or set it to NaN.

**Missing values.** The tools use −999 for missing values, but I found no negative values in the files I checked. How cells outside radar range are marked is open. Until it is known, keep a coverage fraction next to each basin value.

**Threshold.** The IMS code drops values below 0.05 mm. Whether to apply that threshold is open.

**Two problems from the 2025 run to watch for here:**
- **Time zone.** The old basin series started at 22:00 on 30 September instead of 00:00 on 1 October. Keep everything in UTC, write that in the output, and check the first and last hour of every year.
- **Year boundaries.** 31 December went missing in several years. Count the hours in every year (8760 or 8784) and look at the year transitions.

Also parse any dates day-first, explicitly.

**Sanity checks.**
- Compare the basin series with the old gauge-based series for a few storms.
- Compare RainMaps and COMPOSITE over their common years, 2019–2022.

## Useful IMS scripts (read, don't run as-is)

- `merge_weather.py`: the hourly-sum logic. It assumes HH:00 stamps, which is not true for RainMaps.
- `INCA_DATA_DIGGER/RAIN_data_digger_new.py`: the rain value at a single point.
- `INCA_PRECIPITATION_COORDS/radar_lonlat.py`: how the grid is built.

If the INCA temperature or humidity fields are ever needed, they use a different grid:
- 481×201 cells on a Lambert conformal projection (parameters in `INCA_data_digger.py`);
- values are int16/100;
- rows run south to north;
- `INCA_AUXILIARY_DATA/inca_lonlat.asc` gives each cell's lon/lat.
