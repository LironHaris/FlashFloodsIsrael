"""
Module: rain_INCA_preprocessing.py
Description: Basin-average 10-min and hourly rain series from the IMS radar rain grids ("INCA" rain).

The rain grids that the IMS INCA reading tools use are radar products, processed here separately:
  - rainmaps : RainMaps level 85 (RM_level85_YYYYMMDDHHMM.asc.gz), about 2010-2022
  - composite: COMPOSITE_ALL, RM variable only (RMcomp_YYYYMMDDHHMM.asc.gz), about 2019-2026
Each file is a bare 561x561 text matrix: rain depth in mm over the 10 minutes that END at the file's UTC
time stamp. Settings: configs/model2/rain_INCA_preprocessing.yml (one block per product under inca_products).

Pipeline (per product):
1. Radar grid (TOOLS_FOR_READING_INCA_2026/INCA_PRECIPITATION_COORDS/radar_lonlat.py): a regular 1 km grid in
   Israeli TM (EPSG:2039) centred on the radar (32.007N, 34.81456E); row 0 = north, col 0 = west;
   cell centre X = Xc + (col-280)*1000, Y = Yc - (row-280)*1000. ITM is planar and the grid is affine in it,
   so every cell is the same 1 km x 1 km (TM scale error over the basins < 0.02 %). Never average in lat/lon.
   Optionally checked against the IMS RADlat/RADlon cell-centre files.
2. Area weights, computed once: basins reprojected to EPSG:2039; each cell's weight = area of its
   intersection with the basin (exact fractional coverage, no all_touched mask). A cell can count in several
   basins (nested basins, cells on a divide).
3. Every 10-min stamp: mean_rain = sum(w*R)/sum(w) over cells with a valid value (mm / 10 min),
   max_rain = max R over the basin's cells, coverage_frac = sum(w over valid cells) / basin area.
   A missing or unreadable file -> NaN for all basins (never 0). Negative cell values (missing markers) -> NaN.
   Values below rain_threshold_mm -> 0 (0 = keep raw values).
4. Hourly = the six steps HH-50 .. HH:00, labelled HH:00 (end of the hour, UTC). mean_rain is NaN unless all
   six steps are valid - no gap filling. n_valid_10min (0-6) and coverage_frac_min are kept for reporting.
5. Output, NaN written as an empty field (never -999):
   <processed_inca_rain_dir>/<product>/10min/<gauge_id>.csv   date, mean_rain, max_rain, coverage_frac
   <processed_inca_rain_dir>/<product>/hourly/<gauge_id>.csv  date, mean_rain, n_valid_10min, coverage_frac_min
   Reports in <inca_reports_dir>/<product>/: NaN counts by basin x year / year / basin, a basin x year NaN
   heat map, missing stamps, file-name prefixes found, basin cell weights + radar coverage, and a map of the
   wettest hour with the basins on top.

Input files can be plain files under the product's rain_dir (any sub-folder layout) or members of
uncompressed .tar archives under it (read in place), or members of compressed .tar.gz archives (each
archive streamed once, start to end, in parallel - no extraction; RainMaps comes as <year>_data.tar.gz).

Run:
  python src/rain_INCA_preprocessing.py --config configs/model2/rain_INCA_preprocessing.yml --product rainmaps
  python src/rain_INCA_preprocessing.py --config configs/model2/rain_INCA_preprocessing.yml --product composite \
      --map-hour '2020-01-08 10:00'      # only the map + basin means of one hour, no series
"""

import io
import os
import re
import tarfile
import argparse
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

WGS84 = 'EPSG:4326'
ITM = 'EPSG:2039'
STEP = pd.Timedelta('10min')
HOUR = pd.Timedelta('1h')
STEPS_PER_HOUR = 6
STAMP_RE = re.compile(r'^(.*?)(\d{12})\.asc\.gz$')      # any radar grid file: <prefix><YYYYMMDDHHMM>.asc.gz
TAR_SUFFIXES = ('.tar', '.tar.gz', '.tgz', '.tar.bz2', '.tar.xz')
COLS_10MIN = ['mean_rain', 'max_rain', 'coverage_frac']
COLS_HOURLY = ['mean_rain', 'n_valid_10min', 'coverage_frac_min']
DEFAULT_BASEMAP = './data/raw/shapefiles/natural_earth/ne_10m_countries_israel_region.shp'


def load_config(yaml_path):
    with open(yaml_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------------
# 1. Radar grid
# --------------------------------------------------------------------------------
class RadarGrid:
    """Regular square grid in EPSG:2039 centred on the radar; row 0 = north, col 0 = west."""

    def __init__(self, lat0, lon0, n, cell):
        from pyproj import Transformer
        self.n = int(n)
        self.cell = float(cell)
        self.half = (self.n - 1) // 2
        self.xc, self.yc = Transformer.from_crs(WGS84, ITM, always_xy=True).transform(lon0, lat0)
        self.west = self.xc - (self.half + 0.5) * self.cell    # outer edges of the grid
        self.north = self.yc + (self.half + 0.5) * self.cell

    @classmethod
    def from_config(cls, config):
        return cls(config['radar_lat'], config['radar_lon'],
                   config['radar_grid_size'], config['radar_cell_size_m'])

    def centres(self, rows, cols):
        return self.xc + (cols - self.half) * self.cell, self.yc - (rows - self.half) * self.cell

    @property
    def extent(self):
        """(left, right, bottom, top) for matplotlib imshow with origin='upper'."""
        size = self.n * self.cell
        return self.west, self.west + size, self.north - size, self.north


def check_grid_against_ims(grid, lat_file, lon_file):
    """Max distance (m) between our cell centres and the IMS RADlat/RADlon files (rounded to 1e-4 deg)."""
    from pyproj import Transformer
    ims_lat = np.loadtxt(lat_file)
    ims_lon = np.loadtxt(lon_file)
    rows, cols = np.meshgrid(np.arange(grid.n), np.arange(grid.n), indexing='ij')
    x, y = grid.centres(rows, cols)
    ims_x, ims_y = Transformer.from_crs(WGS84, ITM, always_xy=True).transform(ims_lon, ims_lat)
    return float(np.nanmax(np.hypot(x - ims_x, y - ims_y)))


# --------------------------------------------------------------------------------
# 2. Basin weights
# --------------------------------------------------------------------------------
def compute_basin_weights(shapes_itm, grid):
    """
    Per basin: flat cell indices and the overlap area (m2) of each cell with the basin polygon.
    Returns (weights list of dicts, long weights DataFrame, per-basin coverage DataFrame).
    """
    import shapely

    weights, records, summary = [], [], []
    for gauge_id, geom in zip(shapes_itm['gauge_id'], shapes_itm.geometry):
        minx, miny, maxx, maxy = geom.bounds
        c0 = max(0, int(np.floor((minx - grid.west) / grid.cell)))
        c1 = min(grid.n - 1, int(np.floor((maxx - grid.west) / grid.cell)))
        r0 = max(0, int(np.floor((grid.north - maxy) / grid.cell)))
        r1 = min(grid.n - 1, int(np.floor((grid.north - miny) / grid.cell)))

        idx = np.empty(0, dtype=np.int64)
        overlap = np.empty(0, dtype=np.float64)
        if c0 <= c1 and r0 <= r1:
            rows, cols = np.meshgrid(np.arange(r0, r1 + 1), np.arange(c0, c1 + 1), indexing='ij')
            rows, cols = rows.ravel(), cols.ravel()
            x, y = grid.centres(rows, cols)
            h = grid.cell / 2
            areas = shapely.area(shapely.intersection(geom, shapely.box(x - h, y - h, x + h, y + h)))
            keep = areas > 0
            rows, cols, overlap = rows[keep], cols[keep], areas[keep]
            idx = rows.astype(np.int64) * grid.n + cols
            records.append(pd.DataFrame({'gauge_id': gauge_id, 'row': rows, 'col': cols,
                                         'overlap_m2': overlap}))

        basin_area = geom.area
        weights.append({'gauge_id': gauge_id, 'idx': idx, 'w': overlap, 'area': basin_area})
        summary.append({'gauge_id': gauge_id, 'basin_area_km2': basin_area / 1e6, 'n_cells': len(idx),
                        'in_domain_frac': overlap.sum() / basin_area if basin_area > 0 else np.nan})

    weights_df = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    return weights, weights_df, pd.DataFrame(summary)


# --------------------------------------------------------------------------------
# 3. File index (plain files and members of uncompressed tar archives)
# --------------------------------------------------------------------------------
def _is_tar(name):
    return name.endswith(TAR_SUFFIXES)


def build_file_index(root, file_regex, only_subdir=None, file_subdir=None, years=None):
    """
    Index every radar file under root whose name matches file_regex (group 1 = 12-digit UTC stamp).
    A source is a path (plain file) or (archive_path, data_offset, size) for a member of an uncompressed tar.
    Compressed archives (.tar.gz, e.g. RainMaps <year>_data.tar.gz) cannot be read member by member; they are
    returned separately and streamed once each by process_archives().
    Returns (index {Timestamp: source}, prefix Counter of all *<stamp>.asc.gz names seen, n_duplicates,
             list of compressed archive paths).
    only_subdir: walk only root/only_subdir when it exists (fast look-up of one day).
    file_subdir: for the YYYY/MM/DD/<sub-folders> layout, descend inside each day folder only into this
                 sub-path (e.g. 'RM' or 'RADAR/RM'); other day sub-folders are skipped. '.' = the files are in
                 the day folder itself (no day sub-folder is scanned). None = walk everything.
    years: (first, last) - skip top-level YYYY folders outside this range. None = all years.
    """
    pattern = re.compile(file_regex)
    index, prefixes, duplicates = {}, Counter(), 0
    compressed_tars = []

    def add(name, source):
        nonlocal duplicates
        m_any = STAMP_RE.match(name)
        if m_any:
            prefixes[m_any.group(1)] += 1
        m = pattern.match(name)
        if not m:
            return
        stamp = pd.Timestamp(pd.to_datetime(m.group(1), format='%Y%m%d%H%M'))
        if stamp in index:
            duplicates += 1
        else:
            index[stamp] = source

    walk_root = root
    if only_subdir and os.path.isdir(os.path.join(root, only_subdir)):
        walk_root = os.path.join(root, only_subdir)
    if not os.path.isdir(walk_root):
        raise FileNotFoundError(f"rain_dir does not exist: {walk_root}")

    sub_parts = [p for p in str(file_subdir).replace('\\', '/').split('/') if p and p != '.'] if file_subdir else []
    for dirpath, dirnames, files in os.walk(walk_root):
        rel = os.path.relpath(dirpath, root)
        depth = 0 if rel == '.' else len(rel.split(os.sep))
        if depth == 0 and years:
            dirnames[:] = [d for d in dirnames
                           if not (len(d) == 4 and d.isdigit()) or years[0] <= int(d) <= years[1]]
        if file_subdir and 3 <= depth:
            dirnames[:] = [d for d in dirnames if depth < 3 + len(sub_parts) and d == sub_parts[depth - 3]]
        for name in sorted(files):
            path = os.path.join(dirpath, name)
            if _is_tar(name):
                try:
                    with tarfile.open(path, 'r:') as tar:          # uncompressed only: direct access
                        for member in tar:
                            if member.isfile():
                                add(os.path.basename(member.name), (path, member.offset_data, member.size))
                except tarfile.ReadError:
                    compressed_tars.append(path)
            else:
                add(name, path)

    return index, prefixes, duplicates, sorted(compressed_tars)


def product_years(pcfg):
    """(first, last) calendar years of the configured period (+1 at the end: Jan 1 00:00 closes the last hour)."""
    if not (pcfg.get('start_date') or pcfg.get('end_date')):
        return None
    y0 = pd.Timestamp(pcfg['start_date']).year if pcfg.get('start_date') else 0
    y1 = pd.Timestamp(pcfg['end_date']).year + 1 if pcfg.get('end_date') else 9999
    return (y0, y1)


def index_product(pcfg, only_subdir=None, years=None):
    """build_file_index with the product's regex and optional file_subdir."""
    return build_file_index(pcfg['rain_dir'], pcfg['file_regex'], only_subdir=only_subdir,
                            file_subdir=pcfg.get('file_subdir'), years=years)


def _stamp_of(name, pattern):
    m = pattern.match(name)
    return pd.Timestamp(pd.to_datetime(m.group(1), format='%Y%m%d%H%M')) if m else None


def _process_archive(args):
    """
    Stream one compressed archive start to end (each member decompressed once) and average every matching
    grid. Returns (archive, {stamp: (n_basins, 3) stats}, set of unreadable stamps, prefix Counter, n_dup).
    """
    archive, file_regex = args
    pattern = re.compile(file_regex)
    stats, bad, prefixes, dup = {}, set(), Counter(), 0
    with tarfile.open(archive, 'r:*') as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = os.path.basename(member.name)
            m_any = STAMP_RE.match(name)
            if m_any:
                prefixes[m_any.group(1)] += 1
            stamp = _stamp_of(name, pattern)
            if stamp is None:
                continue
            if stamp in stats or stamp in bad:
                dup += 1
                continue
            arr = parse_rain_grid(tar.extractfile(member).read(), f"{archive}:{member.name}",
                                  _WORKER['n'], _WORKER['threshold'])
            if arr is None:
                bad.add(stamp)
            else:
                stats[stamp] = basin_stats(arr, _WORKER['weights'])
    return archive, stats, bad, prefixes, dup


def fetch_grids_from_archives(archives, file_regex, stamps, n, threshold):
    """{stamp: grid} for the wanted stamps, streaming only as far as needed (archives named by year first)."""
    pattern = re.compile(file_regex)
    wanted, found = set(stamps), {}
    years = {str(s.year) for s in stamps}
    ordered = sorted(archives, key=lambda a: not any(os.path.basename(a).startswith(y) for y in years))
    for archive in ordered:
        with tarfile.open(archive, 'r:*') as tar:
            for member in tar:
                if not member.isfile():
                    continue
                stamp = _stamp_of(os.path.basename(member.name), pattern)
                if stamp in wanted and stamp not in found:
                    arr = parse_rain_grid(tar.extractfile(member).read(), member.name, n, threshold)
                    if arr is not None:
                        found[stamp] = arr
                    if len(found) == len(wanted):
                        return found
    return found


# --------------------------------------------------------------------------------
# 4. Reading grids and averaging
# --------------------------------------------------------------------------------
_WARNED = {'n': 0}


def _warn(msg, limit=10):
    _WARNED['n'] += 1
    if _WARNED['n'] <= limit:
        print(f"[WARNING] {msg}")
    elif _WARNED['n'] == limit + 1:
        print("[WARNING] further read warnings from this process suppressed")


def parse_rain_grid(data, label, n, threshold):
    """Gzipped text bytes -> float32 (n x n) grid; NaN for negative (missing) values. None if unusable."""
    if not data:
        _warn(f"{label}: empty file")
        return None
    try:
        arr = pd.read_csv(io.BytesIO(data), sep=' ', header=None, dtype=np.float32,
                          compression='gzip').to_numpy()
    except Exception as e:
        _warn(f"could not read {label}: {e}")
        return None
    if arr.shape != (n, n):
        _warn(f"{label}: shape {arr.shape}, expected ({n}, {n}) - skipped")
        return None
    arr[arr < 0] = np.nan
    if threshold > 0:
        arr[arr < threshold] = 0.0
    return arr


def read_rain_grid(source, n, threshold):
    """One radar grid from a source (path, uncompressed-tar member, or an already read array). None if missing."""
    if source is None:
        return None
    if isinstance(source, np.ndarray):
        return source
    if not isinstance(source, (str, tuple)):     # archive markers: not readable one by one
        return None
    try:
        if isinstance(source, tuple):
            archive, offset, size = source
            with open(archive, 'rb') as f:
                f.seek(offset)
                data = f.read(size)
            label = f"{archive}@{offset}"
        else:
            with open(source, 'rb') as f:
                data = f.read()
            label = source
    except OSError as e:
        _warn(f"could not read {source}: {e}")
        return None
    return parse_rain_grid(data, label, n, threshold)


def basin_stats(arr, weights):
    """(n_basins, 3) array of mean_rain, max_rain, coverage_frac for one grid."""
    flat = arr.ravel()
    out = np.full((len(weights), 3), np.nan, dtype=np.float32)
    for b, wb in enumerate(weights):
        if wb['idx'].size == 0:
            continue
        v = flat[wb['idx']]
        valid = ~np.isnan(v)
        w = wb['w'][valid]
        w_sum = w.sum()
        out[b, 2] = w_sum / wb['area']
        if w_sum > 0:
            out[b, 0] = np.dot(v[valid], w) / w_sum
            out[b, 1] = v[valid].max()
    return out


_WORKER = {}
_FROM_ARCHIVE = object()     # index marker: stats already computed while streaming a .tar.gz
_BAD_IN_ARCHIVE = object()   # index marker: member present in a .tar.gz but unreadable


def _init_worker(weights, n, threshold):
    _WORKER.update(weights=weights, n=n, threshold=threshold)


def _process_chunk(sources):
    """Stats for a list of sources (None = missing) -> ((len, n_basins, 3) array, n_unreadable)."""
    weights = _WORKER['weights']
    out = np.full((len(sources), len(weights), 3), np.nan, dtype=np.float32)
    unreadable = 0
    for i, source in enumerate(sources):
        if source is None:
            continue
        arr = read_rain_grid(source, _WORKER['n'], _WORKER['threshold'])
        if arr is None:
            unreadable += 1
            continue
        out[i] = basin_stats(arr, weights)
    return out, unreadable


def to_hourly(stats):
    """(n_steps, B, 3) 10-min stats starting at HH:10 -> (n_hours, B) mean, n_valid, coverage_min."""
    n_hours = stats.shape[0] // STEPS_PER_HOUR
    m = stats[:, :, 0].reshape(n_hours, STEPS_PER_HOUR, -1)
    cov = stats[:, :, 2].reshape(n_hours, STEPS_PER_HOUR, -1)
    n_valid = (~np.isnan(m)).sum(axis=1)
    hourly = np.where(n_valid == STEPS_PER_HOUR, np.nansum(m, axis=1), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)       # all-NaN hour -> NaN
        cov_min = np.nanmin(cov, axis=1)
    return hourly, n_valid, cov_min


# --------------------------------------------------------------------------------
# 5. Maps and reports
# --------------------------------------------------------------------------------
def hour_window(hour_end):
    """The six 10-min stamps HH-50 .. HH:00 of the hour ending at hour_end."""
    return pd.date_range(hour_end - HOUR + STEP, hour_end, freq=STEP)


def map_hour(product, hour_end, index, grid, shapes_itm, weights, threshold, out_dir, basemap_file):
    """Hourly rain map (sum of the six 10-min grids) with basin outlines + that hour's basin means CSV."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    stamps = hour_window(hour_end)
    grids = [read_rain_grid(index.get(s), grid.n, threshold) for s in stamps]
    found = [g for g in grids if g is not None]
    if not found:
        print(f"[WARNING] {product}: no readable file for the hour ending {hour_end} - no map")
        return None
    total = np.sum(np.stack(found), axis=0)

    # basin means of the hour, same strict rule as the hourly series
    stats = np.stack([basin_stats(g, weights) if g is not None
                      else np.full((len(weights), 3), np.nan, dtype=np.float32) for g in grids])
    hourly, n_valid, cov_min = to_hourly(stats)
    basin_df = pd.DataFrame({'gauge_id': [w['gauge_id'] for w in weights], 'mean_rain_mm_h': hourly[0],
                             'n_valid_10min': n_valid[0], 'coverage_frac_min': cov_min[0]})
    tag = f"{product}_{hour_end:%Y%m%d%H%M}"
    basin_df.to_csv(os.path.join(out_dir, f"map_hour_{tag}_basin_means.csv"), index=False, float_format='%.4f')

    fig, ax = plt.subplots(figsize=(7, 10))
    shown = np.where(total > 0, total, np.nan)
    im = ax.imshow(shown, extent=grid.extent, origin='upper', cmap='Blues', interpolation='nearest')
    if basemap_file and os.path.exists(basemap_file):
        import geopandas as gpd
        gpd.read_file(basemap_file).to_crs(ITM).boundary.plot(ax=ax, color='grey', linewidth=0.6)
    shapes_itm.boundary.plot(ax=ax, color='red', linewidth=0.6)
    minx, miny, maxx, maxy = shapes_itm.total_bounds
    pad = 20000
    ax.set_xlim(minx - pad, maxx + pad)
    ax.set_ylim(miny - pad, maxy + pad)
    ax.set_title(f"{product}: rain (mm/h) in the hour ending {hour_end:%Y-%m-%d %H:%M} UTC\n"
                 f"{len(found)}/{STEPS_PER_HOUR} 10-min files; basins in red; ITM (EPSG:2039)")
    fig.colorbar(im, ax=ax, shrink=0.6, label='mm/h')
    out_png = os.path.join(out_dir, f"map_hour_{tag}.png")
    fig.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Map of the hour ending {hour_end} saved to {out_png} ({len(found)}/{STEPS_PER_HOUR} files)")
    return out_png


def plot_nan_heatmap(by_basin_year, product, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    pivot = by_basin_year.pivot(index='gauge_id', columns='year', values='pct_nan_hourly')
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * pivot.shape[1] + 3), max(6, 0.18 * pivot.shape[0] + 2)))
    im = ax.imshow(pivot.to_numpy(), aspect='auto', cmap='Reds', vmin=0, vmax=100, interpolation='nearest')
    ax.set_xticks(range(pivot.shape[1]), pivot.columns, rotation=90)
    ax.set_yticks(range(pivot.shape[0]), pivot.index, fontsize=6)
    ax.set_title(f"{product}: % NaN hours per basin and year")
    fig.colorbar(im, ax=ax, label='% NaN (hourly)')
    fig.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close(fig)


# --------------------------------------------------------------------------------
# Central processing
# --------------------------------------------------------------------------------
def aligned_timeline(start, end):
    """10-min stamps from the first HH:10 at/before start to the first HH:00 at/after end (whole hours)."""
    first = (start - STEP).floor('h') + STEP
    last = end.ceil('h')
    return pd.date_range(first, last, freq=STEP)


def prepare(config, product):
    """Shared setup: product settings, output dirs, grid, basins and weights."""
    import geopandas as gpd

    products = config['inca_products']
    if product not in products:
        raise KeyError(f"Unknown product '{product}'. Configured: {list(products)}")
    pcfg = products[product]
    out_root = os.path.join(config['processed_inca_rain_dir'], product)
    reports_dir = os.path.join(config['inca_reports_dir'], product)
    os.makedirs(reports_dir, exist_ok=True)

    grid = RadarGrid.from_config(config)
    print(f"[{product}] radar centre in ITM: X={grid.xc:.1f}, Y={grid.yc:.1f}; "
          f"grid {grid.n}x{grid.n} @ {grid.cell:.0f} m")
    lat_file, lon_file = config.get('radar_lat_file'), config.get('radar_lon_file')
    if lat_file and lon_file and os.path.exists(lat_file) and os.path.exists(lon_file):
        err = check_grid_against_ims(grid, lat_file, lon_file)
        print(f"Grid check vs IMS RADlat/RADlon: max cell-centre offset {err:.1f} m "
              f"(files rounded to 1e-4 deg, so up to ~15 m is expected)")
        if err > 100:
            raise RuntimeError(f"Radar grid does not match the IMS cell centres (max offset {err:.0f} m)")
    else:
        print("Grid check vs IMS RADlat/RADlon skipped (files not configured / not found).")

    shapes = gpd.read_file(config['basin_shapes_file'])
    if shapes.crs is None:
        shapes = shapes.set_crs(WGS84)
    shapes_itm = shapes.to_crs(ITM).sort_values('gauge_id').reset_index(drop=True)
    weights, weights_df, coverage_df = compute_basin_weights(shapes_itm, grid)
    weights_df.to_csv(os.path.join(reports_dir, 'basin_cell_weights.csv'), index=False)
    coverage_df.to_csv(os.path.join(reports_dir, 'basin_radar_coverage.csv'), index=False)
    partial = coverage_df[coverage_df['in_domain_frac'] < 0.999]
    print(f"Weights for {len(weights)} basins, {len(weights_df)} basin-cell pairs; "
          f"{len(partial)} basin(s) partly outside the radar domain")
    return pcfg, out_root, reports_dir, grid, shapes_itm, weights, coverage_df


def run_map_hour(config, product, hour_end):
    pcfg, _, reports_dir, grid, shapes_itm, weights, _ = prepare(config, product)
    hour_end = pd.Timestamp(hour_end).ceil('h')
    day_dir = (hour_end - STEP).strftime('%Y/%m/%d')     # fast path for the YYYY/MM/DD layout
    threshold = float(config.get('rain_threshold_mm') or 0)
    index, _, _, archives = index_product(pcfg, only_subdir=day_dir)
    if not any(s in index for s in hour_window(hour_end)):      # other layout / tars: full index
        index, _, _, archives = index_product(pcfg, years=((hour_end - STEP).year, hour_end.year))
    if archives and not any(s in index for s in hour_window(hour_end)):
        print(f"[{product}] reading the hour from {len(archives)} compressed archive(s) ...")
        index = fetch_grids_from_archives(archives, pcfg['file_regex'], hour_window(hour_end), grid.n, threshold)
    map_hour(product, hour_end, index, grid, shapes_itm, weights, threshold,
             reports_dir, config.get('basemap_file', DEFAULT_BASEMAP))


def process_product(config, product):
    pcfg, out_root, reports_dir, grid, shapes_itm, weights, coverage_df = prepare(config, product)
    threshold = float(config.get('rain_threshold_mm') or 0.0)
    dir_10min, dir_hourly = os.path.join(out_root, '10min'), os.path.join(out_root, 'hourly')
    os.makedirs(dir_10min, exist_ok=True)
    os.makedirs(dir_hourly, exist_ok=True)

    # File index + which file-name prefixes (variables / durations) exist under the root
    sub = f", sub-folder {pcfg['file_subdir']}" if pcfg.get('file_subdir') else ''
    print(f"[{product}] indexing {pcfg['rain_dir']} (regex {pcfg['file_regex']}{sub}) ...")
    index, prefixes, duplicates, archives = index_product(pcfg, years=product_years(pcfg))
    n_workers = int(config.get('num_workers') or 0) or int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1))
    pool = ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker,
                               initargs=(weights, grid.n, threshold))

    # Compressed archives (RainMaps <year>_data.tar.gz): each streamed once, in parallel, grids averaged on the fly.
    archive_stats = {}
    if archives and (pcfg.get('start_date') or pcfg.get('end_date')):
        # archives named <year>_... : stream only the years inside the requested period (+ the next one, which
        # can hold the stamp Jan 1 00:00 closing the last hour)
        y0, y1 = product_years(pcfg)
        def _in_period(a):
            m = re.match(r'(\d{4})', os.path.basename(a))
            return m is None or y0 <= int(m.group(1)) <= y1
        archives = [a for a in archives if _in_period(a)]
    if archives:
        print(f"[{product}] streaming {len(archives)} compressed archive(s) with {n_workers} workers ...")
        for archive, stats_a, bad_a, prefixes_a, dup_a in pool.map(
                _process_archive, [(a, pcfg['file_regex']) for a in archives]):
            prefixes.update(prefixes_a)
            for stamp, st in stats_a.items():
                if stamp in index:
                    duplicates += 1
                else:
                    index[stamp] = _FROM_ARCHIVE
                    archive_stats[stamp] = st
            for stamp in bad_a:
                index.setdefault(stamp, _BAD_IN_ARCHIVE)
            duplicates += dup_a
            print(f"  {os.path.basename(archive)}: {len(stats_a)} grids, {len(bad_a)} unreadable")
    pd.DataFrame(sorted(prefixes.items()), columns=['file_prefix', 'n_files']).to_csv(
        os.path.join(reports_dir, 'file_prefixes.csv'), index=False)
    print(f"[{product}] {len(index)} matching 10-min files ({duplicates} duplicate stamps ignored). "
          f"Prefixes found: {dict(prefixes)}")
    if not index:
        raise RuntimeError(f"No file under {pcfg['rain_dir']} matches {pcfg['file_regex']}")

    start = pd.Timestamp(pcfg['start_date']) if pcfg.get('start_date') else min(index)
    end = pd.Timestamp(pcfg['end_date']) if pcfg.get('end_date') else max(index)
    timeline = aligned_timeline(start, end)
    print(f"[{product}] timeline {timeline[0]} .. {timeline[-1]} UTC: {len(timeline)} steps, "
          f"{len(timeline) // STEPS_PER_HOUR} hours")

    gauge_ids = [w['gauge_id'] for w in weights]
    for gid in gauge_ids:   # fresh files, header only; data appended per year
        pd.DataFrame(columns=['date'] + COLS_10MIN).to_csv(os.path.join(dir_10min, f"{gid}.csv"), index=False)
        pd.DataFrame(columns=['date'] + COLS_HOURLY).to_csv(os.path.join(dir_hourly, f"{gid}.csv"), index=False)

    basin_year, year_rows, missing_all = [], [], []
    wettest = (-1.0, None)     # (sum of basin hourly means, hour end)

    # Year block = (Jan 1 00:00, next Jan 1 00:00]: every hour HH:10..HH+1:00 stays inside one block.
    block_year = (timeline - STEP).year
    with pool:
        for year in np.unique(block_year):
            stamps = timeline[block_year == year]
            sources = [index.get(s) for s in stamps]
            to_read = [None if (src is _FROM_ARCHIVE or src is _BAD_IN_ARCHIVE) else src for src in sources]
            chunks = [to_read[i:i + 144] for i in range(0, len(to_read), 144)]
            results = list(tqdm(pool.map(_process_chunk, chunks), total=len(chunks),
                                desc=f"{product} {year}", unit="day"))
            stats = np.concatenate([r[0] for r in results])           # (n_steps, B, 3)
            unreadable = sum(r[1] for r in results)
            for i, (s, src) in enumerate(zip(stamps, sources)):
                if src is _FROM_ARCHIVE:
                    stats[i] = archive_stats.pop(s)
                elif src is _BAD_IN_ARCHIVE:
                    unreadable += 1
            hourly, n_valid, cov_min = to_hourly(stats)
            hour_ends = stamps[STEPS_PER_HOUR - 1::STEPS_PER_HOUR]

            d10 = stamps.strftime('%Y-%m-%d %H:%M:%S')
            dh = hour_ends.strftime('%Y-%m-%d %H:%M:%S')
            for b, gid in enumerate(gauge_ids):
                df = pd.DataFrame(stats[:, b, :], columns=COLS_10MIN)
                df.insert(0, 'date', d10)
                df.to_csv(os.path.join(dir_10min, f"{gid}.csv"), mode='a', header=False, index=False,
                          float_format='%.4f')
                dfh = pd.DataFrame({'date': dh, 'mean_rain': hourly[:, b], 'n_valid_10min': n_valid[:, b],
                                    'coverage_frac_min': cov_min[:, b]})
                dfh.to_csv(os.path.join(dir_hourly, f"{gid}.csv"), mode='a', header=False, index=False,
                           float_format='%.4f')

            # NaN accounting (no filling - report only)
            nan10 = np.isnan(stats[:, :, 0]).sum(axis=0)
            nanh = np.isnan(hourly).sum(axis=0)
            cov = stats[:, :, 2]
            partial = ((cov < 0.999) & ~np.isnan(cov)).sum(axis=0)
            for b, gid in enumerate(gauge_ids):
                basin_year.append({'gauge_id': gid, 'year': int(year),
                                   'n_steps_10min': len(stamps), 'n_nan_10min': int(nan10[b]),
                                   'pct_nan_10min': 100 * nan10[b] / len(stamps),
                                   'n_hours': len(hour_ends), 'n_nan_hourly': int(nanh[b]),
                                   'pct_nan_hourly': 100 * nanh[b] / len(hour_ends),
                                   'n_partial_coverage_10min': int(partial[b])})
            missing = [s for s, src in zip(stamps, sources) if src is None]
            missing_all.extend(missing)
            year_rows.append({'year': int(year), 'n_steps_10min': len(stamps), 'n_hours': len(hour_ends),
                              'n_files_found': len(stamps) - len(missing), 'n_missing_files': len(missing),
                              'n_unreadable_files': unreadable,
                              'pct_missing_or_unreadable': 100 * (len(missing) + unreadable) / len(stamps)})

            totals = np.nansum(hourly, axis=1)
            if totals.size and totals.max() > wettest[0]:
                k = int(totals.argmax())
                wettest = (float(totals[k]), hour_ends[k])
            tqdm.write(f"[{product}] {year}: {len(stamps)} steps, {len(missing)} missing files, "
                       f"{unreadable} unreadable")

    # Reports
    by_basin_year = pd.DataFrame(basin_year)
    by_basin_year.to_csv(os.path.join(reports_dir, 'nan_by_basin_year.csv'), index=False, float_format='%.3f')

    by_year = pd.DataFrame(year_rows)
    agg = by_basin_year.groupby('year').agg(
        pct_nan_10min_mean=('pct_nan_10min', 'mean'), pct_nan_10min_min=('pct_nan_10min', 'min'),
        pct_nan_10min_max=('pct_nan_10min', 'max'), pct_nan_hourly_mean=('pct_nan_hourly', 'mean'),
        pct_nan_hourly_min=('pct_nan_hourly', 'min'), pct_nan_hourly_max=('pct_nan_hourly', 'max')).reset_index()
    by_year = by_year.merge(agg, on='year')
    by_year.to_csv(os.path.join(reports_dir, 'nan_by_year.csv'), index=False, float_format='%.3f')

    by_basin = by_basin_year.groupby('gauge_id')[['n_steps_10min', 'n_nan_10min', 'n_hours', 'n_nan_hourly',
                                                  'n_partial_coverage_10min']].sum().reset_index()
    by_basin['pct_nan_10min'] = 100 * by_basin['n_nan_10min'] / by_basin['n_steps_10min']
    by_basin['pct_nan_hourly'] = 100 * by_basin['n_nan_hourly'] / by_basin['n_hours']
    by_basin = by_basin.merge(coverage_df[['gauge_id', 'in_domain_frac']], on='gauge_id')
    by_basin.to_csv(os.path.join(reports_dir, 'nan_by_basin.csv'), index=False, float_format='%.3f')

    pd.DataFrame({'date': pd.DatetimeIndex(missing_all).strftime('%Y-%m-%d %H:%M:%S')}).to_csv(
        os.path.join(reports_dir, 'missing_stamps.csv'), index=False)
    plot_nan_heatmap(by_basin_year, product, os.path.join(reports_dir, 'nan_heatmap_hourly.png'))
    print(by_year[['year', 'n_files_found', 'n_missing_files', 'n_unreadable_files',
                   'pct_nan_hourly_mean']].to_string(index=False))

    if wettest[1] is not None and wettest[0] > 0:
        window = hour_window(wettest[1])
        if archives and any(index.get(s) is _FROM_ARCHIVE for s in window):
            index = fetch_grids_from_archives(archives, pcfg['file_regex'], window, grid.n, threshold)
        map_hour(product, wettest[1], index, grid, shapes_itm, weights, threshold, reports_dir,
                 config.get('basemap_file', DEFAULT_BASEMAP))
    print(f"[{product}] series in {out_root}; reports in {reports_dir}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Basin-average 10-min + hourly rain from the IMS radar grids.")
    parser.add_argument("--config", type=str, default="configs/model2/rain_INCA_preprocessing.yml")
    parser.add_argument("--product", type=str, default="all",
                        help="A product name from inca_products in the config (e.g. rainmaps, composite) or 'all'.")
    parser.add_argument("--map-hour", type=str, default=None,
                        help="Only map one hour: its END time in UTC, e.g. '2020-01-08 10:00'. No series written.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    names = list(cfg['inca_products']) if args.product == 'all' else [args.product]
    for name in names:
        if args.map_hour:
            run_map_hour(cfg, name, args.map_hour)
        else:
            process_product(cfg, name)
