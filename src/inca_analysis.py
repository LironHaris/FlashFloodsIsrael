"""
Module: inca_analysis.py
Description: Analysis of the IMS radar ("INCA") rain grids.
  1. plot_hour_map: one fixed-format hourly rain map, so every map made from now on looks the same.
  2. compare_products: is one product (e.g. the unified INCA_RAIN_ARCHIVE) the same data as others
     (RainMaps level 85, COMPOSITE)? Availability, basin-series values and raw grids, per year.

plot_hour_map draws, for one clock hour (e.g. 09:00-10:00 UTC = the six 10-min grids stamped 09:10 .. 10:00):
  - main map: hourly rain (mm), country borders (grey), basins (red), the hydrometric stations (basin outlets)
    with rain numbered as in the side list; zoomed to the basins;
  - inset: the whole radar grid (561 x 561 km, dashed), the radar location, the outline of cells with a valid
    value in that hour (radar coverage) and the extent of the main map;
  - side list: stations with rain in the hour (basin-average radar rain, mm), wettest first.
Also writes <png>_stations.csv with every basin (mean, max cell, number of valid 10-min steps).

Settings: configs/model2/rain_INCA_preprocessing.yml (same file as src/rain_INCA_preprocessing.py) plus
station_attributes_file (gauge_id, gauge_name, gauge_lat, gauge_lon).

Run (h2o):
  python src/inca_analysis.py --product composite --hour '2020-01-08 09:00'          # --hour = START of the hour
  python src/inca_analysis.py --product rainmaps --hour '2020-01-08 09:00' '2020-11-04 21:00'
Product comparison (after rain_INCA_preprocessing.py has run for every product involved):
  python src/inca_analysis.py --compare                       # inca_archive vs rainmaps and composite
  python src/inca_analysis.py --compare --new inca_archive --refs rainmaps composite --grid-samples 5
  -> <inca_reports_dir>/compare/: compare_<ref>_availability_by_year.csv, compare_<ref>_by_year.csv,
     compare_<ref>_by_basin.csv, compare_<ref>_grid_samples.csv, compare_summary.png
Layout test with one local 10-min file (repeated six times):
  python src/inca_analysis.py --config <cfg> --product rainmaps --hour '2010-01-17 18:00' --sample-file <RM...asc.gz>
"""

import os
import argparse

import numpy as np
import pandas as pd

import re
from concurrent.futures import ProcessPoolExecutor

from rain_INCA_preprocessing import (load_config, prepare, index_product, fetch_grids_from_archives,
                                     read_rain_grid, basin_stats, to_hourly, hour_window, ITM, STEP,
                                     STEPS_PER_HOUR, DEFAULT_BASEMAP)

DEFAULT_STATIONS = './data/raw/static/attributes_other_il.csv'
RAIN_LIST_MIN_MM = 0.05          # stations listed when their basin-average hourly rain is above this
MAX_LISTED = 60                  # rows in the side list (2 columns x 30); the rest -> "+N more"


# --------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------
def load_hour_grids(config, product, hour_end, grid, sample_file=None):
    """The six 10-min grids of the hour ending at hour_end (None = missing)."""
    threshold = float(config.get('rain_threshold_mm') or 0)
    stamps = hour_window(hour_end)
    if sample_file:
        arr = read_rain_grid(sample_file, grid.n, threshold)
        return [arr.copy() if arr is not None else None for _ in stamps]
    pcfg = config['inca_products'][product]
    day_dir = (hour_end - STEP).strftime('%Y/%m/%d')          # fast path for the YYYY/MM/DD layout
    index, _, _, archives = index_product(pcfg, only_subdir=day_dir)
    if not any(s in index for s in stamps):
        index, _, _, archives = index_product(pcfg, years=((hour_end - STEP).year, hour_end.year))
    if archives and not any(s in index for s in stamps):
        print(f"[{product}] reading the hour from {len(archives)} compressed archive(s) ...")
        index = fetch_grids_from_archives(archives, pcfg['file_regex'], stamps, grid.n, threshold)
    return [read_rain_grid(index.get(s), grid.n, threshold) for s in stamps]


def load_stations(path, shapes_itm):
    """gauge_id, name, outlet x/y in ITM for the basins in shapes_itm (outlet = gauge point)."""
    import geopandas as gpd
    df = pd.read_csv(path)[['gauge_id', 'gauge_name', 'gauge_lat', 'gauge_lon']]
    df = shapes_itm[['gauge_id']].merge(df, on='gauge_id', how='left')
    pts = gpd.GeoSeries(gpd.points_from_xy(df['gauge_lon'], df['gauge_lat']), crs='EPSG:4326').to_crs(ITM)
    df['x'], df['y'] = pts.x.to_numpy(), pts.y.to_numpy()
    df['gauge_name'] = df['gauge_name'].fillna('').astype(str).str.strip().str.title()
    return df


def hour_basin_table(grids, weights, stations):
    """Per basin: hourly mean (NaN unless 6/6 steps), max cell over the hour's sum, n valid steps."""
    stats = np.stack([basin_stats(g, weights) if g is not None
                      else np.full((len(weights), 3), np.nan, dtype=np.float32) for g in grids])
    hourly, n_valid, _ = to_hourly(stats)
    found = [g for g in grids if g is not None]
    total = np.sum(np.stack(found), axis=0) if found else None
    max_cell = [float(np.nanmax(total.ravel()[w['idx']])) if total is not None and w['idx'].size else np.nan
                for w in weights]
    table = pd.DataFrame({'gauge_id': [w['gauge_id'] for w in weights], 'mean_rain_mm': hourly[0],
                          'max_cell_mm': max_cell, 'n_valid_10min': n_valid[0]})
    return stations.merge(table, on='gauge_id'), total, len(found)


# --------------------------------------------------------------------------------
# The fixed-format figure
# --------------------------------------------------------------------------------
def plot_hour_map(grids, hour_end, product, grid, shapes_itm, weights, stations, out_png,
                  basemap_file=DEFAULT_BASEMAP, note=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import geopandas as gpd

    table, total, n_found = hour_basin_table(grids, weights, stations)
    os.makedirs(os.path.dirname(out_png) or '.', exist_ok=True)
    table.drop(columns=['x', 'y']).to_csv(out_png[:-4] + '_stations.csv', index=False, float_format='%.3f')
    if total is None:
        print(f"[WARNING] {product}: no readable file for {hour_end - pd.Timedelta('1h')} - {hour_end}: no map")
        return None

    wet = table[table['mean_rain_mm'] > RAIN_LIST_MIN_MM].sort_values('mean_rain_mm', ascending=False)
    wet = wet.reset_index(drop=True)
    wet.insert(0, 'no', np.arange(1, len(wet) + 1))
    n_incomplete = int((table['n_valid_10min'] < STEPS_PER_HOUR).sum())
    borders = gpd.read_file(basemap_file).to_crs(ITM) if basemap_file and os.path.exists(basemap_file) else None

    fig = plt.figure(figsize=(15, 11))
    ax = fig.add_axes([0.02, 0.04, 0.27, 0.86])        # main map (equal aspect: ~0.25 of the width)
    cax = fig.add_axes([0.295, 0.50, 0.010, 0.38])
    ins = fig.add_axes([0.34, 0.05, 0.27, 0.33])       # whole radar grid
    tax = fig.add_axes([0.63, 0.04, 0.36, 0.86])       # station list
    tax.axis('off')

    # main map
    vmax = max(float(np.nanpercentile(total[total > 0], 99.5)) if (total > 0).any() else 1.0, 1.0)
    im = ax.imshow(np.where(total > 0, total, np.nan), extent=grid.extent, origin='upper', cmap='Blues',
                   vmin=0, vmax=vmax, interpolation='nearest')
    if borders is not None:
        borders.boundary.plot(ax=ax, color='grey', linewidth=0.6)
    shapes_itm.boundary.plot(ax=ax, color='red', linewidth=0.5)
    ax.scatter(stations['x'], stations['y'], s=4, color='black', zorder=3)
    for _, r in wet.iterrows():
        ax.annotate(str(r['no']), (r['x'], r['y']), xytext=(3, 3), textcoords='offset points', fontsize=6.5,
                    fontweight='bold', zorder=4,
                    bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.7))
    minx, miny, maxx, maxy = shapes_itm.total_bounds
    pad = 20000
    view = (minx - pad, maxx + pad, miny - pad, maxy + pad)
    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, cax=cax, label='mm in the hour')

    # inset: whole radar grid and coverage
    valid = ~np.isnan(np.stack([g for g in grids if g is not None])).any(axis=0)
    ins.imshow(np.where(total > 0, total, np.nan), extent=grid.extent, origin='upper', cmap='Blues',
               vmin=0, vmax=vmax, interpolation='nearest')
    if borders is not None:
        borders.boundary.plot(ax=ins, color='grey', linewidth=0.4)
    ys = grid.centres(np.arange(grid.n), np.zeros(grid.n))[1]
    if valid.all():
        ins.add_patch(Rectangle((grid.extent[0], grid.extent[2]), grid.n * grid.cell, grid.n * grid.cell,
                                fill=False, ec='green', lw=1.2, label='valid data (whole grid)'))
    else:
        ins.contour(np.arange(grid.n) * grid.cell + grid.west + grid.cell / 2, ys, valid.astype(float),
                    levels=[0.5], colors='green', linewidths=1.0)
        ins.plot([], [], color='green', label='valid data')
    ins.add_patch(Rectangle((grid.extent[0], grid.extent[2]), grid.n * grid.cell, grid.n * grid.cell,
                            fill=False, ec='black', ls='--', lw=0.8, label=f'radar grid {grid.n} km'))
    ins.add_patch(Rectangle((view[0], view[2]), view[1] - view[0], view[3] - view[2],
                            fill=False, ec='red', lw=0.8, label='main map'))
    ins.plot(grid.xc, grid.yc, marker='^', color='black', ms=6, ls='none', label='radar (Beit Dagan)')
    margin = 15000
    ins.set_xlim(min(grid.extent[0], view[0]) - margin, max(grid.extent[1], view[1]) + margin)
    ins.set_ylim(min(grid.extent[2], view[2]) - margin, max(grid.extent[3], view[3]) + margin)
    ins.set_xticks([])
    ins.set_yticks([])
    ins.set_title('Radar coverage', fontsize=10, loc='left')
    ins.legend(loc='lower left', bbox_to_anchor=(0, 1.08), fontsize=8, frameon=False, ncol=1)

    # side list
    start = hour_end - pd.Timedelta('1h')
    tax.text(0, 1.0, f"Stations with rain in this hour ({len(wet)} of {len(table)})", fontsize=11,
             fontweight='bold', va='top')
    tax.text(0, 0.975, f"basin-average radar rain > {RAIN_LIST_MIN_MM} mm, complete hours only",
             fontsize=8, color='dimgrey', va='top')
    shown = wet.head(MAX_LISTED)
    per_col = 30
    for i, r in shown.iterrows():
        col, row = divmod(i, per_col)
        x0, y0 = col * 0.52, 0.94 - row * 0.03
        name = r['gauge_name'] if len(r['gauge_name']) <= 22 else r['gauge_name'][:21] + '…'
        tax.text(x0, y0, f"{r['no']:>2}", fontsize=8, fontweight='bold', va='top', family='monospace')
        tax.text(x0 + 0.05, y0, f"{r['gauge_id']}  {name}", fontsize=7.5, va='top')
        tax.text(x0 + 0.49, y0, f"{r['mean_rain_mm']:.1f}", fontsize=8, va='top', ha='right', family='monospace')
    if len(wet) > MAX_LISTED:
        tax.text(0, 0.94 - per_col * 0.03, f"+{len(wet) - MAX_LISTED} more (see _stations.csv)", fontsize=8,
                 va='top', color='dimgrey')
    if len(wet) == 0:
        tax.text(0, 0.93, "no station with rain", fontsize=9, va='top')
    foot = (f"{n_incomplete} basins with an incomplete hour (NaN, not listed)" if n_incomplete
            else "all basins have a complete hour (6/6 steps)")
    tax.text(0, 0.0, foot, fontsize=8, color='dimgrey')

    fig.suptitle(f"{product}: rain {start:%Y-%m-%d %H:%M}\u2013{hour_end:%H:%M} UTC (mm)", fontsize=14,
                 x=0.03, ha='left', y=0.975)
    sub = f"{n_found}/{STEPS_PER_HOUR} 10-min files \u00b7 basins in red \u00b7 ITM (EPSG:2039)"
    if note:
        sub += f" \u00b7 {note}"
    fig.text(0.03, 0.925, sub, fontsize=9, color='dimgrey')
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png}  ({len(wet)} stations with rain)")
    return out_png


# --------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------
# --------------------------------------------------------------------------------
# Product comparison
# --------------------------------------------------------------------------------
IDENTICAL_MM = 1e-4              # |difference| below this (mm / 10 min) counts as identical


def _read_series(series_root, product, gauge_id):
    path = os.path.join(series_root, product, '10min', f'{gauge_id}.csv')
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, usecols=['date', 'mean_rain'])
    return pd.Series(df['mean_rain'].to_numpy(float), index=pd.to_datetime(df['date']), name=product)


class _Acc:
    """Running sums for identical share, correlation, sum ratio and MAE of paired values."""
    def __init__(self):
        self.n = self.same = self.n_wet = self.same_wet = 0
        self.sx = self.sy = self.sxx = self.syy = self.sxy = self.sad = 0.0

    def add(self, x, y):
        self.n += x.size
        eq, wet = np.abs(x - y) < IDENTICAL_MM, (x > 0) | (y > 0)
        self.same += int(eq.sum())
        self.n_wet += int(wet.sum()); self.same_wet += int((eq & wet).sum())
        self.sx += x.sum(); self.sy += y.sum(); self.sxx += (x * x).sum(); self.syy += (y * y).sum()
        self.sxy += (x * y).sum(); self.sad += np.abs(x - y).sum()

    def row(self):
        if self.n == 0:
            return dict(n_pairs=0, pct_identical=np.nan, n_wet_pairs=0, pct_identical_wet=np.nan, corr=np.nan, sum_new=np.nan, sum_ref=np.nan,
                        ratio_new_to_ref=np.nan, mae_mm=np.nan)
        cov = self.sxy - self.sx * self.sy / self.n
        vx, vy = self.sxx - self.sx ** 2 / self.n, self.syy - self.sy ** 2 / self.n
        corr = cov / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan
        return dict(n_pairs=self.n, pct_identical=100 * self.same / self.n, n_wet_pairs=self.n_wet,
                    pct_identical_wet=100 * self.same_wet / self.n_wet if self.n_wet else np.nan, corr=corr,
                    sum_new=self.sx, sum_ref=self.sy,
                    ratio_new_to_ref=self.sx / self.sy if self.sy > 0 else np.nan, mae_mm=self.sad / self.n)


def _fetch_year(args):
    archives, regex, stamps, n, threshold = args
    return fetch_grids_from_archives(archives, regex, stamps, n, threshold)


def load_grids(config, product, stamps, n, threshold, n_workers=4):
    """{stamp: raw grid} for the given stamps of a product (day-folder look-up; compressed archives per year)."""
    pcfg = config['inca_products'][product]
    found, archives = {}, []
    by_day = {}
    for s in stamps:
        by_day.setdefault((s - STEP).strftime('%Y/%m/%d'), []).append(s)
    for day, day_stamps in by_day.items():
        index, _, _, arch = index_product(pcfg, only_subdir=day)
        archives = archives or arch
        for s in day_stamps:
            if s in index:
                g = read_rain_grid(index[s], n, threshold)
                if g is not None:
                    found[s] = g
    rest = [s for s in stamps if s not in found]
    if rest and archives:
        jobs = []
        for y in sorted({s.year for s in rest}):
            arch_y = [a for a in archives if re.match(rf'{y}\D', os.path.basename(a))] or archives
            jobs.append((arch_y, pcfg['file_regex'], [s for s in rest if s.year == y], n, threshold))
        print(f"[{product}] reading {len(rest)} grids from compressed archives ({len(jobs)} year(s)) ...")
        with ProcessPoolExecutor(max_workers=max(1, min(n_workers, len(jobs)))) as pool:
            for part in pool.map(_fetch_year, jobs):
                found.update(part)
    return found


def compare_products(config, new='inca_archive', refs=('rainmaps', 'composite'), n_grid_samples=5):
    """Compare product `new` with each product in `refs`; writes CSVs + one PNG to <inca_reports_dir>/compare/."""
    import geopandas as gpd
    series_root, reports_root = config['processed_inca_rain_dir'], config['inca_reports_dir']
    out_dir = os.path.join(reports_root, 'compare')
    os.makedirs(out_dir, exist_ok=True)
    threshold = float(config.get('rain_threshold_mm') or 0)
    n = int(config.get('radar_grid_size', 561))
    n_workers = int(config.get('num_workers') or 4)
    gauge_ids = sorted(gpd.read_file(config['basin_shapes_file'])['gauge_id'])
    summary = {}

    for ref in refs:
        print(f"\n=== {new} vs {ref} ===")
        by_year_acc, by_basin_rows, avail = {}, [], None
        wet_new = None                                   # per stamp: sum over basins of the new mean (common stamps)
        for gid in gauge_ids:
            a, b = _read_series(series_root, new, gid), _read_series(series_root, ref, gid)
            if a is None or b is None:
                continue
            if avail is None:                            # NaN is file-level (same in every basin): one basin is enough
                both_idx = a.index.union(b.index)
                av = pd.DataFrame({'new': a.reindex(both_idx).notna(), 'ref': b.reindex(both_idx).notna()})
                av['both'], av['new_only'], av['ref_only'] = av['new'] & av['ref'], av['new'] & ~av['ref'], \
                    av['ref'] & ~av['new']
                av['year'] = (both_idx - STEP).year
                avail = av.groupby('year').agg(
                    n_stamps=('new', 'size'), n_new=('new', 'sum'), n_ref=('ref', 'sum'), n_both=('both', 'sum'),
                    n_new_only=('new_only', 'sum'), n_ref_only=('ref_only', 'sum')).reset_index()
                for c in ('new', 'ref'):
                    avail[f'pct_missing_{c}'] = 100 * (1 - avail[f'n_{c}'] / avail['n_stamps'])
            pair = pd.concat([a, b], axis=1, join='inner').dropna()
            pair.columns = ['new', 'ref']
            if pair.empty:
                continue
            acc = _Acc(); acc.add(pair['new'].to_numpy(), pair['ref'].to_numpy())
            by_basin_rows.append(dict(gauge_id=gid, **acc.row()))
            years = (pair.index - STEP).year
            for y, grp in pair.groupby(years):
                by_year_acc.setdefault(y, _Acc()).add(grp['new'].to_numpy(), grp['ref'].to_numpy())
            wet_new = pair['new'] if wet_new is None else wet_new.add(pair['new'], fill_value=0)

        if avail is None:
            print(f"  no series found for both {new} and {ref} under {series_root}: skipped")
            continue
        by_year = pd.DataFrame([dict(year=y, **acc.row()) for y, acc in sorted(by_year_acc.items())])
        avail.to_csv(os.path.join(out_dir, f'compare_{ref}_availability_by_year.csv'), index=False, float_format='%.3f')
        by_year.to_csv(os.path.join(out_dir, f'compare_{ref}_by_year.csv'), index=False, float_format='%.5f')
        pd.DataFrame(by_basin_rows).to_csv(os.path.join(out_dir, f'compare_{ref}_by_basin.csv'), index=False,
                                           float_format='%.5f')

        # Raw-grid spot check: the wettest common stamps of each year
        samples = []
        if wet_new is not None and n_grid_samples > 0:
            wet = wet_new[wet_new > 0]
            picks = wet.groupby((wet.index - STEP).year).nlargest(n_grid_samples)
            stamps = sorted(picks.index.get_level_values(-1))
            ga = load_grids(config, new, stamps, n, threshold, n_workers)
            gb = load_grids(config, ref, stamps, n, threshold, n_workers)
            for s in stamps:
                if s not in ga or s not in gb:
                    samples.append(dict(date=s, read_ok=False)); continue
                x, y = ga[s], gb[s]
                ok = ~np.isnan(x) & ~np.isnan(y)
                d = np.abs(x[ok] - y[ok])
                samples.append(dict(date=s, read_ok=True, max_abs_diff_mm=d.max(),
                                    pct_identical_cells=100 * (d < IDENTICAL_MM).mean(),
                                    grid_sum_new=x[ok].sum(), grid_sum_ref=y[ok].sum(),
                                    n_nan_new=int(np.isnan(x).sum()), n_nan_ref=int(np.isnan(y).sum())))
        pd.DataFrame(samples).to_csv(os.path.join(out_dir, f'compare_{ref}_grid_samples.csv'), index=False,
                                     float_format='%.4f')
        summary[ref] = (avail, by_year)
        cols = ['year', 'n_pairs', 'pct_identical', 'pct_identical_wet', 'corr', 'ratio_new_to_ref']
        print(avail[['year', 'n_stamps', 'pct_missing_new', 'pct_missing_ref', 'n_new_only', 'n_ref_only']]
              .round(2).to_string(index=False))
        print(by_year[cols].round(4).to_string(index=False) if len(by_year) else '  no common stamps')
        if samples:
            sdf = pd.DataFrame(samples)
            ok = sdf[sdf['read_ok']]
            print(f"  grid spot check: {len(ok)}/{len(sdf)} stamps read; "
                  f"identical cells {ok['pct_identical_cells'].min():.2f}-{ok['pct_identical_cells'].max():.2f}%, "
                  f"max |diff| {ok['max_abs_diff_mm'].max():.4f} mm" if len(ok) else "  grid spot check: none read")

    if summary:
        _plot_compare_summary(new, summary, os.path.join(out_dir, 'compare_summary.png'))
    print(f"\nComparison written to {out_dir}")


def _plot_compare_summary(new, summary, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'rainmaps': '#1f77b4', 'composite': '#d62728'}
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    first = next(iter(summary.values()))[0]
    axes[0].plot(first['year'], first['pct_missing_new'], 'k-o', label=new)
    for ref, (avail, by_year) in summary.items():
        c = colors.get(ref)
        axes[0].plot(avail['year'], avail['pct_missing_ref'], '-o', color=c, label=ref)
        if len(by_year):
            axes[1].plot(by_year['year'], by_year['pct_identical_wet'], '-o', color=c, label=f'{new} vs {ref}')
            axes[2].plot(by_year['year'], by_year['ratio_new_to_ref'], '-o', color=c, label=f'{new} / {ref}')
    axes[0].set_ylabel('% 10-min stamps missing'); axes[0].set_ylim(-3, 103)
    axes[1].set_ylabel('% identical values\n(basin 10-min, wet steps)'); axes[1].set_ylim(-3, 103)
    axes[2].set_ylabel('rain sum ratio'); axes[2].axhline(1, color='grey', lw=0.8, ls='--')
    axes[2].set_xlabel('year (UTC)')
    axes[2].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(fontsize=9, loc='best')
    fig.suptitle(f'{new} compared with ' + ', '.join(summary), fontsize=13)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Fixed-format hourly radar rain maps.")
    parser.add_argument("--config", default="configs/model2/rain_INCA_preprocessing.yml")
    parser.add_argument("--product", default="composite", help="rainmaps | composite (a key of inca_products)")
    parser.add_argument("--hour", nargs='+', default=None,
                        help="START of each hour in UTC, e.g. '2020-01-08 09:00' (= rain 09:00-10:00)")
    parser.add_argument("--out", default=None, help="Output PNG (single hour only). Default: reports/<product>/maps/")
    parser.add_argument("--sample-file", default=None, help="Layout test: build the hour from this one file")
    parser.add_argument("--compare", action='store_true', help="Compare products instead of drawing maps")
    parser.add_argument("--new", default='inca_archive', help="--compare: product to test")
    parser.add_argument("--refs", nargs='+', default=['rainmaps', 'composite'], help="--compare: reference products")
    parser.add_argument("--grid-samples", type=int, default=5, help="--compare: raw grids checked per year (0 = none)")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.compare:
        compare_products(config, args.new, args.refs, args.grid_samples)
        return
    if not args.hour:
        parser.error("--hour is required (or use --compare)")
    _, _, reports_dir, grid, shapes_itm, weights, _ = prepare(config, args.product)
    stations = load_stations(config.get('station_attributes_file', DEFAULT_STATIONS), shapes_itm)
    for h in args.hour:
        hour_end = pd.Timestamp(h).floor('h') + pd.Timedelta('1h')
        grids = load_hour_grids(config, args.product, hour_end, grid, args.sample_file)
        out = args.out if (args.out and len(args.hour) == 1) else os.path.join(
            reports_dir, 'maps', f"hour_{args.product}_{hour_end - pd.Timedelta('1h'):%Y%m%d_%H%M}.png")
        note = "TEST: one 10-min file repeated" if args.sample_file else None
        plot_hour_map(grids, hour_end, args.product, grid, shapes_itm, weights, stations, out,
                      config.get('basemap_file', DEFAULT_BASEMAP), note)


if __name__ == "__main__":
    main()
