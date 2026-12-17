"""
Module: plot_hydrographs.py
Description: Static Visualization Engine for Multi-Horizon EA-LSTM Flood Forecasting.
             Parses evaluation reports to render fixed-size Matplotlib hydrograph
             and analytics figures consumed by test.py and callable standalone
             for targeted storm event inspection.
"""

import argparse
import os
import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

import find_flood_events as ffe


LEAD_COLORS = {0: '#2b8cbe', 1: '#8856a7', 2: '#cb181d', 3: '#86592d', 6: '#cb181d', 12: '#86592d', 24: '#f16913'}
LEAD_STYLES = {0: '-',       1: '--',      2: '--',      3: ':',       6: '--',      12: ':',      24: ':'}
# Keyed by threshold label (find_flood_events.threshold_label, e.g. '2yr',
# 'sq0.1') for an exact match, falling back to the threshold TYPE
# ('return_period'/'specific_discharge') for any label without its own entry.
THRESHOLD_COLORS = {
    '2yr': '#238b45', '5yr': '#238b45', '10yr': '#ef3b2c', '20yr': '#990000', '30yr': '#67000d',
    'return_period': '#238b45', 'specific_discharge': '#08519c',
}


def load_config(yaml_path):
    """Load YAML configuration variables safely."""
    with open(yaml_path, 'r', encoding='utf-8') as file:
        return yaml.safe_load(file)


def _get_exp_dir(config):
    run_dir = config.get('run_dir', './runs/')
    return os.path.join(run_dir, config['experiment_name'])


def _save_figure(fig, exp_dir, filename):
    """Save a figure into {exp_dir}/hydrograph_plots/ and return the output path."""
    plots_dir = os.path.join(exp_dir, "hydrograph_plots")
    os.makedirs(plots_dir, exist_ok=True)
    out_path = os.path.join(plots_dir, filename)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    return out_path


def _safe_xlim(start, end):
    """
    Widens a (start, end) x-axis bound when they're equal (a single-timestamp
    window - e.g. a one-hour exceedance event with no buffer padding).
    matplotlib's set_xlim falls back to expanding identical low/high values by
    ~0.1% of their absolute numeric value when they're equal; for date-ordinal
    floats that magnitude is years, not hours, which is what produced the
    Locator.MAXTICKS blowup this guards against. A fixed +/-30min margin keeps
    a degenerate single-point window visually sane instead.
    """
    if start == end:
        return start - pd.Timedelta(minutes=30), end + pd.Timedelta(minutes=30)
    return start, end


# config-path tuple -> {gauge_id: name} / {gauge_id: area_km2}, read once per process
_BASIN_NAMES = {}
_BASIN_AREAS = {}
BASIN_NAMES_FILE = 'attributes_other_il.csv'  # inside config['raw_static_dir'], has gauge_name


def basin_title(basin_id, config):
    """
    'Basin il_31163 (DALIYOT - BET ZAYDA ROAD, 104.2 km²)' for hydrograph titles.
    Name: gauge_name from raw_static_dir/attributes_other_il.csv. Area: the same
    static_attributes_file area the specific-discharge (sq) thresholds use
    (find_flood_events.load_basin_area_map). Either part is left out if missing.
    """
    names_path = os.path.join(config.get('raw_static_dir', ''), BASIN_NAMES_FILE)
    if names_path not in _BASIN_NAMES:
        _BASIN_NAMES[names_path] = {}
        if os.path.exists(names_path):
            names_df = pd.read_csv(names_path, usecols=['gauge_id', 'gauge_name'], dtype=str)
            _BASIN_NAMES[names_path] = dict(zip(names_df['gauge_id'], names_df['gauge_name'].str.strip()))
    area_path = config.get('static_attributes_file', '')
    if area_path not in _BASIN_AREAS:
        _BASIN_AREAS[area_path] = ffe.load_basin_area_map(config) if os.path.exists(area_path) else {}

    name = _BASIN_NAMES[names_path].get(basin_id)
    area = _BASIN_AREAS[area_path].get(basin_id)
    parts = []
    if isinstance(name, str) and name:
        parts.append(name)
    if area is not None and pd.notna(area):
        parts.append(f"{float(area):.1f} km²")
    return f"Basin {basin_id}" + (f" ({', '.join(parts)})" if parts else "")


def format_event_time_axis(ax):
    """Storm-window time axis: a labeled tick + gridline every 2 hours and an
    unlabeled, lighter gridline at every hour in between."""
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %Hh'))
    ax.xaxis.set_minor_locator(mdates.HourLocator(interval=1))
    ax.grid(True, which='minor', axis='x', linestyle=':', alpha=0.3, color='#b0b0b0')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')


# NSE CDF plots only: legend positions tried in order (bottom right first).
NSE_CDF_LEGEND_LOCATIONS = ('lower right', 'upper left', 'lower left', 'upper right', 'center right', 'center left')


def place_legend_avoiding_lines(ax, preferred=NSE_CDF_LEGEND_LOCATIONS, **legend_kwargs):
    """
    For the NSE CDF plots: legend at the first location in `preferred` (default
    bottom right) whose box covers none of the plotted lines; if every location
    covers some, the one covering the fewest. Lines are sampled every ~2 px on
    screen (so a segment crossing the box counts even without a vertex inside
    it), and only their visible part inside the axes is considered.
    Returns the legend.
    """
    renderer = ax.figure.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    samples = []
    for line in ax.get_lines():
        xy = np.asarray(line.get_xydata(), dtype=float)
        if len(xy) == 0:
            continue
        pts = line.get_transform().transform(xy)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) == 1:
            samples.append(pts)
        for a, b in zip(pts[:-1], pts[1:]):
            n = max(2, int(np.hypot(*(b - a)) / 2) + 1)
            samples.append(a + np.linspace(0, 1, n)[:, None] * (b - a))
    points = np.vstack(samples) if samples else np.empty((0, 2))
    points = points[(points[:, 0] >= axes_box.x0) & (points[:, 0] <= axes_box.x1)
                    & (points[:, 1] >= axes_box.y0) & (points[:, 1] <= axes_box.y1)]

    best_loc, best_count = preferred[0], None
    for loc in preferred:
        legend = ax.legend(loc=loc, **legend_kwargs)
        box = legend.get_window_extent(renderer)
        count = int(((points[:, 0] >= box.x0) & (points[:, 0] <= box.x1)
                     & (points[:, 1] >= box.y0) & (points[:, 1] <= box.y1)).sum())
        if count == 0:
            return legend
        if best_count is None or count < best_count:
            best_loc, best_count = loc, count
    return ax.legend(loc=best_loc, **legend_kwargs)


def shade_core_window(ax, core_start, core_end):
    """Grey band behind the lines over the event's core window, with a legend entry."""
    start, end = _safe_xlim(pd.to_datetime(core_start), pd.to_datetime(core_end))
    ax.axvspan(start, end, color='#7f7f7f', alpha=0.25, zorder=0, linewidth=0, label='Core event window')


def load_basin_rain_series(basin, config):
    """
    Physical (mm/h) hourly rain series for a basin, for use as a hydrograph
    rain overlay. The processed timeseries holds raw rain (normalization is
    applied on the fly at training time - see normalization.py), so
    hourly_precipitation is used as-is.

    Transition guard: raw rain is never negative, so negative values mean the
    CSV is still from the old pipeline that baked a z-score into it. Then the
    old availability report's hourly_precipitation_mean/std (if still present)
    reverse it as before (rain_mm = z * std + mean); otherwise None is returned
    - no rain overlay rather than a wrong one.

    Returns a DataFrame with ['timestamp', 'rain_mm'], or None if the basin
    has no processed file.
    """
    processed_path = os.path.join(config['processed_timeseries_dir'], f'{basin}.csv')
    if not os.path.exists(processed_path):
        return None

    df = pd.read_csv(processed_path, usecols=['date', 'hourly_precipitation'])
    df['timestamp'] = pd.to_datetime(df['date'])
    df['rain_mm'] = df['hourly_precipitation']

    if (df['hourly_precipitation'] < -1e-6).any():  # beyond float round-off
        report_path = config.get('availability_report_file')
        report = pd.read_csv(report_path).set_index('gauge_id') if report_path and os.path.exists(report_path) else None
        if report is None or basin not in report.index or 'hourly_precipitation_std' not in report.columns:
            print(f"[Warning] {basin}: processed rain looks z-scored (negative values) and no "
                  f"normalization stats are available to reverse it - re-run "
                  f"preprocess_dynamic_data.py. Skipping the rain overlay.")
            return None
        print(f"[Warning] {basin}: processed rain looks z-scored (old pipeline) - de-normalizing "
              f"with the availability report's stats. Re-run preprocess_dynamic_data.py.")
        df['rain_mm'] = (df['hourly_precipitation'] * report.loc[basin, 'hourly_precipitation_std']
                         + report.loc[basin, 'hourly_precipitation_mean'])

    return df[['timestamp', 'rain_mm']]


def add_rain_overlay(ax, timestamps, rain_values):
    """
    Draws an hourly rain-intensity hyetograph on an inverted secondary y-axis
    (0 at top, bars hanging downward) - standard combined hydrograph/hyetograph
    layout. Bars are scaled to occupy roughly the top quarter of the axis so
    the discharge line underneath stays clearly readable. Returns the twin
    axis so callers can merge its legend handles with the primary axis's.
    """
    ax2 = ax.twinx()
    bar_width = 1 / 24  # 1 hour, in matplotlib date units (days)
    ax2.bar(timestamps, rain_values, width=bar_width, color='#f4a460',
             alpha=0.7, label='Rain (basin mean)', align='center')

    max_rain = np.nanmax(rain_values) if len(rain_values) else 0
    top_limit = max(max_rain * 4, 1.0) if np.isfinite(max_rain) else 1.0
    ax2.set_ylim(top_limit, 0)
    ax2.set_ylabel('Rain intensity (mm/h)', fontsize=10.5, labelpad=8)
    return ax2


def _build_hydrograph_figure(plot_df, title, config, hourly_xticks=False, xlim=None, core_window=None):
    """
    Shared Matplotlib figure builder for hydrograph functions.
    Fixed-size canvas (12 x 6.5 in @ 150 dpi).
    Threshold bars drawn are exactly config['shown_threshold_bars'] (falling
    back to return_periods_years if unset, matching pre-existing behavior for
    configs that don't set the new key) - see find_flood_events.normalize_threshold_specs.
    hourly_xticks: if True, format the time axis for storm windows (labels every 2h,
    gridline every hour - format_event_time_axis).
    core_window: optional (core_start, core_end) - shaded as the event's core.
    xlim: optional (start, end) timestamps to fix the x-axis to explicitly.
    Without this, matplotlib autoscales the x-axis from the plotted data - which
    collapses to a degenerate (0, 1) numeric range when a window contains a
    single unique timestamp (e.g. a one-hour exceedance event with little/no
    buffer padding). hourly_xticks then tries to place ticks every 2 hours
    across that bogus range, blowing past Locator.MAXTICKS and rendering as a
    dense tick/gridline smear instead of a hydrograph. Passing the caller's own
    known window bounds sidesteps this regardless of how many rows fall inside.
    X-axis is target time (the real-world moment each value pertains to), not
    forecast-issuance time: a +{lead}h line's value at row timestamp t is a
    prediction FOR t+lead, so it's plotted at x=t+lead - matching the
    convention used by model_compare_test.py:plot_hydrograph_comparison, so
    every lead's line lands on the same real-world moment it actually
    predicts rather than the moment the forecast was made.
    """
    active_leads = config.get('forecast_lead_times', [0, 1, 2, 3])
    shown_specs = ffe.normalize_threshold_specs(
        config.get('shown_threshold_bars', config.get('return_periods_years', [2, 5, 10]))
    )

    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=150, facecolor="#fafafa")
    ax.set_facecolor("#ffffff")

    if xlim is not None:
        ax.set_xlim(*_safe_xlim(*xlim))

    ax.plot(plot_df['timestamp'], plot_df['actual_flow'],
            color='#1e1e1e', linewidth=2.0, label='Actual Streamflow')

    for lead in active_leads:
        col = f"pred_lead_{lead}h"
        if col in plot_df.columns:
            target_times = plot_df['timestamp'] + pd.Timedelta(hours=lead)
            ax.plot(target_times, plot_df[col],
                    color=LEAD_COLORS.get(lead, '#7f7f7f'),
                    linestyle=LEAD_STYLES.get(lead, '-'),
                    linewidth=1.4, alpha=0.85, label=f'+{lead}h Lead')

    # Threshold lines
    for spec in shown_specs:
        label = ffe.threshold_label(spec)
        thresh_col = ffe.threshold_column_name(spec)
        if thresh_col in plot_df.columns:
            thresh_val = float(plot_df[thresh_col].iloc[0])
            if thresh_val > 0:
                color = THRESHOLD_COLORS.get(label, THRESHOLD_COLORS.get(spec['type'], '#d9d9d9'))
                ax.axhline(y=thresh_val, color=color,
                           linestyle='-.', linewidth=2.2, alpha=1.0,
                           label=f'{label} ({thresh_val:.1f} m³/s)')

    if core_window is not None:
        shade_core_window(ax, *core_window)

    ax.set_title(title, fontsize=12, fontweight='bold', pad=15, color='#2c3e50')
    ax.set_xlabel('Time', fontsize=10.5, labelpad=8)
    ax.set_ylabel('Discharge (m³/s)', fontsize=10.5, labelpad=8)
    ax.grid(True, linestyle=':', alpha=0.5, color='#b0b0b0')

    if 'rain_mm' in plot_df.columns:
        ax2 = add_rain_overlay(ax, plot_df['timestamp'], plot_df['rain_mm'])
        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(handles1 + handles2, labels1 + labels2, loc='upper right',
                  frameon=True, facecolor='#ffffff', edgecolor='#e2e2e2', fontsize=9)
    else:
        ax.legend(loc='upper right', frameon=True, facecolor='#ffffff', edgecolor='#e2e2e2', fontsize=9)

    if hourly_xticks:
        format_event_time_axis(ax)

    fig.tight_layout()
    return fig


def plot_basin_storm_event(basin_id, start_window, end_window, config, label=None, event_idx=None,
                            output_experiment_name=None):
    """
    Fixed-size hydrograph for a targeted storm event window, with an hourly time axis.
    Loads the basin's visual_report CSV, applies visual_buffer_days padding,
    saves a PNG, and returns the figure. Returns None if data is missing or empty.
    label/event_idx: when both are given (e.g. 'TP'/'FN'/'FP' from
    compare_flood_events.py), they set the filename and a title suffix so
    real/predicted/matched events are distinguishable at a glance.
    output_experiment_name: when given, the PNG is saved under
    run_dir/output_experiment_name/ instead of alongside the report - lets a
    caller read an existing experiment's report without writing into that
    experiment's folder (e.g. plot_hydrographs.py's standalone --config-driven
    entry point pointing at a report from a different run). Every other
    caller (test.py, quick_test.py, model_compare_test.py) omits this, so the
    figure saves alongside the report exactly as before.
    """
    exp_dir = _get_exp_dir(config)
    report_path = os.path.join(exp_dir, "visualization_reports", f"visual_report_basin_{basin_id}.csv")

    if not os.path.exists(report_path):
        print(f"[ERROR] Visual report missing for basin {basin_id} at {report_path}. Run test.py first.")
        return None

    df = pd.read_csv(report_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    buffer_days = config.get('visual_buffer_days', 4)
    core_start  = pd.to_datetime(start_window)
    core_end    = pd.to_datetime(end_window)
    padded_start = max(core_start - pd.Timedelta(days=buffer_days), df['timestamp'].min())
    padded_end   = min(core_end   + pd.Timedelta(days=buffer_days), df['timestamp'].max())

    plot_df = df[(df['timestamp'] >= padded_start) & (df['timestamp'] <= padded_end)].reset_index(drop=True)

    if plot_df.empty:
        print(f"[ERROR] No data in window for basin {basin_id}.")
        return None

    title = (f"{basin_title(basin_id, config)} — Storm Event" + (f" [{label}]" if label else "") + "\n"
             f"Core: {core_start.strftime('%Y-%m-%d %H:%M')} → {core_end.strftime('%Y-%m-%d %H:%M')}")

    fig = _build_hydrograph_figure(plot_df, title, config, hourly_xticks=True,
                                    xlim=(padded_start, padded_end), core_window=(core_start, core_end))
    if event_idx is not None and label is not None:
        filename = f"hydrograph_{basin_id}_event{event_idx}_{label}.png"
    else:
        filename = f"hydrograph_basin_{basin_id}_storm.png"
    save_dir = (os.path.join(config.get('run_dir', './runs/'), output_experiment_name)
                if output_experiment_name else exp_dir)
    _save_figure(fig, save_dir, filename)
    return fig


def plot_basin_full_history(basin, df, config):
    """
    Fixed-size hydrograph for the full test period of a basin.
    Accepts an in-memory DataFrame (as produced by build_and_export_report in test.py).
    Saves a PNG and returns the figure.
    """
    title = f"Test Period — {basin_title(basin, config)}"
    fig = _build_hydrograph_figure(df, title, config)
    _save_figure(fig, _get_exp_dir(config), f"hydrograph_basin_{basin}_full.png")
    return fig


def plot_nse_cdf(lead, nse_values, config):
    """
    Empirical CDF of basin-level NSE for one lead time.
    X-axis starts at 0; median is marked with a dashed vertical line.
    Saves a PNG and returns the figure, or None if no valid values.
    """
    values = sorted([v for v in nse_values if v is not None and not np.isnan(v)])
    if not values:
        return None

    n = len(values)
    cdf_y = [(i + 1) / n for i in range(n)]
    median_nse = float(np.median(values))

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150, facecolor="#fafafa")
    ax.set_facecolor("#ffffff")

    ax.plot(values, cdf_y, color='#2b8cbe', linewidth=2, label=f'Lead +{lead}h')
    ax.axvline(x=median_nse, color='#cb181d', linewidth=1.5, linestyle='--',
               label=f'Median: {median_nse:.3f}')

    ax.set_title(f'NSE Empirical CDF — Lead +{lead}h ({n} basins)',
                  fontsize=12, fontweight='bold', pad=15, color='#2c3e50')
    ax.set_xlabel('NSE', fontsize=10.5, labelpad=8)
    ax.set_ylabel('CDF', fontsize=10.5, labelpad=8)
    ax.set_xlim(0, max(1.0, max(values) + 0.05))
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle=':', alpha=0.5, color='#b0b0b0')
    place_legend_avoiding_lines(ax, frameon=True, facecolor='#ffffff', edgecolor='#e2e2e2', fontsize=9)

    fig.tight_layout()
    _save_figure(fig, _get_exp_dir(config), f"nse_cdf_lead_{lead}h.png")
    return fig


def main(config_path="configs/model0/config.yml", experiment_name_override=None, output_experiment_name=None):
    config = load_config(config_path)
    if experiment_name_override:
        # In-memory only, same trick model_compare_events_by_year.py/plot_events_by_year.py
        # themselves use to evaluate under a distinct experiment_name - lets this target a
        # report produced by one of those (runs/{experiment_name}_custom_period[_{years_tag}]/
        # visualization_reports/...) instead of test.py's plain runs/{experiment_name}/...
        # location, without editing the config file. Safe because plot_basin_storm_event
        # never loads model weights (those come from config['checkpoint_path'], untouched
        # here) - experiment_name only selects which folder to read the report from.
        config['experiment_name'] = experiment_name_override

    # Independent output location: defaults to the (possibly overridden) read-side
    # experiment_name above, so a plain standalone run - or --experiment-name alone -
    # still saves alongside the report exactly as before. --output-experiment-name lets
    # the PNG/wandb run land somewhere else entirely, so reading someone else's existing
    # report never writes into that report's own experiment folder.
    output_experiment_name = output_experiment_name or config['experiment_name']

    print("=" * 75)
    print("      Hydrograph Generation & Visualization Engine — Storm Event Slice")
    print("=" * 75)

    plot_cfg     = config["plot_hydrographs"]
    basin_id     = plot_cfg["basin_id"]
    start_window = plot_cfg["start_time"]
    end_window   = plot_cfg["end_time"]

    print(f"\n[INFO] Basin: {basin_id}")
    print(f"[INFO] Core Window: [{start_window}] → [{end_window}]")
    print(f"[INFO] Visual padding: {config.get('visual_buffer_days', 4)} days")
    print("-" * 75)

    # Standalone-only wandb wiring: when plot_basin_storm_event is instead called
    # by test.py/quick_test.py/model_compare_test.py, THEY own the wandb
    # login/init/log/finish lifecycle around it - adding it here too would just
    # double-log, so this block only ever runs from this script's own __main__.
    use_wandb = config.get('use_wandb', False) and WANDB_AVAILABLE
    if use_wandb:
        api_key = config.get('wandb_api_key')
        if api_key:
            wandb.login(key=api_key)
        wandb.init(
            project=config.get('wandb_project', 'flash-floods-israel'),
            name=output_experiment_name,
        )

    fig = plot_basin_storm_event(basin_id, start_window, end_window, config,
                                  output_experiment_name=output_experiment_name)

    if fig is not None:
        out_path = os.path.join(config.get('run_dir', './runs/'), output_experiment_name,
                                 "hydrograph_plots", f"hydrograph_basin_{basin_id}_storm.png")

        if use_wandb:
            wandb.log({f"plot_hydrographs/{basin_id}": wandb.Image(fig)})
        plt.close(fig)

        print("\n" + "=" * 75)
        print(f"[✓] Hydrograph saved to: {out_path}")
        print("=" * 75)

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Render one storm-event hydrograph for the basin/window configured in "
                     "config['plot_hydrographs'], for targeted standalone inspection outside "
                     "test.py's full evaluation pipeline. Requires that config's test.py run to "
                     "have already produced visual_report_basin_<id>.csv.")
    parser.add_argument("--config", type=str, default="configs/model0/config.yml",
                         help="Path to the YAML config file for this run.")
    parser.add_argument("--experiment-name", type=str, default=None,
                         help="Override config['experiment_name'] for locating the report to read "
                              "(and, unless --output-experiment-name is also given, for saving the "
                              "PNG too), without editing the config file - e.g. "
                              "'<experiment_name>_custom_period[_<years_tag>]' to target a report "
                              "produced by model_compare_events_by_year.py/plot_events_by_year.py "
                              "instead of test.py's plain experiment folder.")
    parser.add_argument("--output-experiment-name", type=str, default=None,
                         help="Save the PNG (and name the wandb run) under this experiment name "
                              "instead of the (possibly --experiment-name-overridden) read location "
                              "- so reading an existing experiment's report never writes into that "
                              "experiment's own folder. Defaults to the read-side experiment name.")
    args = parser.parse_args()
    main(args.config, experiment_name_override=args.experiment_name,
         output_experiment_name=args.output_experiment_name)
