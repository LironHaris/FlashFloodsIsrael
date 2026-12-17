"""
Module: summarize_family_test_periods.py
Description: One summary per model FAMILY (e.g. model_0 = leads 0/3/6/12) over
             all its lead times x test periods (the best_crossval_<model>_<test years>
             final models). Produces, in run_dir/summary_name/:

               test_<years>/comparison_plots/hydrograph_*.png
                   Event hydrographs (current hydrograph design) per test period,
                   comparing ONLY the family's leads that were tested on those same
                   years (models of other test sets trained on these events), via
                   model_compare_test.run_event_and_peaks_analysis - plus that
                   test set's flood_event_comparison_<thr>.csv / peaks CSVs.
               nse_cdf_leads_test_periods.png
                   NSE empirical CDF: one bright color per lead, a thin curve per
                   test period, and per lead a thick darker MEDIAN curve (the
                   per-CDF-level median of the test-period curves, i.e. the median
                   of their quantile functions) with a dashed vertical line at its
                   median NSE (only the median curves get one).
               nse_per_basin.csv, nse_summary.csv
               stats_by_lead_test_period_<thr>.csv, median_stats_by_lead_<thr>.csv
                   Event statistics (model_comparison_eval columns: TP/FP/FN,
                   precision/recall/F1, peak timing/magnitude) per lead x test
                   period, and their median over test periods per lead, per
                   threshold label (e.g. 2yr, sq0.1).
               availability.csv
                   Which (model, test period) were found / skipped and every
                   input's source.

             Reuses existing outputs as much as possible and works with whatever
             exists (e.g. right after training, before any other analysis):
               - per-basin reports runs/<exp>/visualization_reports/ (test.py /
                 model_compare_test.py) - else the model is evaluated here (GPU);
               - NSE: existing NSE_CDF_compare_test_periods nse_per_basin.csv -
                 else computed from the reports (model_compare_test.report_nse);
               - statistics: existing model_comparison_eval_<thr>.csv of the
                 8-model comparison - else build_eval_summary over that
                 comparison's CSVs - else over this run's own family comparison
                 (FP counts can differ slightly there: events are the union over
                 the compared models; the 'source' column shows which was used).
             A (model, test period) without a config or trained best_model.pt is
             skipped and listed in availability.csv.

             Derived mode (any of the optional keys below): each (model, test period)'s
             reports are rebuilt into summary_name/derived_reports/<model>_<test>/ and
             everything (hydrographs, events, NSE, statistics) runs on those; the
             existing_compare_dir_pattern / existing_nse_dir_pattern reuse is off.
               ensemble_members: ['top1', 'top2', 'top3']   model_config_pattern gets a
                   {member} placeholder; the prediction is the mean of the members'
                   predictions (timestamps all members share)
               eval_flow_type_mask: flow | flow_normal      keep only report rows whose
                   target hour (timestamp + lead) is labeled with that mask's Flow_types
                   (same rule as dataset.py's train_flow_type_mask); intervals from
                   flow_type_intervals_file (default data/processed/flow_type_intervals.csv)
               derived_reports: true                        derived mode with neither

Usage:
  python src/summarize_family_test_periods.py --config configs/model0/summarize_family_test_periods_model_0.yml [--reevaluate]
  [--reports-only]   only make sure every member model has its per-basin reports (evaluate if
                     missing), so parallel summaries sharing models never evaluate concurrently
  [--cumulative-only] only the cumulative-lead statistics (an event counts as predicted at lead L if
                     any lead >= L predicted it) from existing flood_event_comparison CSVs:
                     stats_cumulative_by_lead_test_period_<thr>.csv, median_cumulative_stats_by_lead_<thr>.csv,
                     W&B run <summary_name>_cumulative. A full run writes them too (Step E2).
  [--basin-only]     only the per-basin analysis (family_basin_analysis.py) from the existing outputs:
                     basin_analysis/basin_scores_<thr>.csv (median NSE, pooled precision/recall and cumulative
                     precision/recall per lead, per basin) + per-basin scatter plots vs aridity / area / PC1,
                     W&B run <summary_name>_basin_analysis. A full run writes them too (Step E3).
"""

import argparse
import colorsys
import copy
import glob
import os

import matplotlib
matplotlib.use('Agg')  # file-only backend: never needs an X display (cluster nodes)
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

import find_flood_events as ffe
import plot_hydrographs as ph
from model_compare_test import (load_config, _read_basin_list, run_single_model_eval, report_nse,
                                run_event_and_peaks_analysis)
from model_compare_eval_test import build_eval_summary, compute_cumulative_confusion
from family_basin_analysis import find_event_csv, run_basin_analysis, wandb_log_dict as basin_wandb_log
from NSE_CDF_compare_test_periods import describe_test_years
from dataset import flow_type_intervals
from data_type_mask import flow_mask

QUANTILE_GRID = np.linspace(0.0, 1.0, 201)
REPORT_COLUMN_PREFIXES = ('actual_', 'pred_', 'threshold_')  # what merge_basin_reports / report_nse read


def _exp_dir(config):
    return os.path.join(config.get('run_dir', './runs/'), config['experiment_name'])


def _report_path(config, basin):
    return os.path.join(_exp_dir(config), "visualization_reports", f"visual_report_basin_{basin}.csv")


def lead_colors(models):
    """Bright base color per model (tab10 order) + a darker shade of the same hue for its median."""
    cmap = plt.get_cmap('tab10')
    colors = {}
    for i, model in enumerate(models):
        r, g, b, _ = cmap(i % 10)
        h, l, s = colorsys.rgb_to_hls(r, g, b)
        colors[model] = (mcolors.to_hex((r, g, b)), mcolors.to_hex(colorsys.hls_to_rgb(h, l * 0.55, s)))
    return colors


def is_derived_mode(cfg):
    return bool(cfg.get('ensemble_members') or cfg.get('eval_flow_type_mask') or cfg.get('derived_reports'))


def load_family(cfg):
    """
    {(model, test): [member configs]} for every (model, test period) whose members
    (cfg['ensemble_members'], else just the one config) are all trained, plus
    availability rows for all of them (found or why skipped).
    """
    found, rows = {}, []
    members = cfg.get('ensemble_members') or [None]
    for model in cfg['models']:
        for test in cfg['test_sets']:
            paths = [cfg['model_config_pattern'].format(model=model, test=test, member=m) for m in members]
            configs, problems = [], []
            for path in paths:
                if not os.path.exists(path):
                    problems.append(f'skipped: no config ({path})' if len(paths) > 1 else 'skipped: no config')
                    continue
                config = load_config(path)
                weights = config.get('checkpoint_path') or os.path.join(_exp_dir(config), 'best_model.pt')
                if not os.path.exists(weights):
                    problems.append(f'skipped: not trained ({weights} missing)')
                else:
                    configs.append(config)
            row = {'model': model, 'test_set': test, 'config': ';'.join(paths),
                   'status': '; '.join(problems) if problems else 'used'}
            if problems:
                print(f"[WARNING] {model} / {test}: {row['status']}")
            else:
                found[(model, test)] = configs
            rows.append(row)
    return found, rows


def _reports_complete_marker(config):
    return os.path.join(_exp_dir(config), "visualization_reports", ".reports_complete")


def ensure_reports(config, basins, reevaluate):
    """
    Reuses existing per-basin reports; evaluates the model only on the basins that have none
    (all of them with --reevaluate). A marker file written after a finished evaluation tells a
    complete set (some basins legitimately have no test windows) from one cut off mid-run - e.g.
    a job killed at its time limit - whose remaining basins are then evaluated here.
    """
    marker = _reports_complete_marker(config)
    missing = [b for b in basins if not os.path.exists(_report_path(config, b))]
    if not reevaluate and (not missing or os.path.exists(marker)):
        print(f"[INFO] {config['experiment_name']}: reusing reports for "
              f"{len(basins) - len(missing)}/{len(basins)} test basins.")
        return 'existing reports'
    to_eval = basins if reevaluate else missing
    why = '--reevaluate' if reevaluate else (
        'no existing reports' if len(missing) == len(basins) else f'{len(missing)} basins missing (partial run)')
    print(f"[INFO] {config['experiment_name']}: evaluating on {len(to_eval)} test basins ({why})...")
    run_single_model_eval(config, to_eval)
    with open(marker, 'w') as f:
        f.write('evaluation finished\n')
    return 'evaluated here'


def derive_reports(cfg, model, test, member_configs, basins, lead, out_dir):
    """
    Writes this (model, test period)'s derived per-basin reports - the members' mean
    prediction on their shared timestamps, then (eval_flow_type_mask) only the rows whose
    target hour is in the mask - and returns (config pointing at them, rows before, rows kept).
    """
    derived = copy.deepcopy(member_configs[0])
    derived['run_dir'] = os.path.join(out_dir, 'derived_reports')
    derived['experiment_name'] = f"{model}_{test}"
    report_dir = os.path.join(_exp_dir(derived), 'visualization_reports')
    os.makedirs(report_dir, exist_ok=True)
    mask_name = cfg.get('eval_flow_type_mask')
    intervals_file = cfg.get('flow_type_intervals_file', 'data/processed/flow_type_intervals.csv')

    n_rows = n_kept = 0
    for basin in basins:
        paths = [_report_path(c, basin) for c in member_configs]
        if not all(os.path.exists(p) for p in paths):
            continue
        frames = [pd.read_csv(p, parse_dates=['timestamp']).set_index('timestamp') for p in paths]
        shared = frames[0].index
        for frame in frames[1:]:
            shared = shared.intersection(frame.index)
        df = frames[0].loc[shared, [c for c in frames[0].columns if c.startswith(REPORT_COLUMN_PREFIXES)]].copy()
        for col in [c for c in df.columns if c.startswith('pred_')]:
            df[col] = np.mean([frame.loc[shared, col].to_numpy() for frame in frames], axis=0)
        df = df.sort_index().reset_index()
        n_rows += len(frames[0])
        if mask_name:
            starts, ends = flow_type_intervals(intervals_file, mask_name, basin)
            target_hours = (df['timestamp'] + pd.Timedelta(hours=lead)).to_numpy()
            df = df[flow_mask(target_hours, starts, ends)]
        n_kept += len(df)
        if not df.empty:
            df.to_csv(os.path.join(report_dir, f"visual_report_basin_{basin}.csv"), index=False)
    print(f"[INFO] {model} / {test}: derived reports from {len(member_configs)} member(s), "
          f"mask={mask_name or 'none'}: kept {n_kept:,} of {n_rows:,} rows.")
    return derived, n_rows, n_kept


def collect_nse(cfg, model, test, config, basins, lead):
    """
    (rows, source) of per-basin NSE for this model's test set: existing
    NSE_CDF_compare_test_periods values where present, the remaining basins
    computed from the reports (model_compare_test.report_nse - same math).
    """
    nse_dir = cfg.get('existing_nse_dir_pattern', '').format(model=model, test=test)
    path = os.path.join(nse_dir, 'nse_per_basin.csv') if nse_dir else ''
    existing = {}
    if path and os.path.exists(path):
        df = pd.read_csv(path, dtype={'basin_id': str})
        df = df[(df['test_years'] == describe_test_years(config)) & df['basin_id'].isin(basins)]
        existing = dict(zip(df['basin_id'], df['nse']))
    rows, n_computed = [], 0
    for basin in basins:
        if basin in existing:
            rows.append({'basin_id': basin, 'nse': existing[basin]})
            continue
        nse = report_nse(_exp_dir(config), lead, basin)
        if nse is not None:
            rows.append({'basin_id': basin, 'nse': nse})
            n_computed += 1
    if existing and n_computed:
        source = f'NSE_CDF_compare_test_periods ({len(existing)}) + computed from reports ({n_computed})'
    elif existing:
        source = 'NSE_CDF_compare_test_periods'
    else:
        source = 'computed from reports'
    return rows, source


def median_quantile_curve(value_lists):
    """Per-CDF-level median of several empirical CDFs: median of their quantile functions."""
    quantiles = [np.quantile(np.sort(v), QUANTILE_GRID) for v in value_lists if len(v)]
    return np.median(np.vstack(quantiles), axis=0)


def plot_nse_cdf(nse_df, models, leads, summary_name, out_path):
    colors = lead_colors(models)
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=150, facecolor="#fafafa")
    ax.set_facecolor("#ffffff")
    median_rows = []
    for model in models:
        model_df = nse_df[nse_df['model'] == model]
        if model_df.empty:
            continue
        bright, dark = colors[model]
        period_values = []
        for test_years, period_df in model_df.groupby('test_years'):
            values = np.sort(period_df['nse'].to_numpy())
            period_values.append(values)
            ax.plot(values, np.arange(1, len(values) + 1) / len(values), color=bright, linewidth=1.0, alpha=0.6)
        median_curve = median_quantile_curve(period_values)
        median_nse = float(np.interp(0.5, QUANTILE_GRID, median_curve))
        ax.plot(median_curve, QUANTILE_GRID, color=dark, linewidth=2.6,
                label=f"{model} (+{leads[model]}h) median of {len(period_values)} test periods: {median_nse:.3f}")
        ax.axvline(x=median_nse, color=dark, linewidth=1.5, linestyle='--', alpha=0.9)
        median_rows.append({'model': model, 'lead': leads[model], 'test_years': 'median curve',
                            'n_test_periods': len(period_values), 'median_nse': median_nse})
    ax.plot([], [], color='#9e9e9e', linewidth=1.0, alpha=0.6, label='thin lines: individual test periods')
    ax.set_title(f"NSE Empirical CDF — leads x test periods ({summary_name})",
                 fontsize=12, fontweight='bold', pad=15, color='#2c3e50')
    ax.set_xlabel('NSE', fontsize=10.5, labelpad=8)
    ax.set_ylabel('CDF', fontsize=10.5, labelpad=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle=':', alpha=0.5, color='#b0b0b0')
    ph.place_legend_avoiding_lines(ax, frameon=True, facecolor='#ffffff', edgecolor='#e2e2e2', fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    print(f"[INFO] Saved {out_path}")
    return fig, median_rows


def stats_for(cfg, model, test, thr, family_out_dir):
    """
    (row dict, source) of this model's eval statistics for one test set and
    threshold label, from the first source that has a row for it: the existing
    comparison's eval CSV, else build_eval_summary over that comparison's CSVs
    (all three label models as existing_compare_label_pattern, e.g.
    best_crossval_0_3), else build_eval_summary over this run's family comparison.
    """
    compare_dir = cfg.get('existing_compare_dir_pattern', '').format(model=model, test=test)
    compare_label = cfg.get('existing_compare_label_pattern', '{model}').format(model=model, test=test)
    candidates = []
    if compare_dir:
        eval_csv = os.path.join(compare_dir, f"model_comparison_eval_{thr}.csv")
        if os.path.exists(eval_csv):
            candidates.append(('existing eval CSV', compare_label, lambda p=eval_csv: pd.read_csv(p)))
        if os.path.exists(os.path.join(compare_dir, f"flood_event_comparison_{thr}.csv")):
            candidates.append(('existing comparison CSVs', compare_label,
                               lambda d=compare_dir: build_eval_summary(d, thr)))
    candidates.append(('this run (family only)', compare_label,
                       lambda d=family_out_dir: build_eval_summary(d, thr)))
    for source, label, load in candidates:
        df = load()
        if df is None or df.empty:
            continue
        match = df[df['model_label'].astype(str) == label]
        if not match.empty:
            return match.iloc[0].to_dict(), source
    return None, None


def cumulative_stats(cfg, family, models, leads, thr_labels, out_dir):
    """
    Cumulative-lead event statistics (model_compare_eval_test.compute_cumulative_confusion:
    a lead counts an event as predicted if it or ANY longer lead of the family predicted it)
    per lead x test period, and their median over test periods per lead. Events come from
    flood_event_comparison_<thr>.csv - the existing comparison's (existing_compare_dir_pattern,
    non-derived configs) when it has this family's labels, else this run's test_<test>/ folder.
    Writes stats_cumulative_by_lead_test_period_<thr>.csv and median_cumulative_stats_by_lead_<thr>.csv;
    returns {thr: (long_df, median_df)}.
    """
    label_pattern = cfg.get('existing_compare_label_pattern', '{model}')
    tests = sorted({t for (_, t) in family})
    results = {}
    for thr in thr_labels:
        long_frames = []
        for test in tests:
            label_leads = {label_pattern.format(model=m, test=test): leads[m] for m in models if (m, test) in family}
            label_model = {label_pattern.format(model=m, test=test): m for m in models if (m, test) in family}
            source, events_df = find_event_csv(cfg, out_dir, test, thr, label_leads)
            cum_df = compute_cumulative_confusion(events_df, label_leads) if events_df is not None else None
            if cum_df is None or cum_df.empty:
                print(f"[WARNING] Cumulative stats: no flood_event_comparison_{thr}.csv with labels "
                      f"{sorted(label_leads)} for test set {test}.")
                continue
            cum_df.insert(0, 'model', cum_df['model_label'].map(label_model))
            cum_df['test_set'] = test
            cum_df['source'] = source
            long_frames.append(cum_df)
        if not long_frames:
            continue
        long_df = pd.concat(long_frames, ignore_index=True)
        long_df.to_csv(os.path.join(out_dir, f"stats_cumulative_by_lead_test_period_{thr}.csv"), index=False)
        median_rows = []
        for model, g in long_df.groupby('model', sort=False):
            r = {'model': model, 'lead': leads[model], 'cum_leads': g['cum_leads'].iloc[0],
                 'n_test_periods': len(g), 'test_periods': ';'.join(g['test_set'])}
            r.update({c: float(g[c].median()) for c in ('tp', 'fp', 'fn', 'precision', 'recall', 'f1')})
            median_rows.append(r)
        median_df = pd.DataFrame(median_rows).sort_values('lead', ascending=False).reset_index(drop=True)
        median_df.to_csv(os.path.join(out_dir, f"median_cumulative_stats_by_lead_{thr}.csv"), index=False)
        print(f"\n[INFO] Cumulative median statistics over test periods ({thr}):")
        print(median_df[['model', 'lead', 'cum_leads', 'n_test_periods', 'precision', 'recall', 'f1']]
              .to_string(index=False))
        results[thr] = (long_df, median_df)
    return results


def _wandb_init(cfg, name, job_type):
    if cfg.get('wandb_api_key'):
        wandb.login(key=cfg['wandb_api_key'])
    return wandb.init(project=cfg.get('wandb_project', 'flash-floods-israel'), name=name, job_type=job_type,
                      config={k: v for k, v in cfg.items() if k != 'wandb_api_key'})


def _cumulative_wandb_log(cum_results):
    log = {}
    for thr, (long_df, median_df) in cum_results.items():
        log[f'median_cumulative_stats_by_lead_{thr}'] = wandb.Table(dataframe=median_df)
        log[f'stats_cumulative_by_lead_test_period_{thr}'] = wandb.Table(dataframe=long_df)
        for _, row in median_df.iterrows():
            for m in ('precision', 'recall', 'f1'):
                log[f"cumulative/{thr}/lead_{row['lead']}h/{m}"] = row[m]
    return log


def basin_analysis(cfg, family, models, leads, thr_labels, out_dir):
    """Step E3: per-basin scores + scatter plots (family_basin_analysis.py) from this summary's outputs."""
    tests = {}
    for test in cfg['test_sets']:
        test_models = [m for m in models if (m, test) in family]
        if test_models:
            tests[test] = test_models
    member_config = next(iter(family.values()))[0]
    return run_basin_analysis(cfg, out_dir, models, leads, tests, thr_labels, member_config)


def main(config_path, reevaluate=False, reports_only=False, cumulative_only=False, basin_only=False):
    cfg = load_config(config_path)
    for key in ('models', 'test_sets'):
        if not all(isinstance(v, str) for v in cfg[key]):
            raise ValueError(f"'{key}' entries must be quoted strings in {config_path} - YAML reads unquoted "
                             f"0_12 / 2009_2010_2011 as numbers. Got: {cfg[key]}")
    derived_mode = is_derived_mode(cfg)
    if derived_mode:  # derived reports differ from what the existing analyses scored
        cfg = {k: v for k, v in cfg.items() if k not in ('existing_compare_dir_pattern', 'existing_nse_dir_pattern')}
    out_dir = os.path.join(cfg.get('run_dir', './runs/model_comparisons/'), cfg['summary_name'])
    os.makedirs(out_dir, exist_ok=True)
    print("=" * 75)
    print(f"      Family summary '{cfg['summary_name']}': models {cfg['models']} x test sets {cfg['test_sets']}")
    print("=" * 75)

    family, availability = load_family(cfg)
    if not family:
        raise RuntimeError("No trained (model, test period) found - nothing to summarize. See the warnings above.")
    leads = {}
    for (model, _), member_configs in family.items():
        leads[model] = member_configs[0]['forecast_lead_times'][0]
    models = [m for m in cfg['models'] if m in leads]
    avail_by_key = {(r['model'], r['test_set']): r for r in availability}
    any_config = next(iter(family.values()))[0]
    thr_labels = [ffe.threshold_label(s) for s in ffe.normalize_threshold_specs(any_config['prediction_threshold'])]

    # --cumulative-only: just the cumulative-lead statistics from the flood_event_comparison CSVs already
    # on disk (no reports / evaluation / hydrographs / NSE), in their own W&B run
    if cumulative_only:
        cum_results = cumulative_stats(cfg, family, models, leads, thr_labels, out_dir)
        if not cum_results:
            raise RuntimeError("No flood_event_comparison CSVs found for this family - run the summary first.")
        if cfg.get('use_wandb', False) and WANDB_AVAILABLE:
            _wandb_init(cfg, f"{cfg['summary_name']}_cumulative", 'cumulative_stats')
            wandb.log(_cumulative_wandb_log(cum_results))
            wandb.finish()
        print(f"\n[INFO] --cumulative-only completed. Outputs in: {out_dir}")
        return

    # --basin-only: just the per-basin analysis from nse_per_basin.csv + the flood_event_comparison CSVs
    # already on disk, in its own W&B run
    if basin_only:
        basin_results = basin_analysis(cfg, family, models, leads, thr_labels, out_dir)
        if cfg.get('use_wandb', False) and WANDB_AVAILABLE:
            # The outputs are already on disk - a W&B failure (e.g. a revoked API key) must not fail the job
            try:
                _wandb_init(cfg, f"{cfg['summary_name']}_basin_analysis", 'basin_analysis')
                wandb.log(basin_wandb_log(basin_results))
                wandb.finish()
            except Exception as e:
                print(f"[WARNING] W&B logging failed ({e!r}) - outputs are on disk, not logged to W&B.")
        print(f"\n[INFO] --basin-only completed. Outputs in: {os.path.join(out_dir, 'basin_analysis')}")
        return

    # --reports-only jobs get their own W&B run, logging progress as each (model, test period) finishes
    reports_run = None
    if reports_only and cfg.get('use_wandb', False) and WANDB_AVAILABLE:
        reports_run = _wandb_init(cfg, f"{cfg['summary_name']}_reports", 'reports')
    n_total = sum(len(v) for v in family.values())
    n_done = 0

    # Step A + B: reports, then hydrographs / event comparison per test period (family's leads only)
    nse_rows = []
    for test in cfg['test_sets']:
        test_models = [m for m in models if (m, test) in family]
        if not test_models:
            continue
        basins = sorted(_read_basin_list(family[(test_models[0], test)][0]['test_basin_file']))
        configs = []
        for model in test_models:
            member_configs = family[(model, test)]
            statuses = []
            for c in member_configs:
                statuses.append(ensure_reports(c, basins, reevaluate))
                n_done += 1
                if reports_run is not None:
                    wandb.log({'models_done': n_done, 'models_total': n_total,
                               'evaluated_here': int(statuses[-1] == 'evaluated here')})
            avail_by_key[(model, test)]['reports'] = ';'.join(statuses)
            if reports_only:
                continue
            if derived_mode:
                derived, n_rows, n_kept = derive_reports(cfg, model, test, member_configs, basins, leads[model],
                                                         out_dir)
                avail_by_key[(model, test)].update(report_rows=n_rows, kept_rows=n_kept)
                family[(model, test)] = [derived]
            configs.append(family[(model, test)][0])
        if reports_only:
            continue

        test_out = os.path.join(out_dir, f"test_{test}")
        os.makedirs(test_out, exist_ok=True)
        # Short legend labels (e.g. best_crossval_0_3) - the test years are already in the folder name
        labels = [cfg.get('existing_compare_label_pattern', '{model}').format(model=m, test=test) for m in test_models]
        print(f"\n[INFO] Test set {test}: event hydrographs + comparison for {test_models}")
        run_event_and_peaks_analysis(configs, labels, {lab: leads[m] for lab, m in zip(labels, test_models)},
                                     basins, test_out, use_wandb=False)

        # Step C: NSE per basin
        for model, config in zip(test_models, configs):
            rows, source = collect_nse(cfg, model, test, config, basins, leads[model])
            avail_by_key[(model, test)]['nse_source'] = source
            years = describe_test_years(config)
            nse_rows += [{'model': model, 'lead': leads[model], 'test_years': years, 'test_set': test,
                          'source': source, **r} for r in rows]

    if reports_only:
        pd.DataFrame(availability).to_csv(os.path.join(out_dir, 'availability_reports_only.csv'), index=False)
        if reports_run is not None:
            wandb.log({'availability': wandb.Table(dataframe=pd.DataFrame(availability).astype(str))})
            wandb.finish()
        print(f"\n[INFO] --reports-only: every member model has its reports. Outputs in: {out_dir}")
        return

    # Step D: NSE CDF
    nse_df = pd.DataFrame(nse_rows)
    nse_df.to_csv(os.path.join(out_dir, 'nse_per_basin.csv'), index=False)
    cdf_fig, median_rows = plot_nse_cdf(nse_df, models, leads, cfg['summary_name'],
                                        os.path.join(out_dir, 'nse_cdf_leads_test_periods.png'))
    summary_rows = []
    for (model, years), g in nse_df.groupby(['model', 'test_years'], sort=False):
        v = g['nse'].to_numpy()
        summary_rows.append({'model': model, 'lead': leads[model], 'test_years': years, 'n_basins': len(v),
                             'median_nse': float(np.median(v)), 'frac_nse_gt_0': float(np.mean(v > 0)),
                             'frac_nse_gt_0.5': float(np.mean(v > 0.5))})
    nse_summary = pd.DataFrame(summary_rows + median_rows)
    nse_summary.to_csv(os.path.join(out_dir, 'nse_summary.csv'), index=False)

    # Step E: event statistics per lead x test period, and their median per lead
    stats_tables = {}
    for thr in thr_labels:
        long_rows = []
        for (model, test) in sorted(family, key=lambda k: (cfg['models'].index(k[0]), k[1])):
            row, source = stats_for(cfg, model, test, thr, os.path.join(out_dir, f"test_{test}"))
            avail_by_key[(model, test)][f'stats_source_{thr}'] = source or 'none'
            if row is None:
                print(f"[WARNING] {model} / {test} / {thr}: no event statistics found.")
                continue
            row.update(model=model, lead=leads[model], test_set=test, source=source)
            long_rows.append(row)
        if not long_rows:
            continue
        long_df = pd.DataFrame(long_rows)
        long_df.to_csv(os.path.join(out_dir, f"stats_by_lead_test_period_{thr}.csv"), index=False)
        stat_cols = [c for c in long_df.columns
                     if c not in ('model', 'lead', 'test_set', 'source', 'model_label')
                     and pd.api.types.is_numeric_dtype(long_df[c])]
        median_rows_thr = []
        for model, g in long_df.groupby('model', sort=False):
            r = {'model': model, 'lead': leads[model], 'n_test_periods': len(g),
                 'test_periods': ';'.join(g['test_set']), 'sources': ';'.join(sorted(set(g['source'])))}
            r.update({c: float(g[c].median()) for c in stat_cols})
            median_rows_thr.append(r)
        median_df = pd.DataFrame(median_rows_thr)
        median_df.to_csv(os.path.join(out_dir, f"median_stats_by_lead_{thr}.csv"), index=False)
        stats_tables[thr] = median_df
        print(f"\n[INFO] Median statistics over test periods ({thr}):")
        print(median_df[['model', 'lead', 'n_test_periods'] + [c for c in ('precision', 'recall', 'f1')
                                                              if c in median_df]].to_string(index=False))

    # Step E2: cumulative-lead event statistics (never allowed to stop the rest of the summary)
    try:
        cum_results = cumulative_stats(cfg, family, models, leads, thr_labels, out_dir)
    except Exception as e:
        print(f"[WARNING] Cumulative statistics failed: {e!r}")
        cum_results = {}

    # Step E3: per-basin scores and scatter plots (never allowed to stop the rest of the summary)
    try:
        basin_results = basin_analysis(cfg, family, models, leads, thr_labels, out_dir)
    except Exception as e:
        print(f"[WARNING] Basin analysis failed: {e!r}")
        basin_results = {'tables': {}, 'images': {}}

    availability_df = pd.DataFrame(availability)
    availability_df.to_csv(os.path.join(out_dir, 'availability.csv'), index=False)

    if cfg.get('use_wandb', False) and WANDB_AVAILABLE:
        _wandb_init(cfg, cfg['summary_name'], 'family_test_periods_summary')
        log = {'nse_cdf': wandb.Image(cdf_fig), 'nse_summary': wandb.Table(dataframe=nse_summary),
               'availability': wandb.Table(dataframe=availability_df.astype(str))}
        for thr, df in stats_tables.items():
            log[f'median_stats_by_lead_{thr}'] = wandb.Table(dataframe=df)
        log.update(_cumulative_wandb_log(cum_results))
        log.update(basin_wandb_log(basin_results))
        wandb.log(log)
        for test in cfg['test_sets']:
            for png in sorted(glob.glob(os.path.join(out_dir, f"test_{test}", "comparison_plots", "hydrograph_*.png"))):
                wandb.log({f"hydrographs/test_{test}/{os.path.basename(png)[:-4]}": wandb.Image(png)})
        wandb.finish()
    plt.close(cdf_fig)
    print(f"\n[INFO] Family summary completed. Outputs in: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hydrographs, NSE CDF and median statistics of one model family "
                                                 "over its lead times x test periods.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--reevaluate", action="store_true",
                        help="Re-run every model over its test split even if its reports already exist.")
    parser.add_argument("--reports-only", action="store_true",
                        help="Only evaluate member models that have no reports yet, then stop.")
    parser.add_argument("--cumulative-only", action="store_true",
                        help="Only compute the cumulative-lead event statistics from the existing "
                             "flood_event_comparison CSVs (no GPU, seconds) and log them to their own W&B run.")
    parser.add_argument("--basin-only", action="store_true",
                        help="Only the per-basin analysis (family_basin_analysis.py) from the existing "
                             "nse_per_basin.csv / flood_event_comparison CSVs, logged to its own W&B run.")
    args = parser.parse_args()
    main(args.config, reevaluate=args.reevaluate, reports_only=args.reports_only,
         cumulative_only=args.cumulative_only, basin_only=args.basin_only)
