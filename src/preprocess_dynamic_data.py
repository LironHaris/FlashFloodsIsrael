"""
Module: preprocess_dynamic_data.py
Description: Hourly Hydro-Meteorological Data Preprocessing Pipeline.

This script implements a modular preprocessing pipeline designed to ingest raw, irregular 
catchment observations and standardize them into clean, continuous, hourly time series. 
The outputs serve as a robust foundational dataset for deep learning rainfall-runoff models.

Pipeline Architecture & Functional Stages:
1. Hourly Resampling:
   Transforms raw temporal records into uniform 1-hour block intervals. To preserve the
   physical constraints of hydro-meteorological variables, cumulative features (precipitation)
   are aggregated using a localized temporal sum, while continuous state features (discharge/flow)
   are aggregated via a temporal mean. Both aggregations require every raw sub-hourly reading in
   the hour to be present and non-NaN; if any reading is missing, the hour's result is NaN rather
   than a value silently computed from incomplete data. Bounds are defined using 'left' inclusive
   indexing.

2. Timeline Realignment & Gap Injection:
   Enforces a strict, continuous hourly index mapped between the basin's earliest available 
   dynamic timestamp ('basin_start_date') through the end of the record ('record_end_date'). 
   Any missing temporal steps or data gaps are explicitly instantiated as NaN cells. 
   This maximizes historical training data per individual basin.

3. Quantitative Quality Analysis:
   Evaluates gauge reporting reliability by computing the percentage of valid, non-NaN flow
   observations, and the percentage of hours with BOTH flow and rain simultaneously available.
   Basins below a configured combined-availability threshold are excluded entirely rather than
   processed further (see min_combined_availability_pct in config).

4. No Fabrication Policy:
   Streamflow ('Flow_m3_sec') gaps are never imputed - left explicitly as NaN. Precipitation
   ('hourly_precipitation') gaps are also left as NaN, with one narrow exception: raw sub-hourly
   rain readings missing for at most 30 minutes (a short sensor blip) are linearly interpolated
   between their nearest real neighbors before hourly aggregation (see MAX_RAIN_GAP_STEPS /
   _interpolate_short_rain_gaps). Longer rain gaps, and any gap touching the start/end of a
   basin's record, are still left as real NaN. Inventing values beyond this narrow case would
   compromise the learning capabilities of the neural model and induce false physical behaviors.
   Any training window touching a remaining NaN is excluded downstream by dataset.py's validity
   check.

5. Raw Output (no normalization here):
   The processed CSVs hold RAW values (rain in mm, flow in m3/s). Normalization statistics are
   computed at training time from train_periods only and applied on the fly - see
   normalization.py and dataset.py. Baking a z-score in here would tie every trained model to
   whatever stats happened to be on disk.
"""

import os
import yaml
import pandas as pd
import numpy as np
from tqdm import tqdm

import basin_splits as bs
import flow_quality_check as fqc
import screen_dry_years as sdy
import nan_flow_days as nfd

def load_config(yaml_path):
    """Load the YAML configuration file."""
    with open(yaml_path, 'r', encoding='utf-8') as file:
        return yaml.safe_load(file)

# --------------------------------------------------------------------------------
# 1. Resampling Function
# --------------------------------------------------------------------------------

# Raw sub-hourly rain readings are on a fixed 10-minute native cadence, so a
# 30-minute gap is at most 3 consecutive missing readings.
MAX_RAIN_GAP_STEPS = 3


def _interpolate_short_rain_gaps(rain_series, max_gap_steps):
    """
    Linearly interpolates interior NaN runs in `rain_series` (a regularly
    spaced 10-min series) that are at most `max_gap_steps` readings long,
    using the two nearest real (non-NaN) values bounding each qualifying
    run. Longer runs, and any run touching the start/end of the series (no
    bounding value on one side), are left untouched as real NaN - same
    run-boundary detection pattern as drop_long_flow_nan_stretches below.
    """
    nan_mask = rain_series.isna().to_numpy()
    padded = np.concatenate([[False], nan_mask, [False]])
    starts = np.where(~padded[:-1] & padded[1:])[0]
    ends = np.where(padded[:-1] & ~padded[1:])[0]

    interpolated = rain_series.interpolate(method='linear', limit_area='inside')
    result = rain_series.copy()
    for s, e in zip(starts, ends):
        if (e - s) <= max_gap_steps:
            result.iloc[s:e] = interpolated.iloc[s:e]
    return result


def resample_to_hourly(df, closed='left', label='left'):
    """
    Resample raw data to hourly resolution. closed/label are passed to
    pandas resample (config 'hourly_resample'; default left/left = today's
    baseline: hour 17:00 = readings 17:00..17:50). With closed='right',
    label='left', hour 18:00 = readings 18:10..19:00, i.e. 18:00-18:59 when
    each 10-min reading closes its interval (the radar convention).

    An hour's flow or rain value is only
    computed when every raw sub-hourly reading in that hour is present and non-NaN;
    otherwise the result is NaN. This avoids pandas' default aggregation behavior,
    which would otherwise fabricate a plausible-looking value from incomplete data:
    sum() treats an all-NaN/empty group as 0.0, and mean() with its default
    skipna=True silently averages over just the present sub-readings.

    Before aggregation, short (<=30min) NaN gaps in the raw rain readings are
    linearly interpolated (see _interpolate_short_rain_gaps), so a lone missed
    reading no longer NaNs out its whole hour; longer gaps are left as-is and
    still propagate to a NaN hour as before.
    """
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)

    df['mean_rain'] = _interpolate_short_rain_gaps(df['mean_rain'], MAX_RAIN_GAP_STEPS)

    def strict_sum(s):
        return np.nan if len(s) == 0 or s.isna().any() else s.sum()

    def strict_mean(s):
        return np.nan if len(s) == 0 or s.isna().any() else s.mean()

    # Standardized to use 'hourly_precipitation' as the core dynamic feature name
    resampled = df.resample('h', closed=closed, label=label).agg({
        'Flow_m3_sec': strict_mean,
        'mean_rain': strict_sum
    })
    resampled = resampled.rename(columns={'mean_rain': 'hourly_precipitation'})
    return resampled

def load_radar_hourly(radar_cfg, basin_id, index):
    """
    The basin's radar hourly rain (rain_INCA_preprocessing.py hourly/<gauge_id>.csv,
    columns date, mean_rain, ...) on the given hourly index. With
    stamp_is_hour_end (default True, how that script writes it) the row stamped
    19:00 covers 18:00-19:00, so it is relabelled 18:00 to match
    resample(closed='right', label='left'). A missing file or hour gives NaN.
    """
    path = os.path.join(radar_cfg['series_dir'], f"{basin_id}.csv")
    if not os.path.exists(path):
        tqdm.write(f"WARNING: no radar series for {basin_id} ({path}): rain is all NaN")
        return np.full(len(index), np.nan)
    col = radar_cfg.get('column', 'mean_rain')
    r = pd.read_csv(path, usecols=['date', col], parse_dates=['date'])
    if radar_cfg.get('stamp_is_hour_end', True):
        r['date'] = r['date'] - pd.Timedelta(hours=1)
    return r.set_index('date')[col].reindex(index).to_numpy()


# --------------------------------------------------------------------------------
# 2. Alignment Function
# --------------------------------------------------------------------------------
def align_to_timeline(resampled_df, start_date, end_date):
    """
    Force the dataframe into a continuous hourly timeline.
    This creates explicit NaNs for missing hours or data gaps.
    """
    all_hours = pd.date_range(start=start_date, end=end_date, freq='h')
    aligned_df = resampled_df.reindex(all_hours)
    return aligned_df

# --------------------------------------------------------------------------------
# 3. Quality Analysis Functions
# --------------------------------------------------------------------------------
def analyze_data_quality(aligned_df):
    """
    Calculate the percentage of available (non-NaN) flow data.
    """
    flow_available_pct = aligned_df['Flow_m3_sec'].notna().mean() * 100
    return flow_available_pct

def analyze_combined_availability(aligned_df):
    """
    Calculate the percentage of hours where both Flow_m3_sec and
    hourly_precipitation are simultaneously non-NaN. Used to decide whether a
    basin has enough real (non-fabricated) data to be worth training on at all.
    """
    combined_available_pct = (
        aligned_df['Flow_m3_sec'].notna() & aligned_df['hourly_precipitation'].notna()
    ).mean() * 100
    return combined_available_pct

def combined_availability_for_periods(aligned_df, periods):
    """
    Same as analyze_combined_availability, but restricted to the union of the
    given (start_date_or_None, end_date) slices of aligned_df. Used to check
    combined availability separately per split (train/val/test), since a
    basin can be well-observed in one split and sparse in another.
    """
    if not periods:  # e.g. no test split at all (preprocess_all_data.yml)
        return 0.0
    slices = [aligned_df.loc[start:end] for start, end in periods]
    combined = pd.concat(slices)
    return analyze_combined_availability(combined) if not combined.empty else 0.0

# --------------------------------------------------------------------------------
# 4. Cumulative Rain Feature Function
# --------------------------------------------------------------------------------
def add_cumulative_rain_features(df, windows):
    """
    Add trailing rolling-sum cumulative rain columns to an hourly-resolution
    dataframe. hourly_precipitation may contain real NaN gaps (no imputation
    upstream). min_periods=hours means the full trailing window must be
    NaN-free for a value to be produced - any missing hour inside the window,
    or insufficient history at a basin's start of record, yields NaN, which
    propagates downstream so dataset.py excludes that training window instead
    of silently summing over a gap.
    """
    result = df.copy()
    for w in windows:
        result[w['name']] = (
            result['hourly_precipitation']
            .rolling(window=w['hours'], min_periods=w['hours'])
            .sum()
        )
    return result

# --------------------------------------------------------------------------------
# 5. Long NaN Stretch Removal Function
# --------------------------------------------------------------------------------
def drop_long_flow_nan_stretches(df, seq_length):
    """
    Remove rows belonging to consecutive NaN runs in Flow_m3_sec that exceed seq_length.
    Returns the cleaned DataFrame and the number of dropped rows.
    """
    flow = df['Flow_m3_sec'].values
    nan_mask = np.isnan(flow)

    padded = np.concatenate([[False], nan_mask, [False]])
    starts = np.where(~padded[:-1] &  padded[1:])[0]
    ends   = np.where( padded[:-1] & ~padded[1:])[0]

    drop_positions = []
    for s, e in zip(starts, ends):
        if (e - s) > seq_length:
            drop_positions.extend(range(s, e))

    if not drop_positions:
        return df, 0

    labels_to_drop = df.index[drop_positions]
    return df.drop(index=labels_to_drop), len(drop_positions)


# --------------------------------------------------------------------------------
# Central Processing Function
# --------------------------------------------------------------------------------
def process_dynamic_data(config):
    """
    Orchestrates the data pipeline using modular helper functions.
    All paths and parameters are drawn directly from the config.
    """
    # End of the processed record (preprocessing config's record_end_date - the
    # end of the non-test pool, which can extend past the test period(s)).
    END_DATE = max([pd.to_datetime(config['record_end_date'])]
                   + [pd.to_datetime(e) for _, e in fqc.test_periods(config)])
    
    # Extract all paths from the configuration
    input_dir = config['raw_dynamic_dir']
    output_dir = config['processed_timeseries_dir']
    report_path = config['availability_report_file']

    # Create directories if they do not exist
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    # Basins manually flagged HIS_assessment == 9 in station quality.csv are
    # excluded entirely, before any per-basin processing - they never get a
    # processed CSV or contribute to the availability report / basin splits.
    station_quality_df = pd.read_csv(config['station_quality_file'])
    his_excluded_basins = set(
        station_quality_df.loc[station_quality_df['HIS_assessment'] == 9, 'station_id']
    )

    availability_records = []
    csv_files = [f for f in os.listdir(input_dir) if f.endswith('.csv')]

    # Optional: process only the basins listed in only_basins_file (e.g. model 2
    # restricted to model 0's basins). Listed basins missing from the raw folder
    # or excluded below are reported at the end.
    only_basins = None
    if config.get('only_basins_file'):
        with open(config['only_basins_file'], encoding='utf-8') as f:
            only_basins = {l.strip() for l in f if l.strip()}
        csv_files = [f for f in csv_files if f.replace('.csv', '') in only_basins]
        print(f"only_basins_file: processing {len(csv_files)} of {len(only_basins)} listed basins")

    hr = config.get('hourly_resample') or {}
    resample_closed, resample_label = hr.get('closed', 'left'), hr.get('label', 'left')
    print(f"Hourly resample: closed='{resample_closed}', label='{resample_label}'")
    radar = config.get('radar_rain')
    if radar:
        print(f"Rain source: radar series in {radar['series_dir']} (gauge rain is replaced)")

    # Run the pipeline on each file
    for file_name in tqdm(csv_files, desc="Processing Gauges", unit="file"):
        basin_id = file_name.replace('.csv', '')
        if basin_id in his_excluded_basins:
            availability_records.append({'gauge_id': basin_id, 'excluded': True})
            tqdm.write(f"Skipped {file_name}: HIS_assessment == 9 (excluded by station quality review).")
            continue

        raw_df = pd.read_csv(os.path.join(input_dir, file_name))

        # Step 1: Resample to hourly resolution
        hourly_df = resample_to_hourly(raw_df, resample_closed, resample_label)
        if radar:
            hourly_df['hourly_precipitation'] = load_radar_hourly(radar, basin_id, hourly_df.index)
        
        # Step 2: Extract the earliest available dynamic timestamp specific to this basin
        # This replaces the hardcoded global START_DATE to ensure no historical data is discarded
        basin_start_date = hourly_df.index.min()
        
        # Align to the full timeline starting from the basin's individual birth date
        aligned_df = align_to_timeline(hourly_df, basin_start_date, END_DATE)
        
        # Step 3: Check original data quality (informational only, used in the
        # per-basin console log below - not written to the availability report).
        flow_available = analyze_data_quality(aligned_df)

        # Step 3b: Exclude basins with no viable period at all - preprocessing only
        # distinguishes NON-TEST (the pool training/CV draw from; reported as
        # combined_availability_pct_train) and TEST (test_start_date..test_end_date,
        # or the union of test_periods). A basin failing the combined
        # (flow AND rain) availability threshold in both is dropped; one passing in
        # just one is still processed, and basin_splits.py lists it accordingly.
        # Checked before any further processing so excluded basins skip the rest of
        # the pipeline entirely and never get a processed timeseries CSV written -
        # dataset.py already treats a missing CSV as "basin not available."
        combined_train = combined_availability_for_periods(aligned_df, fqc.non_test_periods(config))
        combined_test = combined_availability_for_periods(aligned_df, fqc.test_periods(config))

        min_pct = config['min_combined_availability_pct']
        if combined_train < min_pct and combined_test < min_pct:
            availability_records.append({
                'gauge_id': file_name.replace('.csv', ''),
                'combined_availability_pct_train': combined_train,
                'combined_availability_pct_test': combined_test,
                'excluded': True,
            })
            tqdm.write(
                f"Skipped {file_name}: combined availability non-test={combined_train:.2f}% "
                f"test={combined_test:.2f}%, below the {min_pct}% threshold in both."
            )
            continue

        # Step 4: Rain gaps are left as real NaN here (no imputation), the same way
        # Flow_m3_sec already is. dataset.py's existing valid_indices check already
        # excludes any training window touching a NaN in either, so this is the only
        # change needed to make rain "skip" instead of fabricating 0.0 for gaps.
        clean_df = aligned_df.copy()

        # Step 4b: Add long-window cumulative (trailing rolling-sum) rain features.
        # Must run before drop_long_flow_nan_stretches (so rolling sees a fully
        # contiguous hourly index).
        clean_df = add_cumulative_rain_features(clean_df, config['cumulative_rain_windows'])

        # Step 5: Remove NaN stretches longer than seq_length (untrainable dead weight)
        clean_df, n_dropped = drop_long_flow_nan_stretches(clean_df, seq_length=config['seq_length'])

        # Saved raw (never normalized - see normalization.py); Pass 2 then
        # screens dry years / nan_flow_days in place.
        availability_records.append({
            'gauge_id': file_name.replace('.csv', ''),
            'combined_availability_pct_train': combined_train,
            'combined_availability_pct_test': combined_test,
            'excluded': False,
        })

        output_path = os.path.join(output_dir, file_name)
        clean_df.to_csv(output_path, index_label='date')

        tqdm.write(f"Pass 1 done {file_name}: Processed from {basin_start_date} to {END_DATE}. {flow_available:.2f}% flow data. Dropped {n_dropped} rows (long NaN stretches).")

    # Write the availability report (combined_availability_pct_* + excluded).
    # This must exist on disk before Pass 2, since fqc.run_quality_check's
    # is_year_used reads combined_availability_pct_* from this file.
    report_df = pd.DataFrame(availability_records)
    report_df.to_csv(report_path, index=False)

    # Regenerate the basin split lists from exactly the basins that passed the
    # availability gate this run, so israel_train/val/test.txt can never
    # reference a basin with no processed CSV on disk. Membership per split is
    # decided inside create_basin_splits from each basin's own per-split
    # combined_availability_pct - a basin may appear in multiple lists, or none.
    included_records = [r for r in availability_records if not r['excluded']]
    if only_basins is not None:
        missing = sorted(only_basins - {r['gauge_id'] for r in included_records})
        if missing:
            print(f"WARNING: {len(missing)} basin(s) from only_basins_file have no processed CSV: {missing}")
    basin_lists_dir = os.path.dirname(config['train_basin_file'])
    os.makedirs(basin_lists_dir, exist_ok=True)
    bs.create_basin_splits(included_records, basin_lists_dir, config['min_combined_availability_pct'])

    # Pass 2: screen out "dry" hydrological years (flagged as used-but-flow-free
    # by flow_quality_check's availability-threshold logic) directly from the
    # processed timeseries just written - in place.
    fqc.run_quality_check(
        config,
        input_dir=output_dir,
        output_path=config['flow_quality_check_output_file'],
        count_suffix='hours',
        include_missing_index_pct=True,
    )
    sdy.screen_years(
        config,
        input_dir=output_dir,
        output_dir=output_dir,
        quality_check_path=config['flow_quality_check_output_file'],
        summary_path=config['dry_years_screening_summary_file'],
    )

    # Pass 2b: screen out days flagged as missing/NaN in the raw
    # water-authority daily record (nan_flow_days.py), same in-place pattern.
    # Basins outside the train+val+test union have no nan_flow_days file and
    # pass through unfiltered.
    nfd.screen_nan_flow_days(
        input_dir=output_dir,
        output_dir=output_dir,
        nan_flow_days_dir=config['nan_flow_days_output_dir'],
    )

    # No Pass 3: the CSVs stay raw. Normalization statistics are computed at
    # training time from train_periods only (normalization.py).
    print(f"\nSummary report saved to: {report_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Preprocess raw dynamic data into raw hourly timeseries.")
    parser.add_argument("--config", type=str, default="configs/model0/preprocess.yml",
                        help="Preprocessing config (default configs/model0/preprocess.yml).")
    args = parser.parse_args()
    process_dynamic_data(load_config(args.config))