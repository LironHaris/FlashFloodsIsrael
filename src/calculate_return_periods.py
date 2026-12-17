"""
Module: calculate_return_periods.py
Description: Extreme Value Analysis (EVA) Pipeline for Catchment Return Periods.

This script executes an Extreme Value Analysis workflow to calculate empirical and 
theoretical return periods for streamflow and precipitation across multiple basins. 
The statistical pipeline is structured into three consecutive steps:

1. Annual Maxima Extraction:
   Continuous hourly time series are grouped by Hydrological Years (defined dynamically 
   by 'hydro_year_start_month'). Maxima series are extracted for both block durations:
   - Hourly Resolutions: Straight maxima aggregation per hydrological year.
   - Daily Resolutions: Resampled daily (mean flow, cumulative rain) before extracting annual maxima.

2. Empirical Return Period Estimation:
   Utilizes the non-parametric Weibull Plotting Position formula to evaluate historic exceedance:
   - Exceedance Probability: P = m / (n + 1)
   - Empirical Return Period (Years): T = 1 / P
   Where 'm' is the descending rank of the extreme value, and 'n' is the total record length in years.

3. Theoretical GEV Distribution Fitting:
   Fits a parametric Generalized Extreme Value (GEV) distribution using Maximum Likelihood Estimation 
   via scipy.stats.genextreme (c, loc, scale parameters). 
   Target quantiles for requested lead years are derived using the Inverse Survival Function (ISF):
   - Theoretical Quantile: x_T = GEV_isf(1 / T, c, loc, scale)

Safeguards & Constraints:
- Minimal Data Sufficiency: Computations are bypassed via 'min_years_for_gev' if a basin's
   valid record length is insufficient to construct stable parametric curves.
- Plausibility Check: For each fitted series, the theoretical value at the largest configured
   return period is compared against 'gev_plausibility_scalar' times the largest observed
   annual maximum. Exceeding this threshold prints a warning, flagging likely GEV fitting
   instability (e.g. from small or zero-inflated samples).
"""

import pandas as pd
import numpy as np
import os
import yaml
from scipy.stats import genextreme
from tqdm import tqdm
import warnings

# Ignore scipy curve-fitting warnings for small datasets
warnings.filterwarnings("ignore")

def load_config(yaml_path):
    with open(yaml_path, 'r', encoding='utf-8') as file:
        return yaml.safe_load(file)

def get_hydrological_year(date_index, start_month=10):
    """
    Assign a hydrological year based on the starting month.
    If the start month is October (10), Oct 2008 belongs to Hydrological Year 2009.
    """
    return date_index.year + (date_index.month >= start_month).astype(int)

# --------------------------------------------------------------------------------
# 1. Core Mathematical Preprocessing Functions
# --------------------------------------------------------------------------------
def calculate_empirical_return_periods(series):
    """
    Calculate empirical return periods using the Weibull plotting position formula (P = m / (n+1)).
    Assumes data has already been sorted and cleaned.
    """
    sorted_series = series.sort_values(ascending=False)
    n = len(sorted_series)
    ranks = np.arange(1, n + 1)
    
    prob_empirical = ranks / (n + 1)
    t_empirical = 1 / prob_empirical
    
    empirical_df = pd.DataFrame({
        'Value': sorted_series.values,
        'Rank': ranks,
        'Exceedance_Probability': prob_empirical,
        'Empirical_Return_Period_Years': t_empirical
    }, index=sorted_series.index)
    
    return empirical_df

def calculate_theoretical_gev_return_periods(series, target_return_periods):
    """
    Fit a Generalized Extreme Value (GEV) distribution to the series and
    compute theoretical values for target return periods.
    """
    c, loc, scale = genextreme.fit(series.values)
    
    theoretical_levels = []
    for t in target_return_periods:
        p_exceedance = 1 / t
        theoretical_val = genextreme.isf(p_exceedance, c, loc=loc, scale=scale)
        theoretical_levels.append(max(0, theoretical_val))
        
    theoretical_df = pd.DataFrame({
        'Return_Period_Years': target_return_periods,
        'Theoretical_Value': theoretical_levels
    })

    return theoretical_df

def check_return_period_plausibility(empirical_df, theoretical_df, scalar, basin_id, series_name):
    """
    Warn if the theoretical value at the largest configured return period exceeds
    `scalar` times the largest observed annual maximum, flagging likely GEV
    fitting instability (e.g. from small or zero-inflated samples).
    """
    max_observed = empirical_df['Value'].iloc[0]
    max_t_row = theoretical_df.loc[theoretical_df['Return_Period_Years'].idxmax()]
    max_t = max_t_row['Return_Period_Years']
    theoretical_val = max_t_row['Theoretical_Value']

    threshold = max_observed * scalar
    if theoretical_val > threshold:
        print(f"[WARNING] {basin_id} - {series_name}: T{int(max_t)} theoretical value "
              f"({theoretical_val:.3f}) exceeds {scalar}x max observed annual maximum "
              f"({max_observed:.3f}) -> threshold {threshold:.3f}.")

def fit_gev_and_calculate_returns(series, target_return_periods, min_years):
    """
    Coordinates the calculation of empirical and theoretical GEV return periods
    for an Annual Maxima series. Safeguarded by a data sufficiency check.
    """
    series = series.dropna()
    series = series[series > 0]

    if len(series) < min_years:
        return None, None
        
    empirical_df = calculate_empirical_return_periods(series)
    theoretical_df = calculate_theoretical_gev_return_periods(series, target_return_periods)
    
    return empirical_df, theoretical_df

# --------------------------------------------------------------------------------
# 2. Basin Preprocessing Sub-Functions
# --------------------------------------------------------------------------------
def load_and_prepare_basin_data(file_path, hydro_start_month):
    """
    Load a basin time series CSV file, format the date index, and 
    append the calculated Hydrological Year.
    """
    gauge_id = os.path.basename(file_path).replace('.csv', '')
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    df['Hydro_Year'] = get_hydrological_year(df.index, start_month=hydro_start_month)
    return df, gauge_id

def extract_annual_maxima(df):
    """
    Perform duration aggregations to extract hourly and daily annual maxima 
    series for both flow and precipitation.
    """
    # --- A. Hourly Maxima ---
    hourly_am = df.groupby('Hydro_Year').max()
    
    # --- B. Daily Maxima (Flow is averaged daily, rain is summed daily) ---
    daily_resampled = df.resample('D').agg({
        'Flow_m3_sec': 'mean',
        'hourly_precipitation': 'sum',
        'Hydro_Year': 'first'
    })
    daily_am = daily_resampled.groupby('Hydro_Year').max()
    
    # Package into a dictionary for clean looping - UPDATED TO HOURLY_PRECIPITATION
    return {
        'Hourly_Flow': hourly_am['Flow_m3_sec'],
        'Hourly_Rain': hourly_am['hourly_precipitation'],
        'Daily_Flow': daily_am['Flow_m3_sec'],
        'Daily_Rain': daily_am['hourly_precipitation']
    }

def save_basin_results(annual_maxima_dict, basin_out_dir, target_periods, min_years, plausibility_scalar):
    """
    Iterates through extracted maxima series, passes them to the statistical engine,
    and writes results to disk if thresholds are met.
    """
    os.makedirs(basin_out_dir, exist_ok=True)
    valid_computations = 0
    basin_id = os.path.basename(basin_out_dir)

    for name, series in annual_maxima_dict.items():
        emp_df, theo_df = fit_gev_and_calculate_returns(series, target_periods, min_years)

        if emp_df is not None:
            check_return_period_plausibility(emp_df, theo_df, plausibility_scalar, basin_id, name)
            emp_df.to_csv(os.path.join(basin_out_dir, f'{name}_empirical_AM.csv'), index_label='Hydro_Year')
            theo_df.to_csv(os.path.join(basin_out_dir, f'{name}_theoretical_GEV.csv'), index=False)
            valid_computations += 1

    return valid_computations > 0

# --------------------------------------------------------------------------------
# 3. Main Functions
# --------------------------------------------------------------------------------
def process_basin_extremes(file_path, output_dir, config):
    """
    Controls the entire extreme value analysis workflow for a single basin file
    by stitching together modular sub-functions.
    """
    # Extract constants from configuration
    hydro_start = config.get('hydro_year_start_month', 10)
    target_periods = config['return_periods_years']
    min_years = config.get('min_years_for_gev', 5)
    plausibility_scalar = config.get('gev_plausibility_scalar', 10)

    # Step 1: Load data and tag hydrological years
    df, gauge_id = load_and_prepare_basin_data(file_path, hydro_start)

    # Step 2: Resample and extract the 4 extreme series
    annual_maxima_dict = extract_annual_maxima(df)

    # Step 3: Fit statistical distributions and export data
    basin_out_dir = os.path.join(output_dir, gauge_id)
    is_successful = save_basin_results(annual_maxima_dict, basin_out_dir, target_periods, min_years, plausibility_scalar)

    return is_successful

def main(config):
    input_dir = config['processed_timeseries_dir']
    output_dir = config['return_periods_output_dir']
    os.makedirs(output_dir, exist_ok=True)
    
    csv_files = [f for f in os.listdir(input_dir) if f.endswith('.csv')]
    
    success_count = 0
    for file_name in tqdm(csv_files, desc="Calculating Return Periods", unit="basin"):
        file_path = os.path.join(input_dir, file_name)
        if process_basin_extremes(file_path, output_dir, config):
            success_count += 1
            
    print(f"\n[INFO] Return periods calculated successfully for {success_count} basins.")
    print(f"[INFO] Results saved to: {output_dir}")

if __name__ == "__main__":
    CONFIG_PATH = "configs/model0/config.yml"
    yaml_config = load_config(CONFIG_PATH)
    main(yaml_config)