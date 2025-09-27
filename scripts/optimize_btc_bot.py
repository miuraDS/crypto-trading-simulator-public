'''
This script performs hyperparameter optimization for a trading bot using Optuna.

It defines an 'objective' function that runs a backtest with a given set of
hyperparameters. The script loads historical OHLCV data, simulates trading,
and evaluates the performance based on the final net profit.

The main execution block sets up an Optuna study, using a SQLite database for
storage to allow for pausing and resuming optimization. It handles loading previous
studies, enqueuing pre-defined good parameters, and running the optimization process.
'''

import datetime
from datetime import datetime, timezone, timedelta, date
import math
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Dict, Any

import numpy as np
import optuna
import pandas as pd
from optuna.trial import TrialState

# Assuming 'module_v93' contains the core trading logic and data models.
# The actual source code for this module is not available here.
from trading_modules.module_v93 import (
    AssetLog,
    Configs,
    Dfs,
    LogPaths,
    MarketConfig,
    OrderLog,
    RateConfig,
    TradingConfig,
    get_pre_best_params_and_adjust_types,
    load_ohlcv,
    main,
    normalize_log_df,
    ohlcv,
)

# --- Global Configuration ---
# Set precision for Decimal calculations
getcontext().prec = 20

# --- Backtest Configuration ---
SYMBOL = 'BTC'
TODAY_STR: str = '20250904'
START_YEAR: int = 2025
MONTHLY_CASH_INJECTION = Decimal("50000")

# Market-specific parameters like tick sizes and fees
MARKET_PARAMS: Dict[str, Dict[str, Decimal]] = {
    'ETH': {
        'size_tick': Decimal("0.0001"),
        'price_tick': Decimal("1"),
        'fee': Decimal("-0.0001"),
    },
    'XRP': {
        'size_tick': Decimal("1"),
        'price_tick': Decimal("0.001"),
        'fee': Decimal("-0.0001"),
    },
    'BTC': {
        'size_tick': Decimal("0.00001"),
        'price_tick': Decimal("1"),
        'fee': Decimal("-0.0001"),
    },
    'SOL': {
        'size_tick': Decimal("0.01"),
        'price_tick': Decimal("1"),
        'fee': Decimal("-0.0003"),
    },
}
CURRENT_MARKET_PARAMS = MARKET_PARAMS[SYMBOL]


def save_logs(trading_logs: Dfs, configs: Configs):
    """
    Saves order and asset logs to Parquet files.

    Converts object columns to strings to prevent potential issues with PyArrow.
    Args:
        trading_logs: The container for log DataFrames.
        configs: The configuration object containing file paths.
    """
    for col in trading_logs.order_log.select_dtypes(include="object").columns:
        trading_logs.order_log[col] = trading_logs.order_log[col].astype(str)

    for col in trading_logs.asset_log.select_dtypes(include="object").columns:
        trading_logs.asset_log[col] = trading_logs.asset_log[col].astype(str)

    trading_logs.order_log.to_parquet(configs.paths.order_log_path, index=False)
    trading_logs.asset_log.to_parquet(configs.paths.asset_log_path, index=False)


def objective(trial: optuna.Trial) -> float:
    """
    The objective function for Optuna optimization.

    This function defines the hyperparameters to be tuned, runs a backtest simulation,
    and returns a score to be maximized.

    Args:
        trial: An Optuna Trial object used to suggest hyperparameters.

    Returns:
        The net profit of the backtest, which Optuna will try to maximize.

    Raises:
        optuna.exceptions.TrialPruned: If the trial's performance is poor
                                       early in the backtest.
    """
    # Define the hyperparameter search space
    rate_config = RateConfig(
        lower_rate=Decimal(str(trial.suggest_float("lower_rate", 0.990, 0.999, log=True))),
        lower_rate_atr_buy=Decimal(str(trial.suggest_float("lower_rate_atr_buy", 0.01, 1.0, log=True))),
        higher_rate_atr_sell=Decimal(str(trial.suggest_float("higher_rate_atr_sell", 0.01, 1.0, log=True))),
        margin_rate=Decimal(str(trial.suggest_float("margin_rate", 0.0005, 0.02, log=True))),
        r_anual=trial.suggest_int("r_anual", 5, 1000, log=True),
        asset_anual=trial.suggest_int("asset_anual", 5, 1000, log=True),
        initial_buy_money=trial.suggest_int("initial_buy_money", 500, 5000, log=True),
        upper_prices_gap=Decimal(str(trial.suggest_float("upper_prices_gap", 0.0001, 0.01, log=True))),
        lower_prices_gap=Decimal(str(trial.suggest_float("lower_prices_gap", 0.0001, 0.01, log=True))),
    )
    print(f"Trial {trial.number} Parameters: {rate_config}")

    # Set up configurations
    trading_config = TradingConfig(
        market=MarketConfig(
            size_tick=CURRENT_MARKET_PARAMS['size_tick'],
            price_tick=CURRENT_MARKET_PARAMS['price_tick'],
            fee=CURRENT_MARKET_PARAMS['fee'],
        ),
        rate=rate_config,
    )
    paths = LogPaths(
        symbol=SYMBOL,
        start_year=START_YEAR,
        trial_num=trial.number,
        today_str=TODAY_STR,
    )
    configs = Configs(trading=trading_config, paths=paths)

    # Load data and initialize log dataframes
    ohlcv_df, trading_logs = load_ohlcv(configs=configs)

    previous_month_info = None
    previous_year = None

    # Main backtest loop
    for i in range(len(ohlcv_df)):
        current_row = ohlcv_df.iloc[i]
        timestamp = current_row.name if ohlcv_df.index.name == "timestamp" else current_row["timestamp"]

        ohlcv_record = ohlcv(
            timestamp=timestamp,
            open=Decimal(str(current_row["op"])),
            high=Decimal(str(current_row["hi"])),
            low=Decimal(str(current_row["lo"])),
            close=Decimal(str(current_row["cl"])),
            atr=Decimal(str(current_row["atr"])),
            volume=Decimal(str(current_row["volume"]))
        )

        # Execute the core trading logic for the current timestep
        trading_logs = main(configs=configs, dfs=trading_logs, ohlcv_record=ohlcv_record)

        # --- Monthly and Yearly Processing ---
        current_month_info = (ohlcv_record.timestamp.year, ohlcv_record.timestamp.month)

        if previous_year != current_month_info[0]:
            previous_year = current_month_info[0]
            print(f"Year changed: {previous_year}")

        if previous_month_info != current_month_info:
            if previous_month_info is not None:  # Avoid injection on the very first month
                last_idx = trading_logs.asset_log.index[-1]
                for col in ["cash", "total_principal", "total_assets"]:
                    trading_logs.asset_log.at[last_idx, col] += MONTHLY_CASH_INJECTION
                print(f"Injected {MONTHLY_CASH_INJECTION} at the start of {current_month_info[0]}-{current_month_info[1]:02d}")
                
                # Save logs monthly
                save_logs(trading_logs, configs)
                trading_logs = normalize_log_df(trading_logs)

            previous_month_info = current_month_info

        # --- Pruning Conditions ---
        last_asset_log = trading_logs.asset_log.iloc[-1]

        # Prune if cash falls below the initial buy amount
        if last_asset_log["cash"] < rate_config.initial_buy_money:
            print(f"Trial {trial.number}: Pruning. Cash ({last_asset_log['cash']}) is less than initial buy money ({rate_config.initial_buy_money}).")
            save_logs(trading_logs, configs)
            raise optuna.exceptions.TrialPruned()

        # Prune if crypto holdings are liquidated after a significant number of transactions
        if ((trading_logs.asset_log['trasaction_num'] >= 1000) & (trading_logs.asset_log['cript'] == 0)).any():
            print(f"Trial {trial.number}: Pruning. Crypto assets sold off after 1000 transactions.")
            save_logs(trading_logs, configs)
            raise optuna.exceptions.TrialPruned()

    # Final log save at the end of the backtest
    save_logs(trading_logs, configs)
    
    final_assets = trading_logs.asset_log["total_assets"].iloc[-1]
    total_principal = trading_logs.asset_log["total_principal"].iloc[-1]
    net_profit = final_assets - total_principal
    
    return net_profit


def enqueue_if_not_exists(study: optuna.Study, params: Dict[str, Any]):
    """
    Enqueues a trial with the given parameters if it hasn't been tried before.

    Args:
        study: The Optuna study object.
        params: A dictionary of parameters to check and enqueue.
    """
    existing_params = [t.params for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if params not in existing_params:
        study.enqueue_trial(params)
        print(f"Enqueued trial with params: {params}")
    else:
        print(f"Skipped (already tried): {params}")


if __name__ == "__main__":
    # --- Optuna Study Setup ---
    paths = LogPaths()
    study_name = f"GMO_{paths.symbol}_after{paths.start_year}"
    storage_name = f"sqlite:///{paths.optuna_db_path}"

    # Create the database file if it doesn't exist
    if not paths.optuna_db_path.exists():
        paths.optuna_db_path.touch()
        print(f"Created new database file at: {paths.optuna_db_path}")

    # Use a sampler that considers parameter correlations
    sampler = optuna.samplers.TPESampler(multivariate=True, n_startup_trials=50)

    # Load or create the study
    try:
        study = optuna.load_study(study_name=study_name, storage=storage_name)
        print(f"Loaded existing study: {study_name}")
    except KeyError:
        print(f"Study '{study_name}' not found. Creating a new one.")
        study = optuna.create_study(
            study_name=study_name,
            storage=storage_name,
            sampler=sampler,
            direction="maximize"
        )

    # --- Enqueue Previous Best Parameters ---
    # This helps the optimizer start from a good baseline
    pre_best_params_list = get_pre_best_params_and_adjust_types(paths.pre_best_params_path)
    if pre_best_params_list:
        print("Enqueuing previously found best parameters...")
        for params in pre_best_params_list:
            enqueue_if_not_exists(study, params)
    
    # --- Run Optimization ---
    # If the study is new, run a few initial trials to get started.
    if len(study.trials) == 0:
        print("No trials found. Running a few initial trials...")
        study.optimize(objective, n_trials=4, n_jobs=1)

    # Display current best trial if any are complete
    complete_trials = [t for t in study.trials if t.state == TrialState.COMPLETE]
    if not complete_trials:
        print("No valid (COMPLETE) trials found yet. Starting new optimization.")
    else:
        best_trial = study.best_trial
        print(f"Current best return: {best_trial.value}")
        print(f"Current best parameters: {best_trial.params}")

    print("Starting new optimization run...")
    study.optimize(objective, n_trials=100, n_jobs=1)
    print("Optimization run completed.")

    # --- Final Results ---
    print("\n--- Optimization Finished ---")
    print(f"Best trial number: {study.best_trial.number}")
    print(f"Best return: {study.best_trial.value}")
    print(f"Best parameters: {study.best_trial.params}")