# %% [markdown]
# # ライブラリのインポート

# %%
import math
import datetime
from datetime import datetime, timezone, timedelta, date

from typing import Literal, List, Dict, Any, Iterable, Union,  Optional, Tuple, Set


from decimal import Decimal, ROUND_DOWN, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, getcontext
from pydantic import BaseModel, Field, PrivateAttr
from sortedcontainers import SortedSet

getcontext().prec = 20

import numpy as np
import pandas as pd
# 表示設定：すべてのカラムを表示
from pathlib import Path
import optuna
from optuna.trial import TrialState

from modules.module_v93 import *

# %%
symbol = 'BTC'
today_str: str = '20250904'
start_year: int = 2025

# 1. シンボルごとの設定を辞書にまとめる
market_params = {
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

# 2. 現在のシンボルに応じた設定を取得
current_market_params = market_params[symbol]

# %%
def objective(trial):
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
    # ✅ 設定されたパラメータを表示
    print(rate_config)
    trading_config = TradingConfig(
    market=MarketConfig(
        size_tick=current_market_params['size_tick'],
        price_tick=current_market_params['price_tick'],
        fee=current_market_params['fee'],
    ),
    rate=rate_config,
    )
    paths = LogPaths(
        symbol=symbol,
        start_year=start_year,
        trial_num=trial.number,
        today_str=today_str,
    )

    configs = Configs(
        trading=trading_config,
        paths=paths
    )

    ohlcv_df, dfs = load_ohlcv(configs=configs)
    # ohlcv_df = ohlcv_df.rename(columns={
    # "op": "open",
    # "hi": "high",
    # "lo": "low",
    # "cl": "close"
    # })

    # ohlcv_df = culculate_atr(ohlcv_df=ohlcv_df, window_size=window_size)

    previous_month = None
    previous_year = None

    for i in range(len(ohlcv_df)):
        ohlcv_record = ohlcv_df.iloc[i]                # 今回処理する1行

        # インデックスが timestamp の場合は index を取得
        timestamp = ohlcv_record.name if ohlcv_df.index.name == "timestamp" else ohlcv_record["timestamp"]

        ohlcv_record = ohlcv(
            timestamp=timestamp,
            open=Decimal(str(ohlcv_record["op"])),
            high=Decimal(str(ohlcv_record["hi"])),
            low=Decimal(str(ohlcv_record["lo"])),
            close=Decimal(str(ohlcv_record["cl"])),
            atr=Decimal(str(ohlcv_record["atr"])),
            volume=Decimal(str(ohlcv_record["volume"]))
        )

        dfs = main(configs=configs, dfs=dfs, ohlcv_record=ohlcv_record)

        # もし前回の月と異なる場合は、月初めの処理を行う
        current_month = (ohlcv_record.timestamp.year, ohlcv_record.timestamp.month)

        if previous_year is None:
            previous_year = current_month[0]
            print(f"Year changed: {current_month[0]}")
        elif current_month[0] != previous_year:
            # 年が変わった場合、前年の月を更新
            previous_year = current_month[0]

            print(f"Year changed: {current_month[0]}")

        if previous_month is None:
            previous_month = current_month
        elif current_month != previous_month:
            last_idx = dfs.asset_log.index[-1]

            for col in ["cash", "total_principal", "total_assets"]:
                dfs.asset_log.at[last_idx, col] += 50000
            print(f"{current_month[0]}年{current_month[1]}月：所持金+50000")

            # Parquetとして保存（indexは保存しない）
            # object型の列を全部strに変換（PyArrowが怒りやすいので事前に対応）
            for col in dfs.order_log.select_dtypes(include="object").columns:
                dfs.order_log[col] = dfs.order_log[col].astype(str)

            for col in dfs.asset_log.select_dtypes(include="object").columns:
                dfs.asset_log[col] = dfs.asset_log[col].astype(str)

            dfs.order_log.to_parquet(configs.paths.order_log_path, index=False)
            dfs.asset_log.to_parquet(configs.paths.asset_log_path, index=False)
            dfs = normalize_log_df(dfs)

            previous_month = current_month

        # ここで枝刈り条件を評価
        if dfs.asset_log.iloc[-1]["cash"] < rate_config.initial_buy_money:
            print(f"Trial {trial.number}: Cash ({dfs.asset_log.iloc[-1]['cash']}) is less than initial buy money ({rate_config.initial_buy_money}). Pruning this trial.")
            for col in dfs.asset_log.select_dtypes(include="object").columns:
                dfs.asset_log[col] = dfs.asset_log[col].astype(str)
            dfs.asset_log.to_parquet(configs.paths.asset_log_path, index=False)
            dfs = normalize_log_df(dfs)

            raise optuna.exceptions.TrialPruned() # 枝刈りを行う

        # 条件を満たす行があるか確認
        if ( (dfs.asset_log['trasaction_num'] >= 1000) & (dfs.asset_log['cript'] == 0) ).any():
            print(f"Trial {trial.number}: 保有暗号資産が0になったので枝狩りします。")
            for col in dfs.asset_log.select_dtypes(include="object").columns:
                dfs.asset_log[col] = dfs.asset_log[col].astype(str)
            dfs.asset_log.to_parquet(configs.paths.asset_log_path, index=False)
            dfs = normalize_log_df(dfs)
            raise optuna.exceptions.TrialPruned()



    for col in dfs.asset_log.select_dtypes(include="object").columns:
        dfs.asset_log[col] = dfs.asset_log[col].astype(str)
    dfs.asset_log.to_parquet(configs.paths.asset_log_path, index=False)
    dfs = normalize_log_df(dfs)

    return dfs.asset_log["total_assets"].iloc[-1] - dfs.asset_log["total_principal"].iloc[-1]  # または純利益やドローダウン等

# %%
if __name__ == "__main__":
    paths = LogPaths()
    pre_best_params_list = get_pre_best_params_and_adjust_types(paths.pre_best_params_path)
    # ✅ 読み込み用のDBを指定してstudyを作成

    if not paths.optuna_db_path.exists():
        open(paths.optuna_db_path, 'w').close()  # 空のファイルを作成
        print(f"new create {paths.optuna_db_path}")

    # パラメータの相関を考慮して最適化
    sampler = optuna.samplers.TPESampler(multivariate=True,consider_prior=False, n_startup_trials=50)

    checkpoint_filename_save = f"sqlite:///{paths.optuna_db_path}"

    # SQLiteまたはその他のストレージからstudyをロード
    # study = optuna.load_study(study_name="GMO_" + paths.symbol, storage=checkpoint_filename_save)
    study_name = "GMO_" + paths.symbol + f"after{paths.start_year}"
    try:
        study = optuna.load_study(
            study_name=study_name,
            storage=checkpoint_filename_save,
        )
    except KeyError:
        print(f"Study {study_name} not found. Creating a new one.")
        study = optuna.create_study(
            study_name=study_name,
            storage=checkpoint_filename_save,
            sampler=sampler,  # 任意
            direction="maximize"  # または "minimize"
        )

    # 再試行対象となる失敗・未完了の試行を取得
    retry_trials = [t for t in study.trials if t.state != TrialState.COMPLETE]

    print(f"対象の再試行数: {len(retry_trials)}")

    for t in retry_trials:
        print(f"⏳ Trial {t.number} を再試行中...")

        try:
            trial = NumberedFixedTrial(number=t.number, params=t.params)
            score = objective(trial)

            # 再実行結果を COMPLETE 状態として反映
            # study.tell(t, TrialState.COMPLETE, values=[score])
            study.tell(trial=t.number, values=[score], state=TrialState.COMPLETE)


            print(f"✅ Trial {t.number} を再実行・登録しました。score={score}")
        except Exception as e:
            print(f"❌ Trial {t.number} の再実行に失敗しました: {e}")

    def enqueue_if_not_exists(study, params: dict):
        # 既存の全パラメータ（辞書）を取得
        existing_params = [t.params for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]

        # 同じパラメータがすでに存在していないか確認
        if params not in existing_params:
            study.enqueue_trial(params)
            print(f"✅ Enqueued: {params}")
        else:
            print(f"⏭️ Skipped (already tried): {params}")

    for params in pre_best_params_list:
        enqueue_if_not_exists(study, params)
        # study.enqueue_trial(params)

    # 最適化試行が存在しない場合は1件だけ実行
    if len(study.trials) == 0:
        print("No trials found in the database. Running optimization...")
        study.optimize(objective, n_trials=4, n_jobs=1)

    # COMPLETEな試行があるか確認してからbest_trial取得
    complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]

    if not complete_trials:
        print("No valid (COMPLETE) trials found yet. Skipping best_trial output.")
    else:
        best_trial = study.best_trial
        print(f"現時点の最適なパラメータ: {best_trial.params}")
        print("最適化されたリターン:", best_trial.value)

    print("Starting optimization...")
    study.optimize(objective, n_trials=100, n_jobs=1)
    print("Optimization completed.")

    # ✅ 結果の表示
    print(f"Best trial: {study.best_trial.params}")

    # ✅ 最適なハイパーパラメータを取得
    best_params = study.best_params.copy()  # コピーして変更可能にする





# %%
# study.trials

# %%



