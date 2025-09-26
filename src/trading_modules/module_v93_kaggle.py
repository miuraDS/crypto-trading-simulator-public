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


# パラメータ管理
# MarketConfigクラスは取引市場に関する設定を管理する
class MarketConfig(BaseModel):
    size_tick: Decimal = Decimal("0.0001")  # 最小価格単位（ティックサイズ）
    price_tick: Decimal = Decimal("1")
    max_pool_num: int = 100            # プールできる注文の最大数
    fee: Decimal = Decimal("-0.0001")  # 取引手数料（例：0.1% = 0.001）


# レートに関する設定を管理するクラス
class RateConfig(BaseModel):
    lower_rate: Decimal = Decimal("0.997")  # 買い注文時の下限レート（例：直近価格の99.7%）
    lower_rate_atr_buy: Decimal = Decimal("0.1")  # ATRを使った買い注文の下限レート調整値
    higher_rate_atr_sell: Decimal = Decimal("0.5")  # ATRを使った売り注文の上限レート調整値
    margin_rate: Decimal = Decimal("0.002") # 最小利益率（前回取引金額からの最小利益率）
    r_anual: Decimal = Decimal("100") # 年間ターゲット利回り（%）
    asset_anual: Decimal = Decimal("50") # 資産の年間成長率推定値（%）
    interval_min: Decimal = Decimal("0.25") # 取引間隔（分単位）
    initial_buy_money: int = 1000 # 初回買い注文の金額
    upper_prices_gap: Decimal = Decimal("0.0015") # 価格の間隔割合（例：0.1% = 0.001）
    lower_prices_gap: Decimal = Decimal("0.001") # 価格の間隔割合（例：0.1% = 0.001）
    far_too_high_border: Decimal = Decimal("200") # 価格が高すぎると判断する閾値（%）
    far_too_low_border: Decimal = Decimal("20") # 価格が低すぎると判断する閾値（%）

    # @property
    # def interval_sec(self) -> int:
    #     # 取引間隔（秒単位）を返す
    #     return int(self.interval_min * 60)

    @property
    def r_per_minute(self) -> Decimal:
        # 1分あたりの利回りを計算して返す
        minutes_per_year = Decimal(365 * 24 * 60)
        return (Decimal(1) + self.r_anual / Decimal(100)) ** (Decimal(1) / minutes_per_year) - Decimal(1)

    @property
    def r_per_interval(self) -> Decimal:
        # interval_minごとの利回りを計算して返す
        return (Decimal(1) + self.r_per_minute) ** self.interval_min - Decimal(1)

    @property
    def asset_per_minute(self) -> Decimal:
        # 1分あたりの資産成長率を計算して返す
        minutes_per_year = Decimal(365 * 24 * 60)
        return (Decimal(1) + self.asset_anual / Decimal(100)) ** (Decimal(1) / minutes_per_year) - Decimal(1)

    @property
    def required_minutes_to_exceed_gap(self) -> Decimal:
        """
        (1 + r_per_minute) ** x > 1 + prices_gap を満たす最小の整数 x を返す
        """
        base = float(1 + self.r_per_minute)
        target = float(1 + self.upper_prices_gap)
        if base <= 1:
            return Decimal("Infinity")  # 利率がゼロまたは負なら永久に超えない
        x = math.log(target) / math.log(base)
        return Decimal(str(math.ceil(x)))

class LogPaths(BaseModel):
    load_folder_str : str = "/kaggle/input/btc-2019-0821-1312/BTC_2019_0903_1048"

    pre_best_params_path : str = "/kaggle/input/pre-best-params-v93-0810/pre_best_params_v93.json"  # 最適化前のパラメータを保存するJSONファイルのパス

    FORMATTED_TIME: str = datetime.now().strftime("%Y%m%d_%H%M")

    # ]# 最適化前のパラメータリスト
    load_data_flg:bool = True # データを更新するフラグ(Trueなら最適化データ引継ぎ、Falseなら新規データ)
    symbol: str = "BTC"
    # 取得するデータの時間間隔(分)
    start_year: int = 2019
    interval_min: int = 1
    trial_num: int = 1 # # Optunaのトライアル番号
    ohlcv_datas_folder: str = "/kaggle/input/df-ohlcv-sol-1min-20250904-preprocesse_ex"

    _database_folder: Path = PrivateAttr()

    _optuna_db_folder: Path = PrivateAttr()
    _load_folder: Path = PrivateAttr()  # ← これを追加
    _load_database_folder: Path = PrivateAttr()
    _load_optuna_db_folder: Path = PrivateAttr()
    _save_folder: Path = PrivateAttr()

    today_str: str = '20250810'

    def model_post_init(self, __context):
        self._load_folder = Path(self.load_folder_str)
        self._load_database_folder = self._load_folder / Path("database") # 読み込み用
        self._load_optuna_db_folder = self._load_folder / Path("optuna_db") # 読み込み用
        self._save_folder = Path(f"/kaggle/working/{self.symbol}_{self.start_year}_{self.FORMATTED_TIME}")
        self._database_folder = self._save_folder / Path("database") # save用
        self.ohlcv_datas_folder = Path(self.ohlcv_datas_folder)
        self._optuna_db_folder = self._save_folder / Path("optuna_db")
        self._database_folder.mkdir(parents=True, exist_ok=True)
        self._optuna_db_folder.mkdir(parents=True, exist_ok=True)

        def is_path_valid(p: Path) -> bool:
          """
          パスの親ディレクトリ名と最下層のフォルダ名が、指定された命名規則に
          沿って一致するかを判定します。一致しない場合は例外を送出します。

          - 親フォルダ形式: {シンボル小文字}-{年}-{月日}-{時分}
          - 最下層フォルダ形式: {シンボル大文字}_{年}_{月日}_{時分}

          Args:
            p: 判定対象のPathオブジェクト

          Returns:
            シンボル名と年月日時間が一致すればTrueを返す

          Raises:
            ValueError: パスが命名規則に合わない場合、またはシンボル/日時が一致しない場合
          """
          # p.parent.name は親ディレクトリ名を取得します (例: 'xrp-2019-0624-0042')
          parent_dir_name = p.parent.name
          # p.name は最下層のフォルダ名/ファイル名を取得します (例: 'XRP_2019_0624_0042')
          bottom_name = p.name

          # --- 名前の分割 ---
          # 命名規則に合わない場合、ここでValueErrorが発生し、呼び出し元に送出されます。
          parent_symbol, parent_datetime = parent_dir_name.split('-', 1)
          bottom_symbol, bottom_datetime = bottom_name.split('_', 1)

          # --- 判定 ---
          # 1. シンボル名が一致するか確認
          is_symbol_match = parent_symbol.lower() == bottom_symbol.lower()
          if not is_symbol_match:
              raise ValueError(f"シンボルが一致しません: 親='{parent_symbol}', 子='{bottom_symbol}'")

          # 一旦コメントアウト
          # # 2. 年月日時が一致するか確認
          # is_datetime_match = parent_datetime == bottom_datetime.replace('_', '-')
          # if not is_datetime_match:
          #     raise ValueError(f"日時が一致しません: 親='{parent_datetime}', 子='{bottom_datetime.replace('_', '-')}'")

          # 全てのチェックをパスした場合のみTrueを返す
          return True
        print(f"passチェック:{is_path_valid(self._load_folder)}")

        # symbolとstart_yearが_pathに含まれているか確認
        load_path_str = str(self._load_folder)

        missing_keywords = []
        if self.symbol not in load_path_str:
            missing_keywords.append(self.symbol)
        if str(self.start_year) not in load_path_str:
            missing_keywords.append(str(self.start_year))

        if missing_keywords:
            raise ValueError(
                f"_load_folder '{self._load_folder}' に以下のキーワードが含まれていません: {', '.join(missing_keywords)}"
            )

    @property
    def order_log_path(self) -> Path:
        return self._database_folder / f"order_log_trial{self.trial_num:04}.parquet"

    @property
    def asset_log_path(self) -> Path:
        return self._database_folder / f"asset_log_trial{self.trial_num:04}.parquet"

    @property
    def load_order_log_path(self) -> Path:
        return self._load_database_folder / f"order_log_trial{self.trial_num:04}.parquet"

    @property
    def load_asset_log_path(self) -> Path:
        return self._load_database_folder / f"asset_log_trial{self.trial_num:04}.parquet"

    @property
    def ohlcv_datas_path(self) -> Path:
        return self.ohlcv_datas_folder / f'df_ohlcv_{self.symbol}_{self.interval_min}min_{self.today_str}_preprocessed.parquet'

    @property
    def optuna_db_path(self) -> Path:
        return self._optuna_db_folder / f'optuna_db_{self.symbol}_GMOBot.db'

    @property
    def load_optuna_db_path(self) -> Path:
        return self._load_optuna_db_folder / f'optuna_db_{self.symbol}_GMOBot.db'


class TradingConfig(BaseModel):
    market: MarketConfig
    rate: RateConfig



class Configs(BaseModel):
    trading: TradingConfig
    paths: LogPaths


class DataFrames(BaseModel):
    order_log: pd.DataFrame
    asset_log: pd.DataFrame

    model_config = {
        "arbitrary_types_allowed": True
    }

class LogBase(BaseModel):
    pass

# PydanticのBaseModel定義
class OrderLog(BaseModel):

    order_no: int                   # ローカル側の注文番号（内部管理用）
    transaction_num: int            # 約定番号（同一注文で複数約定した場合は増える）
    update_num: int                 # 更新回数（注文内容が修正された回数など）
    order_id: int                   # 取引所の注文ID（ユニークなID）

    updated_timestamp: datetime     # この注文の最終更新日時（約定やキャンセルなど）
    register_timestamp: datetime    # 注文登録時刻（新規注文のタイムスタンプ）

    side: Literal["BUY", "SELL"]    # 注文の方向（買い or 売り）

    principal: Decimal = Field(..., ge=0)         # 注文元本（JPY換算、0以上）
    transaction_money: int = Field(..., ge=0) # 実際に約定した金額（JPY換算、0以上）
    profit: int = Field(..., ge=0)            # 利益（JPY換算、0以上）
    total_amount: int = Field(..., ge=0)                        # 手数料・スリッページ等を含めた合計コスト（自由設定）

    initial_price: Decimal = Field(..., ge=0)     # 注文時の初期価格（レート、0以上）
    price: Decimal = Field(..., ge=0)             # 注文価格（最終決定された価格、0以上）
    size: Decimal = Field(..., ge=0)              # 注文サイズ（数量、0以上）


    status: Literal[
        "ORDERED",     # 発注済み
        "POOL",        # プール（保留中）に入っている
        "EXECUTED",    # 約定済み
        "MODIFYING",   # 注文変更中
        "CANCELLING",  # キャンセル処理中
        "CANCELLED",   # キャンセル済み
        "EXPIRED",     # 有効期限切れ
        "UPDATED",     # 更新情報反映済み（内部的更新）
        "CANCELED",     # タイポ防止で旧表記も保持（必要な場合）
        "EXPIRED",    # Post-Onlyで弾かれた場合(公式)
        "TOO_HIGH_PRICE", # 指値が高すぎる場合
        "TOO_LOW_PRICE", # 指値が低いすぎる場合
        "FAR_TOO_HIGH_PRICE", # 指値が高すぎる場合(自分の定義)
        "FAR_TOO_LOW_PRICE"   # 指値が低いすぎる場合(自分の定義)
    ]  # 注文の現在の状態（固定リテラルから選択）

class AssetLog(BaseModel):
    timestamp: datetime
    cash: int
    cript: Decimal  # 例: {"BTC": {"amount": 0.01, "value": 500000}}
    cript_price: Decimal  # 例: {"BTC": 500000}
    total_principal: int = Field(..., ge=0)  # 資産の元本（JPY換算、0以上）
    trasaction_num: int = Field(..., ge=0)  # 約定回数
    total_assets: int = Field(..., ge=0)

    class Config:
        allow_mutation = True


class OrderResponse(BaseModel):
    orderId: str                           # 注文ID
    side: Literal["BUY", "SELL"]          # 売買区分（"BUY": 買い, "SELL": 売り）
    size: Decimal                         # 発注数量（小数、文字列で返るが数値として扱う）
    price: Decimal                        # 注文価格（MARKET注文では0）
    status: str                           # 注文ステータス（例: "ORDERED", "CANCELED", "EXECUTED"）
    timestamp: datetime                   # 注文日時（ISO形式のタイムスタンプ）

class ohlcv(BaseModel):
    timestamp: datetime                   # タイムスタンプ
    open: Decimal                         # 始値
    high: Decimal                         # 高値
    low: Decimal                          # 安値
    close: Decimal                        # 終値
    atr: Decimal                     # ATR
    volume: Decimal                       # 出来高

from optuna.trial import FixedTrial

class NumberedFixedTrial:
    def __init__(self, number, params):
        self._trial = FixedTrial(params)
        self.number = number  # 独自の番号を外部に公開

    def __getattr__(self, name):
        # FixedTrial にある属性はすべて委譲
        return getattr(self._trial, name)

"""使用例
config = TradingConfig(
    market=MarketConfig(),
    rate=RateConfig(),
    paths=LogPaths(market="ETH"),
    system=SystemConfig()
)

# アクセス例
print(config.rate.r_per_interval)
print(config.paths.order_pool_path)
print(config.system.memory)
"""

# データ登録
def register_log(df: pd.DataFrame, log: LogBase) -> pd.DataFrame:
    new_row = pd.DataFrame([log.model_dump()])
    return pd.concat([df, new_row], ignore_index=True)

def register_asset_log(dfs: DataFrames, log: LogBase) -> pd.DataFrame:
    # AssetLogを辞書化し、シンボルカラム用にリネームして追加
    row = log.model_dump()

    # 行追加（1行目として）
    dfs.asset_log.loc[len(dfs.asset_log)] = row
    return dfs

# JSONファイルから過去の良かったパラメータを取得
import json
from typing import List, Dict, Any

def get_pre_best_params_and_adjust_types(filepath: str) -> List[Dict[str, Any]]:
    """
    JSONファイルから 'pre_best_params' のリストを読み込み、
    Optunaのenqueue_trialに渡すために各パラメータの型を調整して返します。
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

            if "pre_best_params" in data and isinstance(data["pre_best_params"], list):
                adjusted_params_list = []
                for param_set in data["pre_best_params"]:
                    adjusted_set = {}
                    for key, value in param_set.items():
                        # Optunaのsuggest_intに合わせるため、特定のパラメータをintに変換
                        # ここにあなたの目的関数のsuggest_*に対応する型変換ロジックを追加
                        if key in ["r_anual", "asset_anual", "initial_buy_money"]:
                            adjusted_set[key] = int(float(value)) # float経由で安全にintに変換
                        elif key in ["lower_rate", "lower_rate_atr_buy", "higher_rate_atr_sell",
                                    "margin_rate", "upper_prices_gap", "lower_prices_gap"]:
                            adjusted_set[key] = float(value) # floatに変換 (json.loadで既にfloatだが念のため)
                        else:
                            adjusted_set[key] = value # その他のキーはそのまま
                    adjusted_params_list.append(adjusted_set)
                return adjusted_params_list
            else:
                print(f"警告: '{filepath}' に 'pre_best_params' キーが見つからないか、リストではありません。")
                return []
    except FileNotFoundError:
        print(f"エラー: ファイル '{filepath}' が見つかりません。")
        return []
    except json.JSONDecodeError:
        print(f"エラー: '{filepath}' は無効なJSON形式です。")
        return []
    except Exception as e:
        print(f"予期せぬエラーが発生しました: {e}")
        return []

# --- Optunaでの使用例 ---
# この部分はあなたのOptunaコードに組み込んでください

# OptunaのStudyをセットアップ
# import optuna
# study = optuna.create_study()

# # JSONファイルから調整されたパラメータリストを取得
# enqueued_params = get_pre_best_params_and_adjust_types('your_params.json') # ファイルパスは適宜変更

# # 各パラメータセットをenqueueする
# if enqueued_params:
#     for params_to_enqueue in enqueued_params:
#         try:
#             # 型調整済みのパラメータセットをenqueue
#             study.enqueue_trial(params_to_enqueue)
#             print(f"パラメータセットをエンキューしました: {params_to_enqueue}")
#         except Exception as e:
#             print(f"エンキュー中にエラーが発生しました: {e}")
#             print(f"問題のパラメータセット: {params_to_enqueue}")
# else:
#     print("エンキューするパラメータがありませんでした。")

# その後、最適化を実行 (通常通り)
# study.optimize(objective, n_trials=...)

## atrを計算
def culculate_atr(ohlcv_df:pd.DataFrame, window_size:int) -> pd.DataFrame:

    df = ohlcv_df.copy()

    # 前日終値を計算
    # df["prev_close"] = df["close"].shift(1)
    df["prev_close"] = df["cl"].shift(1)

    # True Range（3通り）の最大値
    df["tr"] = pd.concat([
        (df["hi"] - df["lo"]),
        (df["hi"] - df["prev_close"]).abs(),
        (df["lo"] - df["prev_close"]).abs()
    ], axis=1).max(axis=1)

    # 14期間ATR（floatで計算）
    df["atr_float"] = df["tr"].rolling(window=window_size).mean()

    # Decimal化したいなら
    df["atr"] = df["atr_float"].apply(lambda x: Decimal(str(x)) if pd.notna(x) else None)

    # 不要な中間列を削除（任意）
    df = df.drop(columns=["prev_close", "tr", "atr_float"])

    return df

# 最適な価格を導出するための関数
def calc_min_price_without_rounding_loss(
    money: float | Decimal,
    max_price: float | Decimal,
    buy_prices: SortedSet,           # SortedSet[Decimal]
    trading_config: TradingConfig,
) -> Tuple[Decimal, Decimal, int]:
    """
    price : Decimal (price_tick の倍数)
    size  : Decimal (qty_tick   の倍数)
    total_cost : int (ceil 円)
    """

    # ---------- 0. 定数まわり ----------------------------------------
    qty_tick   = Decimal(str(trading_config.market.size_tick))         # 0.0001
    price_tick = Decimal(str(trading_config.market.price_tick))   # 1
    gap_rate   = Decimal(str(trading_config.rate.lower_prices_gap))     # 0.001 など

    # すべて整数スケールへ
    # ① 数量（size）を整数化するときの倍率
    #    qty_tick = 0.0001 ETH なら 1 / 0.0001 = 10 000
    #    → 0.0034 ETH は 34 tick（= 0.0034 * qty_scale）
    qty_scale = int((Decimal("1") / qty_tick).to_integral_value())   # 10000

    # ② 価格を整数化するときの倍率
    #    price_tick = 1 円なら 1 / 1 = 1（そのまま円）
    #    price_tick = 0.1 円なら 1 / 0.1 = 10（0.1 円 = 1 tick）
    price_scale = int((Decimal("1") / price_tick).to_integral_value())  # 1

    # ③ 左辺（size_int * price_int）と右辺（money_int * denom）の単位をそろえる係数
    #    = (数量を tick 数に変える倍率) × (価格を tick 数に変える倍率)
    #    ここでは 10000 × 1 = 10000
    denom = qty_scale * price_scale                                      # 10000

    # ④ 所持金を整数（円）に変換した値
    #    計算の途中で小数を扱わないための前処理
    money_int = int(Decimal(str(money)))                                 # 円

    # ⑤ 上限価格（max_price）を「価格 tick 数」で表した整数
    #    価格比較をすべて整数で行うためにスケール変換
    max_cap_int = int(Decimal(str(max_price)) * price_scale)             # 価格×scale

    # ---------- 1. 最大サイズ (tick 整数) ----------------------------
    size_int = (money_int * denom) // (max_cap_int)  # floor
    if size_int == 0:
        raise ValueError("所持金不足で 1 tick も買えません")

    # ---------- 2. size に対する予算内の最大価格 tick ---------------
    def budget_price_int(s_int: int, money_int: int) -> int:
        # 整数式で「この size で出せる最大価格」
        return (money_int * denom) // s_int           # floor

    def max_price_int(s_int: int, money_int: int) -> int:

        return max(1, min(max_cap_int, budget_price_int(s_int, money_int)))

    origin_money_int = money_int
    money_int = int(Decimal(str(size_int*max_cap_int))/denom)
    money_diff = 0
    initial_money_int = money_int

    # ---------- 3. 条件を満たす price_int を探索 --------------------
    while True:


        money_int = initial_money_int - money_diff
        price_int = max_price_int(size_int, money_int)
        # print(f'calc_min_price_without_rounding_loss->price_int:{price_int} size_int:{size_int} money_int:{money_int} origin_money_int:{origin_money_int} initial_money_int:{initial_money_int} money_diff:{money_diff}')

        # ---------- . 余力で size を一気に +tick 拡張 ------------------
        extra_tick = (origin_money_int * denom // price_int) - size_int
        if extra_tick > 0:
            size_int += extra_tick
            money_int = int(Decimal(str(size_int*price_int))/denom)
            money_diff = 0
            initial_money_int = money_int

            continue

        price_dec = Decimal(price_int) / price_scale
        size_dec  = Decimal(size_int)  / qty_scale

        # 予算チェック (ceil)
        total_cost = (price_dec * size_dec * (1 + trading_config.market.fee)).quantize(
                            Decimal("1"), ROUND_CEILING)
        if total_cost > money_int:
            price_int = max(1, price_int - 1)
            continue

        # マイナス手数料の場合、feeを考慮してtotal_costを超えないような価格を計算
        extra_price = (total_cost/size_dec/ (1 + trading_config.market.fee) - price_dec).quantize(
                                trading_config.market.price_tick, ROUND_DOWN)
        if extra_price >= trading_config.market.price_tick:
            price_dec += extra_price
            total_cost = (price_dec * size_dec * (1 + trading_config.market.fee)).quantize(
                                Decimal("1"), ROUND_CEILING)



        # ±gap% の衝突チェック
        lo = price_dec * (1 - gap_rate)
        hi = price_dec * (1 + gap_rate)
        idx = buy_prices.bisect_left(lo)
        if idx < len(buy_prices) and buy_prices[idx] < hi:

            money_diff += max(1, int(gap_rate*price_dec*size_dec))  # 1 tick の価格を引く
            continue

        break  # price_dec と size_dec が確定



    return price_dec, size_dec, int(total_cost)

def calc_minimum_sell_price(
    size: float | Decimal,
    money: float | Decimal,
    y_rate: Decimal = Decimal("0.001"),
    sell_prices: SortedSet = SortedSet(),          # ← 昇順・重複なし
    trading_config = TradingConfig,
) -> Dict[str, Decimal]:
    """
    最小売値を price_tick 刻みで返す (Decimal)。
    戻り値の total_cost は int（円）。
    """
    """
    指定されたETH数量を売却して、money円に対してy_rate以上の利益を得るために必要な
    最小の売値（1円単位、切り上げ）を求める。さらに、実際の利益が1円以上になるように調整する。

    Parameters:
        size (float): 売却するETHの数量（例: 0.001単位）
        money (float): 購入に使った金額（円）
        y_rate (float): 必要な利益率（%ではない割合）
        ETH_tick (Decimal): ETHの価格刻み（例: 1, 0.1, 10など）

    Returns:
        Dict[str, Decimal]: 以下の項目を含む辞書
            - size: ETH数量
            - min_sell_price: 必要な最小売値（円）
            - earned_yen: 売却によって得られる実際の金額（切り捨て済）
            - actual_profit: 実際の利益（円）
            - actual_percent: 実際の利益率（%）
    """

    if not size:
        raise ValueError("ETH 数量が 0")

    # ------------- ① 基本パラメータを整数化 --------------------------
    qty = Decimal(str(size))
    money = Decimal(str(money))

    price_tick = trading_config.market.price_tick
    price_scale = int((Decimal("1") / price_tick).to_integral_value())

    gap_rate = Decimal(str(trading_config.rate.upper_prices_gap))       # 例: 0.001
    one_yen  = Decimal("1")

    # ------------ ② 利益条件を満たす最小価格 (整数 tick) --------------
    target_yen = (money * (Decimal("1") + y_rate)).quantize(one_yen,
                                                            rounding=ROUND_CEILING)
    # 最小価格 = ceil(target_yen / qty) を price_tick で切り上げ
    min_price_dec = (target_yen / qty).quantize(price_tick, rounding=ROUND_CEILING)
    price_int = int(min_price_dec * price_scale)

    # ------------ ③ 価格衝突 & 利益不足を O(log n) で調整 ------------
    while True:
        price_dec = Decimal(price_int) / price_scale

        earned_yen = (qty * price_dec * (1 - trading_config.market.fee)).quantize(one_yen, rounding=ROUND_FLOOR)

        diff_price = (price_dec - earned_yen / qty).quantize(price_tick, rounding=ROUND_DOWN)
        # print(f"diff_price:{diff_price}, price_dec:{price_dec}")
        if diff_price >= price_tick:
            price_dec -= diff_price

        # ±gap% に既存注文があるか？（SortedSet: O(log n)）
        lo = price_dec * (1 - gap_rate)
        hi = price_dec * (1 + gap_rate)
        idx = sell_prices.bisect_left(lo)
        if idx < len(sell_prices) and sell_prices[idx] < hi:
            price_int += 1      # 近すぎ → 1 tick 上げ
            continue


        if earned_yen < target_yen:
            price_int += 1      # 利益不足なら 1 tick 上げ
            continue
        break                   # 条件クリア


    # ------------ ④ 指標値をまとめて返す ----------------------------
    profit     = (earned_yen - money)
    profit_pct = (profit / money * Decimal("100")).quantize(Decimal("0.01"))

    return {
        "size": qty,
        "min_sell_price": price_dec,
        "earned_yen": earned_yen,
        "actual_profit": profit,
        "actual_percent": profit_pct,
    }

## dfs の型を変換
from pydantic import ValidationError

# OrderLogのスキーマに合わせてDataFrameを正規化
def normalize_log_df(dfs: pd.DataFrame) -> pd.DataFrame:
    cleaned_order_log = []
    cleaned_asset_log = []

    # モデルからカラム名を取得（空でも構造を維持）
    order_columns = list(OrderLog.model_fields.keys())
    asset_columns = list(AssetLog.model_fields.keys())

    for i, row in dfs.order_log.iterrows():
        try:
            order_log = OrderLog(
                order_no=int(row["order_no"]),
                transaction_num=int(row["transaction_num"]),
                update_num=int(row["update_num"]),
                order_id=str(row["order_id"]),
                updated_timestamp=pd.to_datetime(row["updated_timestamp"]),
                register_timestamp=pd.to_datetime(row["register_timestamp"]),
                side=str(row["side"]),
                principal=int(str(row["principal"])),
                transaction_money=int(row["transaction_money"]),
                profit=int(row["profit"]),
                total_amount=int(row["total_amount"]),
                initial_price=Decimal(str(row["initial_price"])),
                price=Decimal(str(row["price"])),
                size=Decimal(str(row["size"])),
                status=str(row["status"]),
            )
            cleaned_order_log.append(order_log.model_dump())
        except (ValidationError, KeyError, ValueError) as e:
            # print(dfs.order_log)
            print(f"スキップ：index={i} エラー={e}")

    for i, row in dfs.asset_log.iterrows():
        try:
            asset_log = AssetLog(
                timestamp=row["timestamp"],
                cash=int(row["cash"]),
                cript=Decimal(str(row["cript"])),
                cript_price=Decimal(str(row["cript_price"])),
                total_principal=int(row["total_principal"]),
                trasaction_num=int(row["trasaction_num"]),
                total_assets=int(row["total_assets"]),
            )
            cleaned_asset_log.append(asset_log.model_dump())
        except (ValidationError, KeyError, ValueError) as e:
            # print(dfs.order_log)
            print(f"スキップ：index={i} エラー={e}")

    # 空でもカラム構造を維持
    dfs.order_log = pd.DataFrame(cleaned_order_log, columns=order_columns)
    dfs.asset_log = pd.DataFrame(cleaned_asset_log, columns=asset_columns)

    return dfs

# dfs.order_log = normalize_order_log_df(dfs.order_log)

def load_ohlcv(configs: Configs) -> DataFrames:
    # order_logの読み込み
    print("load_dataframes")

    ohlcv_df = pd.read_parquet(configs.paths.ohlcv_datas_path)

    # 取得対象日付
    # last_asset_timestamp = pd.Timestamp(f"{configs.paths.start_year}-01-01")
    last_asset_timestamp = pd.Timestamp(f"{configs.paths.start_year}-01-01", tz="UTC")

    # ohlcv_dfのtimestamp列がindexであるか、列であるかを確認
    if ohlcv_df.index.name == "timestamp":

        # Indexがtimestampなら、indexベースでフィルタ
        ohlcv_df = ohlcv_df.loc[ohlcv_df.index > last_asset_timestamp]
        if int(configs.paths.start_year) != 2025:
            # 2. timestampを昇順にソート
            ohlcv_df = ohlcv_df.sort_index()

            # 3. 指定された年のデータのみ抽出
            df_year = ohlcv_df[ohlcv_df.index.year == int(configs.paths.start_year)]

            # 4. clが最大となるtimestampを取得
            max_cl_timestamp = df_year['cl'].idxmax()

            # 5. そのtimestamp以降のデータを取得
            ohlcv_df = ohlcv_df[ohlcv_df.index > max_cl_timestamp]
    else:

        # timestampが列にある場合
        ohlcv_df = ohlcv_df.loc[ohlcv_df["timestamp"] > last_asset_timestamp]
        if int(configs.paths.start_year) != 2025:
            # 2. timestampを昇順にソート
            ohlcv_df = ohlcv_df.sort_index()

            # 3. 指定された年のデータのみ抽出
            df_year = ohlcv_df[ohlcv_df.index.year == int(configs.paths.start_year)]

            # 4. clが最大となるtimestampを取得
            max_cl_timestamp = df_year['cl'].idxmax()

        # 5. そのtimestamp以降のデータを取得
        ohlcv_df = ohlcv_df[ohlcv_df.index >= max_cl_timestamp]
    if configs.paths.load_order_log_path.exists():
        order_log_df = pd.read_parquet(configs.paths.load_order_log_path)
    else:
        if (configs.paths.load_data_flg == True) and (not configs.paths._load_folder.exists()):
            raise ValueError("入力データの指定パスに誤りがあります")
        order_log_df = pd.DataFrame(columns=[
            "order_no", "transaction_num", "update_num", "order_id",
            "updated_timestamp", "register_timestamp", "side",
            "principal", "transaction_money","profit", "total_amount",
            "initial_price", "price", "size",  "status"
        ])

    if configs.paths.load_asset_log_path.exists():
        asset_log_df = pd.read_parquet(configs.paths.load_asset_log_path)

        dfs = normalize_log_df(DataFrames(order_log=order_log_df, asset_log=asset_log_df))

        # asset_logの最後のtimestampを取得
        last_asset_timestamp = dfs.asset_log["timestamp"].iloc[-1]

        # ohlcv_dfのtimestamp列がindexであるか、列であるかを確認
        if ohlcv_df.index.name == "timestamp":
            # Indexがtimestampなら、indexベースでフィルタ
            ohlcv_df = ohlcv_df.loc[ohlcv_df.index > last_asset_timestamp]
        else:
            # timestampが列にある場合
            ohlcv_df = ohlcv_df.loc[ohlcv_df["timestamp"] > last_asset_timestamp]
        return ohlcv_df, dfs


    else:
        asset_log_df = pd.DataFrame(columns=[
            "timestamp", "cash", "cript", "cript_price", "total_principal","trasaction_num", "total_assets"
        ])
        # 最初のレコード（Series）を取得
        print(ohlcv_df.head(1))
        initial_row = ohlcv_df.iloc[0]
        timestamp = initial_row.name if ohlcv_df.index.name == "timestamp" else initial_row["timestamp"]
        initial_asset_log = AssetLog(
            timestamp=timestamp,
            cash=300000,
            cript=Decimal("0"),
            # cript_price=Decimal("11564"),
            cript_price=Decimal("0"),
            total_principal=300000,
            trasaction_num=0,
            total_assets=300000,
            )
        dfs = DataFrames(order_log=order_log_df, asset_log=asset_log_df)
        dfs = register_asset_log(dfs=dfs, log=initial_asset_log)
        return ohlcv_df, normalize_log_df(dfs)




# dfs = load_dataframes(configs=configs)

## 初回買い注文
def initial_buy_order(trading_config: TradingConfig, dfs: DataFrames,ohlcv_record:ohlcv):
    #  ETFの分足とATRを取得
    close_buy_price = ohlcv_record.close - ohlcv_record.atr*trading_config.rate.lower_rate_atr_buy # 買い価格の下限
    buy_money = trading_config.rate.initial_buy_money # 購入金額
    executed_buy = dfs.order_log[
        (dfs.order_log["status"] == "EXECUTED") &
        (dfs.order_log["side"] == "BUY")
        ].sort_values("updated_timestamp", ascending=False)

    if not executed_buy.empty:
        latest_buy_price = executed_buy.iloc[0]["price"]*(Decimal(1)-trading_config.rate.margin_rate)
    else:
        latest_buy_price = close_buy_price

    executed_sell = dfs.order_log[
        (dfs.order_log["status"] == "EXECUTED") &
        (dfs.order_log["side"] == "SELL")
    ].sort_values("updated_timestamp", ascending=False)

    if not executed_sell.empty:
        latest_sell_price = executed_sell.iloc[0]["price"]*(Decimal(1)-trading_config.rate.margin_rate)
    else:
        latest_sell_price = close_buy_price

    buy_price = min(close_buy_price,
                    latest_sell_price,
                    latest_buy_price,
            )

    # 買い注文
    buy_price, buy_size, transaction_money = calc_min_price_without_rounding_loss(money=buy_money,
                                                                                max_price=buy_price,
                                                                                buy_prices=SortedSet(),
                                                                                trading_config=trading_config)
    # buy_size を小数点以下4桁で四捨五入
    buy_size = Decimal(str(buy_size)).quantize(Decimal(trading_config.market.size_tick), rounding=ROUND_HALF_UP)

    # buy_price を整数化（小数点以下を切り捨て）
    buy_price = Decimal(str(buy_price)).quantize(Decimal("1"), rounding=ROUND_DOWN)


    order_log_data = {
        "order_no": int(np.max(dfs.order_log["order_no"]) + 1) if not dfs.order_log.empty else 1,
        "transaction_num": 0,
        "update_num": 0,
        "order_id": np.max(dfs.order_log["order_id"]) + 1 if not dfs.order_log.empty else 1,
        "updated_timestamp": ohlcv_record.timestamp,
        "register_timestamp": ohlcv_record.timestamp,
        "side": "BUY",
        "principal": Decimal(str(buy_money)),
        "transaction_money": Decimal(str(transaction_money)),
        "profit": 0,  # 利益は初回は0
        "total_amount": trading_config.rate.initial_buy_money,  # 利益込みでない場合は元本と同じ
        "initial_price": Decimal(str(buy_price)),
        "price": Decimal(str(buy_price)),
        "size": Decimal(str(buy_size)),
        "status": "ORDERED"
    }
    order_log = OrderLog(**order_log_data)

    # 新しい注文をデータベースに追加
    dfs.order_log = register_log(df=dfs.order_log, log=order_log)

## 売却対象のポジション情報をもとに、Exit注文（売り注文）を生成してプールに保存
def store_sell_pool(
    order_log: OrderLog, # 最後の約定買い注文に関する情報
    trading_config: TradingConfig,
    dfs: DataFrames,
    sell_prices: SortedSet = SortedSet(),
    ) -> DataFrames:
    """
    売却対象のポジション情報をもとに、Exit注文（売り注文）を生成し、
    注文プール（order_pool_df）に新たな1行として追加する。

    パラメータ:
        order_log (OrderLog): 約定した最後の買い注文に関する情報
        order_pool_df (pd.DataFrame): 売り注文の情報を格納していくDataFrame。
    戻り値:
        pd.DataFrame: 新しい売り注文が追加された注文プールのDataFrame。
    """
    now = pd.Timestamp.now(tz="Asia/Tokyo")  # 現在時刻（日本時間）を取得

    # 実際の取得価格（掛け算して1円単位で切り上げ）
    bought_money = (order_log.price * order_log.size * (1 + trading_config.market.fee)).quantize(Decimal("1"), rounding=ROUND_CEILING)

    # 利益率の小さい方を選び、売り注文の条件を計算
    sell_order = calc_minimum_sell_price(
        size=order_log.size,
        money=bought_money,
        y_rate=max(trading_config.rate.margin_rate, trading_config.rate.r_per_interval),
        sell_prices=sell_prices,
        trading_config=trading_config,
    )

    sell_prices.add(sell_order["min_sell_price"])

    new_order_log = OrderLog(
            order_no=order_log.order_no, # この注文の元手の識別番号
            transaction_num=order_log.transaction_num + 1, # この元手での売却回数
            update_num=0,
            order_id=0,
            updated_timestamp=now,
            register_timestamp=now,
            side="SELL",

            principal=Decimal(order_log.principal),
            transaction_money=Decimal(sell_order["earned_yen"]),
            profit=int(sell_order["actual_profit"]),
            total_amount=Decimal(order_log.total_amount + sell_order["actual_profit"]),

            initial_price=order_log.price,
            price=Decimal(sell_order["min_sell_price"]),
            size=Decimal(sell_order["size"]),
            status="POOL"
        )

    dfs.order_log = register_log(df=dfs.order_log, log=new_order_log)

    return dfs, sell_prices

## エントリー買い価格を決定
def get_entry_buy_price(order_log : OrderLog, trading_config: TradingConfig, ohlcv_record:ohlcv) -> Decimal:
    """
    買いのエントリー価格を決定する関数（最大3回までリトライ）。

    Args:
        order_detail (Dict[str, str]): 注文の詳細情報。注文価格は 'price' キーで取得。
        trading_config (TradingConfig): トレーディング設定情報。

    Returns:
        Decimal: 決定された新規買いエントリー価格。
    """
    fallback_price = max((order_log.price * trading_config.rate.lower_rate).quantize(trading_config.market.price_tick, rounding=ROUND_DOWN), 1)

    # エントリー価格候補を2通り計算し、小さい方を採用
    new_buy_price = min(
        fallback_price,
        ohlcv_record.close - ohlcv_record.atr*trading_config.rate.lower_rate_atr_buy # 買い価格の下限
    )
    return new_buy_price  # 成功時は即返す

## 買い対象のポジション情報をもとに、Exit注文（買い注文）を生成してプールに保存
def store_buy_pool(
                    order_log: OrderLog,
                    buy_prices: set,
                    trading_config: TradingConfig,
                    dfs: DataFrames,
                    ohlcv_record: ohlcv,
                ) -> pd.DataFrame:
    """
    過去の売却記録をもとに、最適な買い注文（エントリー）情報を作成し、
    注文プール（order_pool_df）に新しい行として追加する。

    パラメータ:
        total_amount (Decimal): 次の買いに使う資金（元本＋利益）。
        order_log (OrderLog): 最後の売り注文情報（1行のDataFrame）。
        order_pool_df (pd.DataFrame): 注文プールを格納しているDataFrame。
        buy_prices (set): 現在の買い注文価格の候補群。
        tick (Decimal): 価格の最小刻み単位。

    戻り値:
        pd.DataFrame: 新しい買い注文を追加した注文プールのDataFrame。
    """
    # エントリー買い価格を決定
    min_buy_price = get_entry_buy_price(
        order_log=order_log,
        trading_config=trading_config,
        ohlcv_record=ohlcv_record
        )

    # 最小の端数誤差で買い注文を出すための価格・数量・実際に使う金額を計算
    new_buy_price, new_buy_size, transaction_money = calc_min_price_without_rounding_loss(
            money=order_log.total_amount,
            max_price=min_buy_price,
            buy_prices=buy_prices,
            trading_config=trading_config,
        )
    if new_buy_price > Decimal("0.99") * min_buy_price or order_log.side == "SELL":
        order_log = OrderLog(
                order_no=order_log.order_no, # この注文の元手の識別番号
                transaction_num=order_log.transaction_num, # この元手での売却回数
                update_num=0,
                order_id=0,
                updated_timestamp=ohlcv_record.timestamp,
                register_timestamp=ohlcv_record.timestamp,
                side="BUY",
                principal=Decimal(order_log.principal),
                transaction_money=Decimal(transaction_money),
                profit=0,  # 利益は初回は0
                total_amount=Decimal(order_log.total_amount),  # 必要に応じて principal + 利益 に変更可
                initial_price=Decimal(new_buy_price),
                price=Decimal(new_buy_price),
                size=Decimal(new_buy_size),
                status="POOL"
            )
        dfs.order_log = register_log(df=dfs.order_log, log=order_log)
        buy_prices.add(new_buy_price)
    return dfs, buy_prices

## 約定した際に新たな注文を注文プールに格納する関数
def store_order_pool(
                    order_log: OrderLog, # 最後の約定注文に関する情報,
                    dfs: DataFrames,
                    trading_config: TradingConfig,
                    buy_prices: SortedSet = SortedSet(),
                    sell_prices: SortedSet = SortedSet(),
                    ohlcv_record: ohlcv = None,
                    ) -> Tuple[DataFrames, SortedSet, SortedSet]:



    if order_log.side == "BUY":
        dfs, sell_prices = store_sell_pool(
                        order_log= order_log,
                        trading_config=trading_config,
                        dfs=dfs,
                        sell_prices=sell_prices
                    )

        # 新しい買い注文を追加(架空の注文から引き継ぐことにする)
        new_buy_order_log = OrderLog(
            order_no=int(np.max(dfs.order_log["order_no"]) + 1) if not dfs.order_log.empty else 1,
            transaction_num=0,
            update_num=0,
            order_id=0,
            updated_timestamp=pd.Timestamp.now(tz="Asia/Tokyo"),
            register_timestamp=pd.Timestamp.now(tz="Asia/Tokyo"),
            side="BUY",
            principal=trading_config.rate.initial_buy_money,
            transaction_money=Decimal("0"),
            profit=0,  # 利益は初回は0
            total_amount=trading_config.rate.initial_buy_money,  # 利益込みでない場合は元本と同じ
            initial_price=order_log.initial_price,
            price=order_log.price,
            size=Decimal("0"),
            status="MODIFYING"
        )

        dfs, buy_prices = store_buy_pool(
                        order_log=new_buy_order_log,
                        buy_prices=buy_prices,
                        trading_config=trading_config,
                        dfs=dfs,
                        ohlcv_record=ohlcv_record,
                        )
    else:
        dfs, new_buy_prices = store_buy_pool(
                        order_log=order_log,
                        buy_prices=buy_prices,
                        trading_config=trading_config,
                        dfs=dfs,
                        ohlcv_record=ohlcv_record,
                        )
        buy_prices = buy_prices | new_buy_prices
    return dfs, sell_prices, buy_prices

## Order_idを指定して直近の注文レコードを取得
def get_most_recent_record(dfs: DataFrames, order_id: str) -> pd.DataFrame:
    """
    指定された order_id に対応する注文ログのうち、最新のレコードを取得する。

    Parameters:
        order_log_df (pd.DataFrame): 注文ログのデータフレーム。
        少なくとも 'order_id' および 'update_num' カラムを含む必要がある。
        order_id (str): 対象となる注文ID（数値または文字列形式）。

    Returns:
        OrderLog: 対象 order_id に該当し、かつ update_num が最大のレコード（1行のDataFrame）。
    """

    # 'order_id' カラムを文字列型に統一（比較のため）
    dfs.order_log["order_id"] = dfs.order_log["order_id"].astype("string")

    # 指定された order_id に一致するレコードをフィルタ
    filtered = dfs.order_log[dfs.order_log["order_id"] == str(order_id)]

    if len(filtered) != 1:
        raise Exception(f"該当の最新レコードが1行ではありません。order_id: {order_id}")

    try:
        log = OrderLog(**filtered.iloc[0].to_dict())
    except IndexError:
        raise Exception("order_recordが空で、1行目が存在しません")

    return log

## 注文ログデータ（dfs.order_log）から約定に近いオーダー情報を抽出する
def extract_order_summary(dfs, trading_config: TradingConfig) -> Tuple[pd.DataFrame, list, pd.DataFrame, list]:
    """
    注文ログデータ（dfs.order_log）から、指定条件に基づいた4種類の結果を抽出する。

    戻り値:
        Tuple:
            - buy_pool_top10 (DataFrame): BUYでPOOLかつpriceが上位10件に入るレコード
            - buy_order_ids_desc (List): BUYで上位10件に入らないWAITING/ORDEREDのorder_id（降順）
            - sell_pool_bottom10 (DataFrame): SELLでPOOLかつpriceが下位10件に入るレコード
            - sell_order_ids_asc (List): SELLで下位10件に入らないWAITING/ORDEREDのorder_id（昇順）
    """

    # 共通フィルタ：status が POOL / WAITING / ORDERED のレコードだけを対象
    statuses = ["POOL", "ORDERED"]

    df = dfs.order_log[
        (dfs.order_log["status"].isin(statuses))
    ].copy()

    # Decimal型に変換した列を作成（元のpriceは保持）
    df["price_decimal"] = df["price"].apply(Decimal)

    # ① BUY & status in [POOL, ORDERED] のうち「price上位10件」かつ status=="POOL"
    buy_df = df[df["side"] == "BUY"]
    top10_buy_prices = (
    buy_df.sort_values("price_decimal", ascending=False)
        .loc[:, "price_decimal"]
        .head(10)
        .unique()
)


    buy_pool_top10 = buy_df[
    (buy_df["price_decimal"].isin(top10_buy_prices)) &
    (buy_df["status"] == "POOL")
].sort_values("price_decimal", ascending=False)


    # ② BUY のうち「priceが上位10件に入らない」かつ status in ["ORDERED"]
    buy_waiting_ordered_not_top10 = buy_df[
        (~buy_df["price_decimal"].isin(top10_buy_prices)) &
        (buy_df["status"].isin(["ORDERED"]))
    ]
    buy_order_ids_desc = (
        buy_waiting_ordered_not_top10
        .sort_values("price_decimal", ascending=True)["order_id"]
        .tolist()
    )

    # ③ SELL & status in [POOL, ORDERED] のうち「price下位10件」かつ status=="POOL"
    sell_df = df[df["side"] == "SELL"]
    bottom10_sell_prices = (
    sell_df.sort_values("price_decimal", ascending=True)
        .loc[:, "price_decimal"]
        .head(10)
        .unique()
)

    sell_pool_bottom10 = sell_df[
        (sell_df["price_decimal"].isin(bottom10_sell_prices)) &
        (sell_df["status"] == "POOL")
    ].sort_values("price_decimal", ascending=True)

    # ④ SELL のうち「priceが下位10件に入らない」かつ status in [ "ORDERED"]
    sell_waiting_ordered_not_bottom10 = sell_df[
        (~sell_df["price_decimal"].isin(bottom10_sell_prices)) &
        (sell_df["status"].isin(["ORDERED"]))
    ]
    sell_order_ids_asc = (
        sell_waiting_ordered_not_bottom10
        .sort_values("price_decimal", ascending=False)["order_id"]
        .tolist()
    )

    return buy_pool_top10, buy_order_ids_desc, sell_pool_bottom10, sell_order_ids_asc

### 注文データをOrderLogに変換する関数
def OrderRecord_to_OrderLog(order_record, ohlcv_record) -> OrderLog:
    """
    辞書形式の注文詳細をOrderLogオブジェクトに変換する関数。

    Args:
        order_record (Dict[str, Any]): 注文詳細の辞書。

    Returns:
        OrderLog: 注文詳細を含むOrderLogオブジェクト。
    """
    order_log = OrderLog(
        order_no=order_record.order_no,
        transaction_num=order_record.transaction_num,
        update_num=order_record.update_num,
        order_id=order_record.order_id,
        updated_timestamp=ohlcv_record.timestamp,
        register_timestamp=order_record.register_timestamp,
        side=order_record.side,
        principal=Decimal(str(order_record.principal)),
        transaction_money=Decimal(str(order_record.transaction_money)),
        profit=int(order_record.profit),
        total_amount=Decimal(str(order_record.total_amount)),
        initial_price=Decimal(str(order_record.initial_price)),
        price=Decimal(str(order_record.price)),
        size=Decimal(str(order_record.size)),
        status=order_record.status,
    )
    return order_log  # Pydanticモデルに変換

### 指定された注文データ（POOL状態）から最大 order_num 件の注文を発注
def place_selected_orders(
    dfs: DataFrames,                          # ログデータ構造（order_log, asset_log を含む）
    selected_pool_df: pd.DataFrame,          # 実行対象のPOOL注文（DataFrame）
    # order_num: int                            # 発注対象とする注文数（上限）
) -> DataFrames:
    """
    指定された注文データ（POOL状態）から最大 order_num 件の注文を発注する。

    Args:
        dfs (DataFrames): order_log や asset_log を保持・更新する構造体。
        selected_pool_df (pd.DataFrame): 発注対象となるPOOL注文レコード（1件以上想定）。
        config (TradingConfig): APIキー、シンボル、市場設定、取引戦略設定などを含む設定オブジェクト。
        order_num (int): 実行する注文の最大件数。

    Returns:
        DataFrames: ステータス更新後の dfs（主に order_log が変更される）。
    """

    for order_log in selected_pool_df.itertuples():
            # 指定件数（order_num）までの注文を順に実行
            # 実際に注文を発行（例：GMOのAPIなど）

        # 成功した注文は "ORDERED" にステータス更新（order_log 内の order_id に基づく）
        idx = order_log.Index  # 元の dfs.order_log のインデックス
        dfs.order_log.at[idx, "order_id"] = int(np.max(dfs.order_log["order_id"]) + 1) if not dfs.order_log.empty else 1
        dfs.order_log.at[idx, "status"] = "ORDERED"

    return dfs

## 注文を約定価格に近い順に10件に絞る
def select_and_change_order(dfs, trading_config: TradingConfig) -> Tuple[DataFrames, List[str]]:
    """
    注文履歴から最新の約定注文を取得し、DataFrame として返す。

    Parameters:
        dfs (DataFrames): 注文履歴を含むデータフレームの集合。BaseModel を継承している。

    Returns:
        dfs(DataFrames): 注文履歴のデータフレーム。
    """

    # - buy_pool_top10 (DataFrame): BUYでPOOLかつpriceが上位10件に入るレコード
    # - buy_order_ids_desc (List): BUYで上位10件に入らないWAITING/ORDEREDのorder_id（降順）
    # - sell_pool_bottom10 (DataFrame): SELLでPOOLかつpriceが下位10件に入るレコード
    # - sell_order_ids_asc (List): SELLで下位10件に入らないWAITING/ORDEREDのorder_id（昇順
    buy_pool_top10, buy_ids_desc, sell_pool_bottom10, sell_ids_asc = extract_order_summary(dfs=dfs, trading_config=trading_config)

    buy_cancel_num = 0
    sell_cancel_num = 0
    # もしキャンセルする注文があれば、キャンセルする

    for cancel_id in buy_ids_desc+sell_ids_asc:

        # キャンセルが成功した際に約定したorder_noの全てのレコードのステータスを"POOL"に更新
        dfs.order_log.loc[dfs.order_log["order_id"] == cancel_id, "status"] = "POOL"


    # 上位10件に入る買い注文を出す（buy_pool_top10 から最大 buy_cancel_num 件）
    dfs = place_selected_orders(
        dfs=dfs,
        selected_pool_df=buy_pool_top10,
    )

    # 下位10件に入る売り注文を出す（sell_pool_bottom10 から最大 sell_cancel_num 件）
    dfs = place_selected_orders(
        dfs=dfs,
        selected_pool_df=sell_pool_bottom10,
    )

    return dfs


## 期待利回りに応じて注文poolの価格を改定
def revision_pool_order(
                        dfs: DataFrames,
                        trading_config:TradingConfig,
                        sell_prices: SortedSet = SortedSet(),
                        buy_prices: SortedSet = SortedSet(),
                        ohlcv_record:ohlcv = None,
                        ) -> DataFrames:
    statuses = ["POOL", "ORDERED", "TOO_LOW_PRICE", "FAR_TOO_LOW_PRICE", "TOO_HIGH_PRICE"]

    # filtered_df = dfs.order_log[
    #     (dfs.order_log["status"].isin(statuses))
    # ].copy()

    gap_minutes = float(trading_config.rate.required_minutes_to_exceed_gap)
    filtered_df = dfs.order_log[
        (dfs.order_log["status"].isin(statuses)) &
        ((ohlcv_record.timestamp - dfs.order_log["updated_timestamp"]) > pd.Timedelta(minutes=gap_minutes))
    ]

    for order_record in filtered_df.itertuples():
        index = order_record.Index
        order_record = OrderLog(
            order_no=order_record.order_no,
            transaction_num=order_record.transaction_num,
            update_num=order_record.update_num,
            order_id=order_record.order_id,
            updated_timestamp=order_record.updated_timestamp,
            register_timestamp=order_record.register_timestamp,
            side=order_record.side,
            principal=Decimal(str(order_record.principal)),
            transaction_money=Decimal(str(order_record.transaction_money)),
            profit=int(order_record.profit),
            total_amount=Decimal(str(order_record.total_amount)),
            initial_price=Decimal(str(order_record.initial_price)),
            price=Decimal(str(order_record.price)),
            size=Decimal(str(order_record.size)),
            status=order_record.status
        )

        # 差分を計算（Timedelta型）
        diff = ohlcv_record.timestamp - order_record.register_timestamp

        # 分単位に変換
        diff_minutes = Decimal(str(diff.total_seconds())) / Decimal("60")

        cahange_price_flg = False

        # 期待利回り(%)を計算
        new_profit_margin_sell = ((Decimal(1) + trading_config.rate.r_per_minute) ** diff_minutes)

        # もし売りかつ最低利回り以上なら
        if order_record.side == "SELL" and order_record.initial_price*new_profit_margin_sell > order_record.price:
            new_sell = calc_minimum_sell_price(
                    size=order_record.size,
                    money=(order_record.initial_price*order_record.size*(1 + trading_config.market.fee)).quantize(Decimal("1."), rounding=ROUND_CEILING),
                    y_rate=new_profit_margin_sell - Decimal(1),
                    sell_prices=sell_prices,
                    trading_config=trading_config,
                    )

            # 計算後のトータル金額()の中身が新たに生まれる利益
            new_total_amount = order_record.total_amount + new_sell["earned_yen"] - order_record.transaction_money
            new_price = new_sell["min_sell_price"]
            new_size = order_record.size
            cahange_price_flg = True
            new_transaction_money = new_sell["earned_yen"]
            new_profit = new_sell["actual_profit"]

            sell_prices.add(new_sell["min_sell_price"])
            # もし古い価格がセットにあれば削除
            sell_prices.discard(order_record.price)

        # もし買いなら
        elif order_record.side == "BUY":
            # 利回り更新後の買い価格
            new_price_buy = order_record.initial_price * (Decimal(1) + trading_config.rate.asset_per_minute) ** diff_minutes
            new_price_buy = new_price_buy.to_integral_value(rounding="ROUND_FLOOR")


            # 買い注文の価格を変更
            new_price, new_size, new_transaction_money = calc_min_price_without_rounding_loss(
                money=order_record.total_amount,
                max_price=new_price_buy,
                buy_prices=buy_prices,
                trading_config=trading_config,
                )

            if new_price > order_record.price:
                cahange_price_flg = True
                new_total_amount = order_record.total_amount
                new_profit = order_record.profit
                buy_prices.add(new_price)
                buy_prices.discard(order_record.price)

        if cahange_price_flg:
            # もし価格が変更されたら、order_logを更新
            # index = order_record.Index
            dfs.order_log.loc[index, [
            "update_num",
            "updated_timestamp",
            "transaction_money",
            "profit",
            "total_amount",
            "price",
            "size"
        ]] = [
            order_record.update_num,
            ohlcv_record.timestamp,
            new_transaction_money,
            new_profit,
            new_total_amount,
            new_price,
            new_size
        ]
    return dfs

### 該当アセットの売りと買いの注文中価格のセットを取得
# from typing import Tuple, Iterable
# from decimal import Decimal
# from sortedcontainers import SortedSet      # ← こちらを使用

def get_order_prices(
    order_log: pd.DataFrame,
    # order_ids: Iterable[str],
) -> Tuple[SortedSet, SortedSet]:
    """
    注文ログから現在の売り注文価格と買い注文価格を抽出し、
    SortedSet (昇順・重複なし) を返す。
    """

    # ① 条件に合う注文だけ抽出
    filtered_df = order_log[
        (order_log["status"].isin(
            ["ORDERED", "WAITING", "POOL", "TOO_HIGH_PRICE", "TOO_LOW_PRICE"]
        ))
    ]

    # ② SELL 側価格を SortedSet へ
    if "SELL" in filtered_df["side"].values:
        sell_prices = SortedSet(filtered_df.loc[
            filtered_df["side"] == "SELL", "price"
        ].unique())
    else:
        sell_prices = SortedSet()

    # ③ BUY 側価格を SortedSet へ
    if "BUY" in filtered_df["side"].values:
        buy_prices = SortedSet(filtered_df.loc[
            filtered_df["side"] == "BUY", "price"
        ].unique())
    else:
        buy_prices = SortedSet()

    return sell_prices, buy_prices

# 注文価格が現在価格±50%以内に収まっているか,さらに高いかチェック
def check_valid_prices(dfs: DataFrames, configs:Configs, ohlcv_record:ohlcv) -> DataFrames:

    trading_config = configs.trading
    # 基準価格（Decimalで厳密に）
    base_price = ohlcv_record.close

    # しきい値の設定
    low_threshold = base_price * Decimal("0.5")
    high_threshold = base_price * Decimal("1.5")
    far_too_low_threshold = base_price * trading_config.rate.far_too_low_border / Decimal("100")
    far_too_high_threshold = base_price * trading_config.rate.far_too_high_border / Decimal("100")

    # price を Decimal に変換
    dfs.order_log["price_decimal"] = dfs.order_log["price"].apply(lambda x: Decimal(str(x)) if x is not None else None)

    # === 1. "POOL" 状態のうち、極端な価格または高すぎ/安すぎを判定 ===
    cond_pool = (dfs.order_log["status"] == "POOL")

    # まず極端すぎる価格を判定
    dfs.order_log.loc[cond_pool & (dfs.order_log["price_decimal"] > far_too_high_threshold), "status"] = "FAR_TOO_HIGH_PRICE"
    dfs.order_log.loc[cond_pool & (dfs.order_log["price_decimal"] < far_too_low_threshold), "status"] = "FAR_TOO_LOW_PRICE"

    # 次に高すぎ/安すぎ（ただし極端でない価格に対して）
    dfs.order_log.loc[
        cond_pool &
        (dfs.order_log["price_decimal"] > high_threshold) &
        (dfs.order_log["price_decimal"] < far_too_high_threshold),
        "status"
    ] = "TOO_HIGH_PRICE"

    dfs.order_log.loc[
        cond_pool &
        (dfs.order_log["price_decimal"] <= low_threshold) &
        (dfs.order_log["price_decimal"] >= far_too_low_threshold),
        "status"
    ] = "TOO_LOW_PRICE"

    # === 2. OUTLIER系状態から "POOL" に戻す条件 ===
    cond_outliers = (
        dfs.order_log["status"].isin(["TOO_HIGH_PRICE", "TOO_LOW_PRICE", "FAR_TOO_HIGH_PRICE", "FAR_TOO_LOW_PRICE"])
    )

    dfs.order_log.loc[
        cond_outliers &
        (dfs.order_log["price_decimal"] >= low_threshold) &
        (dfs.order_log["price_decimal"] <= high_threshold),
        "status"
    ] = "POOL"

    # Decimal列は不要なら削除
    dfs.order_log.drop(columns="price_decimal", inplace=True)

    return dfs

def store_order_pool_expired(
                    order_log: OrderLog, # 最後の約定注文に関する情報
                    dfs: DataFrames,
                    trading_config: TradingConfig,
                    expired_buy_prices: SortedSet = SortedSet(),
                    expired_sell_prices: SortedSet = SortedSet(),
                    ohlcv_record: ohlcv = None,
                    ):



    if order_log.side == "BUY":

        dfs, buy_prices = store_buy_pool(
                        order_log=order_log,
                        buy_prices=expired_buy_prices,
                        trading_config=trading_config,
                        dfs=dfs,
                        ohlcv_record=ohlcv_record,
                        )
    else:
        # 売り注文の約定がPost-Onlyで拒否された場合
        order_log.transaction_num -= 1
        dfs, sell_prices = store_sell_pool(
                        order_log= order_log,
                        trading_config=trading_config,
                        dfs=dfs,
                        sell_prices=expired_sell_prices,
                    )
    return dfs

def main(configs: Configs, dfs: DataFrames, ohlcv_record:ohlcv) -> DataFrames:

    # 最後のレコード（Series）を取得
    last_row = dfs.asset_log.iloc[-1]

    # 辞書化して timestamp を上書き
    asset_log_data = last_row.to_dict()
    asset_log_data["timestamp"] = ohlcv_record.timestamp

    # AssetLog に変換
    new_asset_log = AssetLog(**asset_log_data)

    dfs = register_asset_log(dfs=dfs, log=new_asset_log)

    # 注文価格が現在価格±50%以内に収まっているかチェック
    dfs=check_valid_prices(dfs=dfs, configs=configs, ohlcv_record=ohlcv_record)

    trading_config = configs.trading

    # SELL 条件：price < high and side == "SELL"
    sell_match = ((dfs.order_log["price"] < ohlcv_record.high)
                & (dfs.order_log["side"] == "SELL")
                & (dfs.order_log["status"] == "ORDERED"))

    # BUY 条件：price > low and side == "BUY"
    buy_match = ((dfs.order_log["price"] > ohlcv_record.low)
                & (dfs.order_log["side"] == "BUY")
                & (dfs.order_log["status"] == "ORDERED"))

    # 該当レコードを取得
    sell_orders = dfs.order_log[sell_match]
    buy_orders = dfs.order_log[buy_match]

    # BUY対象を"price"が大きい順にソート
    buy_orders_sorted = buy_orders.sort_values(by="price", ascending=False)

    # cashの制限内で順に追加
    selected_buy_orders = []
    total_buy_money = Decimal("0")

    for _, row in buy_orders_sorted.iterrows():
        next_cost = Decimal(str(row["transaction_money"]))
        if total_buy_money + next_cost <= new_asset_log.cash:
            selected_buy_orders.append(row)
            total_buy_money += next_cost
        else:
            break

    # 空の場合も安全に処理
    if selected_buy_orders:
        buy_orders = pd.DataFrame(selected_buy_orders)
        buy_money_sum = int(total_buy_money)
        buy_size_sum = Decimal(str(buy_orders["size"].sum()))
    else:
        buy_orders = pd.DataFrame(columns=buy_orders.columns)  # カラムは保持
        buy_money_sum = 0
        buy_size_sum = Decimal("0")


    # 売買合計を計算
    sell_size_sum = Decimal(str(sell_orders["size"].sum()))
    sell_money_sum = int(sell_orders["transaction_money"].sum())

    matched_buy_ids = set(buy_orders["order_id"])  # 選別後の買い注文のID
    matched = sell_match | dfs.order_log["order_id"].isin(matched_buy_ids)
    matched_orders = dfs.order_log[matched]

    # ステータスを "EXECUTED" に更新
    dfs.order_log.loc[matched, "updated_timestamp"] = ohlcv_record.timestamp
    dfs.order_log.loc[matched, "status"] = "EXECUTED"

    # 最後の行のインデックスを取得
    last_idx = dfs.asset_log.index[-1]

    # 保有数量（cript）を更新
    dfs.asset_log.at[last_idx, "cript"] = dfs.asset_log.at[last_idx, "cript"] - sell_size_sum + buy_size_sum
    dfs.asset_log.at[last_idx, "cript_price"] = ohlcv_record.close
    dfs.asset_log.at[last_idx, "cash"] = dfs.asset_log.at[last_idx, "cash"] + sell_money_sum - buy_money_sum
    dfs.asset_log.at[last_idx, "trasaction_num"] = dfs.asset_log.at[last_idx, "trasaction_num"] + len(matched_orders)
    dfs.asset_log.at[last_idx, "total_assets"] = int(dfs.asset_log.at[last_idx, "cash"] + dfs.asset_log.at[last_idx, "cript"] * ohlcv_record.close)


    sell_prices, buy_prices = get_order_prices(order_log=dfs.order_log)

    # Post-onlyの対応
    low_price_match = ((dfs.order_log["price"] < ohlcv_record.close)
                & (dfs.order_log["side"] == "SELL")
                & (dfs.order_log["status"] == "POOL"))

    high_price_match = ((dfs.order_log["price"] > ohlcv_record.close)
                & (dfs.order_log["side"] == "BUY")
                & (dfs.order_log["status"] == "POOL"))

    expired_match = low_price_match | high_price_match

    dfs.order_log.loc[low_price_match, ["price", "updated_timestamp","status" ]] = [ohlcv_record.close, ohlcv_record.timestamp, "EXPIRED"]
    dfs.order_log.loc[high_price_match, ["price", "updated_timestamp","status" ]] = [ohlcv_record.close, ohlcv_record.timestamp, "EXPIRED"]

    expired_sell_prices, expired_buy_prices = get_order_prices(order_log=dfs.order_log[expired_match])

    for order_record in dfs.order_log[expired_match].itertuples():
        # 約定した注文の詳細を取得
        order_log = OrderRecord_to_OrderLog(order_record, ohlcv_record)

        dfs = store_order_pool_expired(
                    order_log=order_log, # 注文詳細（約定した注文の詳細）
                    dfs=dfs, # 最後の約定注文に関する情報,
                    trading_config=trading_config,
                    expired_buy_prices=expired_buy_prices,
                    expired_sell_prices=expired_sell_prices,
                    ohlcv_record=ohlcv_record,
                    )





    # もし約定した注文があるなら、新たな注文を出す
    for order_record in matched_orders.itertuples():

        # 約定した注文の詳細を取得
        order_log = OrderRecord_to_OrderLog(order_record, ohlcv_record)

        # もし、約定済みなら
        # 約定した際に新たな注文を注文プールに格納
        dfs, sell_prices, buy_prices = store_order_pool(
            order_log=order_log,
            trading_config=trading_config,
            dfs=dfs,
            buy_prices=buy_prices,
            sell_prices=sell_prices,
            ohlcv_record=ohlcv_record,
        )

    # 注文を約定価格に近い順に10件に絞り、注文中IDのリストを取得
    dfs = select_and_change_order(dfs=dfs, trading_config=trading_config)

    # もし利回りが上がるなら更新
    # 買い/売り注文が存在するか
    condition = (
            dfs.order_log["status"].isin(["ORDERED"])
        )
    existence_buy_order = (dfs.order_log.loc[condition, "side"] == "BUY").any()

    # 有効な買い注文がない場合買い注文を出す
    if (not existence_buy_order) and dfs.asset_log.iloc[-1]["cash"] >= trading_config.rate.initial_buy_money:
        initial_buy_order(trading_config=trading_config,
                        dfs=dfs,
                        ohlcv_record=ohlcv_record,
                        )

    dfs = revision_pool_order(dfs=dfs,
                            trading_config=trading_config,
                            sell_prices=sell_prices,
                            buy_prices=buy_prices,
                            ohlcv_record=ohlcv_record,
                            )

    return dfs






