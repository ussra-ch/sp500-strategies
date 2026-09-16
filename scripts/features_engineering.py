import pandas as pd 
import numpy as np


all_stocks = pd.read_csv("../data/all_stocks_5yr.csv")
print(all_stocks.head())
print("-------")
print(all_stocks.shape)
print("-------")
print(all_stocks.columns)
print("-------")
print(all_stocks.isna().sum())
print("-------")
print(all_stocks.dtypes)
print("-------")
print(all_stocks.duplicated().sum())
print("-------")
print(all_stocks["Name"].nunique())
print("-------")
print("Date range:")
print(all_stocks["date"].min(), "to", all_stocks["date"].max())

all_stocks["date"] = pd.to_datetime(all_stocks["date"])
all_stocks = all_stocks.dropna(subset=["open", "high", "low"])
all_stocks = all_stocks.rename(columns={"Name": "ticker"})
all_stocks = all_stocks.sort_values(["ticker", "date"])

all_stocks = all_stocks.set_index(["date", "ticker"]).sort_index()

# FEATURE ENGINEERING TIIIIIIIMEEEEEE
ticker_groups = all_stocks.groupby(level="ticker")
all_stocks["return_1d"] = ticker_groups["close"].pct_change(
    periods=1,
    fill_method=None,
) #If a stock moves from $100 to $103 Therefore, its return is 0.03, or 3%

all_stocks["return_5d"] = ticker_groups["close"].pct_change(
    periods=5,
    fill_method=None,
)

all_stocks["intraday_return"] = (
    all_stocks["close"] / all_stocks["open"] - 1
) # Price movement between the opening and closing prices

all_stocks["daily_range"] = (
    (all_stocks["high"] - all_stocks["low"]) / all_stocks["close"]
) # Size of the day's trading range relative to its closing price

all_stocks["volume_change_1d"] = ticker_groups["volume"].pct_change(
    periods=1,
    fill_method=None,
) # Percentage change in trading volume

close_by_ticker = all_stocks.groupby(level="ticker")["close"]
def calculate_rolling_mean(prices):
    return prices.rolling(
        window=20,
        min_periods=20,
    ).mean()



all_stocks["bollinger_middle"] = close_by_ticker.transform(
    calculate_rolling_mean
) #calculates the average closing price of a stock over the current day and the previous 19 trading days

# Calculate the rolling 20-day standard deviation
def calculate_rolling_std(prices):
    return prices.rolling(
        window=20,
        min_periods=20,
    ).std()
all_stocks["bollinger_std"] = close_by_ticker.transform(
    calculate_rolling_std
)


all_stocks["bollinger_upper"] = ( # Calculate the upper and lower bands
    all_stocks["bollinger_middle"]
    + 2 * all_stocks["bollinger_std"]
)

all_stocks["bollinger_lower"] = (
    all_stocks["bollinger_middle"]
    - 2 * all_stocks["bollinger_std"]
)

def calculate_rsi(prices, period=14):
    price_change = prices.diff() # Difference between today's price and the previous price
    gains = price_change.clip(lower=0) # Keep positive changes and replace negative changes with zero
    losses = -price_change.clip(upper=0)  # Keep negative changes as positive loss amounts

    # Calculate Wilder-style smoothed average gains
    average_gain = gains.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    # Calculate Wilder-style smoothed average losses
    average_loss = losses.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    relative_strength = average_gain / average_loss
    rsi = 100 - (100 / (1 + relative_strength))

    return rsi

all_stocks["rsi_14"] = close_by_ticker.transform(calculate_rsi)

def calculate_ema_12(prices):
    return prices.ewm(
        span=12,
        adjust=False,
    ).mean()


def calculate_ema_26(prices):
    return prices.ewm(
        span=26,
        adjust=False,
    ).mean()

def calculate_macd_signal(macd_values):
    return macd_values.ewm(
        span=9,
        adjust=False,
    ).mean()
    

all_stocks["ema_12"] = close_by_ticker.transform(calculate_ema_12)

all_stocks["ema_26"] = close_by_ticker.transform(calculate_ema_26)

all_stocks["macd_raw"] = (all_stocks["ema_12"] - all_stocks["ema_26"])
macd_by_ticker = all_stocks.groupby(level="ticker")["macd_raw"]

all_stocks["macd_signal_raw"] = macd_by_ticker.transform(calculate_macd_signal)
all_stocks["macd_histogram_raw"] = (all_stocks["macd_raw"] - all_stocks["macd_signal_raw"])
all_stocks["macd"] = (all_stocks["macd_raw"] / all_stocks["close"])
all_stocks["macd_signal"] = (all_stocks["macd_signal_raw"] / all_stocks["close"])
all_stocks["macd_histogram"] = (all_stocks["macd_histogram_raw"] / all_stocks["close"])
all_stocks["close_d_plus_1"] = close_by_ticker.shift(-1)
all_stocks["close_d_plus_2"] = close_by_ticker.shift(-2)

all_stocks["future_return"] = (
    all_stocks["close_d_plus_2"]
    / all_stocks["close_d_plus_1"]
    - 1
)

all_stocks["target"] = (
    all_stocks["future_return"] > 0
).astype("Int8")
all_stocks["bollinger_position"] = (
    (all_stocks["close"] - all_stocks["bollinger_lower"])
    / (all_stocks["bollinger_upper"] - all_stocks["bollinger_lower"])
)

all_stocks["bollinger_width"] = (
    (all_stocks["bollinger_upper"] - all_stocks["bollinger_lower"])
    / all_stocks["bollinger_middle"]
)

all_stocks["target"] = all_stocks["target"].where(all_stocks["future_return"].notna()) # Keep rows without a future return marked as missing
# Normalized Bollinger features required by ml_utils.py
band_width = all_stocks["bollinger_upper"] - all_stocks["bollinger_lower"]

all_stocks["bollinger_position"] = ((all_stocks["close"] - all_stocks["bollinger_lower"]) / band_width)
all_stocks["bollinger_width"] = (band_width / all_stocks["bollinger_middle"])

# Date when the prediction target finishes
date_by_ticker = all_stocks.index.to_series().groupby(level="ticker")
all_stocks["target_end_date"] = date_by_ticker.shift(-2)

# Keep only rows with a complete future target
all_stocks = all_stocks.dropna(subset=["future_return", "target_end_date"])

all_stocks = all_stocks.reset_index()
all_stocks.to_csv("../data/features.csv", index=False)