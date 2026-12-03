import pandas as pd
import pytest

from freqtrade.configuration import TimeRange
from freqtrade.data.candle_calendar import get_candle_calendar
from freqtrade.data.dataprovider import DataProvider
from freqtrade.data.history.history_utils import get_datahandler, load_pair_history
from freqtrade.enums import CandleType, RunMode
from freqtrade.exceptions import OperationalException
from freqtrade.optimize.backtesting import Backtesting
from freqtrade.strategy import merge_informative_pair


PAIR = "BTC/USDT"


def candle_rows(*opens: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(list(opens), utc=True),
            "open": 2.0,
            "high": 4.0,
            "low": 1.0,
            "close": 3.0,
            "volume": 5.0,
        }
    )


@pytest.mark.parametrize(
    "timeframe, start, missing, end",
    [
        ("1h", "2026-11-05 00:30", "2026-11-05 01:30", "2026-11-05 02:30"),
        ("3h", "2026-11-05 02:30", "2026-11-05 05:30", "2026-11-05 08:30"),
        ("4h", "2026-11-05 00:30", "2026-11-05 04:30", "2026-11-05 08:30"),
        ("6h", "2026-11-05 02:30", "2026-11-05 08:30", "2026-11-05 14:30"),
        ("12h", "2026-11-05 08:30", "2026-11-05 20:30", "2026-11-06 08:30"),
        ("1d", "2022-03-20 20:30", "2022-03-21 20:30", "2022-03-22 19:30"),
        ("1d", "2022-09-19 19:30", "2022-09-20 19:30", "2022-09-21 20:30"),
        ("2d", "2022-09-18 19:30", "2022-09-20 19:30", "2022-09-22 20:30"),
        ("3d", "2022-09-18 19:30", "2022-09-21 20:30", "2022-09-24 20:30"),
    ],
)
def test_history_preserves_native_opens(tmp_path, timeframe, start, missing, end):
    source = candle_rows(start, end)
    handler = get_datahandler(tmp_path)
    handler.ohlcv_store(PAIR, timeframe, source, CandleType.SPOT)

    result = load_pair_history(PAIR, timeframe, tmp_path, exchange_name="nobitex")

    assert result.date.tolist() == pd.to_datetime([start, missing, end], utc=True).tolist()
    pd.testing.assert_frame_equal(
        result.iloc[[0, 2]].reset_index(drop=True), source, check_dtype=False
    )
    assert result.iloc[1].drop("date").to_list() == [3.0, 3.0, 3.0, 3.0, 0.0]
    calendar = result.attrs["candle_calendar"]
    assert calendar.shift(result.date.iloc[1], 1) == result.date.iloc[2]


def test_unknown_grid_is_not_relabelled(tmp_path):
    handler = get_datahandler(tmp_path)
    source = candle_rows("2026-11-05 00:00", "2026-11-05 01:30")
    handler.ohlcv_store(PAIR, "1h", source, CandleType.SPOT)

    with pytest.raises(OperationalException, match="timestamps do not match"):
        load_pair_history(PAIR, "1h", tmp_path, exchange_name="nobitex")

    assert (
        load_pair_history(PAIR, "1h", tmp_path).date.tolist()
        == pd.to_datetime(["2026-11-05 00:00", "2026-11-05 01:00"], utc=True).tolist()
    )


def test_daily_history_includes_warmup_across_long_day(tmp_path):
    source = candle_rows("2022-09-20 19:30", "2022-09-21 20:30", "2022-09-22 20:30")
    get_datahandler(tmp_path).ohlcv_store(PAIR, "1d", source, CandleType.SPOT)
    start = int(pd.Timestamp("2022-09-21T20:30Z").timestamp())
    result = load_pair_history(
        PAIR,
        "1d",
        tmp_path,
        exchange_name="nobitex",
        timerange=TimeRange("date", None, start, 0),
        startup_candles=1,
    )
    assert result.date.tolist() == source.date.tolist()


def test_informative_pair_availability_across_long_day(tmp_path, default_conf_usdt):
    daily = candle_rows("2022-09-19 19:30", "2022-09-20 19:30", "2022-09-21 20:30")
    get_datahandler(tmp_path).ohlcv_store(PAIR, "1d", daily, CandleType.SPOT)
    default_conf_usdt.update(
        exchange={"name": "nobitex"},
        runmode=RunMode.BACKTEST,
        datadir=tmp_path,
        dataformat_ohlcv="feather",
        candle_type_def=CandleType.SPOT,
    )
    provider = DataProvider(default_conf_usdt, None)
    provider._set_dataframe_max_date(pd.Timestamp("2022-09-21T20:00Z"))
    data = provider.get_pair_dataframe(PAIR, "1d")
    assert data.date.tolist() == [daily.date.iloc[0]]
    provider._set_dataframe_max_date(pd.Timestamp("2022-09-21T20:30Z"))
    data = provider.get_pair_dataframe(PAIR, "1d")
    assert data.date.tolist() == daily.date.iloc[:2].tolist()

    informative = provider.historic_ohlcv(PAIR, "1d")
    base = candle_rows("2022-09-21 18:30", "2022-09-21 19:30", "2022-09-21 20:30")
    merged = merge_informative_pair(base, informative, "1h", "1d")
    assert merged.date_1d.tolist() == [daily.date.iloc[0], daily.date.iloc[1], daily.date.iloc[1]]


def test_backtest_clock_follows_native_daily_boundaries():
    backtest = object.__new__(Backtesting)
    backtest.candle_calendar = get_candle_calendar("nobitex", "1d")
    backtest.detail_calendar = get_candle_calendar("nobitex", "1h")
    backtest.timeframe_detail_td = pd.Timedelta(hours=1)
    dates = pd.to_datetime(
        ["2022-09-19 19:30", "2022-09-20 19:30", "2022-09-21 20:30", "2022-09-22 20:30"],
        utc=True,
    )
    assert list(backtest._time_generator(dates[0], dates[-1])) == dates[1:].tolist()
    detail_dates = list(backtest._time_generator_det(dates[1], dates[2]))
    assert len(detail_dates) == 25
    assert detail_dates[0] == (dates[1], True, True, 0)
    assert detail_dates[-1] == (pd.Timestamp("2022-09-21T19:30Z"), False, True, 24)
