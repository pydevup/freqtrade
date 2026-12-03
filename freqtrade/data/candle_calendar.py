"""Opening-time calendars for exchange OHLCV history."""

from dataclasses import dataclass
from datetime import datetime
from typing import overload

from pandas import DatetimeIndex, Timedelta, Timestamp, date_range

from freqtrade.enums import CandleType


@dataclass(frozen=True, slots=True)
class CandleCalendar:
    """Fixed intervals on a local wall-clock grid, with UTC timestamps at the boundary."""

    exchange: str
    period: Timedelta
    timezone: str
    anchor: Timestamp

    def _wall_open(self, date: datetime) -> Timestamp:
        wall_time = Timestamp(date).tz_convert(self.timezone).tz_localize(None)
        return wall_time - (wall_time - self.anchor) % self.period

    @overload
    def _to_utc(self, wall_time: Timestamp) -> Timestamp: ...

    @overload
    def _to_utc(self, wall_time: DatetimeIndex) -> DatetimeIndex: ...

    def _to_utc(self, wall_time: Timestamp | DatetimeIndex) -> Timestamp | DatetimeIndex:
        # At a forward clock change use the first valid instant at a skipped open.
        return wall_time.tz_localize(
            self.timezone, ambiguous=False, nonexistent="shift_forward"
        ).tz_convert("UTC")

    def shift(self, date: datetime, periods: int = 0) -> Timestamp:
        """Find the opening at or before date and move by the given number of candles."""
        wall_open = self._wall_open(date) + periods * self.period
        return self._to_utc(wall_open)

    def opens(self, start: datetime, end: datetime) -> DatetimeIndex:
        """Return the candle opens in the inclusive UTC interval."""
        wall_times = date_range(self._wall_open(start), self._wall_open(end), freq=self.period)
        utc_times = self._to_utc(wall_times)
        return utc_times[(utc_times >= start) & (utc_times <= end)]


_NOBITEX_WALL_MINUTES = {
    "3h": 180,
    "4h": 240,
    "6h": 360,
    "12h": 720,
    "1d": 1440,
    "2d": 2880,
    "3d": 4320,
}


def get_candle_calendar(
    exchange: str | None, timeframe: str, candle_type: CandleType = CandleType.SPOT
) -> CandleCalendar | None:
    """Select a calendar for a known exchange candle grid."""
    if exchange is None or exchange.lower() != "nobitex" or candle_type != CandleType.SPOT:
        return None
    if timeframe == "1h":
        # Both repeated local hours are present across the historical fall clock change.
        return CandleCalendar(exchange, Timedelta(hours=1), "UTC", Timestamp("1970-01-01 00:30"))
    if minutes := _NOBITEX_WALL_MINUTES.get(timeframe):
        return CandleCalendar(
            exchange, Timedelta(minutes=minutes), "Asia/Tehran", Timestamp("1970-01-01")
        )
    return None
