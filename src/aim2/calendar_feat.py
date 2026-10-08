"""
aim2/calendar_feat.py - date-level regime flags for SEQ, shelved until the data window
contains a holiday (the 18 Aug - 8 Sep 2026 window has none, so every flag is constant).

    (loader) calendar_feat.load_calendar(d) -> CALENDAR_FIELDS per sample

Flags: qld_public_holiday, qld_school_holiday, uq_teaching (semester weeks excluding the
mid-semester break), days_to_public_holiday (capped at 14; 0 on the day). Dates below are
the published 2026 Queensland / UQ calendars as known when written - VERIFY before the
semester-end rerun (Term 4 start and the UQ break dates in particular).
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

CALENDAR_FIELDS = ("qld_public_holiday", "qld_school_holiday", "uq_teaching", "days_to_public_holiday")
VERSION = "calendar-v1"
PUBLIC_HOLIDAYS_2026 = {date(2026, 1, 1), date(2026, 1, 26), date(2026, 4, 3), date(2026, 4, 4), date(2026, 4, 5), date(2026, 4, 6),
                        date(2026, 4, 25), date(2026, 5, 4), date(2026, 8, 12),        # Ekka (Brisbane LGA people's day)
                        date(2026, 10, 5), date(2026, 12, 25), date(2026, 12, 26)}
SCHOOL_TERMS_2026 = [(date(2026, 1, 27), date(2026, 4, 2)), (date(2026, 4, 20), date(2026, 6, 26)),
                     (date(2026, 7, 13), date(2026, 9, 18)), (date(2026, 10, 6), date(2026, 12, 11))]
UQ_SEM2_2026 = (date(2026, 7, 27), date(2026, 10, 24)); UQ_BREAK_2026 = (date(2026, 9, 28), date(2026, 10, 2))


def flags_for(day: date) -> tuple[float, float, float, float]:
    ph = float(day in PUBLIC_HOLIDAYS_2026)
    in_term = any(a <= day <= b for a, b in SCHOOL_TERMS_2026)
    sh = float(not in_term and day.weekday() < 5)
    uq = float(UQ_SEM2_2026[0] <= day <= UQ_SEM2_2026[1] and not (UQ_BREAK_2026[0] <= day <= UQ_BREAK_2026[1]))
    future = [h for h in PUBLIC_HOLIDAYS_2026 if h >= day]
    dph = float(min(14, (min(future) - day).days)) if future else 14.0
    return ph, sh, uq, dph


def load_calendar(d: dict) -> dict:
    per_day = np.array([flags_for(date.fromisoformat(s)) for s in d["days"]], np.float32)
    vals = per_day[d["day"].astype(np.int64)]
    return {k: vals[:, i] for i, k in enumerate(CALENDAR_FIELDS)}


if __name__ == "__main__":
    for s in ("2026-08-26", "2026-09-05", "2026-09-21", "2026-10-05", "2026-10-07"):
        print(s, dict(zip(CALENDAR_FIELDS, flags_for(date.fromisoformat(s)))))
