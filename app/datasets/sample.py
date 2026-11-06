"""Built-in example dataset (synthetic employees), in Persian or English."""

import numpy as np
import pandas as pd

_LABELS = {
    "fa": {
        "columns": ["کد", "سن", "جنسیت", "تحصیلات_سال", "سابقه_کار", "شهر", "متاهل", "ساعت_کار_هفته", "درآمد_میلیون", "رضایت_شغلی", "ارتقا", "غیبت_روز"],
        "cities": ["تهران", "اصفهان", "شیراز", "تبریز"], "female": "زن", "male": "مرد", "yes": "بله", "no": "خیر",
    },
    "en": {
        "columns": ["id", "age", "gender", "education_years", "experience", "city", "married", "weekly_hours", "income_million", "job_satisfaction", "promoted", "absence_days"],
        "cities": ["Tehran", "Isfahan", "Shiraz", "Tabriz"], "female": "Female", "male": "Male", "yes": "Yes", "no": "No",
    },
}
_CITY_EFFECT = np.array([6, 1.5, 0, -1.5])


def sample_frame(language: str = "fa", rows: int = 420, seed: int = 7) -> pd.DataFrame:
    labels = _LABELS.get(language, _LABELS["fa"])
    rng = np.random.default_rng(seed)
    age = np.round(23 + rng.random(rows) * 37)
    female = rng.random(rows) < 0.46
    education = np.clip(np.round(13 + rng.normal(0, 3, rows)), 8, 22)
    experience = np.maximum(0, np.round((age - education - 6) * (0.7 + 0.3 * rng.random(rows))))
    city = rng.choice(4, size=rows, p=[0.4, 0.25, 0.2, 0.15])
    married = rng.random(rows) < np.where(age > 28, 0.7, 0.3)
    hours = np.clip(np.round(40 + rng.normal(0, 6, rows) + np.where(female, 0, 2)), 20, 60)
    income = 8 + 1.6 * education + 0.75 * experience + _CITY_EFFECT[city] - np.where(female, 2.5, 0) + 0.12 * (hours - 40) + rng.normal(0, 4, rows)
    income = np.maximum(6, np.round(income, 1))
    satisfaction = np.clip(np.round(3 + 0.05 * (income - 38) - 0.04 * (hours - 40) + rng.normal(0, 0.9, rows)), 1, 5)
    promotion_chance = 1 / (1 + np.exp(-(-2.2 + 0.08 * experience + 0.12 * (education - 14) + 0.3 * (satisfaction - 3))))
    promoted = (rng.random(rows) < promotion_chance).astype(int)
    absence = rng.poisson(np.exp(1.0 - 0.25 * (satisfaction - 3) + 0.02 * (hours - 40)))

    def with_missing(values: np.ndarray, share: float) -> list:
        mask = rng.random(rows) < share
        return [None if m else v for v, m in zip(values.tolist(), mask, strict=True)]

    data = [
        np.arange(1001, 1001 + rows).tolist(), age.astype(int).tolist(),
        [labels["female"] if f else labels["male"] for f in female], education.astype(int).tolist(),
        with_missing(experience.astype(int), 0.04), [labels["cities"][c] for c in city],
        [labels["yes"] if m else labels["no"] for m in married], hours.astype(int).tolist(),
        with_missing(income, 0.02), with_missing(satisfaction.astype(int), 0.06), promoted.tolist(), absence.tolist(),
    ]
    frame = pd.DataFrame(dict(zip(labels["columns"], data, strict=True)))
    for column in frame.columns:                     # nullable numbers become float, which Parquet stores cleanly
        if frame[column].dtype == object and frame[column].map(lambda v: v is None or isinstance(v, int | float)).all():
            frame[column] = pd.to_numeric(frame[column])
    return frame
