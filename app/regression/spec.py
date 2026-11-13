"""The model specification chosen in the regression form. It travels in the URL query string,
so every model view is linkable, cacheable and reproducible."""

import hashlib
import json
from urllib.parse import urlencode

from pydantic import BaseModel, ConfigDict, Field, field_validator

TAUS = (0.1, 0.25, 0.5, 0.75, 0.9)


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    y: str | None = None
    x: list[str] = Field(default_factory=list)            # predictors
    method: str | None = None                             # None → recommended for the outcome type
    log: bool = False
    robust: bool | None = None                           # None = automatic: OLS uses robust errors from 50 observations
    tau: float = 0.5
    entity: str | None = None                             # fixed effects: panel unit
    weight: str | None = None                             # sampling (probability) weight column
    time: str | None = None                               # time variable: sorts rows for time-series and panel models
    cluster: str | None = None                            # OLS: cluster standard errors by
    endog: list[str] = Field(default_factory=list)        # IV: endogenous predictors
    inst: list[str] = Field(default_factory=list)         # IV: excluded instruments
    sq: list[str] = Field(default_factory=list)           # squared terms
    ia: str | None = None                                 # interaction: first variable
    ib: str | None = None                                 # interaction: second variable
    ar: int | None = Field(default=None, ge=0, le=8)      # ARIMA: autoregressive order (None with ma=None: chosen by AIC)
    ma: int | None = Field(default=None, ge=0, le=8)      # ARIMA: moving-average order
    diff: int = Field(default=0, ge=0, le=2)              # ARIMA: differencing order
    lags: int | None = Field(default=None, ge=1, le=12)   # VAR / ARDL: lag length (None: chosen by AIC)
    run: bool = False                                     # the user pressed "Estimate model"
    q: str = ""                                           # predictor search text (UI only)

    @field_validator("tau")
    @classmethod
    def known_tau(cls, value: float) -> float:
        return value if value in TAUS else 0.5

    @field_validator("ar", "ma", "lags", mode="before")
    @classmethod
    def blank_int_is_none(cls, value):
        return None if value in ("", None) else value

    @field_validator("y", "method", "entity", "time", "weight", "cluster", "ia", "ib", mode="before")
    @classmethod
    def blank_is_none(cls, value):
        return value or None

    def model_fields_for_key(self) -> dict:
        """Everything that changes the estimate (not UI-only fields)."""
        return self.model_dump(exclude={"run", "q"})

    def key(self) -> str:
        return hashlib.sha1(json.dumps(self.model_fields_for_key(), sort_keys=True).encode()).hexdigest()

    def query(self, **changes) -> str:
        """Query string for this spec with some fields changed (used for links and HTMX requests)."""
        data = {**self.model_dump(), **changes}
        pairs: list[tuple[str, str]] = []
        for name, value in data.items():
            if name == "robust" and value is False:           # an explicit choice of classical errors must survive the round trip
                pairs.append((name, "0"))
                continue
            if value in (None, "", False, []) or (name == "tau" and value == 0.5):
                continue
            if isinstance(value, list):
                pairs.extend((name, v) for v in value)
            else:
                pairs.append((name, "1" if value is True else str(value)))
        return urlencode(pairs)
