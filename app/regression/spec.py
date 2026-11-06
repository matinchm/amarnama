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
    robust: bool = False
    tau: float = 0.5
    entity: str | None = None                             # fixed effects: panel unit
    cluster: str | None = None                            # OLS: cluster standard errors by
    endog: list[str] = Field(default_factory=list)        # IV: endogenous predictors
    inst: list[str] = Field(default_factory=list)         # IV: excluded instruments
    sq: list[str] = Field(default_factory=list)           # squared terms
    ia: str | None = None                                 # interaction: first variable
    ib: str | None = None                                 # interaction: second variable
    run: bool = False                                     # the user pressed "Estimate model"
    q: str = ""                                           # predictor search text (UI only)

    @field_validator("tau")
    @classmethod
    def known_tau(cls, value: float) -> float:
        return value if value in TAUS else 0.5

    @field_validator("y", "method", "entity", "cluster", "ia", "ib", mode="before")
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
            if value in (None, "", False, []) or (name == "tau" and value == 0.5):
                continue
            if isinstance(value, list):
                pairs.extend((name, v) for v in value)
            else:
                pairs.append((name, "1" if value is True else str(value)))
        return urlencode(pairs)
