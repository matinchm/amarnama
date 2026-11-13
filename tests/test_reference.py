"""External validation: certified NIST values and independent implementations (see tests/reference/cases.py)."""

import pytest

from tests.reference import cases

MINIMUM_DIGITS = {
    "NIST Longley (OLS)": 6, "NIST Wampler 1 (degree-5 polynomial)": 6, "NIST Wampler 2 (degree-5 polynomial)": 6,
    "OLS robust (HC1)": 8, "OLS cluster-robust (CR1)": 8, "Within (fixed effects) estimator": 8, "Within estimator: cluster-robust SE": 2, "2SLS (closed form)": 8,
    "Logit (Newton-Raphson)": 7, "Probit (Newton-Raphson)": 7, "Poisson (IRLS)": 7,
    "Median regression (linear program)": 5, "Tobit (direct maximisation)": 4,
    "Weighted OLS (pweight sandwich)": 8, "Weighted logit (pweight sandwich)": 6,
}


@pytest.fixture(scope="module")
def rows():
    return cases.all_cases()


def test_every_reference_case_ran(rows):
    assert {r[0] for r in rows} == set(MINIMUM_DIGITS)


@pytest.mark.parametrize("case", sorted(MINIMUM_DIGITS))
def test_agreement_with_the_reference(rows, case):
    digits = MINIMUM_DIGITS[case]
    worst = min(r for r in rows if r[0] == case) if False else min((r for r in rows if r[0] == case), key=lambda r: r[4])
    assert worst[4] >= digits, f"{case}: {worst[1]} agrees to only {worst[4]:.1f} digits (reference {worst[2]!r}, Amarnama {worst[3]!r})"
