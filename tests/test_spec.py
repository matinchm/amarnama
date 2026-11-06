from urllib.parse import parse_qs

from app.regression.spec import ModelSpec


def test_query_round_trip():
    spec = ModelSpec(y="income", x=["age", "city"], robust=True, tau=0.25, sq=["age"])
    params = parse_qs(spec.query())
    assert params["x"] == ["age", "city"]
    assert params["robust"] == ["1"]
    assert "run" not in params


def test_ui_fields_do_not_change_the_key():
    a = ModelSpec(y="income", x=["age"])
    assert a.key() == ModelSpec(y="income", x=["age"], run=True, q="ag").key()
    assert a.key() != ModelSpec(y="income", x=["age"], robust=True).key()


def test_unknown_tau_falls_back_to_median():
    assert ModelSpec(tau=0.33).tau == 0.5
