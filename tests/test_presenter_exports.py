from app.exports.specs import coefficient_spec, descriptives_spec
from app.exports.tables import FORMATS, render_file, render_text
from app.analysis.descriptives import descriptive_rows
from app.regression import presenter
from app.regression.engine import fit_model
from app.regression.spec import ModelSpec


def test_presenter_texts_are_complete(data):
    model = fit_model(data, ModelSpec(y="income_million", x=["education_years", "city"]))
    assert "{" not in presenter.model_summary(model)                 # every placeholder filled
    assert presenter.interpretation(model)["items"]
    assert len(presenter.key_stats(model)) == 3
    assert all("{" not in str(w) for w in presenter.watch_out(model))


def test_column_names_are_escaped(data):
    model = fit_model(data, ModelSpec(y="income_million", x=["education_years"]))
    model["y"]["name"] = "<script>"
    assert "<script>" not in presenter.model_summary(model)


def test_every_export_format_renders(data):
    model = fit_model(data, ModelSpec(y="income_million", x=["education_years", "city"]))
    spec = coefficient_spec(model)
    for fmt in FORMATS:
        assert "education" in render_text(spec, fmt)            # LaTeX escapes the underscore
        content, extension, _ = render_file(spec, fmt)
        assert content and extension
    assert "\\begin{tabular}" in render_text(spec, "latex")
    assert render_text(descriptives_spec(descriptive_rows(data), "sample"), "csv").count("\n") > 5
