import re
from pathlib import Path

from app.core.i18n import dictionary

PLACEHOLDER = re.compile(r"\{(\w+)\}")


def test_dictionaries_have_the_same_keys_and_placeholders():
    fa, en = dictionary("fa"), dictionary("en")
    assert fa.keys() == en.keys()
    for key in fa:
        assert set(PLACEHOLDER.findall(fa[key])) == set(PLACEHOLDER.findall(en[key])), key


def test_every_template_compiles():
    from app.core.templates import env

    root = Path(__file__).resolve().parent.parent / "app" / "templates"
    for path in root.rglob("*.html"):
        env.get_template(str(path.relative_to(root)))


def test_literal_translation_keys_exist():
    en = dictionary("en")
    root = Path(__file__).resolve().parent.parent / "app"
    used = set()
    for path in [*root.rglob("*.html"), *root.rglob("*.py")]:
        # whole literal keys only: t("a.b") or t("a.b", ...), not prefixes like t("landing.step" ~ i ~ ".title")
        used |= set(re.findall(r"""\bt\(\s*["']([a-zA-Z]+\.[\w.]+[a-zA-Z])["']\s*[,)]""", path.read_text(encoding="utf-8")))
    assert sorted(k for k in used if k not in en) == []
