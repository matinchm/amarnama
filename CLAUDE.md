# Amarnama: notes for Claude

* **Deploying?** Follow `DEPLOY.md`. When the owner just says "deploy", do exactly that runbook, including its safety rules.
* Language: the owner writes Persian; answer in Persian unless asked otherwise. Product strings go in both `app/i18n/fa.json` and `app/i18n/en.json`.
* Tests (no database needed): `docker build -q --target test -t amarnama-test . && docker run --rm amarnama-test`. Dev loop:
  `docker run --rm -v "$PWD/app:/srv/app" -v "$PWD/tests:/srv/tests" -v "$PWD/docs:/srv/docs" -v "$PWD/research:/srv/research" amarnama-test python -m pytest -q`.
* Never commit or push unless the owner says so. Never put `.env` contents anywhere.
* The owner's economics analyses (files outside this repository, for example under `~/Downloads/advertising_analysis/`) are separate projects; nothing from them belongs here.
* The method advisor is specified in `docs/advisor-procedure.md` and a test keeps it equal to the code; regenerate it after changing the rules:
  `python -c "from app.regression.advisor import render_procedure; print(render_procedure(), end='')" > docs/advisor-procedure.md`.
* `research/` is paper-related and shelved; do not run it unless asked.
