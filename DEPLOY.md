# Deploying Amarnama

This file is the runbook. If the owner says "deploy", follow it from top to bottom. **Do not skip the safety rules, and do not
ask the owner to repeat anything that is written here.** Ask only for what is marked **ASK**.

## 0. Facts

* Repository: `https://github.com/matinchm/amarnama`, branch `main`. Production is built from `main`.
* Live site: `https://amarnama.colondev.ir`. Stack: Docker Compose with `postgres`, `redis`, `migrate` (one-shot), `web`, `worker`.
  One image (`amarnama:latest`, target `runtime`) is used by `migrate`, `web` and `worker`: **all three must be rebuilt together**.
* The worker matters: "Honest intervals", large models and dataset preparation run there. A web-only rebuild leaves those pages
  waiting for a worker running old code.
* Database schema: one Alembic revision (`0001`). The last releases added **no** migration; `migrate` must still run (it is a no-op).
* Persistent state lives in named volumes: `pgdata` (Postgres), `redisdata`, `datasets` (uploaded files). They must survive every deploy.

## 1. Safety rules (never break these)

1. **Never** run `docker compose down -v`, `docker volume rm`, `docker system prune --volumes`, or anything that deletes `pgdata`,
   `redisdata` or `datasets`.
2. **Never** commit, print, paste or log the contents of `.env` (it holds `SECRET_KEY` and database passwords). Never copy a local `.env`
   to the server: the production `.env` is the server's own.
3. Do not change `SECRET_KEY` on a live site (it would sign everyone out).
4. Do not push, force-push, amend or rewrite git history as part of a deploy. A deploy only *reads* `main`.
5. Do not run anything under `research/` on the server (long Monte Carlo jobs).
6. If any step fails, **stop**, report the exact error and which step it was, and do not improvise destructive fixes.

## 2. Before touching the server (on the owner's machine, in the repository)

```bash
git fetch origin && git status --short && git log --oneline origin/main -3
```

* The working tree should be clean and `HEAD` equal to `origin/main`. If not, tell the owner what differs and stop.
* Run the tests (they need no database):

```bash
docker build -q --target test -t amarnama-test . && docker run --rm amarnama-test
```

  All tests must pass (about 220; a few minutes). If any fail, do not deploy.

## 3. Production settings the server's `.env` must have

Compare the server's `.env` with `.env.example` **by variable name only** (do not print values of `SECRET_KEY` or passwords).

| Variable | Required value |
|---|---|
| `ENVIRONMENT` | `production` |
| `SECRET_KEY` | long random string, already set; leave as it is |
| `AUTH_ENABLED` | `true` (accounts + optional guest). `false` is the old guest-only mode and hides the sign-in page |
| `GUEST_ENABLED` | `true` unless the owner wants accounts only |
| `GUEST_TTL_MINUTES`, `GUEST_CLEANUP_MINUTES` | `180`, `10` |
| `POSTGRES_*`, `REDIS_URL`, `CELERY_*`, `DATA_DIR=/data` | as already configured on the server |

Add any variable that exists in `.env.example` but not on the server, with the example's default. Change `AUTH_ENABLED` to `true` if it is
`false` (this is the one change the current release needs). Tell the owner exactly which variables you added or changed.

## 4. Deploy

**ASK (once, only if you do not already know it): how do I reach the production server?** (SSH host/user, or the hosting panel's
deploy method). Everything below runs **on the server**, in the directory that holds `docker-compose.yml` and `.env`.

```bash
git pull --ff-only origin main            # fast-forward only; if it refuses, stop and report
docker compose build                       # builds the one image used by migrate, web and worker
docker compose up -d                       # recreates migrate (runs and exits), web and worker; postgres/redis stay up
docker compose ps
```

Build notes from earlier deploys:

* If dependency download is slow or blocked, the owner may need the VPN on. `PIP_INDEX_URL` in `.env` is an optional PyPI mirror; the
  Runflare mirror once failed with "Insufficient credit". Leave `PIP_INDEX_URL` empty unless the owner says otherwise.
* If the `migrate` container exits non-zero, run `docker compose logs migrate`, report it, and stop (do not start `web` against an
  unmigrated database).

If the hosting platform builds from GitHub itself (a panel with "deploy from GitHub"), then instead: trigger the build of `main`, make sure
the same environment variables from section 3 are set there, and make sure **both the web service and the worker service** are redeployed.

## 5. Verify (all must pass)

```bash
docker compose ps                                         # web, worker, postgres, redis: healthy / running; migrate: exited 0
curl -fsS https://amarnama.colondev.ir/health             # {"status":"ok"}
curl -fsS -o /dev/null -w "%{http_code}\n" https://amarnama.colondev.ir/login      # 200 (accounts are on)
curl -fsS https://amarnama.colondev.ir/login | grep -c 'action="/guest"'           # 1 when GUEST_ENABLED=true
docker compose logs --since 5m web worker | grep -iE "error|traceback" || echo "no errors in the last 5 minutes"
```

Then a browser smoke test (use the built-in browser or ask the owner to look):

1. Open the site, press "Continue as guest", then "Try the sample data". The sample project opens (the overview computes in the worker, so
   the "preparing" screen disappearing proves the worker is alive).
2. Tests tab: pick an outcome and two predictors, press "Run all tests": results appear, no 500.
3. Regression tab: a model with OLS shows the "Recommended methods" card with a line "this advice comes from N tests ...".
4. Press "Honest intervals ..." under the coefficient table: it must finish (this needs the worker running the new code).
5. Create an account from the guest session: the sample project must still be there afterwards.

## 6. Rollback (only if verification fails and the owner agrees)

```bash
git log --oneline -5                       # find the previous good commit, e.g. 8a045ba
git checkout <previous-good-commit>        # on the server only, detached
docker compose build && docker compose up -d
```

Never roll back the database: the releases so far have no schema changes. After a rollback tell the owner the server is on a detached commit
and must return to `main` with `git checkout main` once the fix is released.

## 7. Report back

Give the owner: the commit deployed (`git rev-parse --short HEAD`), the variables added or changed (names only), the output of
`docker compose ps`, the result of each verification step, and anything you could not check.
