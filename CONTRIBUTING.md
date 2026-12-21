# Contributing

Thanks for helping improve LLM Pool Manager! This guide covers the local workflow; the same checks run in CI.

## Set up

You need Python 3.11+ and [uv](https://docs.astral.sh/uv/) (recommended):

```shell
git clone https://github.com/MeetRVyas/pool_manager.git
cd pool_manager
uv sync                      # creates .venv with the package (editable) and all dev tools
uv run pre-commit install    # optional: run the checks on every commit
```

Prefer plain pip? With pip 25.1 or newer:

```shell
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e . --group dev
```

The package uses a `src/` layout, so tests always run against the installed package, never a stray checkout.

## Check your work

```shell
uv run ruff check .            # lint
uv run ruff format --check .   # formatting (drop --check to apply it)
uv run mypy                    # strict type check of src/pool_manager
uv run pytest --cov            # tests + coverage (offline: no API keys needed)
```

Ruff covers the whole repository; `evals/` is linted but deliberately not reformatted. mypy runs in `--strict` mode on the package only.

The tests use provider doubles, so they never call a real API and never need keys. Timing-sensitive scheduler tests use injected clocks. If you add concurrency or timing behavior, prefer the same pattern over real sleeps.

## Project layout

| Path | Contents |
| --- | --- |
| `src/pool_manager/` | The library: the only thing shipped in the wheel |
| `tests/` | Offline test suite |
| `evals/` | Evaluation harness (simulated and live); repo and sdist only, not installed |
| `configs/` | Example configuration and evaluation profiles |
| `docs/` | Design notes and measured results |
| `scripts/` | Maintainer tooling, including `release_tools.py` |

## Pull requests

- Keep changes focused and add or update tests for behavior changes.
- Add a line under **Unreleased** in [CHANGELOG.md](CHANGELOG.md) for anything user-visible.
- Don't commit API keys, `.env` files or `configs/local.yaml` (all git-ignored).
- Anything in `pool_manager.__all__` is public API: breaking it needs a major version bump (or a minor one while the version is `0.x`).

## Releasing (maintainers)

Releases are published to PyPI by GitHub Actions using [Trusted Publishing](https://docs.pypi.org/trusted-publishers/), so no API token is stored anywhere.

1. Move the **Unreleased** entries in `CHANGELOG.md` under a new `## [X.Y.Z] - YYYY-MM-DD` heading, update the compare/tag links at the bottom, and set `version = "X.Y.Z"` in `pyproject.toml`.
2. Merge to `main` once CI is green.
3. Optional dry run: **Actions → Release → Run workflow** builds the distributions and uploads them to TestPyPI only.
4. Tag and push:

   ```shell
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   git push origin vX.Y.Z
   ```

The `Release` workflow verifies that the tag, `pyproject.toml` and `CHANGELOG.md` agree, builds the sdist and wheel, tests the built wheel, publishes to PyPI (after approval, if you configured the `pypi` environment with required reviewers), and creates the GitHub Release with the changelog entry as its notes.

Uploaded versions can never be replaced on PyPI. If something is wrong, yank the release and publish a new patch version.

### One-time setup

1. On PyPI, add a *pending publisher* (Account settings → Publishing) for project `llm-pool-manager`: owner `MeetRVyas`, repository `pool_manager`, workflow `release.yml`, environment `pypi`. Repeat on TestPyPI with environment `testpypi` if you want dry runs.
2. In the GitHub repository settings, create the environments `pypi` and `testpypi`. For `pypi`, add yourself as a required reviewer so every upload needs a manual approval.
3. Protect `main` and require the `CI success` check.
