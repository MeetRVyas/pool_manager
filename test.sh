#!/usr/bin/env bash
# Full local validation + TestPyPI release flow for pool-manager.
# Run after: conda activate pool_manager
# Usage: ./test.sh [--no-upload] [--yes] [--keep-temp]

set -Eeuo pipefail
IFS=$'\n\t'

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

UPLOAD=true
ASSUME_YES=false
KEEP_TEMP=false

usage() {
    cat <<'EOF'
Usage: ./test.sh [options]

Runs the complete package pipeline in the currently activated Conda environment:
  1. Install/update the project and its dev dependency group with uv.
  2. Run pre-commit hooks, Ruff, mypy, and the full coverage-gated test suite.
  3. Build the wheel and sdist, then validate both distributions.
  4. Install the wheel in a clean temporary environment and run the full tests.
  5. Upload the exact distributions to TestPyPI (unless --no-upload is used).
  6. Install the TestPyPI wheel in another clean environment and test it.

Options:
  --no-upload   Run checks and build/test the local wheel, but do not upload.
  --yes, -y     Skip the interactive TestPyPI upload confirmation.
  --keep-temp   Keep temporary virtual environments for inspection.
  --help, -h    Show this help.

The script publishes to TestPyPI only. Production PyPI publishing remains in the
repository's GitHub Actions Trusted Publishing release workflow.
EOF
}

log() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
info() { printf '    %s\n' "$*"; }
warn() { printf '\033[1;33mWARNING: %s\033[0m\n' "$*" >&2; }
die() { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

on_error() {
    local status=$?
    printf '\n\033[1;31mFAILED at test.sh:%s (exit %s). Stopping; later stages were not run.\033[0m\n' "$1" "$status" >&2
    exit "$status"
}
trap 'on_error "$LINENO"' ERR

TEMP_ROOT=""
cleanup() {
    if [[ -n "$TEMP_ROOT" && -d "$TEMP_ROOT" ]]; then
        if [[ "$KEEP_TEMP" == true ]]; then
            info "Temporary test environments kept at: $TEMP_ROOT"
        else
            rm -rf -- "$TEMP_ROOT"
        fi
    fi
}
trap cleanup EXIT

while (($#)); do
    case "$1" in
        --no-upload) UPLOAD=false ;;
        --yes|-y) ASSUME_YES=true ;;
        --keep-temp) KEEP_TEMP=true ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; die "Unknown option: $1" ;;
    esac
    shift
done

# This workflow is intentionally tied to the user's existing Conda environment.
[[ -n "${CONDA_PREFIX:-}" ]] || die "No active Conda environment. Run: conda activate pool_manager"
[[ "${CONDA_DEFAULT_ENV:-}" == "pool_manager" ]] || die "Expected Conda environment 'pool_manager'; active environment is '${CONDA_DEFAULT_ENV:-unknown}'."

PYTHON="$(command -v python || true)"
[[ -n "$PYTHON" && -x "$PYTHON" ]] || die "python was not found in PATH."
case "$(readlink -f "$PYTHON")" in
    "$(readlink -f "$CONDA_PREFIX")"/*) ;;
    *) die "python does not resolve inside CONDA_PREFIX. Check your Conda activation and PATH." ;;
esac
command -v uv >/dev/null 2>&1 || die "uv is not installed or is not on PATH."

[[ -f pyproject.toml ]] || die "pyproject.toml not found. Run this script from the pool_manager repository."
[[ -f .pre-commit-config.yaml ]] || die ".pre-commit-config.yaml not found."
[[ -f scripts/release_tools.py ]] || die "scripts/release_tools.py not found."

ROOT_DIR="$SCRIPT_DIR"
VERSION="$("$PYTHON" - <<'PY'
import tomllib
from pathlib import Path
print(tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]["version"])
PY
)"
[[ -n "$VERSION" ]] || die "Could not read [project].version from pyproject.toml."

log "Environment"
info "Conda:  ${CONDA_DEFAULT_ENV}"
info "Python: $($PYTHON --version) ($PYTHON)"
info "uv:     $(uv --version)"
info "Project version: $VERSION"

# Validate that pyproject.toml, the release tag format, and CHANGELOG agree.
log "Check release metadata"
"$PYTHON" scripts/release_tools.py check-tag "v$VERSION"

# Install into the active Conda environment. This deliberately avoids `uv sync`
# and `uv run`, which would manage/use a project .venv.
log "Install project and all development dependencies into Conda"
uv pip install --python "$PYTHON" -e . --group dev

# The local mypy hook in .pre-commit-config.yaml currently uses `uv run mypy`.
# Skip that one hook here to avoid creating/using .venv; run `mypy` directly below
# in the active Conda environment instead.
log "Run pre-commit hooks on all tracked files (mypy runs directly below)"
SKIP=mypy pre-commit run --all-files

log "Ruff lint"
ruff check .

log "Ruff format check"
ruff format --check .

log "Strict mypy type check"
mypy

log "Full offline test suite with branch coverage"
pytest --cov --cov-report=term-missing:skip-covered

log "Build wheel and source distribution"
rm -rf -- dist
uv build

shopt -s nullglob
WHEELS=(dist/*.whl)
SDISTS=(dist/*.tar.gz)
DIST_FILES=("${WHEELS[@]}" "${SDISTS[@]}")
[[ ${#WHEELS[@]} -eq 1 ]] || die "Expected exactly one wheel in dist/, found ${#WHEELS[@]}."
[[ ${#SDISTS[@]} -eq 1 ]] || die "Expected exactly one sdist in dist/, found ${#SDISTS[@]}."

log "Validate distribution metadata"
twine check --strict "${DIST_FILES[@]}"

log "Validate wheel contents"
check-wheel-contents "${WHEELS[0]}"

log "Review generated distributions"
ls -lh "${DIST_FILES[@]}"

TEMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/pool-manager-flow.XXXXXX")"

assert_installed_wheel() {
    local interpreter="$1"
    local label="$2"
    PROJECT_ROOT="$ROOT_DIR" "$interpreter" - "$label" <<'PY'
import os
import sys
from pathlib import Path
import pool_manager

project = Path(os.environ["PROJECT_ROOT"]).resolve()
module = Path(pool_manager.__file__).resolve()
try:
    module.relative_to(project)
except ValueError:
    pass
else:
    raise SystemExit(f"ERROR: {module} is inside the checkout; the test is not using the installed wheel")

print(f"{sys.argv[1]} import: {module}")
print(f"Package version: {getattr(pool_manager, '__version__', 'not exposed')}")
PY
}

log "Test the locally built wheel in a clean virtual environment"
WHEEL_VENV="$TEMP_ROOT/wheel-venv"
uv venv --python "$PYTHON" "$WHEEL_VENV"
WHEEL_PYTHON="$WHEEL_VENV/bin/python"
uv pip install --python "$WHEEL_PYTHON" \
    "${WHEELS[0]}" \
    pytest pytest-cov pytest-timeout httpx python-dotenv
assert_installed_wheel "$WHEEL_PYTHON" "Local wheel"
(
    cd "$ROOT_DIR"
    "$WHEEL_PYTHON" -m pytest -q -p no:cacheprovider
)
uv pip check --python "$WHEEL_PYTHON"

if [[ "$UPLOAD" == false ]]; then
    log "Finished without uploading"
    info "Local checks, distributions, and installed-wheel tests all passed."
    exit 0
fi

log "TestPyPI upload confirmation"
if [[ "$ASSUME_YES" != true ]]; then
    [[ -t 0 ]] || die "Non-interactive run: pass --yes to confirm the TestPyPI upload, or --no-upload to stop before publishing."
    printf 'Upload %s to TestPyPI? This version cannot be overwritten. [y/N] ' "$VERSION"
    read -r answer
    [[ "$answer" =~ ^[Yy]([Ee][Ss])?$ ]] || die "Upload cancelled. No distribution was uploaded."
fi

if ! git diff --quiet || ! git diff --cached --quiet || [[ -n "$(git ls-files --others --exclude-standard)" ]]; then
    warn "The Git working tree has uncommitted or untracked changes. TestPyPI will receive the artifacts built from this working tree."
fi

log "Upload distributions to TestPyPI"
# Do not use --skip-existing: if this version already exists, stop rather than
# accidentally testing an older upload under the same immutable version.
twine upload --repository testpypi "${DIST_FILES[@]}"

log "Create clean environment and install runtime/test dependencies from PyPI"
TESTPYPI_VENV="$TEMP_ROOT/testpypi-venv"
uv venv --python "$PYTHON" "$TESTPYPI_VENV"
TESTPYPI_PYTHON="$TESTPYPI_VENV/bin/python"

mapfile -t RUNTIME_DEPS < <("$PYTHON" - <<'PY'
import tomllib
from pathlib import Path
project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
for requirement in project["project"].get("dependencies", []):
    print(requirement)
PY
)
mapfile -t TEST_DEPS < <("$PYTHON" - <<'PY'
import tomllib
from pathlib import Path
project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
for requirement in project.get("dependency-groups", {}).get("test", []):
    print(requirement)
PY
)
[[ ${#RUNTIME_DEPS[@]} -gt 0 ]] || die "No runtime dependencies found in pyproject.toml."

uv pip install --python "$TESTPYPI_PYTHON" "${RUNTIME_DEPS[@]}" "${TEST_DEPS[@]}"

log "Install the uploaded package from TestPyPI"
PACKAGE_SPEC="llm-pool-manager==$VERSION"
INSTALLED=false
for attempt in {1..8}; do
    if uv pip install --python "$TESTPYPI_PYTHON" \
        --index-url https://test.pypi.org/simple/ \
        --no-deps \
        --only-binary=:all: \
        "$PACKAGE_SPEC"; then
        INSTALLED=true
        break
    fi
    if [[ "$attempt" -lt 8 ]]; then
        warn "TestPyPI has not exposed $PACKAGE_SPEC yet (attempt $attempt/8); retrying in 10 seconds."
        sleep 10
    fi
done
[[ "$INSTALLED" == true ]] || die "Could not install $PACKAGE_SPEC from TestPyPI after 8 attempts."

log "Verify and test the TestPyPI-installed wheel"
assert_installed_wheel "$TESTPYPI_PYTHON" "TestPyPI wheel"
(
    cd "$ROOT_DIR"
    "$TESTPYPI_PYTHON" -m pytest -q -p no:cacheprovider
)
uv pip check --python "$TESTPYPI_PYTHON"

log "TestPyPI pipeline completed successfully"
info "Uploaded: https://test.pypi.org/project/llm-pool-manager/$VERSION/"
info "Wheel:    ${WHEELS[0]}"
info "Sdist:    ${SDISTS[0]}"
info "Production PyPI publishing remains a separate GitHub Actions tag release."
