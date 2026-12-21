#!/usr/bin/env bash
# Production release trigger for pool_manager.
# Run this only after ./test.sh has completed successfully, including its TestPyPI tests.
# It validates the committed release state, creates an annotated version tag, and pushes it.
# GitHub Actions then builds, tests, publishes to PyPI using Trusted Publishing, and creates
# the GitHub Release. This script does not build or upload distributions itself.

set -Eeuo pipefail
IFS=$'\n\t'

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

REMOTE="origin"
BRANCH="main"
DRY_RUN=false
ASSUME_YES=false

usage() {
    cat <<'USAGE'
Usage: ./release.sh [options]

Run after ./test.sh has passed, including the TestPyPI upload and remote-wheel tests.

The script:
  1. Reads the distribution name and version from pyproject.toml.
  2. Validates the version against CHANGELOG.md using scripts/release_tools.py.
  3. Requires a clean working tree on main, exactly synchronized with origin/main.
  4. Requires a successful GitHub Actions CI run for that exact main commit.
  5. Checks that the release workflow uses the current distribution name.
  6. Creates an annotated vX.Y.Z tag and pushes it to origin.

Pushing the tag triggers .github/workflows/release.yml. GitHub Actions handles
production PyPI Trusted Publishing and creates the GitHub Release.

Options:
  --dry-run     Perform all preflight checks but do not create or push a tag.
  --yes, -y     Skip the final interactive confirmation.
  --help, -h    Show this help.

Requirements:
  - Run from the repository (or keep this script in its root).
  - Git remote named 'origin', with branch 'main'.
  - GitHub CLI (gh), authenticated with access to this repository.
  - A successful ./test.sh run for this exact committed release state.
USAGE
}

log()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
info() { printf '    %s\n' "$*"; }
warn() { printf '\033[1;33mWARNING: %s\033[0m\n' "$*" >&2; }
die()  { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

on_error() {
    local status=$?
    printf '\n\033[1;31mFAILED at release.sh:%s (exit %s). No further release steps were run.\033[0m\n' "$1" "$status" >&2
    exit "$status"
}
trap 'on_error "$LINENO"' ERR

while (($#)); do
    case "$1" in
        --dry-run) DRY_RUN=true ;;
        --yes|-y) ASSUME_YES=true ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; die "Unknown option: $1" ;;
    esac
    shift
done

for command_name in git python3 gh; do
    command -v "$command_name" >/dev/null 2>&1 || die "Required command not found: $command_name"
done

[[ -f pyproject.toml ]] || die "pyproject.toml not found. Keep release.sh in the repository root."
[[ -f CHANGELOG.md ]] || die "CHANGELOG.md not found."
[[ -f scripts/release_tools.py ]] || die "scripts/release_tools.py not found."
[[ -f .github/workflows/release.yml ]] || die ".github/workflows/release.yml not found."
[[ -f .github/workflows/ci.yml ]] || die ".github/workflows/ci.yml not found."

git rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "Not inside a Git repository."

# Read package metadata directly from pyproject.toml; package name is not hardcoded.
readarray -t PROJECT_METADATA < <(python3 - <<'PY'
import re
import tomllib
from pathlib import Path

project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
name = str(project["name"])
version = str(project["version"])
canonical_name = re.sub(r"[-_.]+", "-", name).lower()
print(name)
print(canonical_name)
print(version)
PY
)
[[ ${#PROJECT_METADATA[@]} -eq 3 ]] || die "Could not read package name/version from pyproject.toml."
DIST_NAME="${PROJECT_METADATA[0]}"
CANONICAL_NAME="${PROJECT_METADATA[1]}"
VERSION="${PROJECT_METADATA[2]}"
TAG="v$VERSION"

log "Release metadata"
info "Distribution: $DIST_NAME"
info "Version:      $VERSION"
info "Tag:          $TAG"
info "Import name:  pool_manager (unchanged)"

log "Validate tag against pyproject.toml and CHANGELOG.md"
python3 scripts/release_tools.py check-tag "$TAG"

# Catch a stale environment URL after a distribution rename, before pushing a tag.
log "Check release workflow project URLs"
grep -Fq "https://test.pypi.org/project/$CANONICAL_NAME/" .github/workflows/release.yml \
    || die "Release workflow TestPyPI environment URL does not match '$CANONICAL_NAME'. Update .github/workflows/release.yml."
grep -Fq "https://pypi.org/project/$CANONICAL_NAME/" .github/workflows/release.yml \
    || die "Release workflow PyPI environment URL does not match '$CANONICAL_NAME'. Update .github/workflows/release.yml."
info "Both TestPyPI and PyPI project URLs match the distribution name."

log "Check Git working tree"
CURRENT_BRANCH="$(git branch --show-current)"
[[ "$CURRENT_BRANCH" == "$BRANCH" ]] \
    || die "Releases must be cut from '$BRANCH'; current branch is '$CURRENT_BRANCH'."

if [[ -n "$(git status --porcelain --untracked-files=all)" ]]; then
    git status --short
    die "Working tree is not clean. Commit or discard all tracked and untracked changes first."
fi
info "Working tree is clean."

log "Fetch latest origin/main"
git remote get-url "$REMOTE" >/dev/null 2>&1 || die "Git remote '$REMOTE' does not exist."
git fetch --quiet "$REMOTE" "+refs/heads/$BRANCH:refs/remotes/$REMOTE/$BRANCH" --tags
LOCAL_SHA="$(git rev-parse HEAD)"
REMOTE_SHA="$(git rev-parse "refs/remotes/$REMOTE/$BRANCH")"
[[ "$LOCAL_SHA" == "$REMOTE_SHA" ]] || die \
    "HEAD ($LOCAL_SHA) is not identical to $REMOTE/$BRANCH ($REMOTE_SHA). Push/pull main and rerun."
info "Local HEAD matches $REMOTE/$BRANCH: ${LOCAL_SHA:0:12}"

log "Check that version tag does not already exist"
if git show-ref --verify --quiet "refs/tags/$TAG"; then
    die "Local tag '$TAG' already exists. Do not reuse or move a release tag."
fi
if REMOTE_TAG_RESULT="$(git ls-remote --exit-code --tags "$REMOTE" "refs/tags/$TAG" 2>&1)"; then
    [[ -z "$REMOTE_TAG_RESULT" ]] || die "Remote tag '$TAG' already exists. Published release tags must never be reused."
else
    REMOTE_TAG_STATUS=$?
    [[ "$REMOTE_TAG_STATUS" -eq 2 ]] || die "Could not check remote tag '$TAG': $REMOTE_TAG_RESULT"
fi
info "Tag '$TAG' is unused locally and on $REMOTE."

log "Verify GitHub authentication"
gh auth status >/dev/null 2>&1 || die "GitHub CLI is not authenticated. Run: gh auth login"

log "Verify CI passed for this exact main commit"
CI_RUNS="$(gh run list \
    --commit "$LOCAL_SHA" \
    --branch "$BRANCH" \
    --event push \
    --workflow ci.yml \
    --limit 50 \
    --json status,conclusion,event,headBranch,headSha,url 2>/dev/null)" \
    || die "Could not query GitHub Actions. Check gh authentication and repository access."

CI_RUN_URL="$(printf '%s' "$CI_RUNS" | python3 -c '
import json, sys
sha = sys.argv[1]
runs = json.load(sys.stdin)
valid = [r for r in runs if
    r.get("status") == "completed" and
    r.get("conclusion") == "success" and
    r.get("event") == "push" and
    r.get("headBranch") == "main" and
    r.get("headSha") == sha]
print(valid[0].get("url", "") if valid else "")
' "$LOCAL_SHA")"
[[ -n "$CI_RUN_URL" ]] || die \
    "No successful CI push run was found for commit $LOCAL_SHA on main. Wait for CI to pass, then rerun."
info "Successful CI run: $CI_RUN_URL"

log "Pre-release summary"
info "Repository:       $(git remote get-url "$REMOTE")"
info "Branch:           $BRANCH"
info "Commit:           $LOCAL_SHA"
info "Distribution:     $DIST_NAME"
info "Release version:  $VERSION"
info "Tag to push:      $TAG"
info "CI:               successful"
info "Production upload: GitHub Actions Trusted Publishing (OIDC)"

if [[ "$DRY_RUN" == true ]]; then
    log "Dry run complete"
    info "All checks passed. No tag was created and nothing was pushed."
    exit 0
fi

if [[ "$ASSUME_YES" != true ]]; then
    [[ -t 0 ]] || die "Non-interactive run: pass --yes to confirm the production release."
    printf '\nHave you run ./test.sh successfully, including the TestPyPI upload and remote-wheel tests? [y/N] '
    read -r flow_answer
    [[ "$flow_answer" =~ ^[Yy]([Ee][Ss])?$ ]] \
        || die "Confirmation not given. No release tag was created."

    printf 'Push tag %s and trigger the production PyPI release? This is an immutable release. [y/N] ' "$TAG"
    read -r release_answer
    [[ "$release_answer" =~ ^[Yy]([Ee][Ss])?$ ]] \
        || die "Release cancelled. No release tag was created."
fi

log "Create annotated release tag"
git tag -a "$TAG" -m "Release $TAG"

log "Push release tag to $REMOTE"
if ! git push "$REMOTE" "refs/tags/$TAG"; then
    warn "Tag '$TAG' exists locally, but the push failed. Do not recreate or move it."
    warn "After resolving the push issue, inspect with: git show '$TAG'"
    warn "Then push the existing tag with: git push '$REMOTE' 'refs/tags/$TAG'"
    exit 1
fi

REMOTE_URL="$(git remote get-url "$REMOTE")"
REPO_SLUG="${REMOTE_URL#*github.com:}"
REPO_SLUG="${REPO_SLUG#*github.com/}"
REPO_SLUG="${REPO_SLUG%.git}"

log "Release tag pushed"
info "Tag:       $TAG"
info "Commit:    $LOCAL_SHA"
info "Actions:   https://github.com/$REPO_SLUG/actions/workflows/release.yml"
info "PyPI:      https://pypi.org/project/$CANONICAL_NAME/$VERSION/"
info "GitHub Actions will now build/test the tag, publish to PyPI, and create the GitHub Release."
info "Monitor the Release workflow; approve the 'pypi' environment if required."
