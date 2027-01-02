#!/usr/bin/env bash
# Build WARP's pinned ESMFold2 (cf-ef2) checkpoint in an isolated directory without
# disturbing warp-hopper's OpenBind-0 (cf-af3) working tree or cpp submodule.
#
# Usage:
#   bash scripts/build-ef2-warp.sh [BUILD_DIR] [JOBS]
# Example:
#   bash scripts/build-ef2-warp.sh /tmp/warp-ef2-build 16
set -euo pipefail

EF2_BRANCH="warp-hopper-ef2"
EF2_SHA="564923129a7dfba7a25184117ffa111304f2a5d3"
EF2_BASE_SHA="ca4879a2e" # origin/faster Batch 87
EF2_CPP_SHA="074f4c810c4958f233a346f86eabb1c9a6900b47"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${1:-/tmp/warp-ef2-build}"
JOBS="${2:-16}"

echo "[build-ef2-warp] repo=${REPO_ROOT}"
echo "[build-ef2-warp] ef2=${EF2_SHA} (branch ${EF2_BRANCH}, base B87 ${EF2_BASE_SHA})"
echo "[build-ef2-warp] cpp=${EF2_CPP_SHA}"
echo "[build-ef2-warp] dir=${BUILD_DIR} jobs=${JOBS}"

git -C "${REPO_ROOT}" fetch origin "${EF2_BRANCH}"
if [ -d "${BUILD_DIR}/.git" ] || [ -f "${BUILD_DIR}/.git" ]; then
  git -C "${BUILD_DIR}" checkout --detach "${EF2_SHA}"
else
  mkdir -p "$(dirname "${BUILD_DIR}")"
  git -C "${REPO_ROOT}" worktree add --detach "${BUILD_DIR}" "${EF2_SHA}"
fi

git -C "${BUILD_DIR}" submodule update --init cpp
ACTUAL_CPP="$(git -C "${BUILD_DIR}/cpp" rev-parse HEAD)"
if [ "${ACTUAL_CPP}" != "${EF2_CPP_SHA}" ]; then
  echo "[build-ef2-warp] ERROR: cpp at ${ACTUAL_CPP}, expected ${EF2_CPP_SHA}" >&2
  exit 1
fi

cd "${BUILD_DIR}"
bash build.sh ef2 --incremental --jobs="${JOBS}"
echo "[build-ef2-warp] ready: ${BUILD_DIR}/cf-ef2"
