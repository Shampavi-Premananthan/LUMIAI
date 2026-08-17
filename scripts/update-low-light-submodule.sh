#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUBMODULE_PATH="low-light-image-enhancer-original"

git -C "$ROOT_DIR" submodule update --init --remote --merge "$SUBMODULE_PATH"
git -C "$ROOT_DIR" add "$SUBMODULE_PATH"

if git -C "$ROOT_DIR" diff --cached --quiet -- "$SUBMODULE_PATH"; then
  echo "low-light-image-enhancer-original is already up to date."
  exit 0
fi

SUBMODULE_COMMIT="$(git -C "$ROOT_DIR/$SUBMODULE_PATH" rev-parse --short HEAD)"
git -C "$ROOT_DIR" commit -m "Update low-light-image-enhancer-original to $SUBMODULE_COMMIT" -- "$SUBMODULE_PATH"
