#!/usr/bin/env bash
# Copies the model contract from model/ into the iOS and Android packages.
# Usage: scripts/sync_model.sh [--check]
#   --check  copy nothing; exit 1 and list destination files that are missing,
#            differ from model/, or no longer exist there.
set -euo pipefail

ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CHECK=0
[[ "${1:-}" == "--check" ]] && CHECK=1

MODEL_FILES=(cloud_classifier.tflite labels.json recognizer_config.json)
MODEL_DESTS=(
  "ios/Sources/CloudRecognizer/ModelFiles"
  "android/cloudrecognizer/src/main/assets/cloudrecognizer"
)
FIXTURE_DESTS=(
  "ios/Tests/CloudRecognizerTests/Fixtures"
  "android/cloudrecognizer/src/test/resources/fixtures"
  "android/cloudrecognizer/src/androidTest/assets/fixtures"
)

stale=0

sync_file() {
  local src=$1 dst=$2
  if [[ $CHECK == 1 ]]; then
    if ! cmp -s "$src" "$dst"; then
      echo "stale: ${dst#"$ROOT"/}"
      stale=1
    fi
  else
    mkdir -p "$(dirname "$dst")"
    cp "$src" "$dst"
  fi
}

for f in "${MODEL_FILES[@]}"; do
  [[ -f "$ROOT/model/$f" ]] || continue
  for d in "${MODEL_DESTS[@]}"; do
    sync_file "$ROOT/model/$f" "$ROOT/$d/$f"
  done
done

# The model card and attributions ship inside both packages (CC BY data requires attribution).
for src in "$ROOT/model/MODEL_CARD.md" "$ROOT/NOTICE"; do
  [[ -f "$src" ]] || continue
  for d in "${MODEL_DESTS[@]}"; do
    sync_file "$src" "$ROOT/$d/$(basename "$src")"
  done
done

if [[ -d "$ROOT/model/fixtures" ]]; then
  for d in "${FIXTURE_DESTS[@]}"; do
    if [[ $CHECK == 1 ]]; then
      if [[ -d "$ROOT/$d" ]]; then
        while IFS= read -r dst; do
          if [[ ! -f "$ROOT/model/fixtures/${dst#"$ROOT/$d"/}" ]]; then
            echo "orphaned: ${dst#"$ROOT"/}"
            stale=1
          fi
        done < <(find "$ROOT/$d" -type f | sort)
      fi
    else
      rm -rf "${ROOT:?}/$d"
    fi
  done
  while IFS= read -r src; do
    rel=${src#"$ROOT/model/fixtures"/}
    for d in "${FIXTURE_DESTS[@]}"; do
      sync_file "$src" "$ROOT/$d/$rel"
    done
  done < <(find "$ROOT/model/fixtures" -type f | sort)
fi

exit $stale
