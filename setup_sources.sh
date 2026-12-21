#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p external
checkout() {
  local name="$1" url="$2" revision="$3"
  if [[ ! -e "external/$name" ]]; then
    git clone --quiet "$url" "external/$name"
  fi
  local actual
  actual="$(git -C "external/$name" rev-parse HEAD)"
  if [[ "$actual" != "$revision" ]]; then
    if [[ -n "$(git -C "external/$name" status --porcelain)" ]]; then
      echo "external/$name has local edits; refusing to change revision" >&2
      exit 1
    fi
    git -C "external/$name" checkout --quiet "$revision"
  fi
  echo "$name $(git -C "external/$name" rev-parse HEAD)"
}
checkout STAS https://github.com/zowiezhang/STAS.git 631272534ac7618d479971054d41e9d9b23ad866
checkout TAR2 https://github.com/AdityaKapoor74/MARL_Agent_Temporal_Credit_Assignment.git 883173c04df31c06530d92aace647a5d5e11f7a9
checkout lb-foraging https://github.com/uoe-agents/lb-foraging.git 1252b558168edf0fe35900a88049d0c234e720d6
