#!/usr/bin/env bash
# X5 RetailHero uplift dataset, mirrored by the scikit-uplift project.
set -euo pipefail
cd "$(dirname "$0")"
BASE=https://github.com/maks-sh/scikit-uplift-data/releases/download/x5-v1
for f in uplift_train.csv.gz clients.csv.gz purchases.csv.gz; do
  [ -f "$f" ] || curl -fL -o "$f" "$BASE/$f"
done
