#!/bin/bash
# Download Nasdaq TotalView-ITCH 5.0 sample days and convert 10:00-12:00 for MSFT and INTC
# to LOBSTER format in data/real/. Files are streamed (never stored whole) and the
# converter stops reading once it passes 12:00.
#   bash scripts/fetch_itch.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p data/real build
gcc -O2 -o build/itch2lobster tools/itch2lobster.c
BASE="https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH"
for pair in S112825:2025-11-28 S120825:2025-12-08 S120925:2025-12-09 S121025:2025-12-10 \
            S121125:2025-12-11 S121225:2025-12-12 S121625:2025-12-16 S121725:2025-12-17 \
            S121825:2025-12-18 S061226:2026-06-12; do
  f=${pair%%:*}; d=${pair##*:}
  echo "$d"
  curl -s "$BASE/$f-v50.txt.gz" | gunzip -c 2>/dev/null | build/itch2lobster data/real "$d" 36000 43200 5 MSFT INTC
done
