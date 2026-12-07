#!/usr/bin/env bash
# Phase 1.2 on Alpine: fetch the upstream datasets archive (C23) and check it against the Spark
# checksums in results/phase1/datasets_listing.txt. Run from the repo on an acompile node:
#   scripts/pin_alpine/fetch_data.sh
# Output: results/pin_alpine/data_check.txt. Exit 1 on any checksum mismatch.
set -eo pipefail  # no -u: see env.sh
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/pin_alpine/env.sh activate
OUT=results/pin_alpine/data_check.txt
mkdir -p data/raw results/pin_alpine
ARCHIVE=data/raw/datasets.tar.gz
{
echo "# $(date -Is) host $(hostname); gdown $(python -I -c 'import gdown; print(gdown.__version__)')"
[ -f "$ARCHIVE" ] || gdown 1uAf4VEbok7CI5W34F7SzsJGU2t3YzN5W -O "$ARCHIVE"   # -O output path
echo "# archive"
sha256sum "$ARCHIVE"; stat -c "size_bytes %s" "$ARCHIVE"
# refuse absolute or parent-relative members before extracting (-t list, -z gunzip, -f file)
if tar -tzf "$ARCHIVE" | grep -E '^/|(^|/)\.\.(/|$)'; then echo "unsafe member paths"; exit 1; fi
tar -xzf "$ARCHIVE" -C data/raw/                                              # -x extract, -C destination
echo "# per-file sha256 (data/raw)"
find data/raw -type f ! -name datasets.tar.gz | sort | xargs sha256sum
} > "$OUT" 2>&1
# compare every sha256 line of the Spark listing (archive and files) with the Alpine ones
grep -E '^[0-9a-f]{64}  ' results/phase1/datasets_listing.txt | sort -k2 > "$TMPDIR/spark.sha"
grep -E '^[0-9a-f]{64}  ' "$OUT" | sort -k2 > "$TMPDIR/alpine.sha"
if diff "$TMPDIR/spark.sha" "$TMPDIR/alpine.sha" >> "$OUT"; then
    echo "# RESULT: all $(wc -l < "$TMPDIR/spark.sha") sha256 lines identical to results/phase1/datasets_listing.txt" | tee -a "$OUT"
else
    echo "# RESULT: MISMATCH against results/phase1/datasets_listing.txt (diff above)" | tee -a "$OUT"; exit 1
fi
