#!/bin/bash
# Extract only the folders the preprocessing reads (Synscapes/img/rgb, img/class, img/depth) from the downloaded
# chunks into AII_RAW, with the extraction time as file time (tar --touch), then check the file names and counts.
# macOS metadata entries ("._<name>", AppleDouble) present in the archive are not extracted.
# Run on the login node inside tmux, after download_synscapes.sh:
#     bash /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/extract_synscapes.sh
# Refuses to run if AII_RAW is not empty.
set -euo pipefail
source /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/env.sh

LAST_CHUNK=40
EXPECTED_COUNT=25000
MEMBERS=(Synscapes/img/rgb Synscapes/img/class Synscapes/img/depth)
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=${AII_LOGS}/ai_in_industry_extract_synscapes_${STAMP}.log
SIZES=${AII_CHUNKS}/chunk_sizes.txt

aii_require_allowed_path "$AII_RAW" "$AII_LOGS" || exit 1
aii_require_empty_or_missing "$AII_RAW" || exit 1
if [ ! -x "$AII_VENV/bin/python" ]; then
    echo "Refused, no virtualenv at $AII_VENV (run setup_venv.sh first)" >&2
    exit 1
fi
if [ ! -f "$SIZES" ]; then
    echo "Refused, $SIZES missing (download_synscapes.sh has not completed)" >&2
    exit 1
fi
chunks=()
for i in $(seq -w 0 "$LAST_CHUNK"); do
    name=synscapes.tar.gz.${i}
    expected=$(awk -v n="$name" '$1 == n {print $2}' "$SIZES")
    actual=$(stat -c %s "${AII_CHUNKS}/${name}" 2>/dev/null || echo missing)
    if [ -z "$expected" ] || [ "$actual" != "$expected" ]; then
        echo "Refused, $name: size $actual, expected ${expected:-unknown}" >&2
        exit 1
    fi
    chunks+=("${AII_CHUNKS}/${name}")
done

mkdir -p "$AII_RAW" "$AII_LOGS"
exec > >(tee -a "$LOG") 2>&1
echo "date: $(date -Is)  host: $(hostname)  chunks: $AII_CHUNKS  target: $AII_RAW"
echo "members: ${MEMBERS[*]}"

cat "${chunks[@]}" | tar -xzf - --touch --no-same-owner --exclude='._*' -C "$AII_RAW" "${MEMBERS[@]}"
echo "$(date -Is) extraction finished"

cd "$AII_PART1"
"$AII_VENV/bin/python" -m source.scripts.check_dataset_files raw --root "${AII_RAW}/Synscapes" \
    --expected-count "$EXPECTED_COUNT"
du -sh "${AII_RAW}/Synscapes/img"/*
echo "log: $LOG"
echo "done: $(date -Is)"
