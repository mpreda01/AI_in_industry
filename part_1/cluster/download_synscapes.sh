#!/bin/bash
# Download the 41 Synscapes chunks (synscapes.tar.gz.00-.40, official source) into AII_CHUNKS.
# Run on the login node inside tmux (it takes hours):
#     bash /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/download_synscapes.sh
# Re-running it skips complete chunks and resumes a partial one. The site publishes no checksums: each chunk is
# checked against the size announced by the server, and the sizes are written to chunk_sizes.txt for the extraction.
set -euo pipefail
source /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/env.sh

BASE_URL=https://synscapes.on.liu.se/synscapes
LAST_CHUNK=40
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=${AII_LOGS}/ai_in_industry_download_synscapes_${STAMP}.log
SIZES=${AII_CHUNKS}/chunk_sizes.txt

aii_require_allowed_path "$AII_CHUNKS" "$AII_LOGS" || exit 1
mkdir -p "$AII_CHUNKS" "$AII_LOGS"
exec > >(tee -a "$LOG") 2>&1
echo "date: $(date -Is)  host: $(hostname)  source: $BASE_URL  target: $AII_CHUNKS"

: > "${SIZES}.tmp"
for i in $(seq -w 0 "$LAST_CHUNK"); do
    name=synscapes.tar.gz.${i}
    url=${BASE_URL}/${name}
    file=${AII_CHUNKS}/${name}
    expected=$(curl -sfIL --max-time 60 "$url" | awk 'tolower($1) == "content-length:" {v = $2} END {print v}' | tr -d '\r')
    if ! [[ "$expected" =~ ^[0-9]+$ ]]; then
        echo "ERROR: no size from the server for $url" >&2
        exit 1
    fi
    size=$( [ -f "$file" ] && stat -c %s "$file" || echo 0 )
    if [ "$size" -gt "$expected" ]; then
        echo "ERROR: $file is larger than on the server ($size > $expected bytes); delete that file and re-run" >&2
        exit 1
    fi
    if [ "$size" -lt "$expected" ]; then
        echo "$(date -Is) downloading $name (have $size of $expected bytes)"
        curl -fL --retry 10 --retry-delay 30 --retry-all-errors -C - -o "$file" "$url"
        size=$(stat -c %s "$file")
    else
        echo "$(date -Is) complete $name ($size bytes)"
    fi
    if [ "$size" -ne "$expected" ]; then
        echo "ERROR: $name has $size bytes, the server announces $expected" >&2
        exit 1
    fi
    echo "$name $expected" >> "${SIZES}.tmp"
done
mv "${SIZES}.tmp" "$SIZES"
echo "all $((LAST_CHUNK + 1)) chunks complete; total $(awk '{s += $2} END {print s}' "$SIZES") bytes; sizes in $SIZES"
echo "log: $LOG"
echo "done: $(date -Is)"
