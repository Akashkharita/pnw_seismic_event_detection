#!/bin/bash
# Retry the LON days that hit the EarthScope rate limit, from the shared token-fetched cache; then swap LON into the
# catalog's detection/envelope folders (old files kept) and redo the October 2024 tiers.
set -e
cd /home/ak287/pnw_seismic_event_detection/src
C=/data/wsd01/ak287/iris_cache
~/miniconda3/envs/surface/bin/python daily_detection_gpu.py --start 2019-06-20 --end 2026-01-01 --out /data/wsd01/ak287/lonfix/det --station_lists /data/wsd01/ak287/lonfix/lists --iris_cache $C --io_threads 6 --save_probs
~/miniconda3/envs/surface/bin/python envelope_pass.py --det /data/wsd01/ak287/lonfix/det --out /data/wsd01/ak287/lonfix/env --station_lists /data/wsd01/ak287/lonfix/lists --iris_cache $C --workers 8
cd /home/ak287/pnw_seismic_event_detection
B=/data/wsd01/ak287/lon_en_backup_catalog; mkdir -p $B/det $B/env
for y in 2019 2020 2021 2022 2023 2024 2025 2026; do
  for f in /data/wsd01/ak287/lonfix/det/$y/UW.LON_*; do b=$(basename $f); [ -e data/detection_gpu/$y/$b ] && mv data/detection_gpu/$y/$b $B/det/; cp $f data/detection_gpu/$y/; done
  for f in /data/wsd01/ak287/lonfix/env/$y/UW.LON_*; do b=$(basename $f); [ -e data/envelopes/$y/$b ] && mv data/envelopes/$y/$b $B/env/; cp $f data/envelopes/$y/; done
done
echo SWAPPED
T=/data/wsd01/ak287/tiers_2024_10; for n in s17 c8; do rm -rf $T/$n; done
$T/run.sh
~/miniconda3/envs/surface/bin/python src/stations/tier_breakdown.py $T 2024-10 > $T/tiers.txt
~/miniconda3/envs/surface/bin/python dashboard/book/figures/wes_feedback/make_slides.py tiers
echo LONFIX2_DONE
