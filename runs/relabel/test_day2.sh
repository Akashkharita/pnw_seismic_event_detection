#!/bin/bash
# 1-day test of src/retrain/relabel_stream.py: stream the day, then rerun 60 of its events through the old
# per-event path (event_net fetch -> pick_summit pick -> event_net qxn) for an equivalence check.
cd /home/ak287/pnw_seismic_event_detection
O=/data/wsd01/ak287/relabel; DAY=${1:-2024-06-15}; C=$O/check_$DAY
SB="env PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src /home/ak287/miniconda3/envs/seisbench-310/bin/python"
PY=/home/ak287/miniconda3/envs/surface/bin/python
NEXT=$(date -d "$DAY + 1 day" +%F)
/usr/bin/time -v $SB src/retrain/relabel_stream.py stream --out $O --start $DAY --end $NEXT --procs 32 2> $O/stream_time_$DAY.log || exit 1
mkdir -p $C/wave
$PY - <<PYEOF
import pandas as pd
e = pd.read_csv("$O/days/$DAY/events.csv").sample(60, random_state=0)
e.assign(cls="unk", source="v2", split="test", group="v2", sta="").to_csv("$C/events.csv", index=False)
PYEOF
$PY src/retrain/event_net.py fetch --out $C --procs 6 || exit 1
[ -f $C/picks.csv ] || { PYTHONPATH=/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/pick_summit.py pick --out $C || exit 1; }
[ -f $C/qxn.csv ] || { $PY src/retrain/event_net.py qxn --out $C --models v13=models/quakexnet_v13/best.pt || exit 1; }
echo TESTDAY_DONE
