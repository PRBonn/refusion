#!/bin/bash
# ReFusion headless demo: track + fuse a Bonn RGB-D Dynamic sequence on the GPU,
# write trajectory/mesh, evaluate ATE against the ground truth.
# Usage: run_demo.sh [SEQ_NAME|/path/to/sequence] [MAX_FRAMES]
#   default SEQ_NAME = rgbd_bonn_balloon2 (267 MB zip, downloaded into /data if missing)
set -u
SEQ=${1:-rgbd_bonn_balloon2}
MAXF=${2:--1}
if [[ "$SEQ" == /* ]]; then DIR=$SEQ; else DIR=/data/$SEQ; fi
NAME=$(basename "$DIR")
if [ ! -f "$DIR/rgb.txt" ]; then
  echo "[demo] downloading $NAME ..."
  mkdir -p "$(dirname "$DIR")"
  curl -fsSL -o "/tmp/$NAME.zip" "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/$NAME.zip" \
    && unzip -q "/tmp/$NAME.zip" -d "$(dirname "$DIR")" && rm -f "/tmp/$NAME.zip" \
    || { echo "[demo] RESULT: FAIL (download)"; exit 1; }
fi
[ -f "$DIR/associated.txt" ] || python3 /opt/refusion/docker/associate.py "$DIR/depth.txt" "$DIR/rgb.txt" > "$DIR/associated.txt"
NASSOC=$(wc -l < "$DIR/associated.txt")
EXPECT=$NASSOC; [ "$MAXF" -gt 0 ] 2>/dev/null && [ "$MAXF" -lt "$NASSOC" ] && EXPECT=$MAXF
OUT=/out/$NAME; mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.used,temperature.gpu --format=csv,noheader || { echo "[demo] RESULT: FAIL (no GPU)"; exit 1; }
echo "[demo] sequence $NAME: $NASSOC associated frames, processing $EXPECT"
/opt/refusion/bin/refusion_headless "$DIR" "$MAXF" "$OUT" || { echo "[demo] RESULT: FAIL (refusion exit $?)"; exit 1; }
NPOSE=$(wc -l < "$OUT/result.txt")
NV=$(grep -c '^v ' "$OUT/mesh.obj" || true)
echo "[demo] poses=$NPOSE mesh_vertices=$NV (triangles=$((NV/3)))"
ATE=$(python3 /opt/refusion/docker/eval_ate.py "$DIR/groundtruth.txt" "$OUT/result.txt")
echo "$ATE" | sed 's/^/[demo] /'
RMSE=$(echo "$ATE" | sed -n 's/.*ATE_RMSE=\([0-9.]*\).*/\1/p')
if [ "$NPOSE" -eq "$EXPECT" ] && [ "$NV" -gt 1000 ] && python3 -c "import sys; sys.exit(0 if float('$RMSE') < 0.5 else 1)"; then
  echo "[demo] RESULT: PASS ($NAME: $NPOSE frames, ATE RMSE $RMSE m, $((NV/3)) mesh triangles)"
else
  echo "[demo] RESULT: FAIL ($NAME: poses $NPOSE/$EXPECT, ATE RMSE $RMSE m, $NV vertices)"; exit 1
fi
