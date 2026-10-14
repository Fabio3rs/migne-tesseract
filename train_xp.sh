#!/bin/bash

MAX_ITERATIONS=100000000

BASE="data/migne512.old/checkpoints/migne512"
OUT="data/migne512/checkpoints/migne512"

mkdir -p data/migne512/checkpoints

/homessddata/Projects/tesstrain/tesseract/build/bin/lstmtraining \
  --debug_interval 0 \
  --max_image_MB 32768 \
  --continue_from "data/migne512.old/checkpoints/migne512_0.178_1180455_9557500.checkpoint" \
  --traineddata data/migne512/migne512.traineddata \
  --append_index 5 \
  --net_spec '[Lfx512 O1c1008]' \
  --model_output "$OUT" \
  --train_listfile data/migne512/list.train \
  --eval_listfile data/migne512/list.eval \
  --max_iterations "$MAX_ITERATIONS" \
  --target_error_rate 0.01 \
  2>&1 | tee -a data/migne512/training.log

  