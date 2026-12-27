#!/bin/bash

#  --reset_learning_rate
# --reset_learning_rate --learning_rate 0.001  

MAX_ITERATIONS=100000000
#   --net_spec  "[1,48,0,1 Ct3,3,16 Mp3,3 Lfys96 Lfx192 Lrx192 Lfx384 O1c1008]"
#  --append_index 5 --net_spec '[Lfx512 O1c1008]'

/homessddata/Projects/tesstrain/tesseract/build/bin/lstmtraining   --debug_interval 0  --perfect_sample_delay 8  --max_image_MB 32768  --traineddata data/migne512/migne512.traineddata   --model_output data/migne512/checkpoints/migne512   --train_listfile data/migne512/list.train   --eval_listfile data/migne512/list.eval   --max_iterations $MAX_ITERATIONS   --target_error_rate 0.01 2>&1 | tee -a data/migne512/training.log

