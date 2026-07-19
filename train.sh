#!/bin/bash

#  --reset_learning_rate

MAX_ITERATIONS=100000000

/homessddata/Projects/tesstrain/tesseract/build/bin/lstmtraining   --debug_interval 0  --max_image_MB 32768  --traineddata data/migne/migne.traineddata  --learning_rate 0.0001   --net_spec "[1,48,0,1 Ct3,3,16 Mp3,3 Lfys96 Lfx192 Lrx192 Lfx384 O1c1008]"   --model_output data/migne/checkpoints/migne   --train_listfile data/migne/list.train   --eval_listfile data/migne/list.eval   --max_iterations $MAX_ITERATIONS   --target_error_rate 0.01 2>&1 | tee -a data/migne/training.log

