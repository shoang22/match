#!/bin/bash
# Does temporal MATCH run on TCE049 at the Hopper clip length (#83)? Temporal MATCH at initialization (the pretrained
# per-frame weights with fresh temporal sublayers, as big as a fine-tuned checkpoint) with windows of 40 frames
# (configs/match/train_temporal_match_multiface_hopper.gin) on SEN_a_good_morrow_to_you_my_boy, whose 40 frames are one
# window, in one submission from the repo root:
#   hop submit scripts/hopper/eval_tce049_temporal_init.sbatch --tag eval-tce049-temporal     (or: sbatch <this file>)
# Array task 0 of scripts/hopper/eval_tce049.sbatch; --array=0-5 would run all six TCE049 sequences.
# Output: experiments/match/eval_sequence/ticket83_temporal_init_clip40_run2/SEN_a_good_morrow_to_you_my_boy on
# $SCRATCH/match; its metrics.json 'inference' section gives the window and 'resources' the wall time and peak memory.
# A window of 40 needs about 63 GiB (#73's validation clip), so one 80 GB card. expandable_segments as in training at
# clip length 40, so that fragmentation of the large window activations doesn't run the card out of memory.
# On contrib-H100 (preemptible; a requeued eval just reruns), as #79's eval cost job: on 2026-12-10 `sbatch --test-only`
# put an A100.80gb job on 2026-12-29 and an H100 one on 2026-12-15.
#SBATCH --job-name=match-eval-tce049-temporal
#SBATCH --partition=contrib-H100
#SBATCH --qos=gpu
#SBATCH --gres=gpu:H100.80gb:1
#SBATCH --cpus-per-task=16        # RAFT for the temporal metrics runs on the CPU
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --array=0

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# run2: job 4354541 ran 4acf877, without the OpenCV FFmpeg fallback, and was cancelled while still queued
exec bash scripts/hopper/eval_tce049.sbatch experiments/match/eval_sequence/ticket83_temporal_init_clip40_run2 \
  --gin_bindings "TEMPORAL = True" --gin_bindings "Options.clip_length = 40"
