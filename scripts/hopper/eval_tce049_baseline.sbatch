#!/bin/bash
# The per-frame side of spec #77's TCE049 no-regression check (#83): pretrained per-frame MATCH (uv_res_1024, 860k) on
# TCE049's six eval sequences, one array task each (scripts/hopper/eval_tce049.sbatch lists them), in one submission
# from the repo root:
#   hop submit scripts/hopper/eval_tce049_baseline.sbatch --tag eval-tce049-baseline     (or: sbatch <this file>)
# Outputs: experiments/match/eval_sequence/ticket83_baseline_uv_res_1024_run2/<segment> on $SCRATCH/match. They should
# reproduce the local RTX 4090 runs, e.g. 22.18 / 0.751 / 0.270 (PSNR / SSIM / LPIPS on the held-out cameras) on
# SEN_a_good_morrow_to_you_my_boy.
# Per-frame MATCH peaks at 12.7 GiB allocated (#79), so a full A100 40GB. Not a MIG slice: MIG has no graphics
# contexts, which the EGL rendering of the coarse-mesh and orbit panels needs.
# On contrib-H100 (preemptible; a requeued eval just reruns): on 2026-12-11 `sbatch --test-only` put an A100.40gb job on
# 2026-12-29 and an H100 one on 2026-12-16. Back on gpuq: --partition=gpuq --gres=gpu:A100.40gb:1.
#SBATCH --job-name=match-eval-tce049-baseline
#SBATCH --partition=contrib-H100
#SBATCH --qos=gpu
#SBATCH --gres=gpu:H100.80gb:1
#SBATCH --cpus-per-task=16        # RAFT for the temporal metrics runs on the CPU
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --array=0-5

# run2: job 4354540 ran 4acf877, without the OpenCV FFmpeg fallback, and was cancelled while still queued
exec bash scripts/hopper/eval_tce049.sbatch experiments/match/eval_sequence/ticket83_baseline_uv_res_1024_run2
