# Q1: How temporal / 4D methods handle sequences longer than one forward pass

Sources: arXiv HTML full text, fetched 2027 (local copies in `/tmp/wf100/src/<id>.txt`). Section and table numbers refer to each paper. Anything marked **unverified** could not be confirmed in the primary text.

## 1. Per-method handling of long sequences

| Method (arXiv) | Temporal context per pass | Long-sequence strategy | Overlap / stitching | Boundary artifacts reported? | fps / data |
|---|---|---|---|---|---|
| **PointSplatV2** (2612.11717) | Chunk of T=4 frames × V views → one 4DGS (§3) | Sequential chunks at test time: **W=4, O=1, S=3** (App. A.2) | **Hard handoff**: "the shared boundary frame is rendered by the earlier chunk; … neither image-space blending nor primitive merging" (A.2). Trained with BAST, an L2 loss between the two chunks' renders of the overlapping frames (§3.5, Eq. 15) | **Yes, quantified** (A.4, A.8, A.9; see §2) | DNA-Rendering, Neural3DV; fps **unverified** |
| **L4GM** (2406.10324) | T=8 in training, T=16 at inference (§4/§5) | **Autoregressive chunks of T frames**. The last Gaussians are rendered from 4 orthogonal views to seed the next chunk (§3.3, Fig. 3) | "one-frame overlap between two consecutive reconstructions" (Fig. 3). A separate **4D interpolation model** raises the 8 fps output to 24 fps | Shorter T starts better but "drops faster" because it needs more self-reconstructions. T=16 chosen as the balance (App. "Autoregressive Reconstruction for Longer Videos", per-frame PSNR plot). Works for ">10" AR steps "without a significant drop" (§3.3) | Trained at **8 fps** (24 fps source downsampled) |
| **4DGT** (2506.08015) | Trained on 128-frame segments subsampled every 8 frames (N=16), then N=64 (§3.3) | "**64-frame rolling windows**" for long videos (abstract, §1). Inside a pass, a temporal level-of-detail attention splits frames into M=4 "trunks", with L=3 levels (§3.2) | Stride and stitching **unverified** (not stated in the text) | Not reported | monocular posed video; datasets/fps **unverified** |
| **DGS-LRM** (2506.09997) | N=24 frames, temporal rate l=4 → 6 keyframes (§4) | Long-range tracking by **flow chaining** with sliding windows: "set the end frame of the first video as the first frame of the second", then nearest-neighbour chaining (§4.4) | 1-frame overlap; association by NN | Says longer windows are "computationally expensive in practice" (§3) | — |
| **BTimer** (2412.03526) | 4 context frames, raised to 12 in Stage 3 "long-context window fine-tuning" (§3.3) | **No windowing**. For each bullet time t, include frame t plus |I_c|−1 context frames "uniformly distribute[d] … across the whole duration of the video" (§3.2). This is a **sparse global context** | No stitching: each timestamp gets its own independent 3DGS. The NTE interpolator uses the nearest frames and a KV-cache (§3.2) | — | — |
| **MoVieS** (2507.10065) | 13 frames, sampled from a 65-frame clip on DyCheck (§4) | None. "scaling MoVieS to handle long videos … remains a challenge" (Limitations) | — | — | — |
| **4D-LRM** (2506.18890) | 24 frames (§4) | None. Future work: "variants that can handle longer contexts with hybrid models" (§6/App.) | — | — | — |
| **NoPo4D** (2605.22190) | Pairwise frame (t,t+1) attention. Trained on 16-frame batches, stride 4–8 (§4) | Eval is **chunk-based**: 5-timestamp chunks (4 context + middle target), capped at 60–100 chunks/scene (§4) | No cross-chunk stitching | — | Ego-Exo4D etc. |
| **StreamSplat (2025)** (2506.08862) | Frame pairs | **Online streaming** of "arbitrarily long" streams with a bidirectional deformation field and adaptive Gaussian fusion via time-dependent opacity (§3) | Fusion instead of windows | Error accumulation discussed (§4 ablation) | — |
| **StreamSplat (2026)** (2608.01659) | Chunks of views (static scenes) | Voxel-Aligned Causal Cache, with memory bounded by scene geometry rather than stream length. Scales to 1024 views (abstract) | Cache fusion | — | static scenes only |
| **FA-LAM** (2607.20922) | Per-frame plus an accumulated **latent UV state** (§3.4) | Autoregressive, "constant memory consumption regardless of sequence length", visibility-gated fusion of the UV state (§3.4) | Recurrent state, no windows | — | NeRSemble-v2, Ava-256 |
| **GIGA** (2504.07144) | None | "GIGA processes each frame independently" (§3). Temporal consistency is left to future work (§6) | — | — | DNA-Rendering, MVHumanNet |
| **Avat3r** (2502.20220) | 4 input images, possibly from different timesteps (§3) | N/A (avatar reconstruction, then animation) | — | — | Ava-256 at **7.5 fps**, 80 cams (§4) |
| **TEMPEH** (2306.07437) | None. "frame-by-frame inferred meshes are temporally coherent" (abstract) | Per-frame | — | — | Own 60 fps capture. Trains on 40 random frames/expression sequence (§4) |
| **ToFu** (2110.02948) | None. Per-frame; "explore video sequences … temporal coherency" is future work (§6) | Per-frame | — | — | Own capture |
| **FlowFace** (2404.09819) | Per-image 2D alignment, then a joint fit over the **entire sequence** (shared identity/camera, per-frame expression) (§3) | Whole sequence at once (optimization). Regression baselines get a temporal Gaussian filter (§4) | — | Measures temporal stability with SSME over windows h=1..30 (1 s) (§3.3, Fig. 4) | **Multiface, 30 fps**, 86 sequences of ~2–4 s (App. C) |
| **Multiface baseline** (2207.11243) | None. Conditional VAE (Deep Appearance Model) per frame (§4) | Per-frame | — | — | 30 fps release (capture at 90 fps) (§3) |

## 2. Block vs. overlapping windows: is it compared?

I found only one primary source with numbers: **PointSplatV2, App. A.4 (Fig. 7), A.8 (Tab. 6–7), A.9 (Tab. 9–10)**. The setup is one BAST-trained model with W=4 on DNA-Rendering, and only the inference overlap/stride is changed:

| Inference config | Boundary − interior PSNR | Mean PSNR |
|---|---|---|
| O=0 (block, S=4) | **−1.586 dB** | lower (exact value only in the plot) |
| O=1, S=3, hard handoff | −0.241 dB | **26.126 dB** (best) |
| O=2, S=2 | −0.040 dB | no gain over O=1 |

Other results from the same paper:
- **The training-time boundary loss matters more than the overlap.** Without BAST, PSNR is 24.68 vs. 26.09 with it (Tab. 6). At actual chunk transitions, E_δ is 0.0745 vs. 0.0695 (Tab. 7). L4GM's autoregressive chunks score E_δ 0.1061 at transitions (Tab. 7).
- **Disagreement does not accumulate over length** because chunks are independent. PSNR stays at about 26 dB from 25 to 150 frames, and overlap MSE goes from 0.00137 to 0.00252 (Tab. 9). Time per frame is constant at about 250 ms, and peak memory is about 12 GiB at every length (Tab. 10).
- **They do not blend.** The overlap frame is taken from the earlier chunk. Image-space or primitive-level blending is not evaluated.

L4GM compares test-time chunk length T for its autoregressive scheme (App., per-frame PSNR vs. T). That is a different axis: chunk length, not block vs. overlap.

No paper evaluated on Multiface, NeRSemble, Ava-256, RenderMe-360 or Goliath reports a block vs. sliding comparison. I found none (**unverified** beyond the papers fetched here).

## 3. Whole-sequence processing in the current SOTA

No feed-forward 4D model attends densely over all frames of a long sequence. The patterns used instead:
- **Sparse global context**: BTimer samples 12 context frames uniformly over the whole video plus the target frame (§3.2). 4DGT and DGS-LRM subsample in time (every 8th frame; rate l=4 → keyframes).
- **Hierarchical or chunked attention inside a pass**: 4DGT's temporal level-of-detail, with M=4 trunks and coarser spatial resolution at wider temporal range, for about 2× compute savings (§3.2).
- **Recurrent or constant-memory state**: FA-LAM's latent UV state (§3.4), StreamSplat's Gaussian fusion or voxel cache. These handle unbounded length but risk error accumulation, which is what L4GM reports for many AR steps.
- **Optimization over the full sequence**: FlowFace's tracker fits all frames jointly. It is not feed-forward.
- Memory tricks within a pass: gradient checkpointing, bf16, DeepSpeed (MoVieS §4). 4D-LRM uses deferred backprop (App.).

## 4. Which methods actually use Multiface?

Among the papers fetched, only **FlowFace** (30 fps, 86 sequences of ~2–4 s, one camera per sequence, App. C) and the **Multiface paper itself** (30 fps release, v1 about 40 views and v2 about 150 views per frame, §3) use Multiface. The text-search count for "Multiface" is 0 in every other paper here, including all the feed-forward 4D models and TEMPEH, ToFu, GIGA, Avat3r and FA-LAM. A metadata search on arXiv also turned up NPVA (2307.05000), a per-subject avatar that I did not inspect (**unverified** whether it uses temporal context). No feed-forward 4D or video-transformer method that evaluates on Multiface was found, so MATCH would have no direct windowing precedent on that dataset.

## Implications for MATCH

1. No direct Multiface precedent exists. The closest evidence is PointSplatV2: block windows cost about 1.6 dB at boundaries, while a 1-frame overlap with hard handoff brings that to about 0.24 dB (App. A.4).
2. With 40-frame windows and about 120-frame takes, use overlapping windows (e.g. S < 40). Report boundary − interior PSNR and overlap-frame MSE, as PointSplatV2 does, so that block vs. sliding is measured rather than assumed.
3. The training-time boundary loss beat inference-only overlap (+1.4 dB from BAST, Tab. 6). Consider training on two consecutive overlapping clips with a consistency loss on the shared frames.
4. A per-frame sliding window (one centered window per target frame) is the BTimer and NoPo4D style. It removes seams at a cost of 40× compute and was not compared against block windows in any paper found.
5. As an alternative to windowing, sparse whole-take context (e.g. uniformly subsampled frames plus local frames, as in BTimer) fits ~120-frame takes and avoids stitching altogether.
