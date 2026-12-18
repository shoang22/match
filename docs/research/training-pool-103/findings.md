# Training a pooled canonical colour when only a clip fits in memory

Research note for issue #103. Context: [ADR 0001](../../adr/0001-pool-canonical-colour-in-one-sweep.md), [GLOSSARY](../../../GLOSSARY.md).

## Question

At inference, feed-forward 4D MATCH pools the **material** of the **canonical texture** over all ~120 frames of a take, C = Σ_t w_t c_t / Σ_t w_t. Training can backprop through only one contiguous 40-frame clip, because the clip needs temporal attention. Which set should the training pool cover?

- **(a)** only the 40-frame clip;
- **(b)** the clip with gradient, plus the rest of the take computed under no-grad;
- **(c)** the clip plus a few strided distant frames;
- **(d)** the clip plus a stale cache or memory bank of (c, w), refreshed every N steps.

What do published methods do, and how does the set they aggregate in training compare with the set at inference?

All quotes come from the arXiv PDFs, extracted as text with `pypdf` on 2026-12-18. Section, equation and table numbers refer to the arXiv version given. Statements marked **[ours]** are our own reasoning, not claims from a source.

## Summary

1. **Pool size by itself is a weak problem for normalised, order-free pooling.** Methods that aggregate a set with a (weighted) mean or variance routinely train on fewer items than they test on. Testing on more items helps them, with no fix needed: MVSNet (train 3 views, test 5), GPAvatar (train 1–2 images, test up to 4, with a weighted mean that has our exact form), NAN (pools all frames, and pooling across several videos beats pooling one), and Deep Sets (train sets of ≤10, test up to 100). Mismatch hurts when the aggregator has **position or index embeddings**: Fast3R's index embeddings, Transformer-XL with absolute encodings. L4GM, a temporal-attention model, shows a slight drop when the test window is twice the training window.
2. **Every pooling precedent that trains on a subset draws that subset at random or for diversity across the whole set** (IBRNet, GPNR, GPAvatar, Avat3r, Fast3R, VGGT, SBP's sampler). None trains on a contiguous run, so **none tests option (a)'s real risk**: a 40-frame clip covers too few expressions and its frames are strongly correlated. **[ours]**
3. **Keeping the whole set in the forward pass and dropping only some backward paths (option b) has direct evidence.** Stochastic Backpropagation keeps every frame's forward pass and backprops through 25% of frames, and loses 0.6–2.1 top-1 against end-to-end training. Frame Dropout, which drops the same frames from both passes (option a), loses 1.9–7.1 (Table 1). Transformer-XL, MeMViT, LFB and TallFormer all extend the context with stop-gradient features.
4. **Stale caches (option d) work when the encoder drifts slowly.** That means a warm-up, a small learning rate, or a momentum encoder. They are known to hurt otherwise: memory bank vs MoCo, MoCo at m = 0, Wu et al.'s oscillation. TallFormer refreshes once per visit, adds an attention module to reconcile fresh and cached features, and stays within 1 mAP.
5. **The precedents favour (b)** for our case. (d) is the cost-saving approximation of (b), if no-grad compute proves too dear. DGS-LRM is the closest precedent for (c) (a contiguous clip plus 4 distant reference frames). (b) contains (c), and (c) carries a context mismatch that (b) avoids (see "Implications").

## 1. Feed-forward 4D, reconstruction and avatar methods

| Method (arXiv) | What is fused across frames/views | Set in training | Set at inference | Notes |
|---|---|---|---|---|
| GPAvatar 2401.10215 | Tri-planes, by a normalised weighted mean (Eq. 2) | 1 or 2 random frames | "any number"; Table 3 uses 1–4 | **Closest analogue to our pool** |
| Avat3r 2502.20220 | Union of per-pixel Gaussians from the input images (no averaging) | 4 diverse views × 4 diverse timesteps | 4 (Fig. 6 also shows 3–6, qualitatively) | Not a pool |
| CAP4D 2412.12093 | Reference images condition a multi-view diffusion model | R = 1, then R ≤ 4 | 1 to 100 references, through random subsets of ≤ 4 at each denoising step | Final avatar is fitted per subject, not feed-forward |
| LAM 2502.17796 | One reference image → canonical Gaussians | 1 | 1 | No multi-frame fusion |
| Portrait4D 2311.18729 | One-shot | 1 | 1 | No multi-frame fusion |
| L4GM 2406.10324 | Temporal self-attention across T frames | T = 8 | T = 16, autoregressive on longer videos | Slight drop at longer T |
| 4DGT 2506.08015 | Transformer over N frames → 4D Gaussians | N = 16 (stage 1), N = 64 (stage 2) | 64-frame rolling windows | Window size matched; no fusion across windows |
| DGS-LRM 2506.09997 | Transformer over a contiguous clip plus distant reference frames | N = 24 clip + K = 4 refs | 24 clip + 4 refs at ±48, ±96 frames | **Precedent for (c)** |
| BTimer 2412.03526 | Aggregates context frames into a bullet-time 3DGS | \|I_c\| = 4, then 12 in stage 3 | 12 | Matched in the final stage |
| CUT3R 2501.12387 | Recurrent state | 4 views, then 4–64 views (encoder frozen) | Longer sequences | Curriculum |
| VGGT 2503.11651 | Alternating global and frame attention | 2–24 random frames | Up to hundreds | |
| Fast3R 2501.13928 | All-to-all attention | N = 20, indices drawn from a pool of N′ = 1000 | Up to 1500 views | Needs index-embedding randomisation |

Key quotes:

- **GPAvatar §3.3, Eq. 2**: P = Σ_i (w_i / Σ_j w_j) E(I_i), "where w_i = L_q(Q) L_k(E(I_i))". In the same section: "During training, we use two random frames as input and one frame as the target, while during inference, our MTA can accept any number of images as input." And from §4.1: "in each iteration, we sampled two inputs with a 70% probability and one input with a 30% probability." **Table 3** (VFHQ): with their weighting, PSNR goes 22.08 (1 input), 22.86 (2), 23.27 (3), 23.49 (4), and LPIPS 0.177 → 0.164. So 3 and 4 inputs, never seen in training, keep improving. The plain-mean baseline improves too (22.75 → 23.16), but its LPIPS gets worse (0.190 → 0.194), which they attribute to "feature blurring caused by average fusion".
- **Avat3r §4 (data)**: "For each training sample, we randomly select 4 reasonably diverse viewpoints and 4 timesteps with diverse expressions as input images." Fig. 6 caption: "Our model accepts different numbers of views." Fig. 15 caption: "using more than 4 input images during training does not lead to significant improvements."
- **CAP4D §3.2**: "Since the MMDM architecture can only take up to four reference images as input in a single forward pass, outputs of the model when using different reference images could have a very different likeness. To bypass this issue, we use a stochastic input–output (I/O) conditioning procedure where we pass a random subset of input reference images and generated images to the model at each diffusion timestep." §4: "We train the model for 80k iterations with R = 1, then train it for an additional 20k iterations with randomly chosen R <= 4."
- **L4GM §6.1**: "In training, we set T = 8 … During inference, we used T = 16." §6.3 / Fig. 6(c): "When the ground-truth multiviews are provided, the quality slightly drops when using longer video length."
- **4DGT §3.3**: "we increase the number of input frames to N = 64". Abstract: "Our model processes 64 consecutive posed frames in a rolling-window fashion."
- **DGS-LRM §3.1**: "limiting the window size N can reduce the camera baselines among input frames … we additionally introduce optional reference frames … we sample R temporally distant from I, and we do not predict per-pixel deformable 3D Gaussians for these frames." §4.1: "our DGS-LRM only uses a 24-frame continuous clip and 4 reference frames … selected [−96, −48, 48, 96] frames apart." Table 3: removing the reference frames drops DyCheck mPSNR from 14.67 to 13.91. *Uncertain*: in training, the reference frames come from a second synchronised camera stream (§3.2, "we sample K frames from the other sequence as R"), not from distant times of the same stream. So training and inference choose references differently.
- **Fast3R §3.3**: with naive index embeddings, "the resulting model did not work well when the number of input images exceeded that used during training". Their fix is to "randomly draw N indexes from a larger pool N′ … This strategy enables Fast3R to handle N = 1000 images during inference, even if only trained with N = 20 images." §4.2: "Fast3R's predictions improve with more views."
- **VGGT §3.4**: "For every batch, we randomly sample 2–24 frames from a random training scene."

None of these methods pools appearance over a long take while backpropagating through only part of it. Each one either fits the whole training set in memory or windows inference to match training. Our setting has no direct precedent in this family.

## 2. Multi-view image-based rendering and MVS with set pooling

- **IBRNet 2102.13090 §3.4**: "During training, we sample N uniformly at random from [8, 12]". To vary view density, they "first identify a pool of n·N nearby views (n is sampled uniformly at random from [1, 3]), and then randomly sample N views from the pool. This sampling strategy simulates various view densities during training and therefore helps the network generalize across view densities." §4.2: "To render each test view we sample 10 source views." **Table 3** (fine-tuned model, test-time view count): PSNR 25.80 / 26.56 / 26.73 with 5 / 8 / 10 views. The test count lies inside the training range, and fewer views degrade quality gracefully.
- **GPNR 2207.10662 §3.2**: "We randomly sub-sample K views from this subset during training, and use the closest K views for inference" (K = 10, N = 20, §4.1). The set size matches; which views are in it does not (random in training, nearest at test). In App. A.2 / Table A.2, a separate model is trained for each K ∈ {3, 5, 7, 10, 12}. PSNR rises up to K = 10 (25.72) and then flattens (12: 25.69).
- **MVSNet 1804.02505**. Eq. 2 (§3.2) is a variance cost over N views: "To adapt arbitrary number of input views, we propose a variance-based cost metric". §4.1: "A reference image and two source images (N = 3) are used in our training." §5.3: "testing with N = 5 performs better than with N = 3, even though the model is trained with the 3 views setting."

## 3. Set aggregation trained on smaller or random sets

- **Neural Aggregation Network 1603.05474 §2.2, Eq. 1**: r = Σ_k a_k f_k. Their design principles include that "the module should be able to process different numbers of images" and be "invariant to the image order". §2.3.2/§3.1: the CNN is trained first and frozen, and "we train the aggregation module on top of the features extracted by CNN". That fixes the per-frame network and trains the weights on full sets of cheap 128-d features: one way to dodge our memory problem, at the price of freezing the per-frame net. Fig. 2: the learned weights favour sharp, frontal faces and down-weight "blur, occlusion, improper exposure and extreme poses". **Table 4** (Celebrity-1000): pooling all of a subject's gallery videos ("SubjectAggr") beats pooling per video ("VideoAggr"), e.g. 90.44 vs 88.04 rank-1 at 100 subjects. The pool at evaluation is larger than any one video.
- **Deep Sets 1703.06114 §4.1.2**: "Training is done on tasks of length 10 at most, while at test time we use examples of length up to 100 … DeepSets generalize much better" than LSTM/GRU. Caveat: this is sum pooling with a sum target, not a normalised mean.

## 4. Stop-gradient context

- **Transformer-XL 1901.02860 §3.2**: h̃^{n−1}_{τ+1} = [SG(h^{n−1}_τ) ∘ h^{n−1}_{τ+1}], "where the function SG(·) stands for stop-gradient". From the same section: "Although the gradient still remains within a segment, this additional input allows the network to exploit information in the history"; "This is analogous to truncated BPTT (Mikolov et al., 2010)"; and "we set M equal to the segment length during training, and increase it by multiple times during evaluation." §4.1 (WikiText-103): "attention length to 384 during training and 1600 during evaluation." §4.2 / Table 6: "Although the backpropagation length during training is only 128 … the attention length can be increased to 640 at test time." The Table 6 caption adds that "Increasing the attention length during evaluation improves performance only when our positional encoding is used." The cached memory comes from the previous training step, so it is one optimiser step stale.
- **MeMViT 2201.08383 §4.1, Eqs. 5–6**: K̄(t) := [sg(K̄(t−M)), …, sg(K̄(t−1)), K̄(t)], where the "'stop gradient' operator (sg) breaks further dependency into the past in backpropagation". §4.3: training and inference read consecutive clips sequentially, so the memory comes from earlier iterations' weights (up to M steps stale), and training and inference use the same sequential memory scheme.
- **Long-Term Feature Banks 1812.05038 §3.4**: "Joint, end-to-end training of the entire model … is not feasible due to the computational and memory complexity of back-propagating through the long-term feature bank. Instead, we treat the 3D CNN and detector that are used to compute L as fixed components that are trained offline … We have experimented with alternating optimization methods for updating these models … but found that they did not improve results." This is a frozen context, i.e. maximally stale.
- **Stochastic Backpropagation (SBP) 2203.16755**. This is the closest precedent for **(b)**.
  - Abstract: "SBP keeps all forward paths but randomly and independently removes the backward paths".
  - §3.2.1, for spatial-then-temporal models (per-frame network, then aggregation; our structure): "During forward, we track all the activations for Set-1 and only track the extracted features for Set-2. Then we concatenate the extracted features and do fully forward and backward on the temporal model."
  - §3.1.2: "In tree-models, the gradients of sampled nodes are exactly the same as training using all the nodes."
  - §3.1.2, against frame selection: "the differences between SBP and frame selection methods are whether to preserve forward-path for the unsampled frames. We argue that keeping all the forward-paths is important."
  - **Table 1** (keep-ratio 0.25):

    | Model | Training | K400 top-1 | Epic-55 top-1 |
    |---|---|---|---|
    | Swin-T | end-to-end | 78.8 | 46.0 |
    | Swin-T | SBP | 78.2 | 45.2 |
    | Swin-T | Frame Dropout | 76.3 | 38.9 |
    | Swin-B | end-to-end | 82.7 | 49.4 |
    | Swin-B | SBP | 81.9 | 47.3 |
    | Swin-B | Frame Dropout | 80.8 | 44.8 |

  - §4.2: "This demonstrates the importance of keeping all the forward paths during training and inference."
  - §3.4: time ratio "(1+2r)/2", assuming forward and backward take equal time.
  - Tables 4 and 5: on THUMOS'14, keep-ratios down to 0.125 match end-to-end within ~0–1.8 mAP.
  - *Uncertain*: the paper does not say explicitly whether Frame Dropout was evaluated on all frames or on the subsample. Its sampler is uniform-random over chunks (§5.1.3), not contiguous.
- **Gradient checkpointing** (Chen et al., "Training Deep Nets with Sublinear Memory Cost", 1604.06174) is the exact alternative to all four options. SBP Table 2 reports that SBP without checkpointing uses about the memory of end-to-end training with checkpointing, while running ~30% faster.

## 5. Memory banks and staleness

- **TallFormer 2204.01680**. This is the closest precedent for **(d)**, combined with (b).
  - §1: "process only a fraction of randomly selected frames at each training iteration … For the remaining (i.e., not selected) video frames, the video features are sampled from long-term memory, which stores the features of all previously processed frames for that particular video … they also do not require backpropagating the gradients".
  - §3.2: "before training, we initialize the LMM with the features extracted by our short-term Transformer encoder." It works because the encoder "evolves more slowly than the other modules in the network (i.e., it uses a smaller learning rate …)". And: "during inference, we extract all features using a short-term Transformer encoder (i.e., without using LMM)."
  - §3.3: "most clip-level features stored in the LMM are extracted using the same short-term Transformer encoder but from the previous iterations. Thus, the short-term features associated with different clips might have different feature distributions, which can potentially degrade TAL performance." The added Temporal Consistency Module gives +1.5 mAP (Table 5b).
  - Table 5a: clip sampling rate r = 0.15 gives 59.0 mAP vs 60.0 at r = 0.6 (r = 1 runs out of memory).
  - Table 2: short-term end-to-end baselines (short or sparse temporal support at equal memory) lose 2.9–4.1 mAP. A frozen backbone with long support loses 6.5.
  - Staleness: each video's memory is refreshed only when that video is revisited, i.e. about once per epoch. **[ours, inferred from §3.1–3.2]**
- **MoCo 1911.05722**.
  - §3.2, on the memory bank: entries reflect "the encoders at multiple different steps all over the past epoch and thus are less consistent."
  - §4.1 / Fig. 3: the memory bank is "2.6% worse than MoCo … the keys in the memory bank are from very different encoders all over the past epoch and they are not consistent."
  - Momentum ablation: m = 0 "fail", 0.9 → 55.2, 0.999 → 59.0, and "at the extreme of no momentum (m is 0), the training loss oscillates and fails to converge."
- **Instance discrimination (Wu et al.) 1805.01978 §3.3**: with a memory bank where each entry is "only visited once" per epoch, "the learning process oscillates a lot". They add a proximal term λ‖v_i^(t) − v_i^(t−1)‖² (Eq. 9) to stabilise it.
- **Cross-Batch Memory 1912.06798 §3.2**: "slow drift". The feature drift D(x,t;Δt) = ‖f(x;θ_t) − f(x;θ_{t−Δt})‖² (Eq. 2) is large early in training, but features "become relatively stable within about 3K iterations … when the learning rate decreases, the drift gets extremely slow". Lemma 1 bounds the gradient error by the embedding error. §3.3: "we warm up the neural networks with 1k iterations" before filling the memory.

## 6. Does a train/inference mismatch in pool size hurt?

| Evidence | Mismatch | Effect |
|---|---|---|
| MVSNet §5.3 | train 3, test 5 (variance pool) | **helps** |
| GPAvatar Table 3 | train ≤ 2, test 3–4 (weighted mean) | **helps** |
| NAN Table 4 | per-video vs multi-video pool | **larger pool helps** |
| Deep Sets Fig. 2 | train ≤ 10, test ≤ 100 (sum) | generalises |
| Transformer-XL Table 6 | memory longer at test | helps with relative PE only |
| Fast3R §5.3 / Fig. 8 | train 20, test ≤ 1500 (attention) | fails without randomised index PE, then helps |
| L4GM Fig. 6(c) | attention T: train 8, test 16 | slight drop |
| SBP Table 1 | train forward on 25% of frames (FD) vs all (SBP) | FD loses 1.9–7.1 points; SBP 0.6–2.1 |

Summary: a permutation-invariant normalised average generalises to larger sets and gets better with them. The harm shows up (i) when the aggregator encodes position or count, and (ii) when the model trained only on the subset's forward pass misses context that the full set provides (SBP's FD row). No source isolates our specific worry, a contiguous, expression-poor subset feeding a learned weight w_t.

## 7. Implications for feed-forward 4D MATCH [ours]

All of this section is our reasoning from the sources above.

- **(a) clip only.** The precedents suggest a larger pool at inference is not harmful in itself. But they all train on random or diverse subsets, and ours would be 40 *contiguous* frames, about 1.3 s of one expression segment. Two consequences:
  - w_t would learn to arbitrate only among near-duplicate frames. It never sees, for example, mouth-open and mouth-closed frames compete for a texel's material in the same pool.
  - The shading/residual decoder would train against a canonical colour that is a noisier, segment-biased average. At inference that average comes from 120 frames.

  This matches SBP's FD condition, the one that lost 1.9–7.1 points.
- **(b) clip with gradient + rest under no-grad.** This matches SBP's spatial-then-temporal recipe, with the pool as the "temporal model".
  - The canonical colour is the inference quantity exactly. It differs only in that two-thirds of its terms carry no gradient.
  - The pool's gradient on clip frames is ∂C/∂c_t = w_t / Σ_all w and ∂C/∂w_t = (c_t − C) / Σ_all w. So w_t learns relative to the whole take's consensus.
  - Because frames are independent up to the pool (SBP's "tree-model" case), the clip frames' gradients through the pool are exact, not approximate. One caveat: temporal attention couples frames within a window, so the no-grad frames should run in their own 40-frame windows, as at inference. 120 = 3 × 40 makes this clean.
  - Side effect: each clip frame's gradient through the pool shrinks by roughly the clip's weight share (~1/3), which may call for a learning-rate adjustment on the colour and confidence heads.
  - Cost: two extra no-grad windows per step. With backward ≈ 2× forward, that is about 1.7× the step time of (a) (200 vs 120 frame-forward units); with SBP's equal-time assumption it is 2× (160 vs 80). This is a rough count that ignores fixed per-step costs.
  - Render losses on non-clip frames could also flow into the canonical, and through it to the clip frames' c, w. This would use cached no-grad geometry for those frames. It is an option to weigh, not something any source tested.
- **(c) clip + strided distant frames.** DGS-LRM shows that distant frames help geometry. But a strided frame processed without its own 40-frame temporal window would produce (c, w) from a different input context than at inference. Processing it inside a window costs as much as (b). The pool would also still be a subset. (b) contains (c).
- **(d) stale cache.** This is the TallFormer/XBM pattern. It saves (b)'s no-grad compute, at the price of a staleness of N steps or one epoch. The precedents work when:
  - the encoder warms up before the cache is filled (XBM, TallFormer);
  - the encoder has a small learning rate or drifts slowly (TallFormer, MoCo m ≥ 0.99);
  - optionally, a module reconciles fresh and stale features (TallFormer's TCM).

  Our per-frame network is trained from vanilla MATCH weights, so slow drift is plausible, but nobody has measured it. The 3.8 GB per-take cache in ADR 0001 is for inference. A training cache of (c, w) per take across the dataset would need its own storage estimate.
- **Note on ADR 0001.** The ADR says training runs "on a sample of frames spread across a take". A contiguous 40-frame clip for temporal attention conflicts with that wording. (b) or (d) would reconcile them, since the pool still covers frames spread across the take.

## 8. Uncertainties and what was not verified

- In SBP, it is not stated whether Frame Dropout was evaluated on all frames or on the subsample.
- In DGS-LRM, reference frames are chosen differently in training (second synchronised camera stream) and at inference (same stream, ±48/±96 frames).
- TallFormer's staleness per video (about once per epoch) is inferred from the method description, not stated as a number.
- Truncated BPTT is cited through Transformer-XL (Mikolov et al., 2010; Williams & Peng, 1990). We did not read those primary sources.
- LAM and Portrait4D are one-shot, so they offer no precedent on pooling.
- We did not search exhaustively for feed-forward head-avatar methods that pool appearance over a whole video. None of the papers checked does.
- No source measures the effect of a contiguous vs random training subset for a pooled representation. A small ablation of (a) vs (b) in our setting would be the direct test.

## Sources

| arXiv id | Paper |
|---|---|
| 2401.10215 | GPAvatar (ICLR 2024) |
| 2502.20220 | Avat3r |
| 2412.12093 | CAP4D |
| 2502.17796 | LAM |
| 2311.18729 | Portrait4D |
| 2406.10324 | L4GM |
| 2506.08015 | 4DGT |
| 2506.09997 | DGS-LRM |
| 2412.03526 | BTimer (Feed-Forward Bullet-Time Reconstruction) |
| 2501.12387 | CUT3R |
| 2503.11651 | VGGT |
| 2501.13928 | Fast3R |
| 2102.13090 | IBRNet |
| 2207.10662 | GPNR |
| 1804.02505 | MVSNet |
| 1603.05474 | Neural Aggregation Network |
| 1703.06114 | Deep Sets |
| 1901.02860 | Transformer-XL |
| 2201.08383 | MeMViT |
| 1812.05038 | Long-Term Feature Banks |
| 2203.16755 | Stochastic Backpropagation |
| 2204.01680 | TallFormer |
| 1911.05722 | MoCo |
| 1805.01978 | Non-parametric instance discrimination |
| 1912.06798 | Cross-Batch Memory |
| 1604.06174 | Training Deep Nets with Sublinear Memory Cost (checkpointing; abstract page only) |
