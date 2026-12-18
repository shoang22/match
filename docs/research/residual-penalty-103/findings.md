# Colour residual penalty and pooling the target frame: research findings (#103)

Two questions about feed-forward 4D MATCH (see `GLOSSARY.md` and `docs/adr/0001-pool-canonical-colour-in-one-sweep.md`):

- **Q2.** What penalty do published methods put on a per-frame or per-instance appearance residual layered on top of a shared appearance, and how do they handle the scale ambiguity between a colour and a grey **shading** multiplier?
- **Q5.** When a shared representation is pooled from a set of frames or views and each member is then rendered, is the target kept in its own pool during training, or left out?

Our setting: per texel and frame, colour_t = material × shading_t (grey) + colour residual_t (RGB). The **material** in the **canonical texture** is Σ_t w_t c_t / Σ_t w_t, and a per-texel decoder takes (c_t, canonical, geometry_t) and outputs shading_t and the residual.

Method: every paper below was downloaded from arXiv as a PDF and its text extracted with `pypdf`. Quotes are copied from that text, with ligatures and line breaks normalised. Numbers were read off the extracted tables. Where a claim comes from code, the file is named. Anything marked **(our inference)** is reasoning from these sources and is not stated by any of them.

---

## Q2. Penalty on a per-frame appearance residual

### What each method does

| Method | Residual or correction on top of a shared appearance | Penalty form | Weight | Ablation |
|---|---|---|---|---|
| **IntrinsicNeRF** (Ye et al., ICCV 2023, arXiv 2210.00647) | C = R ⊙ S + Re. Reflectance R and **grey shading** S are view-independent; the residual Re is view-dependent (Eq. 2-3). | Squared L2: "L_residual(x) = ‖re(x)‖²₂" (Eq. 10) | "λ_residual = 1 in the early 100K iterations and dropped to 0.02 in the later iterations" (§3.5) | Tab. 2 (reflectance on Blender): without L_residual, PSNR 21.13 against 23.42 for the full model. Fig. 4: without it "the shading and residual are exceptionally unfavorable". |
| **NeRF-W** (Martin-Brualla et al., CVPR 2021, arXiv 2008.02268) | A transient head adds per-image density σ^(τ)_i and colour c^(τ)_i on top of the static field (Eq. 8-11). A per-image uncertainty β weights the photometric loss. | L1 on the (non-negative) transient **density**, averaged over ray samples: "λ_u/K Σ_k σ^(τ)_i(t_k)" (Eq. 13). The colour itself is not penalised. The uncertainty term is ‖C−Ĉ‖²/(2β²) + log β²/2, with β ≥ β_min. | λ_u = 0.01, β_min = 0.03 (App. A) | Only component ablations (NeRF-A, NeRF-U, Tab. 1), no comparison of penalty forms. |
| **D²NeRF** (Wu et al., NeurIPS 2022, arXiv 2205.15838) | (a) A dynamic field layered on a static one, with dynamic-to-static density ratio w. (b) A **multiplicative shadow ratio** ρ ∈ [0,1] that darkens static radiance: (1−ρ)·σ_S·c_S (Eq. 12-13). | (a) Skewed binary entropy H_b(w^k) (Eq. 9) plus L_r = max_t w along each ray (Eq. 10). (b) Squared magnitude averaged along the ray: "L_ρ = 1/(t_f−t_n) ∫ ρ(r(t),τ_i)² dt" (Eq. 14). | λ_ρ = 0.1 for dynamic objects with shadows, 0.001 for view-correlated shadows only (§4.1). λ_s, λ_r and k come from a grid search. | Tab. 2 (synthetic, mean PSNR of the static part): no skew and no L_r 22.20; skew only 23.29; L_r only 28.58; both 31.18. §5 names beta and Laplacian priors as alternatives: "the former has a vanishing gradient when approaching 0, while the gradients of the latter become infinity". |
| **NPGA** (Giebenhain et al., SIGGRAPH Asia 2024, arXiv 2405.19331) | An expression-conditioned MLP G predicts offsets δ^G_a for **all** canonical Gaussian attributes, SH colour included (Eq. 5). The stated purpose is "appearance changes, e.g. due to ambient occlusions and changes in blood flow concentration". | Squared L2 to the neutral element, "Σ_a λ^G_a ‖δ^G_a − e_a‖²₂" (Eq. 12), plus a kNN Laplacian smoothness on the offsets (Eq. 11) and weight decay 0.1 on F and G. | λ^G_a values are not given in the paper text. | Fig. 5 / Tab. 2: the Laplacian smoothness "significantly shrinks the generalization gap". The offset penalty is not ablated on its own. |
| **Bilateral guided radiance fields** (Wang et al., SIGGRAPH Asia 2024, arXiv 2406.00448) | A per-image 3D bilateral grid of affine colour transforms applied after rendering (Eq. 3). | Total variation (squared finite differences) on each grid (Eq. 4). Identity initialisation, no magnitude penalty. | "we generally set λ_TV = 10" | §5.2 / Fig. 9: with no TV, the translation component "can partially encode low-frequency appearance, e.g., the shadow on the wall", which leaves ghosts. "λ_TV = 0.1 fails to address this issue … only with a large weight of TV loss (λ_TV = 10)" do the ghosts go away. |
| **Robust PCA** (Candès et al., J. ACM 2011, arXiv 0912.3599) | M = L (low-rank, shared) + S (sparse residual) | ‖L‖_* + λ‖S‖₁ (Eq. 1.1) | λ = 1/√max(n₁,n₂), which is universal in theory. The authors note "if we know that S is very sparse, increasing λ will allow us to recover matrices L of larger rank" (§4). | Theory: exact recovery when S is sparse. §4 applies it to "removing shadows and specularities from face images". |
| **4DGS** (Wu et al., CVPR 2024, arXiv 2310.08528) | An optional colour deformation head ΔC = φ_C(f_d) (appendix) | None stated | n/a | Appendix: "modeling Gaussian color and opacity change may cause irrational shape changes … the color is changed, making the tracking difficult to achieve." |
| **Dynamic 3D Gaussians** (Luiten et al., 3DV 2024, arXiv 2308.09713) | No colour residual: colour, opacity and size are fixed over time. The only per-camera correction is "a scale and offset parameter for each colour channel for each camera". | Structural: colour is fixed, nothing is penalised. | n/a | Tab. 3: "No Param Fixing" (colour, opacity and size free) gives 3D median trajectory error 30.7 cm against 1.90 cm for the full model, and PSNR 27.14 against 29.48. |
| **Deep Appearance Models** (Lombardi et al., SIGGRAPH 2018, arXiv 1808.00362) | The decoder outputs a view-specific texture from (z_t, view vector). | No residual term. A KL on z (λ_Z = 0.01) and a view-averaged encoder input keep view information out of z (§4). | n/a | n/a |
| **RGCA** (Saito et al., CVPR 2024, arXiv 2312.03704) | c = c_diffuse + c_specular(ω_o). Albedo ρ_k is "statically define[d] on each Gaussian"; transfer and specular are decoded per frame (Eq. 5). | No penalty on the per-frame terms. Regularisers cover only negative diffuse colour, min(c_diffuse,0)², scale, and eye opacity/visibility (Eq. 13-16). | λ_c− = 1e-2 | n/a |
| **PointAvatar** (Zheng et al., CVPR 2023, arXiv 2212.08377) | c_d = a ∘ s_d, with RGB shading s_d = MLP(n_d) (Eq. 7-8) | None. Separation comes from inputs: albedo sees only canonical position, shading only the normal. | n/a | Fig. 6: separating shading improves normals. |
| **Nerfies / HyperNeRF / Animatable NeRF / Neural Body** | Low-dimensional per-frame appearance latent codes condition the colour MLP | None in the stated losses. Nerfies: L_total = L_rgb + λL_elastic-r + μL_bg; Neural Body: plain squared photometric error (Eq. 6). The code dimension (Nerfies uses 8) is the only limit. | n/a | n/a |
| **Neural Head Avatars** (Grassal et al., CVPR 2022, arXiv 2112.01554) | A dynamic texture network conditioned on expression, pose and normals | None | n/a | Fig. 8b: "Static texture representations fail to reconstruct highly dynamic face regions such as the interior of the mouth cavity." This supports needing a residual on planar faces. |

Uncertainty weighting appears only on the **photometric** loss, never on the residual: NeRF-W's β, WildGaussians' DINO-based uncertainty (arXiv 2407.08447, Eq. 9), and RobustNeRF's trimmed robust kernel (arXiv 2302.00833).

### Scale ambiguity between a colour and a grey multiplier

- **IntrinsicNeRF** uses the grey shading assumption explicitly: "the shading layer is single-channel" (§3.2). It pins the scale with an intensity prior, "L_intensity(x) = ‖i_r(x) − i(x)‖²₂", so reflectance intensity matches image intensity (Eq. 11). Its weight is 0.1 for the first 50K iterations and 0.01 after. A chromaticity prior ties reflectance hue to the image (Eq. 6).
- **D²NeRF** bounds its multiplier: ρ ∈ [0,1], so it can only darken, and Eq. 14 pulls it to "no shadow". Fig. 4 shows what happens without a dedicated multiplier: "the average shadow gets integrated in the static component, and the dynamic component incorrectly learns the differential with respect to this average and appears as a brighter surface".
- **NeRFactor** (arXiv 2106.01970, §4) follows intrinsic-image convention: "the absolute brightness of albedo and shading is unrecoverable". It fixes the scale only at evaluation, with a per-channel global scale. **IntrinsicAvatar** (arXiv 2312.05210, §4.3) also aligns predicted albedo to ground truth before scoring.
- **RGCA** and **PointAvatar** add no explicit normalisation.

**(our inference)** In our model, c_t is an internal guess and is not directly supervised, so c_t → k·c_t together with shading → shading/k renders identically. Some anchor is needed. Two options have precedent:
- Pull shading to 1, D²NeRF style. One way is to penalise the confidence-weighted mean of log shading_t per texel.
- Tie material intensity to observed intensity, IntrinsicNeRF style.

### What is typical

- **Squared L2 on the residual's magnitude** is the most common explicit form: IntrinsicNeRF (residual), D²NeRF (shadow ratio), NPGA (attribute offsets including colour). Weights are scheduled or tuned per scene type.
- **L1/sparsity** appears where the extra term should be off almost everywhere: NeRF-W (transient density), Robust PCA (sparse component), and D²NeRF's entropy and max-along-ray terms.
- Many avatar methods use **no penalty** and rely on structure instead: low-dimensional codes (Nerfies, Neural Body), input restrictions (PointAvatar), or fixed colour (Dynamic 3D Gaussians).
- **No paper found here ablates L1 against squared L2 (or Charbonnier, Huber) on an appearance residual.** The only comparisons of form are D²NeRF (entropy variants and the ray-max term) and BilaRF (TV weight). Ablations that remove the penalty all show it is needed: IntrinsicNeRF Tab. 2, D²NeRF Tab. 2, BilaRF Fig. 9, Dynamic 3D Gaussians Tab. 3.

### Which form precedent favours for us

**(our inference)** Treat the residual for one pixel as free and assume an L2 photometric loss:

- With an L1 penalty, min_r ½(e − r)² + λ|r| gives the soft threshold r = sign(e)·max(|e| − λ, 0). The residual is exactly 0 until the material × shading error passes λ, then takes up the rest. That is the behaviour we want: zero on skin, kept on **planar faces**.
- With a squared-L2 penalty, min_r ½(e − r)² + μr² gives r = e/(1 + 2μ). The residual takes a fixed fraction of every error. It is never exactly zero on skin, and it shrinks the residual on mouth interiors by the same factor. IntrinsicNeRF works around this with a schedule (λ = 1 early, then 0.02).

So the precedents and this argument both favour an **L1-type penalty** (L1 or Charbonnier as a smooth L1) on the RGB residual. If squared L2 is chosen, use an IntrinsicNeRF-style schedule that starts high and decays.

Shading should stay **unpenalised but anchored**, D²NeRF and IntrinsicNeRF style. Brightness changes then go to the cheap grey channel, and only hue changes that shading cannot make go to the residual.

Two more lessons:
- BilaRF found the penalty weight is decisive: 0.1 failed where 10 worked. Expect to sweep λ over orders of magnitude.
- 4DGS and Dynamic 3D Gaussians report that free per-frame colour hurts tracking, which bears on **sliding**.

Caveats:
- The threshold argument assumes a free per-pixel residual. Ours comes from a shared decoder and is seen by several cameras.
- MATCH's loss also has L1, SSIM and LPIPS terms. With an L1 photometric loss the same calculation gives all-or-nothing (r = e if λ < 1, r = 0 if λ > 1).
- Treat the argument as a guide, not a guarantee.

---

## Q5. Is the target kept in its own pool?

### Target is never an input at inference (novel view or reenactment): held out

- **IBRNet** (arXiv 2102.13090, §3.4) picks a target view, then "N nearby views as source views". The code excludes the target explicitly: `dists[tar_id] = 1e3  # make sure not to select the target id itself` (`ibrnet/data_loaders/data_utils.py`, `get_nearest_pose_ids`).
- **GPAvatar** (arXiv 2401.10215, §4.1): "One frame was used as the target for reenactment, while the others served as source images." It uses two inputs with probability 70% and one with probability 30%.
- **GAGAvatar** (arXiv 2410.07971, §3.4): "randomly sample two images from the same video, one as the source image and the other as the driving image and target image."
- **Avat3r** (arXiv 2502.20220, §4.1) is a mixed case. It uses 4 input images at diverse timesteps. Supervision images "are randomly sampled over all available cameras and timesteps", and the 8 supervision views come "from the target expression". The paper does not say whether supervision images that coincide with inputs are excluded. Training on inputs from random timesteps rather than one timestep improves PSNR from 21.3 to 21.6 (Tab. 2).

### Target is an input at inference: included

- **Deep3DFace multi-image** (Deng et al., CVPRW 2019, arXiv 1903.08527, §5) is the closest analogue to ours. It pools with confidence weights, "α_aggr = (Σ_j c_j ⊙ α_j) ⊘ (Σ_j c_j)" (Eq. 7), then renders **every** image of the set with the pooled shape and that image's own coefficients, using loss "1/M Σ_j L(x̂_j)" (Eq. 8). The confidences are learned from that loss alone. In Tab. 5 all pooling variants beat the mean per-image error, and learned element-wise confidences beat plain averaging (shape error 1.67 against 1.78 for averaging and 1.97 for the per-image mean). The authors pool only shape: "We also bypass texture as we found the skin color of a subject can vary significantly across in-the-wild images."
- **Neural Statistician** (arXiv 1606.02185, §3.2, §3.4) computes q(c|D) by mean-pooling over the whole set D ("We use the sample mean for all experiments"). Every x ∈ D is then reconstructed through q(z|x,c), which **also sees x directly**. This has the same structure as our decoder getting both c_t and the canonical texture. KL terms on c and z set the balance.
- **Disentangled Sequential Autoencoder** (arXiv 1803.02991, §2) has a static code q(f|x_{1:T}) from the whole sequence and per-frame z_t from x_t, and reconstructs every frame. Separation "may be achieved when choosing the dimensionality of z_t to be small enough".
- **Deep Appearance Models** (arXiv 1808.00362, §4) feeds the encoder the texture averaged over **all** cameras, Eq. 1 summing over v = 1..V, and decodes each camera's view-specific texture. So each target view is in the average. The stated reason for averaging is "to prevent the latent space from containing view information".
- **Video Autoencoder** (Lai et al., ICCV 2021, arXiv 2110.02951, Fig. 2) encodes 3D structure from the clip's first frame and reconstructs the whole input clip, first frame included.
- **Conditional and latent Neural Processes** (arXiv 1807.01613, §2.3; arXiv 1807.01622, §2.2) score targets that are a superset of the context: "the targets it scores Q_θ on include both the observed and unobserved values". NP: "n + m target points which consists of all points in C as well as m additional unobserved points".

### Evidence about shortcuts

- **NAN** (arXiv 2204.04668, §4.2) runs IBRNet on clean images with "the clean target image … omitted to avoid a trivial solution". For burst denoising, NAN does include the noisy target and supervises against the clean image (§4.1, §5). Copying is a problem only when the input equals the supervision.
- **Noise2Self** (arXiv 1901.11365, §1-2): training f(x) ≈ x calls for J-invariance, because a UNet "can, in particular, learn the identity function". Leaving the target out is required **only** when the input is the target and nothing else limits copying.
- **DRNet** (arXiv 1705.10915, §3) takes content from frame t and pose from frame t+k with k ∈ [0,K], so k = 0 is allowed. Reconstruction alone "is insufficient to induce the desired factorization", and DRNet adds an adversarial loss so the per-frame pose code cannot carry content. Without that loss, "the pose vectors are no longer isolated from content".

No source here reports a measured train/test gap caused by leaving the target out when it is an input at inference. No source reports shortcut copying through a mean pool over many members.

### Which option precedent favours for us

Precedent favours **keeping the target in its own pool**. Every precedent where the target is also an input at inference does so: Deep3DFace, Neural Statistician, DSAE, DAM, Video Autoencoder, NPs. Held-out targets appear only where the target is never an input (IBRNet, GPAvatar, GAGAvatar), or where the input would equal the clean supervision (NAN, Noise2Self).

**(our inference)** Points specific to our design:

1. **Leaving the target out does not remove the shortcut.** The decoder already receives c_t, computed from frame t's own images. In MATCH, input and render cameras are drawn independently with `torch.randperm(V)` (`match/models/match_model.py`, lines 610 and 791), so rendered cameras overlap input cameras. Copying through the residual is already possible. The guard against it is the residual penalty, playing the role of DRNet's adversarial loss or DSAE's small z. Leaving frame t out of the canonical texture would not close this path.
2. **The size of the leak differs between training and inference.** At inference a 120-frame take gives frame t about 1/120 of the pool. With K training frames it gets about 1/K, for example 1/4. Including the target therefore makes training canonicals more specific to the target than inference canonicals. The residual learns to do less than inference needs. Leaving the target out gives weight 0, which is closer to 1/120 than 1/4 is. So for small K, leaving it out matches inference **better**, the opposite of the usual train/test-mismatch worry. Options:
   - Include the target (precedent) and use K as large as memory allows.
   - Include it but scale w_t during training to about the inference share.
   - Treat leave-one-out as an ablation.
3. **Leave-one-out breaks at rarely seen texels.** A texel visible only in frame t, such as a mouth interior seen once, has Σ_{s≠t} w_s = 0, so its canonical texture is undefined and needs a fallback. The canonical texture would also differ for every frame in training but be one texture at inference, which conflicts with the glossary's "one Gaussian texture for a whole captured sequence".
4. **Learned confidence with the target included has a working precedent.** Deep3DFace trains confidences end to end while every pooled image is rendered. Each frame's loss can raise its own w_t, but all frames are rendered, so the pressure is symmetric. Deep3DFace reports this works.

---

## Uncertainty

- **Q2:** No direct L1-vs-L2 ablation on an appearance residual was found. The recommendation rests on what the precedents use plus the threshold argument above. Candidates not checked in full text: HQ3DAvatar (arXiv 2303.14471, downloaded, no residual penalty found by search), Neural-PIL (no residual term found), GaussianAvatars (static colour), Gaussian Head Avatar and other expression-conditioned colour MLPs, Spacetime Gaussians, and supervised intrinsic decomposition with residuals (e.g. Careaga & Aksoy). NPGA's λ^G values are not given in the paper text.
- **Q5:** For Avat3r, the paper does not say whether supervision frames can coincide with inputs. The size-of-leak argument (inference point 2 under Q5) is ours and untested. Its weight depends on the training K, which the ADR leaves open.
