# UV/chart seams in prior work: what applies to a blended-UV flow loss

Sources are the papers' own arXiv HTML text and official GitHub code. Any claim that is not tied to a fetched source is marked **unverified**.

## 0. Baseline: HQ3DAvatar has no seam problem
HQ3DAvatar (arXiv 2303.14471, §3.4 "Optical flow based Loss", Eq. 5) works as follows:
- It takes flow-corresponding pixels p_t and p_{t+1}.
- It volume-renders the **expected depth** at each pixel to get 3D points x_t and x_{t+1}.
- It maps both points through the deformation MLP A_θ into canonical space.
- The loss is L_of = ‖x_o^t − x_o^{t+1}‖₁, with λ_of = 0.2 (§3.5).

The canonical space is ℝ³, so nothing is ever cut. The seam problem appears only because MATCH swaps ℝ³ for UV.

## A. Methods that render or regress UV per pixel

| Method | Seam problem | Mechanism | Evidence |
|---|---|---|---|
| **DensePose** (1802.00434, §2, §3.1, Fig. 7) | Body cut into 24 charts, each with its own local UV | **Classify, then regress.** Cross-entropy over part index (plus background), then per-part (u,v) regression. "We break it into multiple independent pieces and parameterize each piece using a local two-dimensional coordinate system." | Design choice; no seam ablation |
| **CSE: Continuous Surface Embeddings** (2011.12438, §1, §3, Fig. 2) | DensePose's arbitrary charts create "seams between the parts that affect DensePose" | **Drops UV.** Each pixel predicts a learned per-vertex embedding E, initialised from Laplace–Beltrami eigenfunctions (§3.1). This "removes the seams between the different charts" | Fig. 2: CSE gives "smooth seamless predictions" where IUV shows discontinuities. The paper says CSE is as accurate as DensePose or better (Abstract/§1) |
| **UV Volumes** (2203.14402, §3.1 Eq. 3, §3.2 Eq. 7, Eq. 8) | Uses DensePose's 24-chart UV, so a volume-rendered UV would mix charts | Each sample predicts **part probabilities P̂ plus per-part (U_k,V_k)**. Colour is decoded **per part** and then mixed as Ĉ = Σ_k P̂_k Ĉ_k (Eq. 7). The UV supervision L_uv = Σ_k P_k(‖Û_k−U_k‖² + ‖V̂_k−V_k‖²) is **weighted by part probability** (Eq. 8). L_p is a part cross-entropy | Weights follow a schedule (App. B, Fig. 16). There is no ablation that isolates seams |
| **Neural Actor** (2106.02019, App. C) | "Boundary pixels in the UV space cannot preserve continuity in the 3D space" | (1) **Re-cut** the SMPL seam in Blender so the UV is **one piece**. (2) **Inpaint the dilated region** of the generated texture maps | Fig. 2 shows the resulting map. No numbers |
| **NeuTex** (2103.00762, §3.3, Supp. §1) | A learned texture space with a 2D chart needs cuts | The texture coordinate **u is a 3D point on the unit sphere**, a domain with no seams. Cubemaps are used for visualisation only | Design choice |
| **Texture-GS** (2403.10050, §4.2, §5 Limitations) | Same as NeuTex | The UV-mapping MLP regresses texture coordinates and the "texture space [is] a unit sphere". The authors suggest multi-chart (Nuvo) for complex scenes. **Unverified:** whether the code stores 3D sphere points or (θ,φ) | Fig. 8: ray–Gaussian intersection UV beats per-Gaussian "pre-fetching", which leaves the texture discontinuous (Tab. 3a) |
| **Nuvo** (2312.05283, §3, Eq. 1) | Multi-chart neural UV | A **chart-assignment MLP outputs a probability mass function over charts**, and each chart has its own UV MLP. Cycle losses are **weighted by chart probability** c(x)[i]. An entropy loss pushes the assignment toward one-hot | Design choice |
| **Animatable Gaussians** (2311.16096, §I, §III) | "Challenging to unwrap the template … onto a unified and continuous UV space" | Avoids UV: **orthographic front and back maps**, one Gaussian per pixel | UV Gaussians (2403.11589, §4.3) points out this misses side-view regions |
| **Deferred Neural Rendering** (1904.12356); **UV Gaussians** (2403.11589); **HumanNeRF / NeuralBody** | — | No seam handling found in the fetched text (**searched, not found**) | — |

## B. Predicting attributes in UV space with CNNs

| Method | Finding |
|---|---|
| Deep Appearance Models (1808.00362), MVP (2103.01954), Pixel Codec Avatars (2104.04638), RGCA (2312.03704), Multiface (2207.11243), SMPLitex (2309.01855) | Grep for seam / dilate / pad / chart / wrap found **no explicit seam mechanism**. Pixel Codec Avatars uses *learned* piece-wise-linear UV encodings m_uv, m_u, m_v to capture discontinuities (§6.2), but those are appearance discontinuities, not seam handling. |
| **Paint3D** (2312.13913, §1, §3.2) | Names "texture discontinuity" in UV space as the challenge. Mitigation: the UV diffusion is **conditioned on a position map** (3D xyz per texel), so the network can tell which texels are adjacent in 3D. Ablation in App. B.1 ("Evaluation of Position Map"); numbers not extracted (**unverified**). |
| **TEXTure** (2302.01721, §3) | Seams come from view projection, not UV. Mechanism: a trimap of keep, refine and generate regions plus a **soft (blurred) mask m_s at region boundaries** (m_s = m_h ∗ g). |
| **Cylindrical (circular) padding** | Published in code: HorizonNet `model.py:27-29` `lr_pad`, which "Pad[s] left/right-most to each other instead of zero padding", wrapping 360° panoramas. This is the direct analogue of MATCH's u=0/1 wrap. |
| Toric-cover CNNs (Maron et al. 2017) and geometry-image CNNs (Sinha et al. 2016) | Seamless-padding CNNs on surfaces. **Unverified:** not fetched (not on arXiv). |

## C. Geometry processing and graphics
- **Seam Erasure** (Liu, Ferguson, Jacobson 2017). Source: the official repo README, `zfergus/seam-erasure`. Bilinear interpolation across seams causes artifacts. The method solves a sparse least-squares problem that "minimiz[es] the difference between interpolated values of edge pairs". It works for colour, normal, displacement and skinning textures and for geometry images. In short, it is a **texel-value fix**, not a coordinate fix.
- **Spherical UV** (NeuTex and Texture-GS, above) is the learning-side version of a seamless parametrisation.
- **Periodic (cos/sin) encoding of u to remove a wrap seam:** no primary source found among those checked. **Unverified.** Treat it as engineering inference.

## D. Explicit seam masking, chart-id argmax, periodic UV
- **Chart id plus per-chart UV**, with losses weighted or gated by chart probability: DensePose §3.1, UV Volumes Eq. 7–8, Nuvo Eq. 1. All three are published. None masks pixels *near* seams; each instead gates the loss by chart membership.
- **Loss masking of pixels near a seam:** not found in any fetched source. **Unverified / likely unpublished.**
- **Seam-free coordinate embedding** (sphere point, or LBO-eigenfunction embedding): NeuTex §3.3, CSE §3.1.

## Ranked mechanisms for a blended-UV flow loss

| Rank | Mechanism | Status | Fit for MATCH |
|---|---|---|---|
| 1 | **Seam-aware embedding of UV before blending.** Render φ(u,v) instead of (u,v): **(cos 2πu, sin 2πu)** for the wrap, plus a crown term that is symmetric under (u,1)~(1−u,1). Then compare φ_t(p) with φ_{t+1}(p+f) | Analogous to NeuTex sphere and CSE embeddings (published); the exact cos/sin form is inference | Keeps UV semantics, with no masks. The crown gluing needs care: at v=1 the (u, 1−u) identification is a reflection, not a translation |
| 2 | **Blend-purity mask.** Also render a per-pixel "side" or chart-id channel (e.g. sign of u−0.5 near the back seam). Drop pixels whose rendered value is not ≈ ±1, i.e. mixed sides | Inference from DensePose/UV Volumes/Nuvo chart gating (published idea, new use) | Simple and exact. Loses a thin band of supervision at the seam |
| 3 | **Chart split plus per-chart UV with probability-weighted loss.** Treat the two sides of the back seam as two charts. Render P̂ and per-chart UV, and weight the loss by P̂ as in UV Volumes Eq. 8 | Published (UV Volumes, Nuvo) | More channels. Mostly equivalent to #2 for a 2-chart case |
| 4 | **Wrap-aware difference.** Use Δu = ((u_t − u_{t+1} + ½) mod 1) − ½ | Inference | Fixes only *non*-blended wrap pairs. A blended u≈0.5 still corrupts the loss, so combine it with #2 |
| 5 | **Re-cut or relocate the seam** to an unobserved or hair-covered region (Neural Actor App. C) | Published | Our seam is already at the back of the head, so this is low marginal value. Inpainting/dilation only helps texel-attribute maps, not rendered coordinates |

Not applicable here: Seam Erasure and texture dilation fix texel values, not blended coordinates.

## Options for MATCH (keeping UV)
1. Render the seam-free embedding φ(u,v) = (cos 2πu, sin 2πu, v′). Pick a crown term v′ that respects the (u,1)~(1−u,1) reflection, e.g. damp the u-terms by (1−v) near the crown. Apply the flow L1 in φ-space (inference, NeuTex/CSE-style).
2. Add a rendered "side/chart" channel and mask pixels with mixed blends, |side| < τ (inference from DensePose/UV Volumes chart gating).
3. If you need exact UV in the loss, use the 2-chart variant: per-chart UV, with the loss weighted by rendered chart probability (UV Volumes Eq. 8).
4. Use the wrap-aware Δu in every case, so that clean pairs across the seam are not penalised by ≈1.
5. Separately, consider circular padding along u in the UV-space CNN decoder (HorizonNet `lr_pad`) so that predicted Gaussians stay consistent across the wrap.
