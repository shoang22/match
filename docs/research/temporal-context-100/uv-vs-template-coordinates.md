# UV vs. 3D template coordinates for an HQ3DAvatar-style flow loss in MATCH

Sources: the arXiv HTML text of each paper (fetched with curl) and gsplat's `main` branch on GitHub. Anything marked **unverified** I could not confirm from a primary source.

## Repo facts (checked)
- **Template OBJ** (`assets/ava256/face_topology_cleaned.obj`): 5741 `v`, 5779 `vt`, 11432 faces. **38 vertices carry 2 UVs**, and the UV faces form **one connected island**. So there is **one seam**, a wrap-around cut: every duplicated vertex has u=0 and u=1 with almost the same v (e.g. v 0.513 vs 0.517). Part of the cut also runs along the v=1 edge (pairs like u 0.074 / 0.930 at v=1). The seam's 3D points have x≈-75…-95 mm and y from -101 to 184 mm, inside a mesh bbox of x∈[-126, 69]. It probably runs down one side or the back of the head. Whether it is visible in training views is **unverified**; rendering the u channel would settle it.
- **Blending consequence:** a pixel that straddles the seam gets blended u≈0.5, which belongs to the middle of the face. That is a large error, not a small one.
- **Extra-channel rendering already exists:**
  - `GSplatRenderer.render(features=...)` in `match/models/gsplat_renderer/gsplat_renderer.py:128-205` appends per-Gaussian channels to RGB. It renders them on a zero background and divides by alpha.
  - `render_motion` in `match/models/gsplat_renderer/motion.py` uses that path to render X_t and X_{t+1} for each texel and derive flow.
  - Masking helpers exist in `match/utils/metric_util.py:272-318`: `motion_boundary` (Ruder Eq. 6), the forward-backward test, and `RELIABILITY['opacity_min']=0.99` (`near_opaque`).
  - The texel→template barycentric interpolation is in `match_model.py:1304-1327`. So per-texel template 3D positions are one `features=` channel away.

## Q1. How prior work handles seams and blended correspondences

| Work | What is rendered or compared | How seams and blending are handled |
|---|---|---|
| **DensePose** (1802.00434, §3.1 Eq. 3) | Part index I plus per-part (U,V), with 24 charts | Uses **chart IDs with argmax**: c* = argmax P(c\|i), then the regressor R^{c*} for that part. UV is never averaged across charts. Evaluation uses **geodesic** distance, not UV distance (§2.3). |
| **CSE** (2011.12438, §1, §3 Eq. 1-4, Fig. 2) | A per-pixel D=16 embedding matched to mesh vertices | Says charting is "arbitrary"; dropping it "removes the 'seams' between the parts that affect DensePose" (§1, §3 "Comparison with DensePose"). Its loss is cross-entropy against a Gaussian over **geodesic** distance (Eq. 4). Fig. 2 shows "smooth seamless predictions". It also matches or beats IUV training (Table 2). |
| **BANMo** (2112.12761, §3.1 Eq. 5, §3.3 Eq. 15-17) | **Volume-rendered expected canonical 3D point** X*(x)=Σ τ_i X*_i, compared with the soft-argmax canonical point found by CSE-embedding matching | Blends 3D canonical coordinates, not UV. There is no explicit seam handling because none is needed. Its 3D cycle loss is opacity-weighted (Eq. 19). |
| **HQ3DAvatar** (2303.14471, §3.4 Eq. 5) | See Q3 | No mask is described. |
| **Layered Neural Atlases** (2109.11418, §3.3 Eq. 11-13; the "Kasten et al." HQ3DAvatar cites) | 2D atlas (u,v) per layer, flow-consistency L1 | Each layer's term is **weighted by alpha** (Eq. 11). There is a separate alpha-consistency term (Eq. 12). W^p=0 where the **forward-backward flow check fails (1 px)** (Eq. 13). §3 says one 2D atlas works only with "no significant self-occlusions"; otherwise they split into more layers. |
| **Neural Actor** (2106.02019, §4 / implementation) | SMPL UV texture features | "boundary pixels in the UV space cannot preserve continuity in the 3D space". Their fixes were to **re-cut the seam and unwrap into one piece**, plus **inpainting a dilated region** of the texture. |
| **Shape of Motion** (2407.13764, §3 Eq. 5, 8-9) | **Alpha-blended 3D positions at t'**, Σ T_i α_i μ_{i,t'}, projected to 2D tracks | Plain blending with an L1 loss. Tracks are weighted by TAPIR visibility and uncertainty only during initialization (§3). |
| **GaussianFlow** (2403.12365, §3.3, impl.) | Alpha-blended per-Gaussian 2D motion | Uses the weighted sum over the **top-K=20** Gaussians per pixel, from a custom CUDA kernel. |
| **Dynamic 3D Gaussians** (2308.09713, §3.3 "tracking") | Rendered depth → unproject → **"highest influence Gaussian determined, tracked"** | An **argmax over Gaussians** is used for correspondence. This is for evaluation and tracking, not as a loss. |
| **Pixel Codec Avatars** (2104.04638, §3, §4 Eq. 2) | Hard rasterization: triangle id plus barycentrics → (u,v) | No blending, so no averaging. Its learned UV encoding maps "contain spatial discontinuity information … learned from the data". |
| **NOCS** (1901.02970, §3) | Per-pixel 3D normalized object coordinates, used instead of UV | Has no chart issue by design. Its special handling is for symmetric objects (§5). |
| GaussianAvatars (2312.02069), RGCA (2312.03704) | Do not render UV or correspondences as a loss target. RGCA rasterizes only a UV eyeball-visibility mask. | Not applicable. |
| FlowFace, ReFA, ToFu | — | **Not checked (unverified).** |

## Q2. Cheap masking recipes with evidence
- **Opacity threshold (alpha weighting):** LNA Eq. 11 weights by alpha, and BANMo Eq. 19 weights by opacity. MATCH already has `alpha > 0.99` (`near_opaque`).
- **Flow reliability:** LNA uses a forward-backward check with a 1 px threshold (Eq. 13). MATCH has this plus Ruder's motion-boundary test.
- **Argmax or top-K instead of blending:** DensePose Eq. 3, the Dynamic 3D Gaussians tracking paragraph, and GaussianFlow's top-K. gsplat exposes `rasterize_to_indices_in_range` (gsplat `cuda/_wrapper.py`), which returns per-pixel Gaussian ids. Building a "dominant texel id" from it would mean running a second pass. Its cost is **unverified**.
- **Seam-distance channel, or "blended UV ≠ dominant UV" test:** I found **no paper evaluating these** (**unverified as a published recipe**).
- **My own suggestion (not from the literature):** also render E[X²] and drop pixels where the blended variance E[X²]−E[X]² is large. This is one extra 3-channel feature in the same pass, and it flags pixels where Gaussians from distant surface points mix.
- **Seam-specific trick, inferred from the repo:** the seam is a pure u-wrap. Encoding u as (cos 2πu, sin 2πu) makes it nearly continuous. The residual Δv is ≤ ~0.02 at the duplicated vertices.

## Q3. What HQ3DAvatar compares, and known problems
- **What it compares:** for flow-corresponding pixels p^t and p^{t+1}, it takes the **volume-rendered expected depth**, back-projects to the 3D points x^t and x^{t+1} ("can be considered to be close to the surface"), and maps them through the deformation net A_θ to canonical x_o. The loss is L_of=‖x_o^t − x_o^{t+1}‖₁ (§3.4, Eq. 5).
- **Where blending happens:** it blends **depth**, not canonical coordinates, then deforms a single point. At silhouettes that point floats between surfaces, which is the same failure mode as blending.
- **Masking:** none is described, not even flow-consistency masking (**absence is from the paper's text**).
- **Known problems at boundaries:** the paper's own Limitations (§5) report artifacts under "strong disocclusions", e.g. around the mouth boundary as the tongue emerges (Fig. 15). It suggests "occlusion-aware priors" as future work.
- **Other critiques:** I found no third-party critique of Eq. 5 specifically (**unverified**).

## Q4. Option (a) UV vs (b) template 3D
- **(a) UV.**
  - Pro: 2D, cheap, and already the texel index.
  - Con: discontinuous at chart seams. This motivated CSE (§1/§3), and Neural Actor had to re-cut the seam and inpaint.
  - Con: UV distance does not measure surface distance (DensePose and CSE both use geodesics: DensePose §2.3, CSE Eq. 4), and UV stretch varies across the face.
  - Con: blended values at seam pixels are badly wrong, not merely blurred.
- **(b) Template 3D (mm).**
  - Pro: continuous everywhere on the surface, and Euclidean distance roughly tracks geodesic distance locally. This is the NOCS / BANMo Eq. 5 / Shape of Motion Eq. 5 practice.
  - Pro: already renderable via `features=`.
  - Con: still blends across **depth layers** at occlusion edges (lips over teeth, nose over cheek, eyelids), so an opacity and motion-boundary mask is still needed.
  - Con: Euclidean distance shortcuts across thin gaps such as the lips and eyelids, where geodesic distance is large (inference from CSE's geodesic argument). In MATCH this concerns only texels on opposite lips.
  - Con: the loss scale is in mm and needs a weight.

## Recommendation for MATCH
1. Use option (b): render each texel's fixed template 3D position (barycentric, mm) as a 3-channel `features=` input next to `render_motion`'s xyz, at t and at t+1.
2. Compute the L1 between canonical(t, p) and the bilinear sample of canonical(t+1) at p + RAFT flow(p), as in HQ3DAvatar Eq. 5.
3. Mask with the existing `flow_reliability_mask` (forward-backward, motion boundary, foreground, alpha>0.99), applied at both frames, as in LNA Eq. 13.
4. Optionally add an E[X²] variance gate (an untested heuristic) to drop pixels that mix distant surface points across occlusion edges.
5. If UV is needed anyway, encode u periodically (cos/sin 2πu), since the only seam is a u-wrap. Before relying on it, check by rendering that this seam is actually visible in training views.
