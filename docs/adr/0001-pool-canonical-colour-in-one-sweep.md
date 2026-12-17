# Pool the canonical colour from every frame in one sweep

Feed-forward 4D MATCH gives each take one **canonical texture** (material) and per-frame geometry, opacity, **shading** and **colour residual**. The canonical colour is a confidence-weighted average of colour guesses that the full per-frame pass makes on every frame, alongside that frame's geometry. A light per-texel decoder then turns each frame's cached colour guess, the canonical texture and the geometry into its shading and residual. We chose this because the full per-frame pass has to run once per frame anyway for geometry, so pooling costs nothing extra. Attention memory stays at vanilla's per-frame size, whatever the take's length. And each frame's pass corrects the TEMPEH coarse mesh's misalignment before its colour is averaged. In training the same flow runs on a sample of frames spread across a take, and the shared average is the only path by which one frame's render loss reaches the others.

## Considered Options

- **Joint attention over K = 4-8 context frames.** It can reason across frames, but memory grows with K at about 12-35 images per frame, and content seen only in frames left out is missed.
- **One reference frame.** Sentence takes have no guaranteed neutral frame, and it loses whatever that frame hides.
- **Averaging reprojected image colours before the network (UIKA-style).** It is cheap, but it averages colours sampled at jittering TEMPEH positions before any network can realign them. It is kept as an ablation.
- **A second full sweep with the canonical texture as input.** It can reread the images for shading and residual, at 2x compute. It is the fallback if the cached colour guess proves too lossy.

## Consequences

- Per-frame outputs (about 30 MB per frame at 1024² in fp16, about 3.8 GB per 120-frame take) are cached until the canonical texture is known.
- Per-frame geometry never sees the canonical texture, as in vanilla MATCH.
- The claim that shared material reduces sliding in a feed-forward model is untested. The evidence comes only from per-scene fits.
