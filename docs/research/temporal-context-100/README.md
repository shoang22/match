# Research for "Decide temporal context for per-frame geometry" (#100)

Throwaway branch, never merged. Findings gathered while resolving https://github.com/shoang22/match/issues/100.

- `windowing-long-sequences.md`: how feed-forward 4D and Multiface methods handle sequences longer than one pass; PointSplatV2's block vs overlap numbers.
- `uv-vs-template-coordinates.md`: rendering UV vs template 3D positions for an HQ3DAvatar-style flow loss; repo facts about the template's UV cut and the renderer's feature channels.
- `uv-seams-prior-work.md`: how prior work handles UV seams (DensePose, UV Volumes, Nuvo, Neural Actor, NeuTex, CSE, ...).

Correction to `uv-seams-prior-work.md`: UV Volumes' part-weighted UV loss is Eq. 10 (§3.3) in arXiv v5, not Eq. 8. It supervises against DensePose pseudo-labels; the paper never mentions seams.
