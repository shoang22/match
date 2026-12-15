# MATCH

MATCH predicts a Gaussian texture for a head from calibrated multi-view images. This repo extends it to sequences, so these terms cover motion over time as well as single frames.

## Losses over time

**Trajectory smoothness loss**:
A penalty on the second difference over time of each texel's position and colour. It is zero for any motion at constant velocity.
_Avoid_: temporal loss

**Rendered-flow loss**:
A penalty comparing each texel's motion, projected into a camera, with that camera's 2D optical flow between the same two frames.
_Avoid_: 2D flow loss, optical flow loss

**Scene-flow loss**:
A penalty comparing each texel's 3D motion with a target triangulated beforehand from several cameras' 2D optical flow.
_Avoid_: 3D optical flow loss, triangulated flow loss

**Flow loss**:
Either the rendered-flow loss or the scene-flow loss, when the distinction doesn't matter.

## Motion errors

**Sliding**:
A texel creeping off its assigned spot of skin onto neighbouring skin over the frames of a sequence, while each frame on its own looks plausible.
_Avoid_: following, swimming

**Accumulated drift**:
Our own sliding metric, not one from the literature: per texel and held-out camera, the sum over a clip's frame pairs of the texel's signed difference between its rendered motion and the optical flow, in mm. Steady creep adds up even when each pair's difference is below flow noise; noise that changes sign cancels.

**Correspondence error**:
The distance between a texel's predicted position and the registered-mesh position of the spot it is assigned to, at one frame.
_Avoid_: identity error

## Optical flow

**Reliability mask**:
The pixels where estimated optical flow is trusted enough to score or train against: they pass the forward-backward test, are not on a motion boundary, are foreground in both frames and, when a render is involved, near-opaque. One function (`metric_util.flow_reliability_mask`) serves the sliding diagnostic and its 3D view.

**Noise floor**:
RAFT's own error, the part of an end-point error that is flow noise, not sliding. Two estimates. The **round-trip floor**, on real footage: how far a pixel ends up from itself after following the forward flow and then the backward flow. It is a lower bound, since an error both directions share cancels; on TCE049 it is about 4x below RAFT's true error. **RAFT's measured error**: the RAFT accuracy check's error against the exact motion on rendered video. The stage-2 go condition is judged against the measured error. Its 3D counterpart, the 3D RAFT accuracy check, triangulates RAFT's flow on MATCH's rendered input views per texel, as the 3D view does on real footage, and scores it against each texel's exact 3D motion in mm.

**Agreeing cameras**:
For one texel and frame pair, the input cameras whose flow its triangulated 3D motion was solved from: cameras that see the texel (its depth agrees with a depth render of the model), whose flow passes the reliability mask at its pixel, and that outlier rejection kept. With fewer than 3 the texel's 3D motion is not recovered (zero confidence).
_Avoid_: inlier cameras (in prose; `inliers` in code)

## 4D

**Replay**:
Rendering a captured sequence from novel viewpoints, reproducing only what was captured.
_Avoid_: animation, reenactment (those drive expressions that were never captured)

**Canonical texture**:
One Gaussian texture for a whole captured sequence, holding the attributes that do not change over it; per-frame geometry moves its Gaussians in each frame.
_Avoid_: template texture, reference texture

**Persistent Gaussian**:
A Gaussian whose identity and time-independent attributes hold across a sequence, so only its per-frame geometry changes. Each texel of a **canonical texture** is one. A per-frame MATCH texel is not: every one of its attributes is predicted afresh each frame.
_Avoid_: tracked Gaussian
