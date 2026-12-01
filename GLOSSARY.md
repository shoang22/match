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

**Correspondence error**:
The distance between a texel's predicted position and the registered-mesh position of the spot it is assigned to, at one frame.
_Avoid_: identity error
