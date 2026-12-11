"""Sequence evaluation of MATCH: a prediction for every frame of a sequence (an Ava-256 segment, a Multiface sequence),
rendered from held-out cameras that are never inputs. Per-frame MATCH runs an independent forward pass per frame; a temporal
checkpoint runs on windows of frames and keeps each frame from one window (sliding or block mode).

Flicker-only run: with no held-out cameras (e.g. a calibrated capture whose cameras are all inputs), the
configured input camera `fixed_view_input_camera` is the fixed view. The run scores flicker and geometric
jitter there, but no image quality, which would be no novel-view result; metrics.json's `quality_scores` says so.

Writes to `out_dir`: a 24 fps grid video of labelled panels (each source frame held for its true
duration), a faster preview of the grid (each source frame shown once, at preview_fps), a metrics JSON
keyed by source frame ID and held-out camera, per-frame metric plots, and copies of the gin configs.
Configs and run command: configs/match/eval_sequence_*.gin.

Extension points (one place each):
- how each frame's Gaussian texture is predicted: `build_predictor` (predictors in match/sequence_eval/predictors.py)
- grid panels: `build_panels` (panel classes in match/sequence_eval/panels.py)
- metrics: `build_metric_collectors` (collectors in match/sequence_eval/metrics.py, the RAFT accuracy check
  in match/sequence_eval/flow_check.py and flow_check_3d.py, and the sliding diagnostic in
  match/sequence_eval/sliding.py and sliding_3d.py)
- outputs: `write_outputs` (helpers in match/sequence_eval/outputs.py)
"""
import os

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')  # before anything imports pyrender

import argparse
from pathlib import Path

import gin
import torch
import tqdm

from match import data
from match.options import Options
from match.runner import MatchRunner
from match.sequence_eval import flow_check
from match.sequence_eval import flow_check_3d
from match.sequence_eval import metrics as seq_metrics
from match.sequence_eval import outputs as seq_outputs
from match.sequence_eval import panels as seq_panels
from match.sequence_eval import plots as seq_plots
from match.sequence_eval import predictors as seq_predictors
from match.sequence_eval import sliding as seq_sliding
from match.sequence_eval import sliding_3d as seq_sliding_3d
from match.sequence_eval.context import SequencePlan, build_frame_context
from match.sequence_eval.frames import (FrameLoadError, SequenceFrames, check_fixed_view_input_camera,
                                        check_heldout_cameras, closest_to_frontal, frame_ids, segment_ids,
                                        single_capture)
from match.utils import data_util


def build_panels(plan, opt) -> list[seq_panels.Panel]:
    """The grid's panels, in layout order (row-major)."""
    return [
        seq_panels.PredictionPanel(plan.fixed_view_camera),
        seq_panels.RealPanel(plan.fixed_view_camera, input_camera=plan.fixed_view_is_input),
        seq_panels.TempehMeshPanel(plan.fixed_view_camera, opt.template_mesh_path),
        seq_panels.OrbitPanel(plan.n_output_frames),  # loops from the config
    ]


# Geometric jitter averages over the face skin: the texels whose triangle lies in the template's fitting_region_skin
# vertex group (36% of the uv_res_1024 grid). The rest of the grid is ears, eyes, mouth interior, neck and scalp,
# where TEMPEH's coarse mesh has no reliable surface to measure jitter against.
JITTER_REGION = 'fitting_region_skin'


def jitter_region(model) -> seq_metrics.TexelRegion:
    return seq_metrics.TexelRegion(JITTER_REGION, model.texels_in_vertex_group(JITTER_REGION))


# The face areas that correspondence error, the RAFT accuracy checks, the sliding diagnostic and its 3D view average
# over: the template's vertex groups, by the name metrics.json uses. The lips are in fitting_region_skin (#52,
# frame_pairs.LIPS).
FACE_AREAS = {'skin': 'fitting_region_skin', 'eyes': 'eyes', 'mouth': 'mouth', 'ears': 'ears'}


def face_areas(model) -> list[seq_metrics.TexelRegion]:
    return [seq_metrics.TexelRegion(area, model.texels_in_vertex_group(group)) for area, group in FACE_AREAS.items()]


def registered_texel_positions(model):
    """(ctx) -> (L, 3) the frame's registered mesh (the batch's 'verts', dataset coordinates, metres) read at every
    masked texel: barycentric interpolation on the texel's template triangle, as for the p2p loss's targets."""
    def positions(ctx):
        return model._masked_uvgridfeats_from_vertfeats(ctx.batch['verts'].float())[0]
    return positions


def registered_texel_frames(model):
    """(ctx) -> (L, 3, 3) frame of every masked texel's triangle on the frame's registered mesh, rows (tangent along
    the triangle's first edge, second tangent, normal): turns with the mesh, so an offset held in it turns too."""
    def frames(ctx):
        verts = ctx.batch['verts'][0].float()
        tri = verts[model.uv_grid_vert_ids_filtered.to(verts.device)]  # (L, 3 corners, 3)
        edge = tri[:, 1] - tri[:, 0]
        normal = torch.nn.functional.normalize(torch.linalg.cross(edge, tri[:, 2] - tri[:, 0]), dim=1, eps=1e-12)
        tangent = torch.nn.functional.normalize(edge, dim=1, eps=1e-12)
        return torch.stack([tangent, torch.linalg.cross(normal, tangent), normal], dim=1)
    return frames


def resolve_capture_fps(capture, configured=None) -> int:
    """The capture's frame IDs per second: read from the capture where its type knows it (`frame_ids_per_second`,
    Multiface), else the configured value. Raises if the configured value disagrees with the capture's, or if
    neither is there."""
    measured = capture.frame_ids_per_second
    if measured is None:
        if configured is None:
            raise ValueError(f'{type(capture).__name__} captures do not record their frame rate: set '
                             'eval_sequence.capture_fps (frame IDs per second) in the config')
        return configured
    if configured is not None and configured != measured:
        raise ValueError(f'eval_sequence.capture_fps = {configured} disagrees with the capture {capture.dir}, whose '
                         f'frame IDs advance {measured} per second; drop the binding or fix it')
    return measured


def correspondence_collector(capture, model) -> seq_metrics.MetricCollector:
    """Correspondence error per face area if the capture has registered meshes on disk, else a note saying why not."""
    missing = capture.missing_registered_meshes()
    if missing:
        return seq_metrics.CorrespondenceErrorNotComputed(missing)
    return seq_metrics.CorrespondenceError(registered_texel_positions(model), face_areas(model),
                                           registered_frames=registered_texel_frames(model))


@gin.configurable(denylist=['plan', 'jitter_region', 'correspondence', 'areas', 'capture_fps', 'out_dir'])
def build_metric_collectors(plan, jitter_region: seq_metrics.TexelRegion = None,
                            correspondence: seq_metrics.MetricCollector = None,
                            areas: list[seq_metrics.TexelRegion] = None, raft_check: bool = False,
                            capture_fps: int = 90, sliding: bool = False, sliding_3d: bool = False,
                            out_dir=None, clear_hotspot: bool = None, hotspot_judgement: str = None,
                            raft_check_3d: bool = False, motion_smoothing: tuple = (),
                            raft_check_frame_steps: tuple = (1, 2, 3)) -> list[seq_metrics.MetricCollector]:
    """Image quality is scored only at held-out cameras: at an input camera it would be no novel-view result, so a
    flicker-only run writes a note that it was not computed instead. jitter_region: the texels the geometric
    jitter averages over (all masked texels if None). correspondence: the correspondence-error collector
    (`correspondence_collector`), left out if None. areas: the face areas (`face_areas`). capture_fps: frame IDs
    per second (eval_sequence's). out_dir: the run's output folder, for collectors that write files of their own.

    raft_check: also run the RAFT accuracy check (match/sequence_eval/flow_check.py, metrics.json's 'raft_check'
      section) on every face area, from the held-out cameras, at frame steps 1, 2 and 3; it passes or fails on the
      'skin' area at step 1. Off by default: per frame and frame step it adds a motion render and RAFT-large on the
      CPU per held-out camera.
    sliding: also run the sliding diagnostic (match/sequence_eval/sliding.py, metrics.json's 'sliding' section, and
      the per-texel sliding in out_dir/sliding_texels.npz): MATCH's rendered motion against RAFT on the held-out
      cameras' real footage, per pair, face area and texel. Off by default: per pair it adds two renders and
      RAFT-large on the CPU both ways per held-out camera. Its go condition (stage 2's gate) is judged against
      RAFT's error measured by the RAFT accuracy check when raft_check is on too, else against RAFT's round trip.
    clear_hotspot, hotspot_judgement: the researcher's judgement of the sliding heatmap, recorded in the go condition
      (SlidingDiagnostic); None until someone has looked at the maps.
    sliding_3d: also run the sliding diagnostic's 3D view (match/sequence_eval/sliding_3d.py, metrics.json's
      'sliding_3d' section, per-texel arrays and UV maps of the agreeing cameras and the 3D difference in out_dir):
      each texel's motion triangulated from the 12 input cameras' RAFT flow against MATCH's 3D motion. Off by default:
      per pair it adds a depth render and RAFT-large on the CPU both ways per input camera, and the triangulation.
    raft_check_3d: also run the 3D RAFT accuracy check (match/sequence_eval/flow_check_3d.py, metrics.json's
      'raft_check_3d' section) on every face area, at frame steps 1, 2 and 3: RAFT on MATCH's rendered input views,
      triangulated as the 3D view does it, against each texel's exact 3D motion. With sliding_3d on too, the 3D view
      reports its difference next to this error per area, on the texels triangulated in both. Off by default: per
      frame it adds a render, and per frame step RAFT-large on the CPU both ways per input camera and the
      triangulation.
    motion_smoothing: UV neighbourhood sizes n; the RAFT accuracy checks, the sliding diagnostic and its 3D view also
      score against MATCH's motion averaged over each texel's n x n UV neighbourhood (frame_pairs.uv_smoothed), so
      that texel-to-texel jitter, which RAFT's smooth flow can't follow, drops out of RAFT's measured error.
    raft_check_frame_steps: the frame steps the RAFT accuracy checks (2D and 3D) score; the gate is step 1.
    """
    image_quality = (seq_metrics.ImageMetrics() if plan.heldout_camera_ids
                     else seq_metrics.ImageQualityNotComputed(plan.fixed_view_camera))
    # RAFT for the temporal metrics runs on the CPU (~2.5 s per pair): the model still holds the GPU.
    # BlankViews: the frames whose inputs or held-out views include a blank image (#89)
    collectors = [image_quality, seq_metrics.TemporalMetrics(device='cpu'), seq_metrics.GeometricJitter(jitter_region),
                  seq_metrics.BlankViews()]
    if plan.heldout_camera_ids:
        # what the masked image quality is made of: the mask MATCH's Gaussians don't reach, and the quality where they do
        collectors.insert(1, seq_metrics.ImageCoverage())
    if correspondence is not None:
        collectors.append(correspondence)
    check = None
    if raft_check:
        if not plan.heldout_camera_ids:
            raise ValueError('The RAFT accuracy check scores the rendered video of the held-out cameras; this run has '
                             'no held-out cameras')
        check = flow_check.RaftAccuracyCheck(areas or [], gate_area='skin', capture_fps=capture_fps,
                                             frame_steps=raft_check_frame_steps, motion_smoothing=motion_smoothing)
        collectors.append(check)
    if sliding:
        if not plan.heldout_camera_ids:
            raise ValueError('The sliding diagnostic compares with the real footage of the held-out cameras; this run '
                             'has no held-out cameras')
        collectors.append(seq_sliding.SlidingDiagnostic(areas or [], out_dir=out_dir,
                                                        raft_error=check.gate if check else None,
                                                        clear_hotspot=clear_hotspot,
                                                        hotspot_judgement=hotspot_judgement,
                                                        motion_smoothing=motion_smoothing))
    check_3d = None
    if raft_check_3d:
        # Before the 3D view: it reads the check's error on each pair as soon as it scores the pair itself.
        check_3d = flow_check_3d.RaftAccuracyCheck3D(areas or [], capture_fps=capture_fps,
                                                     frame_steps=raft_check_frame_steps,
                                                     motion_smoothing=motion_smoothing)
        collectors.append(check_3d)
    if sliding_3d:
        collectors.append(seq_sliding_3d.Sliding3D(areas or [], out_dir=out_dir,
                                                   raft_error_3d=check_3d.texel_error if check_3d else None,
                                                   motion_smoothing=motion_smoothing))
    return collectors


def load_sequence(opt, heldout_camera_ids, fixed_view_input_camera=None):
    """Builds the dataset from the first val_loader_params entry and checks the held-out cameras on disk, or, in a
    flicker-only run, that the fixed-view input camera is an input on every frame.

    Raises HeldOutCameraError or FixedViewCameraError before the model is loaded.
    """
    params = opt.val_loader_params[0]
    dataset = data.get_dataset_cls(params['cls'])(**params['kwargs']['dataset_kwargs'])
    capture = single_capture(dataset)
    check_heldout_cameras(capture, heldout_camera_ids, frame_ids(capture))
    if fixed_view_input_camera is not None:
        check_fixed_view_input_camera(capture, fixed_view_input_camera, frame_ids(capture))
    return SequenceFrames(capture, heldout_camera_ids, fixed_view_input_camera)


@gin.configurable()
def build_predictor(runner, texture_filter_sigma: float = None, inference_mode: str = None
                    ) -> seq_predictors.FramePredictor:
    """How each frame's Gaussian texture is predicted.

    inference_mode: 'per_frame' (one forward pass per frame), or windowed inference on clips of
      `opt.clip_length` frames, keeping each frame from one window: 'sliding' (the window from one frame
      before it) or 'block' (non-overlapping windows); see match/sequence_eval/windows.py. None picks
      'sliding' for a temporal checkpoint (`opt.temporal`) and 'per_frame' otherwise. Windowed runs write
      an `inference` section (mode, and each frame's window start and slot) to metrics.json.
    texture_filter_sigma: if set, the per-frame textures are smoothed over time by a centred Gaussian of
      this width in frames (the temporal-filter baseline, match/sequence_eval/texture_filter.py); off by
      default. Per-frame inference of a per-frame checkpoint only.
    """
    opt = runner.opt
    mode = seq_predictors.resolve_inference_mode(opt.temporal, inference_mode)
    if texture_filter_sigma is not None and (opt.temporal or mode != 'per_frame'):
        raise ValueError('The texture filter is the baseline for per-frame MATCH: it cannot run on a temporal '
                         f'checkpoint or with windowed inference (temporal={opt.temporal}, inference_mode={mode!r})')
    if mode == 'per_frame':
        predictor = seq_predictors.PerFramePredictor(forward=seq_predictors.frame_forward(runner))
        if texture_filter_sigma is not None:
            predictor = seq_predictors.TextureFilterPredictor(predictor, sigma=texture_filter_sigma)
        return predictor
    return seq_predictors.WindowedPredictor(seq_predictors.clip_forward(runner), clip_length=opt.clip_length,
                                            mode=mode)


def load_batches(runner, sequence):
    """Yields the batch (B=1, on the runner's device) of every frame of the sequence, in order."""
    num_workers = runner.opt.val_loader_params[0]['kwargs']['dataloader_kwargs'].get('num_workers', 0)
    loader = torch.utils.data.DataLoader(sequence, batch_size=1, shuffle=False, num_workers=num_workers)
    for i, sample in enumerate(loader):
        batch = data_util.MatchBatch(sample)
        batch.to_device(runner.device)
        frame = batch['frame'][0]
        if frame != sequence.frame_ids[i]:
            raise FrameLoadError(f'Expected frame {sequence.frame_ids[i]} at position {i}, got {frame}')
        yield batch


def predicted_in_order(frames, frame_ids):
    """Passes the predictor's frames through, raising FrameLoadError unless they are exactly the sequence, in order."""
    n = 0
    for frame in frames:
        emitted = frame.batch['frame'][0]
        if n == len(frame_ids) or frame.frame_index != n or emitted != frame_ids[n]:
            expected = f'frame {frame_ids[n]} at position {n}' if n < len(frame_ids) else 'no more frames'
            raise FrameLoadError(f'The predictor emitted frame {emitted} at position {frame.frame_index}, '
                                 f'expected {expected}')
        yield frame
        n += 1
    if n != len(frame_ids):
        raise FrameLoadError(f'The predictor stopped after {n} of {len(frame_ids)} frames')


def run_frames(runner, plan, predictor, panels, collectors, video, preview):
    """Metrics and grid frames for every frame the predictor emits, in frame order. Returns the input camera IDs per frame.

    The predictor reads the frames' batches and may read several before it emits one. The preview gets the
    first grid frame of every source frame, so it shows each source frame exactly once.
    """
    sequence = plan.sequence
    input_cameras = {}
    with torch.autocast('cuda', dtype=torch.float16), torch.no_grad():
        frames = predicted_in_order(predictor.predict(load_batches(runner, sequence)), sequence.frame_ids)
        for predicted in tqdm.tqdm(frames, desc='Frames', total=len(sequence)):
            predicted = predicted.to(runner.device)
            i, batch = predicted.frame_index, predicted.batch
            input_cameras[batch['frame'][0]] = [str(c) for c in batch['camera'][0].tolist()]

            ctx = build_frame_context(runner, batch, predicted.gaussians, plan, frame_index=i)
            for collector in collectors:
                collector.add_frame(ctx)
            for k, grid in seq_panels.render_grid_frames(panels, ctx):
                video.write(k, grid)
                if k == ctx.output_frame_indices[0]:
                    preview.write(i, grid)
            del ctx, predicted, batch
    return input_cameras


def write_outputs(out_dir, video, preview, metrics, meter: seq_outputs.ResourceMeter = None):
    """Finishes the files of the run. Configs are copied at the start of the run. The plots and metrics.json come
    first, so the scores are kept if a video fails to encode (#79). With a meter, metrics.json gets the run's wall
    time and peak GPU memory up to here (video encoding not included)."""
    metrics['plots'] = seq_plots.write_metric_plots(out_dir, metrics)
    if meter is not None:
        metrics.update(meter.section())
    seq_outputs.write_metrics_json(out_dir, metrics)
    video.finish()
    preview.finish()


@gin.configurable()
def eval_sequence(opt: Options, out_dir: str = None, heldout_camera_ids: list = None, fps: int = 24,
                  capture_fps: int = None, preview_fps: int = 10, store_config_files: list = (),
                  fixed_view_input_camera: str = None):
    """Evaluates the pretrained model on every frame of the configured segment. See the module docstring.

    Set either heldout_camera_ids (the fixed view is the one closest to frontal) or, for a flicker-only run,
    fixed_view_input_camera (an input camera). capture_fps: frame IDs per second; read from the capture where its type
    knows it (Multiface), which a configured value must then agree with, else required (`resolve_capture_fps`).
    """
    if not out_dir:
        raise ValueError('eval_sequence.out_dir must be set in the config')
    heldout_camera_ids = [str(c) for c in heldout_camera_ids or []]
    if bool(heldout_camera_ids) == (fixed_view_input_camera is not None):
        raise ValueError('Set exactly one of eval_sequence.heldout_camera_ids and '
                         'eval_sequence.fixed_view_input_camera (the input camera of a flicker-only run), got '
                         f'{heldout_camera_ids} and {fixed_view_input_camera!r}')
    # wall time and peak GPU memory from here on (metrics.json's 'resources' section)
    meter = seq_outputs.ResourceMeter(torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    # fails before anything is loaded or written
    sequence = load_sequence(opt, heldout_camera_ids, fixed_view_input_camera)
    capture = sequence.capture
    capture_fps = resolve_capture_fps(capture, capture_fps)
    fixed_view_camera = (closest_to_frontal(capture, heldout_camera_ids) if heldout_camera_ids
                         else str(fixed_view_input_camera))
    plan = SequencePlan(sequence, schedule=seq_outputs.output_frame_schedule(sequence.frame_ids, fps, capture_fps),
                        fixed_view_camera=fixed_view_camera)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_outputs.copy_configs(out_dir, store_config_files)

    runner = MatchRunner(opt)
    runner.logger.info(f'Evaluating {len(sequence)} frames of {capture.dir} into [{out_dir}]')
    runner.val_loaders = []  # this run loads its own frames; accelerate_prepare only places the model
    runner.accelerate_prepare()
    runner.eval()

    panels = build_panels(plan, opt)
    model = runner.get_unwrapped_model()
    collectors = build_metric_collectors(plan, jitter_region(model), correspondence_collector(capture, model),
                                         areas=face_areas(model), capture_fps=capture_fps, out_dir=out_dir)
    video = seq_outputs.GridVideoWriter(out_dir, n_frames=plan.n_output_frames, fps=fps)
    preview = seq_outputs.GridVideoWriter(out_dir, n_frames=len(sequence), fps=preview_fps,
                                          name=seq_outputs.PREVIEW_VIDEO)
    predictor = build_predictor(runner)
    with meter.timed('frames'):
        input_cameras = run_frames(runner, plan, predictor, panels, collectors, video, preview)

    metrics = {
        'model': {'path': opt.load_pretrained_model, 'checkpoint': runner.pretrained_model_iter},
        'subject': capture.sid,
        'segments': segment_ids(capture),
        'frames': sequence.frame_ids,
        'heldout_cameras': heldout_camera_ids,
        'fixed_view_camera': plan.fixed_view_camera,
        'fixed_view_kind': 'input' if plan.fixed_view_is_input else 'heldout',
        'input_cameras': input_cameras,
        'video': {'file': seq_outputs.GRID_VIDEO, 'fps': fps, 'capture_fps': capture_fps,
                  'n_frames': plan.n_output_frames, 'panels': [p.label for p in panels]},
        'output_frames': [sequence.frame_ids[s] for s in plan.schedule],
        'preview': {'file': seq_outputs.PREVIEW_VIDEO, 'fps': preview_fps, 'n_frames': len(sequence),
                    'output_frames': list(sequence.frame_ids)},
    }
    with meter.timed('finish_metrics'):  # e.g. RAFT on the CPU for the temporal metrics
        finished = [(predictor, predictor.metrics())] + [(c, c.finish()) for c in collectors]
    for source, sections in finished:
        clash = set(sections) & set(metrics)
        if clash:
            raise KeyError(f'{type(source).__name__} returned metrics sections that already exist: {clash}')
        metrics.update(sections)
    write_outputs(out_dir, video, preview, metrics, meter)
    runner.logger.info(f'Wrote {out_dir / seq_outputs.GRID_VIDEO}, {out_dir / seq_outputs.PREVIEW_VIDEO}, '
                       f'{out_dir / seq_outputs.METRICS_JSON} and plots {metrics["plots"]}')
    runner.graceful_exit(0)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--gin_configs', action='append', default=[])
    parser.add_argument('--gin_bindings', action='append', default=[])
    FLAGS = parser.parse_args(argv)
    gin.parse_config_files_and_bindings(
        config_files=FLAGS.gin_configs, bindings=FLAGS.gin_bindings, skip_unknown=True)
    opt = Options()
    eval_sequence(opt, store_config_files=FLAGS.gin_configs)


if __name__ == '__main__':
    main()
