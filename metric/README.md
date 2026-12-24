# PhysForce Benchmark Evaluation

`metric/evaluate_ood.py` and `metric/evaluate_id.py` evaluate the 14 metrics reported in the paper across Force Alignment, Video Quality, and GT-based Physics Alignment.

| Entry point | Benchmark | Default metrics |
| --- | --- | --- |
| `evaluate_ood.py` | ForcePrompting OOD (305 point + 52 wind cases) | 5 Force Alignment + 5 Video Quality |
| `evaluate_id.py` | GT80 ID paired benchmark (80 cases) | 5 Force Alignment + 4 GT-based Physics Alignment (+ Pair Score) |

## Usage

Install the evaluation dependencies in a separate environment. Its `pyiqa` dependency uses full OpenCV and needs `libGL.so.1` on the host.

```bash
conda create -n physforce-eval python=3.11 -y
conda activate physforce-eval
python -m pip install -r metric/requirements.txt
python scripts/prepare_metric_assets.py
```

### Evaluate one generated video

Pass the generated video and the conditions used to produce it. For OOD, supply the force control and prompt:

```bash
python metric/evaluate_ood.py \
  --video outputs/result.mp4 --control-npz outputs/force.rgba.npz \
  --prompt "A ball rolls to the right across a table." \
  --output-dir outputs/ood_metrics
```

Use `--metrics force` to evaluate force alignment with just the video and control, or `--metrics quality` to evaluate video quality with just the video and prompt.

For GT80 ID, supply the force control and the matching ground-truth clip:

```bash
python metric/evaluate_id.py \
  --video generated.mp4 --control-npz force.rgba.npz --gt-video reference.mp4 \
  --output-dir outputs/id_metrics
```

### Evaluate a benchmark

Each case must have exactly one generated video. The evaluator rejects duplicate cases, multiple seed directories, and multiple MP4 files in a case's `gen/` directory before scoring. It computes every metric for a case from the same generated video, then averages cases with equal weight.

Run OOD evaluation:

```bash
python metric/evaluate_ood.py \
  --inference-root /path/to/ood_results \
  --output-dir /path/to/ood_metrics \
  --device cuda:0 --workers 16
```

Run ID evaluation:

```bash
python metric/evaluate_id.py \
  --inference-root /path/to/id_results \
  --output-dir /path/to/id_metrics \
  --workers 16
```

Dataset root defaults to `${PHYSFORCE_EVAL_ROOT:-data/PhysForce_dataset/eval}` and can be overridden with `--eval-root` or `--point-dataset`, `--wind-dataset`, and `--id-dataset`.

Example layout for batch inference:

```text
OOD_ROOT/{force_prompting_point,force_prompting_wind}/case_00000/seed_0000000007/gen/ep.mp4
ID_ROOT/cases/case_00000/seed_0000000007/gen/ep.mp4
```

Each case can also use `case_00000/gen/ep.mp4` directly. For OOD, run inference separately for the point and wind splits and pass `OOD_ROOT/force_prompting_point` or `OOD_ROOT/force_prompting_wind` as `--output-dir`. For ID, pass `ID_ROOT/cases`.

For custom inputs, use `--manifest samples.jsonl` with one row per case. Each row needs a unique `case_id`, one `video_path`, and the corresponding conditions (`control_npz` and `prompt` for full OOD, `control_npz` and `gt_path` for ID). Relative paths resolve from the manifest directory. An optional `seed` records how the video was generated.

GT80 evaluation requires exactly 81 generated frames at 24 FPS. The evaluator uses the first 81 frames of each 24 FPS ground-truth clip and rejects shorter ground truth or mismatched frame rates.

## Metric Definitions

| Group | JSON field | Display name / interpretation |
| --- | --- | --- |
| Force | `direction_cosine` | DCS ↑ |
| Force | `direction_accuracy_30` | DA@30° ↑ |
| Force | `direction_accuracy_45` | DA@45° ↑ |
| Force | `motion_response` | MRR ↑ |
| Force | `roi_motion_magnitude` | RMM ↑ |
| OOD Quality | `CLIP_T` | CLIP-T ↑ |
| OOD Quality | `PickScore` | PickScore ↑ |
| OOD Quality | `MotionSmoothness` | Motion Smoothness ↑ |
| OOD Quality | `AestheticQuality` | Aesthetic Quality ↑ |
| OOD Quality | `ImagingQuality` | Imaging Quality ↑ |
| ID Physics | `spatial_iou` | Spatial IoU ↑ |
| ID Physics | `spatiotemporal_iou` | ST-IoU ↑ |
| ID Physics | `weighted_spatial_iou` | Weighted IoU ↑ |
| ID Physics | `mse` | MSE ↓ |

## Sharded Execution

Use `--num-shards N --shard-index k` to parallelize across GPUs or workers, then merge shard outputs:

```bash
python metric/evaluate_ood.py --merge-results /path/to/shard_* --output-dir /path/to/merged
python metric/evaluate_id.py --merge-results /path/to/shard_* --output-dir /path/to/merged
```
