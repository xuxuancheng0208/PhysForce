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

Run OOD evaluation:

```bash
python metric/evaluate_ood.py \
  --inference-root /path/to/ood_results \
  --output-dir /path/to/ood_metrics \
  --device cuda:0 --workers 16 --expected-seeds 1
```

Run ID evaluation:

```bash
python metric/evaluate_id.py \
  --inference-root /path/to/id_results \
  --output-dir /path/to/id_metrics \
  --workers 16 --expected-seeds 1
```

Dataset root defaults to `${PHYSFORCE_EVAL_ROOT:-data/PhysForce_dataset/eval}` and can be overridden with `--eval-root` or `--point-dataset`, `--wind-dataset`, and `--id-dataset`.

Expected generated-video layout:

```text
OOD_ROOT/{force_prompting_point,force_prompting_wind}/case_00000/seed_0000000007/gen/ep.mp4
ID_ROOT/cases/case_00000/seed_0000000007/gen/ep.mp4
```

For OOD, run inference separately for the point and wind splits and pass `OOD_ROOT/force_prompting_point` or `OOD_ROOT/force_prompting_wind` as `--output-dir`. For ID, pass `ID_ROOT/cases`.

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
