# PhysForce Evaluation

Both benchmarks use **one generated video per case**. The evaluator computes every requested metric on that video and gives each case equal weight in the overall score.

| Benchmark | Cases | Evaluator | Metrics |
| --- | ---: | --- | --- |
| ForcePrompting OOD | 357 (305 point, 52 wind) | [`evaluate_ood.py`](evaluate_ood.py) | Force alignment and video quality |
| GT80 ID | 80 | [`evaluate_id.py`](evaluate_id.py) | Force alignment and physics alignment against ground truth |

## Setup

Run the commands below from the repository root in a separate evaluation environment. On Linux, the OpenCV package used by `pyiqa` requires `libGL.so.1`.

```bash
conda create -n physforce-eval python=3.11 -y
conda activate physforce-eval
python -m pip install -r metric/requirements.txt
```

For OOD video quality metrics, download the model weights once. The script saves them to `cache/metric_assets/` by default. Set `PHYSFORCE_METRIC_ASSET_ROOT` to use a different directory for both download and evaluation.

```bash
python scripts/prepare_metric_assets.py
```

## Evaluate a single video

### ForcePrompting OOD

This example uses the video, force control, and prompt from the [inference example](../README.md#inference).

```bash
python metric/evaluate_ood.py \
  --video outputs/result.mp4 \
  --control-npz outputs/force.rgba.npz \
  --prompt "A ball rolls to the right across a table." \
  --output-dir outputs/ood_metrics
```

| OOD option | Inputs in addition to `--video` | What it measures |
| --- | --- | --- |
| `--metrics all` (default) | `--control-npz` and `--prompt` | Force alignment and video quality |
| `--metrics force` | `--control-npz` | Force alignment |
| `--metrics quality` | `--prompt` | Video quality |

### GT80 ID

The generated video must contain **exactly 81 frames at 24 fps**. The evaluator pairs these frames with the first 81 frames of the 24 fps ground-truth clip. When generating a single GT80 video with `infer.py`, pass `--frames 81 --fps 24`.

```bash
python metric/evaluate_id.py \
  --video generated.mp4 \
  --control-npz force.rgba.npz \
  --gt-video reference.mp4 \
  --output-dir outputs/id_metrics
```

## Evaluate a benchmark

### Dataset and generated videos

The evaluator matches each case number to an entry in the split's `labels/data.pkl`. The dataset root defaults to `data/PhysForce_dataset/eval`. Override it with `--eval-root` or `PHYSFORCE_EVAL_ROOT`.

| Split | Dataset directory under the evaluation root | Output directory for [`infer.py`](../infer.py) |
| --- | --- | --- |
| OOD point force | `ood/force_prompting/point_force` | `outputs/ood/force_prompting_point` |
| OOD wind force | `ood/force_prompting/wind_force` | `outputs/ood/force_prompting_wind` |
| ID | `id/PhysIQ_GT_80` | `outputs/id/cases` |

Run inference separately for each split. Use `--point-dataset`, `--wind-dataset`, or `--id-dataset` to override individual dataset paths during evaluation.

These paths show the first case in each split with the default inference seed of `42`.

```text
outputs/ood/force_prompting_point/case_00000/seed_0000000042/gen/ep.mp4
outputs/ood/force_prompting_wind/case_00000/seed_0000000042/gen/ep.mp4
outputs/id/cases/case_00000/seed_0000000042/gen/ep.mp4
```

You can also place the MP4 directly in `case_00000/gen/`. Use one layout per case. The evaluator rejects duplicate cases, multiple seed directories, and multiple MP4 files in the same `gen/` directory.

### Run evaluation

```bash
python metric/evaluate_ood.py \
  --inference-root outputs/ood \
  --output-dir outputs/ood_benchmark \
  --device cuda:0 --workers 16

python metric/evaluate_id.py \
  --inference-root outputs/id \
  --output-dir outputs/id_benchmark \
  --workers 16
```

Add `--prepare-only` to validate the input paths and inspect `prepared_manifest.jsonl` before loading any models. To resume an interrupted run, repeat the command with `--resume` and the same output directory. The evaluator checks that the inputs, evaluation code, and metric settings match the original run.

### Custom datasets

Use `--manifest samples.jsonl` in place of `--inference-root`. Give each case a unique `case_id` and one `video_path`. Paths are relative to the manifest's directory. Each line contains one JSON object, as in this OOD example.

```json
{"case_id":"ball_01","video_path":"ball.mp4","control_npz":"ball.rgba.npz","prompt":"A ball rolls to the right across a table."}
```

For ID, provide `gt_path` in place of `prompt`. The optional `seed` field records the generation seed.

### Parallel evaluation

Split cases across workers with `--num-shards N` and `--shard-index k`, where `k` runs from `0` to `N - 1`. Give each shard its own output directory. Once all shards finish, merge them into a separate directory using the same evaluator.

```bash
python metric/evaluate_ood.py --merge-results outputs/ood_shard_* --output-dir outputs/ood_merged
python metric/evaluate_id.py --merge-results outputs/id_shard_* --output-dir outputs/id_merged
```

## Results

| File in `--output-dir` | Contents |
| --- | --- |
| `summary.md` | Overall and per-subset scores rounded to three decimal places |
| `summary.json` | Full-precision scores under `protocols.single_seed.overall` and `protocols.single_seed.by_subset` |
| `per_video.csv`, `per_video.jsonl` | One row per case with the video path and individual scores |

## Metrics

The two benchmarks cover the 14 metrics reported in the paper. ↑ means higher is better, and ↓ means lower is better.

### Force alignment · OOD and ID

By default, the evaluator estimates motion direction from the first 16 consecutive frame pairs. It measures motion magnitude over all frame pairs in the evaluation window.

| Metric | JSON field | Definition |
| --- | --- | --- |
| DCS ↑ | `direction_cosine` | Cosine similarity between the estimated motion direction and the applied force direction |
| DA@30° ↑ | `direction_accuracy_30` | Fraction of cases with angular error ≤ 30° |
| DA@45° ↑ | `direction_accuracy_45` | Fraction of cases with angular error ≤ 45° |
| MRR ↑ | `motion_response` | Fraction of cases where RMM reaches the response threshold (default 0.35 pixels per frame) |
| RMM ↑ | `roi_motion_magnitude` | Mean optical flow magnitude in the region of interest, in pixels per frame |

### Video quality · OOD

| Metric | JSON field | Definition |
| --- | --- | --- |
| CLIP-T ↑ | `CLIP_T` | Mean CLIP cosine similarity between the prompt and each frame |
| PickScore ↑ | `PickScore` | Mean PickScore across all frames for the given prompt |
| Motion Smoothness ↑ | `MotionSmoothness` | Agreement between actual frames and frames interpolated from their neighbors |
| Aesthetic Quality ↑ | `AestheticQuality` | Mean VBench aesthetic score multiplied by 100 |
| Imaging Quality ↑ | `ImagingQuality` | Mean MUSIQ image quality score across frames |

### Physics alignment · ID

The evaluator compares generated and ground-truth frames and motion masks at one quarter of the ground-truth width and height.

| Metric | JSON field | Definition |
| --- | --- | --- |
| Spatial IoU ↑ | `spatial_iou` | Intersection over union of the regions that move at least once during each clip |
| ST-IoU ↑ | `spatiotemporal_iou` | Mean framewise intersection over union of the motion masks |
| Weighted IoU ↑ | `weighted_spatial_iou` | Spatial IoU weighted by how often each pixel moves |
| MSE ↓ | `mse` | Mean squared error between corresponding frames with pixel values scaled to [0, 1] |

The ID evaluator also reports **Pair Score** (`physics_pair_score`), the mean of the three IoUs minus MSE.
