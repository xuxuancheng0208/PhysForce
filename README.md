<p align="center">
  <img src="assets/title.png" width="100%" alt="PhysForce">
</p>

<h1 align="center">PhysForce: Physics-aware Force Control for Interactive Video World Model</h1>

## <div align="center">🎈 **ICLR 2027** 🎈</div>

<p align="center">
  <a href="https://xuxuancheng0208.github.io/">Xuancheng Xu</a><sup>1</sup> ·
  <a href="https://jeffwang987.github.io/">Xiaofeng Wang</a><sup>2,3</sup> ·
  Yue Ma<sup>3</sup> ·
  <a href="https://www.zhengzhu.net/">Zheng Zhu</a><sup>2,†</sup> ·
  <a href="https://www.scholat.com/bkbao.en">Bing-Kun Bao</a><sup>4,†</sup>
</p>

<p align="center">
  <sup>1</sup>Nanjing University of Posts and Telecommunications ·
  <sup>2</sup>GigaAI ·
  <sup>3</sup>Tsinghua University ·
  <sup>4</sup>Hefei University of Technology<br>
  <sup>†</sup> Corresponding authors
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.27164"><img src="https://img.shields.io/badge/arXiv-2611.27164-B31B1B?logo=arxiv&amp;logoColor=white" alt="Paper on arXiv"></a>
  <a href="https://xuxuancheng0208.github.io/PhysForce_page/"><img src="https://img.shields.io/badge/Project-Page-2563EB?logo=githubpages&amp;logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/XuanchengXu/PhysForce-ckpt"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&amp;logoColor=FFD21E" alt="Weights on Hugging Face"></a>
</p>

## Abstract

<p align="center">
  <img src="assets/abstract.png" width="100%" alt="PhysForce teaser showing point-force, wind, and multi-force generation">
</p>

Interactive video world models aim to predict how visual environments evolve in response to user interventions, including physically consistent state changes induced by applied forces. Existing methods often represent forces as motion trajectories, which may introduce inappropriate motion priors, causing the model to over-rely on encoded displacement patterns. More fundamentally, the model’s internal representations do not reliably localize force-induced state changes, making it difficult to associate applied forces with their resulting physical responses. Also, limited force-annotated data make it difficult to produce physically consistent and temporally stable predictions in unseen scenarios.

To address these limitations, we propose PhysForce, a two-stage framework that integrates supervised fine-tuning and reinforcement learning through three complementary components. During supervised fine-tuning, (1) the Latent Force Intervention Encoder maps force location, direction, and magnitude into the video latent space without exposing future motion; and (2) the Physics Attribution Network associates force interventions with localized changes in the latent state, strengthening the learning of physical responses to applied forces. During reinforcement learning, (3) Physics-Aware Reinforcement Learning uses self-supervised rewards on out-of-distribution videos to improve physical consistency and generalization. Extensive experiments show that PhysForce improves force responsiveness, physical consistency, and generalization, demonstrating its effectiveness for interactive video world models.

## Pipeline

<p align="center">
  <img src="assets/pipeline.png" width="100%" alt="PhysForce two-stage training pipeline">
</p>

## Quick Start

Run the commands from the PhysForce directory on Linux x86-64 with an NVIDIA GPU and a driver that supports CUDA 12.8. The model downloads below take about 35 GB.

```bash
conda create -n physforce python=3.11 -y
conda activate physforce
python -m pip install -r requirements.txt

hf download alibaba-pai/Wan2.2-Fun-5B-Control --local-dir models/Wan2.2-Fun-5B-Control
hf download XuanchengXu/PhysForce-ckpt --local-dir checkpoints
```

## Inference

Save your input image as `first_frame.png`. This example applies a rightward push at `(416, 240)` on the resized `832×480` image. Set `--point` to the object you want to push and write a prompt for your scene.

```bash
python scripts/build_force_control.py single \
  --point 416 240 --angle-deg 0 --strength 0.6 --frames 49 \
  --output outputs/force.rgba.npz

CUDA_VISIBLE_DEVICES=0 python infer.py \
  --base-model-dir models/Wan2.2-Fun-5B-Control \
  --stage1-dir checkpoints/Stage1 --stage2-dir checkpoints/Stage2 \
  --image first_frame.png --prompt "A ball rolls to the right across a table." \
  --control-rgba outputs/force.rgba.npz --output outputs/result.mp4
```

The video is saved to `outputs/result.mp4`. Omit `--stage2-dir` to run Stage 1 alone. For wind, generate the control with `--spatial-type global` in place of `--point 416 240`.

## Training

Use a prepared training dataset and set its absolute path below. The expected subdirectories are listed in the [Stage 1](configs/stage1_lfie_pan_lora.yaml) and [Stage 2](configs/stage2_parl.yaml) configs.

```bash
export PHYSFORCE_DATA_ROOT=/absolute/path/to/dataset
export PHYSFORCE_MODEL_ROOT="$PWD/models"
export PHYSFORCE_OUTPUT_ROOT="$PWD/outputs"
export PHYSFORCE_CACHE_ROOT="$PWD/cache"
export PHYSFORCE_INIT_DIT="$PWD/checkpoints/Stage1/main_dit_step4600.safetensors"
```

### Stage 1 · Supervised fine-tuning

```bash
WANDB_MODE=offline CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train_stage1.sh
```

Stage 1 trains LFIE, PAN, and DiT LoRA for 4,600 steps and saves them under `outputs/stage1/run-*/`.

### Stage 2 · Physics-aware reinforcement learning

Stage 2 uses six GPUs for training and two for the reward servers. Install the reward environment once. Its OpenCV dependency requires `libGL.so.1` on the host.

```bash
conda create -n physforce-reward python=3.11 -y
conda run -n physforce-reward python -m pip install -r requirements-reward.txt
export WMREWARD_PYTHON="$(conda run -n physforce-reward python -c 'import sys; print(sys.executable)')"
```

<details>
<summary>Download the Stage 2 reward assets</summary>

```bash
download() { curl -fL --retry 3 --create-dirs "$1" -o "$2"; }

download https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt models/VJEPA2.1/vjepa2_1_vitg_384.pt
download https://huggingface.co/lalala125/AMT/resolve/main/amt-s.pth cache/vbench/amt_model/amt-s.pth
download https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/main/sa_0_4_vit_l_14_linear.pth cache/vbench/aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth
download https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt cache/clip/ViT-L-14.pt
download https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt cache/vbench/clip_model/ViT-B-32.pt
download https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth cache/vbench/dino_model/dino_vitbase16_pretrain.pth
git clone --depth 1 https://github.com/facebookresearch/dino.git cache/vbench/dino_model/facebookresearch_dino_main
download https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip cache/vbench/raft_model/models.zip
unzip -n cache/vbench/raft_model/models.zip -d cache/vbench/raft_model
download https://github.com/chaofengc/IQA-PyTorch/releases/download/v0.1-weights/musiq_spaq_ckpt-358bb6af.pth cache/vbench/pyiqa_model/musiq_spaq_ckpt-358bb6af.pth
```

If the reward files are already on your machine, point the variables in [`env.example`](env.example) at them.

</details>

Set the Stage 1 weights. These paths use the released checkpoint.

```bash
export PHYSFORCE_SFT_LORA="$PWD/checkpoints/Stage1/dit_lora_step4600.safetensors"
export PHYSFORCE_SFT_ADAPTER="$PWD/checkpoints/Stage1/rgba_control_adapter_step4600.pt"
export PHYSFORCE_PAN_HEAD="$PWD/checkpoints/Stage1/force_attr_head_step4600.pt"
```

<details>
<summary>Use your own Stage 1 run</summary>

Before launching Stage 2, point all three paths at the same Stage 1 step. Use the same `PHYSFORCE_INIT_DIT` as in your Stage 1 run.

```bash
S1_RUN=/absolute/path/to/outputs/stage1/run-YYYYMMDDHHMMSS
export PHYSFORCE_SFT_LORA="$S1_RUN/step-4600.safetensors"
export PHYSFORCE_SFT_ADAPTER="$S1_RUN/extra_modules/rgba_control_adapter/step-4600.pt"
export PHYSFORCE_PAN_HEAD="$S1_RUN/extra_modules/force_attr_head/step-4600.pt"
```

For inference with these weights, pass `--stage1-dir "$S1_RUN" --force-base-checkpoint "$PHYSFORCE_INIT_DIT"` and pair them with the Stage 2 checkpoint trained from that run.

</details>

Launch Stage 2. The script starts both reward servers.

```bash
PHYSFORCE_WANDB_MODE_OVERRIDE=offline CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  WMREWARD_GPU_A=6 WMREWARD_GPU_B=7 bash scripts/train_stage2.sh
```

Stage 2 stops at step 55. To use a trained checkpoint for inference, set `--stage2-dir` to `outputs/stage2/run-…/checkpoint-00000055`. Prefix either training command with `VALIDATE_ONLY=1` to check your paths and data before launching.

## Citation

```bibtex
@article{xu2026physforce,
  title={PhysForce: Physics-aware Force Control for Interactive Video World Model},
  author={Xu, Xuancheng and Wang, Xiaofeng and Ma, Yue and Zhu, Zheng and Bao, Bing-Kun},
  journal={arXiv preprint arXiv:2611.27164},
  year={2026}
}
```
