import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import json
import re
import torch, os, argparse, accelerate, warnings
from datetime import datetime
from datetime import timedelta
import torch.nn.functional as F
import numpy as np
from PIL import Image
from safetensors import safe_open
from diffsynth.core import load_state_dict
from diffsynth.core.data.giga_basemodel_dataset_ctrl import GigaBaseModelDatasetCtrl
from diffsynth.core.data.operators import LoadVideo, LoadAudio, ImageCropAndResize, ToAbsolutePath
from diffsynth.pipelines.wan_video import (
    WanVideoPipeline,
    ModelConfig,
    RGBAControlLatentAdapter,
)
from diffsynth.diffusion import *
from physforce.models.pan import ForceAttributeHead
from physforce.models.lfie_ablation import ForceCrossInjection
from physforce.config import load_training_config
import accelerate
import random
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def video_to_sobel_edges(pixel_values: torch.Tensor) -> torch.Tensor:
    gray = (
        0.299 * pixel_values[:, 0:1]
        + 0.587 * pixel_values[:, 1:2]
        + 0.114 * pixel_values[:, 2:3]
    )
    b, _, t, h, w = gray.shape
    gray_2d = gray.permute(0, 2, 1, 3, 4).reshape(b * t, 1, h, w)
    sobel_x = torch.tensor(
        [[[-1, 0, 1],
          [-2, 0, 2],
          [-1, 0, 1]]],
        dtype=gray_2d.dtype,
        device=gray_2d.device,
    ).unsqueeze(0)
    sobel_y = torch.tensor(
        [[[-1, -2, -1],
          [ 0,  0,  0],
          [ 1,  2,  1]]],
        dtype=gray_2d.dtype,
        device=gray_2d.device,
    ).unsqueeze(0)
    grad_x = F.conv2d(gray_2d, sobel_x, padding=1)
    grad_y = F.conv2d(gray_2d, sobel_y, padding=1)
    edge = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)
    edge = edge / (edge.amax(dim=(2, 3), keepdim=True) + 1e-6)
    edge = edge * 2.0 - 1.0
    edge = edge.reshape(b, t, 1, h, w).permute(0, 2, 1, 3, 4)
    edge = edge.repeat(1, 3, 1, 1, 1)
    return edge


def pil_list_to_bctHW(frames: list) -> torch.Tensor:
    arr = np.stack([np.array(f.convert("RGB")).astype(np.float32) for f in frames], axis=0)
    tensor = torch.from_numpy(arr).permute(3, 0, 1, 2)
    tensor = tensor / 127.5 - 1.0
    return tensor.unsqueeze(0)


def tensor_bctHW_to_pil_list(tensor: torch.Tensor) -> list:
    tensor = tensor[0].permute(1, 2, 3, 0)
    tensor = ((tensor.clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).cpu().numpy()
    return [Image.fromarray(frame) for frame in tensor]

def is_main_process():
    return int(os.environ.get("LOCAL_RANK", -1)) in [-1, 0]


def _resolve_stage1_checkpoint(value, finetune_mode):
    path = Path(value).expanduser()
    if path.is_file() and path.suffix == ".safetensors":
        return str(path.resolve())
    if not path.is_dir():
        raise FileNotFoundError(f"Expected a Stage 1 .safetensors file or directory: {path}")

    files = [candidate for candidate in path.glob("*.safetensors") if candidate.is_file()]
    published = r"dit_lora_step(\d+)" if finetune_mode == "lora" else r"main_dit_step(\d+)"
    for pattern in (r"step-(\d+)", r"epoch-(\d+)", published):
        numbered = [
            (int(match[1]), candidate)
            for candidate in files
            if (match := re.fullmatch(pattern, candidate.stem))
        ]
        if numbered:
            return str(max(numbered)[1].resolve())
    if finetune_mode == "lora" and (path / "sft_lora.safetensors").is_file():
        return str((path / "sft_lora.safetensors").resolve())
    if len(files) == 1:
        return str(files[0].resolve())
    if not files:
        raise FileNotFoundError(f"No Stage 1 checkpoint found in {path}")
    raise ValueError(f"Choose a specific Stage 1 checkpoint in {path}")


def _load_stage1_extra(module, name, resume_checkpoint, explicit_path=None):
    if explicit_path is not None:
        source = Path(explicit_path).expanduser()
        state = load_state_dict(str(source))
    elif resume_checkpoint is not None:
        checkpoint = Path(resume_checkpoint)
        sources = [checkpoint.parent / "extra_modules" / name / f"{checkpoint.stem}.pt"]
        match = re.fullmatch(r"(?:dit_lora|main_dit)_step(\d+)", checkpoint.stem)
        if match:
            sources.append(checkpoint.parent / f"{name}_step{match[1]}.pt")
        elif checkpoint.stem == "sft_lora":
            sources.append(checkpoint.parent / f"{name}.pt")
        source = next((candidate for candidate in sources if candidate.is_file()), None)
        if source is not None:
            state = load_state_dict(str(source))
        else:
            prefixes = (f"pipe.{name}.", f"pipe.dit.{name}.", f"{name}.")
            source = checkpoint
            with safe_open(str(checkpoint), framework="pt", device="cpu") as bundle:
                state = {}
                for key in bundle.keys():
                    normalized = key.removeprefix("module.")
                    for prefix in prefixes:
                        if normalized.startswith(prefix):
                            state[normalized[len(prefix):]] = bundle.get_tensor(key)
                            break
            if not state:
                raise FileNotFoundError(
                    f"No {name} weights for {checkpoint}. "
                    f"Expected matching sidecar {sources[0]} or bundled tensors."
                )
    else:
        return False
    module.load_state_dict(state, strict=True)
    if is_main_process():
        print(f"Loaded {name} checkpoint: {source}", flush=True)
    return True


class WanTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None, resume_from_path=None,
        tokenizer_path=None, audio_processor_path=None,
        trainable_models=None,
        finetune_mode="auto",
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        device="cpu",
        task="sft",
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        no_control_prob=0,
        no_image_prob=0,
        no_prompt_prob=0,
        enable_rgba_control=False,
        rgba_control_hidden_dim=32,
        rgba_control_latent_channels=16,
        rgba_control_input_channels=4,
        rgba_control_adapter_resume_path=None,
        enable_force_attr=False,
        force_attr_k=2,
        force_attr_lambda=0.1,
        force_attr_direction_lambda=0.0,
        force_attr_direction_radius=2,
        force_attr_direction_temperature=0.07,
        force_attr_direction_magnitude_lambda=0.5,
        force_attr_hidden_dim=64,
        force_attr_in_channels=16,
        force_attr_top_quantile=0.8,
        force_attr_binary_lambda=0.0,
        force_attr_loss_type="l1",
        force_attr_mask_threshold=0.5,
        force_attr_vis_threshold=0.5,
        force_attr_detach_main=True,
        force_attr_use_force_condition=False,
        force_attr_only_control=False,
        enable_direct_delta_loss=False,
        direct_delta_k=1,
        direct_delta_lambda=0.02,
        direct_delta_loss_type="l1",
        enable_wan_move=False,
        main_dit_resume_path=None,
        force_attr_resume_path=None,
        lfie_representation="factorized",
        lfie_branch="dual",
        lfie_injection="concat",
    ):
        super().__init__()

        def _normalize_optional_path(path_value):
            if not isinstance(path_value, str):
                return path_value, False
            normalized = path_value.strip()
            if normalized.lower() in {"", "none", "null", "~"}:
                return None, True
            return normalized, False

        requested_finetune_mode = str(finetune_mode).strip().lower()
        if requested_finetune_mode not in {"auto", "full", "lora"}:
            raise ValueError(
                "finetune_mode must be one of: auto, full, lora; got "
                f"{finetune_mode!r}"
            )
        if requested_finetune_mode == "auto":
            finetune_mode = "lora" if lora_base_model is not None else "full"
        else:
            finetune_mode = requested_finetune_mode

        if finetune_mode == "lora":
            if isinstance(trainable_models, str) and trainable_models.strip():
                raise ValueError(
                    "finetune_mode=lora requires trainable_models to be empty/null; "
                    "otherwise the full DiT would also be trainable."
                )
            if lora_base_model is None:
                lora_base_model = "dit"
        elif requested_finetune_mode == "full" and lora_base_model is not None:
            raise ValueError(
                "finetune_mode=full cannot be combined with lora_base_model. "
                "Use finetune_mode=lora or remove the LoRA settings."
            )

        resume_from_path, _ = _normalize_optional_path(resume_from_path)
        main_dit_resume_path, _ = _normalize_optional_path(main_dit_resume_path)
        lora_checkpoint, _ = _normalize_optional_path(lora_checkpoint)
        force_attr_resume_path, force_attr_resume_explicit_none = _normalize_optional_path(force_attr_resume_path)
        (
            rgba_control_adapter_resume_path,
            rgba_adapter_resume_explicit_none,
        ) = _normalize_optional_path(rgba_control_adapter_resume_path)

        resume_checkpoint = None
        if resume_from_path is not None:
            resume_checkpoint = _resolve_stage1_checkpoint(resume_from_path, finetune_mode)
            if finetune_mode == "lora":
                if lora_checkpoint is None:
                    lora_checkpoint = resume_checkpoint
                else:
                    resume_checkpoint = _resolve_stage1_checkpoint(lora_checkpoint, finetune_mode)
                    lora_checkpoint = resume_checkpoint
            if is_main_process():
                print(f"Warm-starting Stage 1 weights from {resume_checkpoint}", flush=True)
        if not use_gradient_checkpointing:
            warnings.warn("Gradient checkpointing is detected as disabled. To prevent out-of-memory errors, the training framework will forcibly enable gradient checkpointing.")
            use_gradient_checkpointing = True
        
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, None, fp8_models=fp8_models, offload_models=offload_models, device=device)
        default_local_tokenizer = os.environ.get("PHYSFORCE_TOKENIZER", "models/Wan2.2-Fun-5B-Control/google/umt5-xxl")
        if isinstance(tokenizer_path, str) and len(tokenizer_path.strip()) > 0:
            tokenizer_config = ModelConfig(path=tokenizer_path.strip(), skip_download=True)
        elif os.path.isdir(default_local_tokenizer):
            tokenizer_config = ModelConfig(path=default_local_tokenizer, skip_download=True)
            if is_main_process():
                print(f"ℹ️ tokenizer_path not provided, use local tokenizer: {default_local_tokenizer}")
        else:
            tokenizer_config = ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="google/umt5-xxl/")
        audio_processor_config = self.parse_path_or_model_id(audio_processor_path)
        self.pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config, audio_processor_config=audio_processor_config,redirect_common_files=False)
        self.pipe.wan_move_enabled = bool(enable_wan_move)
        if lfie_representation not in {"factorized", "vector"}:
            raise ValueError("Invalid LFIE representation")
        if lfie_branch not in {"dual", "adapter_only"}:
            raise ValueError("Invalid LFIE branch")
        if lfie_injection not in {"concat", "cross_attention"}:
            raise ValueError("Invalid LFIE injection")
        self.pipe.lfie_representation = lfie_representation
        self.pipe.lfie_branch = lfie_branch
        self.pipe.lfie_injection = lfie_injection

        if main_dit_resume_path is not None:
            if not os.path.exists(main_dit_resume_path):
                raise FileNotFoundError(f"main_dit_resume_path not found: {main_dit_resume_path}")
            state_dict = load_state_dict(main_dit_resume_path)
            missing, unexpected = self.pipe.dit.load_state_dict(state_dict, strict=False)
            if is_main_process():
                print(f"✅ loaded main DiT checkpoint before LoRA injection: {main_dit_resume_path}")
                print(f"   missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")

        if resume_checkpoint is not None and finetune_mode == "full":
            state_dict = load_state_dict(resume_checkpoint)
            dit_weights = {}
            for key, value in state_dict.items():
                key = key.removeprefix("module.").removeprefix("pipe.dit.").removeprefix("pipe.")
                if not key.startswith(("rgba_control_adapter.", "force_attr_head.", "force_cross_adapter.")):
                    dit_weights[key] = value
            self.pipe.dit.load_state_dict(dit_weights, strict=True)

        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model)
        
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            task=task,
        )

        if finetune_mode == "lora" and not task.endswith(":data_process"):
            lora_model = getattr(self.pipe, lora_base_model)
            trainable_lora_names = [
                name for name, param in lora_model.named_parameters()
                if param.requires_grad
            ]
            if not trainable_lora_names:
                raise RuntimeError("LoRA mode did not create any trainable parameters.")
            unexpected_trainable = [
                name for name in trainable_lora_names if ".lora_" not in name
            ]
            if unexpected_trainable:
                preview = ", ".join(unexpected_trainable[:8])
                raise RuntimeError(
                    "LoRA mode unexpectedly left base DiT parameters trainable: "
                    f"{preview}"
                )
            if is_main_process():
                trainable_count = sum(
                    param.numel() for param in lora_model.parameters()
                    if param.requires_grad
                )
                print(
                    f"✅ LoRA-only DiT training enabled: {len(trainable_lora_names)} "
                    f"tensors / {trainable_count:,} parameters"
                )
        
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        self.finetune_mode = finetune_mode
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "direct_distill:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
        }
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        self.no_control_prob = no_control_prob
        self.no_image_prob = no_image_prob
        self.no_prompt_prob= no_prompt_prob
        self.extra_ckpt_modules = {}
        self.enable_force_attr = bool(enable_force_attr)
        self.force_attr_k = int(force_attr_k)
        self.force_attr_lambda = float(force_attr_lambda)
        self.force_attr_direction_lambda = float(force_attr_direction_lambda)
        self.force_attr_direction_radius = int(force_attr_direction_radius)
        self.force_attr_direction_temperature = float(force_attr_direction_temperature)
        self.force_attr_direction_magnitude_lambda = float(force_attr_direction_magnitude_lambda)
        self.force_attr_top_quantile = float(force_attr_top_quantile)
        self.force_attr_binary_lambda = float(force_attr_binary_lambda)
        self.force_attr_loss_type = str(force_attr_loss_type).lower()
        self.force_attr_mask_threshold = float(force_attr_mask_threshold)
        self.force_attr_vis_threshold = float(force_attr_vis_threshold)
        self.force_attr_detach_main = bool(force_attr_detach_main)
        self.force_attr_use_force_condition = bool(force_attr_use_force_condition)
        self.force_attr_only_control = bool(force_attr_only_control)
        self.pipe.force_attr_only_control = self.force_attr_only_control
        self.enable_direct_delta_loss = bool(enable_direct_delta_loss)
        self.direct_delta_k = int(direct_delta_k)
        self.direct_delta_lambda = float(direct_delta_lambda)
        self.direct_delta_loss_type = str(direct_delta_loss_type).lower()
        if self.enable_direct_delta_loss and self.enable_force_attr:
            raise ValueError(
                "Direct-delta ablation and PAN attribution cannot be enabled "
                "in the same run."
            )
        if self.direct_delta_k < 1:
            raise ValueError("direct_delta_k must be >= 1")
        if self.direct_delta_lambda < 0:
            raise ValueError("direct_delta_lambda must be >= 0")
        if self.direct_delta_loss_type not in {"l1", "mse"}:
            raise ValueError(
                "direct_delta_loss_type must be 'l1' or 'mse', got "
                f"{self.direct_delta_loss_type!r}"
            )
        self.pipe.direct_delta_enabled = self.enable_direct_delta_loss
        self.pipe.direct_delta_k = self.direct_delta_k
        self.pipe.direct_delta_lambda = self.direct_delta_lambda
        self.pipe.direct_delta_loss_type = self.direct_delta_loss_type
        self.enable_rgba_control = bool(enable_rgba_control)
        self.enable_wan_move = bool(enable_wan_move)

        if self.enable_wan_move:
            patch_volume = int(np.prod(self.pipe.dit.patch_size))
            output_channels = int(self.pipe.dit.head.head.out_features) // patch_volume
            if output_channels != 48:
                raise ValueError(
                    "Wan-Move 5B mode requires the Wan2.2 48-channel VAE/DiT, "
                    f"but detected {output_channels} output channels."
                )
            condition_channels = int(self.pipe.dit.in_dim) - 48
            if condition_channels < 52:
                raise ValueError(
                    "Wan-Move 5B mode requires at least 52 DiT condition channels "
                    f"for [mask(4), latent(48)], but got {condition_channels}. "
                    "Use Wan2.2-Fun-5B-Control (in_dim=148)."
                )
            if is_main_process():
                print(
                    "✅ Wan-Move trajectory propagation enabled for Wan2.2-5B "
                    "([mask=4, VAE latent=48])."
                )

        if self.enable_rgba_control:
            rgba_adapter = RGBAControlLatentAdapter(
                latent_channels=rgba_control_latent_channels,
                hidden_dim=rgba_control_hidden_dim,
                input_channels=rgba_control_input_channels,
            )
            self.pipe.rgba_control_adapter = rgba_adapter
            self.pipe.rgba_control_enabled = True
            if self.force_attr_only_control:
                rgba_adapter.requires_grad_(False)
            self.register_extra_ckpt_module(
                "rgba_control_adapter", rgba_adapter
            )

            restored = _load_stage1_extra(
                rgba_adapter,
                "rgba_control_adapter",
                None if rgba_adapter_resume_explicit_none else resume_checkpoint,
                rgba_control_adapter_resume_path,
            )
            if not restored and is_main_process():
                trainable = sum(p.numel() for p in rgba_adapter.parameters())
                print(
                    "ℹ️ initialize zero-residual factorized force-control "
                    f"adapter from scratch ({trainable:,} parameters, "
                    f"input_channels={rgba_control_input_channels})."
                )
        else:
            self.pipe.rgba_control_adapter = None
            self.pipe.rgba_control_enabled = False

        if lfie_injection == "cross_attention":
            cross_adapter = ForceCrossInjection(
                self.pipe.dit.dim, rgba_control_latent_channels, self.pipe.dit.patch_size,
            ).to(device=device, dtype=torch.bfloat16)
            self.pipe.dit.force_cross_adapter = cross_adapter
            self.register_extra_ckpt_module("force_cross_adapter", cross_adapter)
            _load_stage1_extra(cross_adapter, "force_cross_adapter", resume_checkpoint)
        if is_main_process():
            print(f"LFIE ablation: representation={lfie_representation}, branch={lfie_branch}, injection={lfie_injection}", flush=True)

        if self.enable_force_attr:
            self.force_attr_head = ForceAttributeHead(
                in_channels=force_attr_in_channels,
                hidden_dim=force_attr_hidden_dim,
                use_force_condition=self.force_attr_use_force_condition,
            )
            self.register_extra_ckpt_module("force_attr_head", self.force_attr_head)
            self.pipe.force_attr_head = self.force_attr_head
            self.pipe.force_attr_enabled = True
            self.pipe.force_attr_k = self.force_attr_k
            self.pipe.force_attr_lambda = self.force_attr_lambda
            self.pipe.force_attr_direction_lambda = self.force_attr_direction_lambda
            self.pipe.force_attr_direction_radius = self.force_attr_direction_radius
            self.pipe.force_attr_direction_temperature = self.force_attr_direction_temperature
            self.pipe.force_attr_direction_magnitude_lambda = self.force_attr_direction_magnitude_lambda
            self.pipe.force_attr_top_quantile = self.force_attr_top_quantile
            self.pipe.force_attr_binary_lambda = self.force_attr_binary_lambda
            self.pipe.force_attr_loss_type = self.force_attr_loss_type
            self.pipe.force_attr_mask_threshold = self.force_attr_mask_threshold
            self.pipe.force_attr_vis_threshold = self.force_attr_vis_threshold
            self.pipe.force_attr_detach_main = self.force_attr_detach_main
            self.pipe.force_attr_use_force_condition = self.force_attr_use_force_condition
            self.pipe._force_attr_control_latents = None
            _load_stage1_extra(
                self.force_attr_head,
                "force_attr_head",
                None if force_attr_resume_explicit_none else resume_checkpoint,
                force_attr_resume_path,
            )
        else:
            self.pipe.force_attr_enabled = False

    def register_extra_ckpt_module(self, name: str, module: torch.nn.Module):
        if not isinstance(name, str) or len(name.strip()) == 0:
            raise ValueError("name must be a non-empty string.")
        if module is None:
            raise ValueError("module must not be None.")
        self.extra_ckpt_modules[name] = module

    def export_extra_state_dicts(self):
        out = {}
        for name, module in self.extra_ckpt_modules.items():
            if module is None:
                continue
            try:
                out[name] = module.state_dict()
            except Exception:
                continue
        return out
        
    def parse_extra_inputs(self, data, extra_inputs, inputs_shared, drop_image, drop_control=False):
        for extra_input in extra_inputs:
            if extra_input == "prev_latents":
                if data['prev_latents'] is None:
                    inputs_shared["prev_latents"] = data["video"][0]
                else:
                    inputs_shared["prev_latents"] = data["prev_latents"]
            elif extra_input == "vace_video":
                inputs_shared["vace_video"] = data["replay"]
            elif extra_input == "vace_reference_image":
                if data['prev_latents'] is None:
                    inputs_shared["vace_reference_image"] = data["video"][0]
                else:
                    inputs_shared["vace_reference_image"] = data["prev_latents"]
            elif extra_input == "control_video":
                if drop_control:
                    if torch.is_tensor(data.get("control_video")):
                        control_video = torch.zeros_like(data["control_video"])
                    else:
                        control_video = [
                            Image.new("RGB", frame.size, (0, 0, 0))
                            for frame in data["video"]
                        ]
                    inputs_shared["control_video"] = control_video
                else:
                    inputs_shared["control_video"] = data["control_video"]
            elif extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][0] if not drop_image else None
            elif extra_input == "end_image":
                inputs_shared["end_image"] = data["video"][-1]
            elif extra_input == "reference_image":
                inputs_shared[extra_input] = data["video"][0] if not drop_image else None
            else:
                inputs_shared[extra_input] = data[extra_input]
        if inputs_shared.get("framewise_decoding", False):
            inputs_shared["num_frames"] = 4 * (len(data["video"]) - 1) + 1
        return inputs_shared
    
    def get_pipeline_inputs(self, data):
        drop_image = random.random() < getattr(self, "no_image_prob", 0)
        drop_prompt = random.random() < getattr(self, "no_prompt_prob", 0)
        drop_control = random.random() < getattr(self, "no_control_prob", 0)

        if drop_prompt and drop_image and drop_control:
            keep = random.choice(["prompt", "image", "control"])
            if keep == "prompt":
                drop_prompt = False
            elif keep == "image":
                drop_image = False
            else:
                drop_control = False

        inputs_posi = {"prompt": data["prompt"] if not drop_prompt else ""}
        inputs_nega = {}
        inputs_shared = {
            "input_video": data["video"],
            "height": data["video"][0].size[1],
            "width": data["video"][0].size[0],
            "num_frames": len(data["video"]),
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }
        if drop_prompt:
            drop_image = False
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared, drop_image, drop_control)
        return inputs_shared, inputs_posi, inputs_nega
    
    def forward(self, data, inputs=None):
        if inputs is None: inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        loss_out = self.task_to_loss[self.task](self.pipe, *inputs)
        if self.task.endswith(":data_process"):
            return loss_out
        if isinstance(loss_out, tuple):
            if len(loss_out) >= 2:
                loss, pred_x0 = loss_out[0], loss_out[1]
            elif len(loss_out) == 1:
                loss, pred_x0 = loss_out[0], None
            else:
                raise RuntimeError("Empty tuple returned from task_to_loss.")
        else:
            loss, pred_x0 = loss_out, None
        loss_dict = getattr(self.pipe, "_last_loss_dict", None)
        return loss, pred_x0, loss_dict


def wan_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--project_name", type=str, help="Project name for W&BDB.")
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to tokenizer.")
    parser.add_argument(
        "--finetune_mode",
        type=str,
        default="auto",
        choices=["auto", "full", "lora"],
        help="Parameter update strategy. 'full' keeps the existing full-DiT path; 'lora' freezes the DiT base weights.",
    )
    parser.add_argument("--audio_processor_path", type=str, default=None, help="Path to the audio processor. If provided, the processor will be used for Wan2.2-S2V model.")
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0, help="Max timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0, help="Min timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")
    parser.add_argument("--framewise_decoding", default=False, action="store_true", help="Enable it if this model is a WanToDance global model.")
    parser.add_argument("--no_control_prob", type=float, default=0.05, help="Probability of dropping control signal.")
    parser.add_argument(
        "--enable_rgba_control",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Read PhysForce factorized 4/6-channel controls and enable the trainable latent residual adapter.",
    )
    parser.add_argument(
        "--rgba_control_hidden_dim",
        type=int,
        default=32,
        help="Hidden channels of the RGBA-to-control-latent residual adapter.",
    )
    parser.add_argument(
        "--rgba_control_latent_channels",
        type=int,
        default=16,
        help="Control VAE latent channels: 16 for Wan2.1, 48 for Wan2.2-5B.",
    )
    parser.add_argument(
        "--rgba_control_input_channels",
        type=int,
        default=4,
        choices=[4, 6],
        help="Number of factorized force control channels.",
    )
    parser.add_argument(
        "--rgba_control_adapter_resume_path",
        type=str,
        default=None,
        help="Optional rgba_control_adapter .pt checkpoint; none initializes its zero-residual state.",
    )
    parser.add_argument(
        "--force_control_length_prob",
        type=str,
        default='{"49": 1.0}',
        help="JSON probability mapping for active force-control prefix frame lengths.",
    )
    parser.add_argument(
        "--enable_wan_move",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable Wan-Move first-frame feature propagation in the 52-channel "
            "Wan2.2-5B image condition."
        ),
    )
    parser.add_argument(
        "--wan_move_track_suffix",
        type=str,
        default=".wanmove.npz",
        help="Sidecar suffix derived from each cam_high video path.",
    )
    parser.add_argument(
        "--wan_move_max_tracks",
        type=int,
        default=64,
        help="Fixed padded track count returned by the dataset.",
    )
    parser.add_argument(
        "--wan_move_require_tracks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip samples without a precomputed Wan-Move trajectory sidecar.",
    )
    parser.add_argument("--enable_force_attr", default=False, action="store_true", help="Enable force attribution auxiliary head/loss.")
    parser.add_argument("--force_attr_k", type=int, default=2, help="Temporal gap k for attribution delta.")
    parser.add_argument("--force_attr_lambda", type=float, default=0.1, help="Loss weight for attribution loss.")
    parser.add_argument("--force_attr_direction_lambda", type=float, default=0.0, help="Weight of GT temporal response-direction loss inside the attribution objective.")
    parser.add_argument("--force_attr_direction_radius", type=int, default=2, help="Latent-grid search radius for local direction correspondence.")
    parser.add_argument("--force_attr_direction_temperature", type=float, default=0.07, help="Softmax temperature for local latent correspondence.")
    parser.add_argument("--force_attr_direction_magnitude_lambda", type=float, default=0.5, help="Magnitude term weight inside the direction block.")
    parser.add_argument("--force_attr_hidden_dim", type=int, default=64, help="Hidden dim of force attribution head.")
    parser.add_argument("--force_attr_in_channels", type=int, default=16, help="Input channel count of latent for force attribution head.")
    parser.add_argument("--force_attr_top_quantile", type=float, default=0.8, help="Quantile for pseudo mask thresholding.")
    parser.add_argument("--force_attr_binary_lambda", type=float, default=0.0, help="Weight for mask1 binarization regularization (penalize near 0.5).")
    parser.add_argument("--force_attr_loss_type", type=str, default="l1", choices=["mse", "l1"], help="Delta-feature attribution loss type.")
    parser.add_argument("--force_attr_mask_threshold", type=float, default=0.5, help="Threshold to generate hard mask1 from attribute feature response.")
    parser.add_argument("--force_attr_vis_threshold", type=float, default=0.5, help="Visualization-only threshold for saving binary mask images.")
    parser.add_argument("--force_attr_detach_main", action=argparse.BooleanOptionalAction, default=True, help="Detach pred_x0 before computing the PAN loss.")
    parser.add_argument("--force_attr_use_force_condition", action=argparse.BooleanOptionalAction, default=False, help="Condition PAN on detached force latents.")
    parser.add_argument(
        "--force_attr_only_control",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Feed force latents to PAN while zeroing DiT control latents.",
    )
    parser.add_argument(
        "--enable_direct_delta_loss",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Align signed pred_x0 and GT latent deltas directly.",
    )
    parser.add_argument(
        "--direct_delta_k",
        type=int,
        default=1,
        help="Temporal latent interval for direct delta alignment.",
    )
    parser.add_argument(
        "--direct_delta_lambda",
        type=float,
        default=0.02,
        help="Weight of the direct signed latent-delta loss.",
    )
    parser.add_argument(
        "--direct_delta_loss_type",
        type=str,
        default="l1",
        choices=["l1", "mse"],
        help="Loss type for direct latent-delta alignment.",
    )
    parser.add_argument("--enable_force_attr_eval_on_save", action=argparse.BooleanOptionalAction, default=True, help="Export PAN attribution diagnostics on checkpoint save.")
    parser.add_argument("--enable_force_attr_infer_on_save", action=argparse.BooleanOptionalAction, default=True, help="Run sample video inference on checkpoint save.")
    parser.add_argument("--main_dit_resume_path", type=str, default=None, help="Path to a base DiT safetensors checkpoint.")
    parser.add_argument("--force_attr_resume_path", type=str, default=None, help="Path to a PAN head .pt checkpoint.")
    parser.add_argument("--enable_sync_valset_infer", action=argparse.BooleanOptionalAction, default=True, help="Run synchronized validation inference across ranks during training.")
    parser.add_argument("--sync_valset_root", type=str, default=os.environ.get("PHYSFORCE_VAL_ROOT", "data/PhysForce_dataset/val_set"), help="Validation case directory for synchronized inference.")
    parser.add_argument("--sync_val_every", type=int, default=-1, help="Step interval for synchronized validation inference.")
    parser.add_argument("--sync_val_num_frames", type=int, default=49, help="Maximum frame count per synchronized validation case.")
    parser.add_argument("--sync_val_infer_steps", type=int, default=15, help="Denoising steps for synchronized validation inference.")
    parser.add_argument("--sync_val_save_fps", type=int, default=10, help="Output video FPS for synchronized validation inference.")
    parser.add_argument("--sync_val_seed", type=int, default=1, help="Random seed for synchronized validation inference.")
    parser.add_argument("--ddp_timeout_seconds", type=int, default=7200, help="Distributed process group timeout in seconds.")
    return parser

if __name__ == "__main__":
    parser = wan_parser()
    args = parser.parse_args()
    config = load_training_config(args.config)
    load_and_apply_config(args, config)
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[
            accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters),
            accelerate.InitProcessGroupKwargs(timeout=timedelta(seconds=int(getattr(args, "ddp_timeout_seconds", 7200)))),
        ],
    )

    accelerate.utils.set_seed(int(getattr(args, "seed", 42)))
    if isinstance(args.output_path, str) and "yyyymmddtime" in args.output_path:
        timestamp = [datetime.now().strftime("%Y%m%d%H%M%S") if accelerator.is_main_process else None]
        if accelerator.num_processes > 1:
            torch.distributed.broadcast_object_list(timestamp, src=0)
        args.output_path = args.output_path.replace("yyyymmddtime", timestamp[0])
    if accelerator.is_main_process:
        import yaml
        os.makedirs(args.output_path, exist_ok=True)
        with open(os.path.join(args.output_path, "resolved_config.yaml"), "w", encoding="utf-8") as stream:
            yaml.safe_dump(vars(args), stream, sort_keys=False)
        print(f"Stage 1 output: {args.output_path}", flush=True)
    accelerator.wait_for_everyone()

    dataset = GigaBaseModelDatasetCtrl(
        data_root=args.data_root,
        video_len_prob= args.video_len_prob,
        video_res_prob= args.video_res_prob,
        video_fps_downsample_prob= args.video_fps_downsample_prob,
        multi_view_prob=args.multi_view_prob,
        long_prompt_prob=args.long_prompt_prob,
        repeat=args.dataset_repeat,
        random_start=args.random_start,
        shuffle=args.shuffle,
        force_control_length_prob=args.force_control_length_prob,
        enable_wan_move_tracks=args.enable_wan_move,
        wan_move_track_suffix=args.wan_move_track_suffix,
        wan_move_max_tracks=args.wan_move_max_tracks,
        wan_move_require_tracks=args.wan_move_require_tracks,
        log_folder=os.path.join(args.output_path, "data_config"),
    )

    model = WanTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        resume_from_path=args.resume_from_path,
        tokenizer_path=args.tokenizer_path,
        audio_processor_path=args.audio_processor_path,
        trainable_models=args.trainable_models,
        finetune_mode=args.finetune_mode,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        task=args.task,
        device="cpu" if args.initialize_model_on_cpu else accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        no_control_prob=args.no_control_prob,
        no_image_prob=args.no_image_prob,
        no_prompt_prob=args.no_prompt_prob,
        enable_rgba_control=args.enable_rgba_control,
        rgba_control_hidden_dim=args.rgba_control_hidden_dim,
        rgba_control_latent_channels=args.rgba_control_latent_channels,
        rgba_control_input_channels=args.rgba_control_input_channels,
        rgba_control_adapter_resume_path=args.rgba_control_adapter_resume_path,
        enable_force_attr=args.enable_force_attr,
        force_attr_k=args.force_attr_k,
        force_attr_lambda=args.force_attr_lambda,
        force_attr_direction_lambda=args.force_attr_direction_lambda,
        force_attr_direction_radius=args.force_attr_direction_radius,
        force_attr_direction_temperature=args.force_attr_direction_temperature,
        force_attr_direction_magnitude_lambda=args.force_attr_direction_magnitude_lambda,
        force_attr_hidden_dim=args.force_attr_hidden_dim,
        force_attr_in_channels=args.force_attr_in_channels,
        force_attr_top_quantile=args.force_attr_top_quantile,
        force_attr_binary_lambda=args.force_attr_binary_lambda,
        force_attr_loss_type=args.force_attr_loss_type,
        force_attr_mask_threshold=args.force_attr_mask_threshold,
        force_attr_vis_threshold=args.force_attr_vis_threshold,
        force_attr_detach_main=args.force_attr_detach_main,
        force_attr_use_force_condition=args.force_attr_use_force_condition,
        force_attr_only_control=args.force_attr_only_control,
        enable_direct_delta_loss=args.enable_direct_delta_loss,
        direct_delta_k=args.direct_delta_k,
        direct_delta_lambda=args.direct_delta_lambda,
        direct_delta_loss_type=args.direct_delta_loss_type,
        enable_wan_move=args.enable_wan_move,
        main_dit_resume_path=args.main_dit_resume_path,
        force_attr_resume_path=args.force_attr_resume_path,
        lfie_representation=getattr(args, "lfie_representation", "factorized"),
        lfie_branch=getattr(args, "lfie_branch", "dual"),
        lfie_injection=getattr(args, "lfie_injection", "concat"),
    )

    accelerate.utils.set_seed(int(getattr(args, "seed", 42)) + accelerator.process_index)
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
    )
    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "direct_distill:data_process": launch_data_process_task,
        "sft": launch_training_task,
        "sft:train": launch_training_task,
        "direct_distill": launch_training_task,
        "direct_distill:train": launch_training_task,
    }
    
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
