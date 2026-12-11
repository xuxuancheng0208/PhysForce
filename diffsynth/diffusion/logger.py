import os, torch
import time
import glob
import re
from accelerate import Accelerator
import socket

class ModelLogger:
    def __init__(self, output_path, 
                 remove_prefix_in_ckpt=None, 
                 state_dict_converter=lambda x:x,
                 log_interval=1,
                 ema_alpha=0.9,):
        self.output_path = output_path
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.state_dict_converter = state_dict_converter
        self.num_steps = 0

        self.log_interval = log_interval
        self.ema_alpha = ema_alpha
        self.loss_ema = {}

        self.start_time = time.time()
        self.last_step_time = time.time()

    def _to_cpu_state_dict(self, state_dict):
        cpu_state_dict = {}
        for k, v in state_dict.items():
            if torch.is_tensor(v):
                cpu_state_dict[k] = v.detach().cpu()
            else:
                cpu_state_dict[k] = v
        return cpu_state_dict

    def _save_extra_state_dicts(self, model: torch.nn.Module, file_name: str):
        if not hasattr(model, "export_extra_state_dicts"):
            return
        try:
            extra_state_dicts = model.export_extra_state_dicts()
        except Exception as e:
            print(f"⚠️ failed to export extra state dicts: {e}", flush=True)
            return
        if not isinstance(extra_state_dicts, dict) or len(extra_state_dicts) == 0:
            return

        stem = os.path.splitext(file_name)[0]
        base_dir = os.path.join(self.output_path, "extra_modules")
        for module_name, state_dict in extra_state_dicts.items():
            if not isinstance(state_dict, dict):
                continue
            save_dir = os.path.join(base_dir, str(module_name))
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"{stem}.pt")
            torch.save(self._to_cpu_state_dict(state_dict), save_path)
            print(f"💾 saved extra module checkpoint: {save_path}", flush=True)
    
    def _format_time(self, seconds):
        seconds = max(0, int(seconds))
        h = seconds // 3600
        m = (seconds % 3600) // 60
        s = seconds % 60
        return f"{h:02d}:{m:02d}:{s:02d}"

    def on_step_end(
        self,
        accelerator,
        model,
        save_steps=None,
        total_steps=None,
        max_ckpt_num=None,
        en_debug=False,
        **kwargs,
    ):

        self.num_steps += 1

        now = time.time()
        step_time = now - self.last_step_time
        self.last_step_time = now

        global_rank = accelerator.process_index
        world_size = accelerator.num_processes

        local_rank = int(os.environ.get("LOCAL_RANK", -1))

        machine_rank = int(
            os.environ.get(
                "MLP_ROLE_INDEX",
                os.environ.get("NODE_RANK", 0),
            )
        )

        num_machines = int(
            os.environ.get(
                "MLP_WORKER_NUM",
                os.environ.get("NNODES", 1),
            )
        )

        hostname = socket.gethostname()

        if torch.cuda.is_available():
            try:
                cur_device = torch.cuda.current_device()
                gpu_name = torch.cuda.get_device_name(cur_device)
            except Exception:
                cur_device = local_rank
                gpu_name = "unknown-gpu"
        else:
            cur_device = -1
            gpu_name = "cpu"

        lr = None
        optimizer = kwargs.get("optimizer", None)
        if optimizer is not None and len(optimizer.param_groups) > 0:
            lr = optimizer.param_groups[0]["lr"]

        loss_info = {}

        if "loss" in kwargs and kwargs["loss"] is not None:
            loss = kwargs["loss"]
            loss_info["loss"] = (
                loss.detach().float().item()
                if torch.is_tensor(loss)
                else float(loss)
            )

        if "loss_dict" in kwargs and kwargs["loss_dict"] is not None:
            for k, v in kwargs["loss_dict"].items():
                loss_info[k] = (
                    v.detach().float().item()
                    if torch.is_tensor(v)
                    else float(v)
                )

        for k, v in loss_info.items():
            if k not in self.loss_ema:
                self.loss_ema[k] = v
            else:
                self.loss_ema[k] = (
                    self.ema_alpha * self.loss_ema[k]
                    + (1 - self.ema_alpha) * v
                )

        eta_str = ""
        if total_steps is not None:
            elapsed = now - self.start_time
            if self.num_steps > 0:
                avg = elapsed / self.num_steps
                eta = max(0, (total_steps - self.num_steps) * avg)
                eta_str = self._format_time(eta)

        if self.num_steps % self.log_interval == 0 and en_debug:

            parts = []

            parts.append(
                f"🖥️ node={machine_rank}/{num_machines} "
                f"rank={global_rank}/{world_size} "
                f"local={local_rank} "
                f"cuda={cur_device}"
            )

            parts.append(f"🧭 host={hostname}")
            parts.append(f"🎮 gpu={gpu_name}")

            parts.append(f"🧠 step={self.num_steps}")

            parts.append(f"⚡ {step_time:.2f}s")

            if lr is not None:
                parts.append(f"📈 lr={lr:.1e}")

            if "loss" in loss_info:
                parts.append(f"🎯 loss={loss_info['loss']:.4f}")

            rollout_keys = []

            for k in loss_info:
                if k.startswith("rollout"):
                    try:
                        int(k.split("_")[-1])
                        rollout_keys.append(k)
                    except Exception:
                        pass

            rollout_keys = sorted(
                rollout_keys,
                key=lambda x: int(x.split("_")[-1]),
            )

            if rollout_keys:
                rollout_str = " ".join(
                    [f"{k.split('_')[-1]}:{loss_info[k]:.3f}" for k in rollout_keys]
                )
                parts.append(f"🧩 rollout loss[{rollout_str}]")

            if "loss" in self.loss_ema:
                parts.append(f"🌊 ema={self.loss_ema['loss']:.4f}")

            if eta_str:
                parts.append(f"⏳ eta={eta_str}")

            print(" | ".join(parts), flush=True)

        if save_steps is not None and self.num_steps % save_steps == 0:
            self.save_model(
                accelerator,
                model,
                f"step-{self.num_steps}.safetensors",
                max_ckpt_num=max_ckpt_num,
            )

    def on_epoch_end(self, accelerator: Accelerator, model: torch.nn.Module, epoch_id, ema=None):
        accelerator.wait_for_everyone()
        state_dict = accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            unwrapped_model = accelerator.unwrap_model(model)
            state_dict = unwrapped_model.export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            file_name = f"epoch-{epoch_id}.safetensors"
            path = os.path.join(self.output_path, file_name)
            accelerator.save(state_dict, path, safe_serialization=True)
            self._save_extra_state_dicts(unwrapped_model, file_name)
            if ema is not None and accelerator.is_main_process:
                torch.save(ema.state_dict(), os.path.join(self.output_path, f"epoch-{epoch_id}_ema.pt"))
                print("✅ EMA saved")

    def on_training_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None):
        if save_steps is not None and self.num_steps % save_steps != 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")


    def save_model(
        self,
        accelerator: Accelerator,
        model: torch.nn.Module,
        file_name,
        max_ckpt_num=None,
    ):
        accelerator.wait_for_everyone()
        state_dict = accelerator.get_state_dict(model)

        if accelerator.is_main_process:
            unwrapped_model = accelerator.unwrap_model(model)
            state_dict = unwrapped_model.export_trainable_state_dict(
                state_dict,
                remove_prefix=self.remove_prefix_in_ckpt,
            )
            state_dict = self.state_dict_converter(state_dict)

            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, file_name)

            accelerator.save(
                state_dict,
                path,
                safe_serialization=True,
            )
            self._save_extra_state_dicts(unwrapped_model, file_name)

            print(f"💾 saved checkpoint: {path}", flush=True)

            if max_ckpt_num is not None and max_ckpt_num > 0:
                ckpt_paths = glob.glob(
                    os.path.join(self.output_path, "step-*.safetensors")
                )

                def extract_step(p):
                    name = os.path.basename(p)
                    m = re.match(r"step-(\d+)\.safetensors$", name)
                    return int(m.group(1)) if m else -1

                ckpt_paths = [
                    p for p in ckpt_paths
                    if extract_step(p) >= 0
                ]

                ckpt_paths = sorted(
                    ckpt_paths,
                    key=extract_step,
                )

                if len(ckpt_paths) > max_ckpt_num:
                    remove_paths = ckpt_paths[:-max_ckpt_num]

                    for old_path in remove_paths:
                        try:
                            os.remove(old_path)
                            print(f"🗑️ removed old checkpoint: {old_path}", flush=True)
                        except Exception as e:
                            print(
                                f"⚠️ failed to remove old checkpoint: {old_path}, err={e}",
                                flush=True,
                            )
