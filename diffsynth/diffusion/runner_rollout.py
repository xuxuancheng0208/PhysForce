import os, torch, io, contextlib
from tqdm import tqdm
from accelerate import Accelerator
from .training_module import DiffusionTrainingModule
from .logger import ModelLogger
import random
import imageio
import os
from PIL import Image
import wandb
from datetime import datetime
from .came_8bit import CAME8Bit
from prettytable import PrettyTable
from safetensors.torch import save_file

class CPUEMA:
    def __init__(self, params, decay=0.999):
        self.decay = decay
        self.shadow_params = [
            p.detach().cpu().clone()
            for p in params
            if p.requires_grad
        ]

    @torch.no_grad()
    def step(self, params):
        params = [p for p in params if p.requires_grad]
        for s, p in zip(self.shadow_params, params):
            p_cpu = p.detach().cpu()
            s.mul_(self.decay).add_(p_cpu, alpha=1.0 - self.decay)

    def state_dict(self):
        return {
            "decay": self.decay,
            "shadow_params": self.shadow_params,
        }

    def load_state_dict(self, state_dict):
        self.decay = state_dict["decay"]
        self.shadow_params = state_dict["shadow_params"]


def _slice_data(data, start_idx, end_idx):
    data_slice = {}
    for k, v in data.items():
        if k.startswith("video") or k.startswith("depth") or k.startswith("replay"):
            data_slice[k] = v[start_idx:end_idx]
        else:
            data_slice[k] = v
    return data_slice

def _get_trainable_params(model):
    with contextlib.redirect_stdout(io.StringIO()):
        trainable = model.trainable_modules()
    
    params = []

    if isinstance(trainable, torch.nn.Module):
        params = list(trainable.parameters())

    elif isinstance(trainable, (list, tuple)):
        for x in trainable:
            if isinstance(x, torch.nn.Parameter):
                params.append(x)
            elif isinstance(x, torch.nn.Module):
                params.extend(list(x.parameters()))
            else:
                try:
                    params.extend(list(x.parameters()))
                except Exception:
                    pass

    else:
        try:
            params = list(trainable)
        except Exception:
            params = list(model.parameters())

    table = PrettyTable()
    table.field_names = ["Module Name", "Shape", "Trainable", "Dtype", "Device"]
    table.align["Module Name"] = "l"
    table.align["Shape"] = "c"
    table.align["Trainable"] = "c"

    total_train = 0
    total_all = 0

    for name, param in model.named_parameters():
        total_all += param.numel()
        if param.requires_grad:
            total_train += param.numel()
            table.add_row([
                name[:60],
                str(tuple(param.shape)),
                "✅ YES",
                str(param.dtype).split(".")[-1],
                str(param.device)
            ])

    info_table = PrettyTable()
    info_table.field_names = ["Total Parameters", "Trainable Parameters", "Ratio"]
    info_table.add_row([
        f"{total_all:,}",
        f"{total_train:,}",
        f"{total_train/total_all*100:.4f}%" if total_all > 0 else "0.0000%"
    ])

    print("\n" + "="*80)
    print("📦  TRAINABLE PARAMETERS LIST")
    print("="*80)
    print(table)
    print("\n📊  SUMMARY")
    print(info_table)
    print("="*80 + "\n")

    return params

def launch_training_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 1,
    save_steps: int = None,
    num_epochs: int = 1,
    args = None,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs
        use_ema = getattr(args, "use_ema", False)
        ema_decay = getattr(args, "ema_decay", 0.999)
    trainable_params = _get_trainable_params(model)
    if args.optimizer == "CAME8Bit":
        print("Using CAME8Bit optimizer with 8-bit precision for training.")
        optimizer = CAME8Bit(trainable_params,lr=learning_rate,weight_decay=weight_decay)
    elif args.optimizer == "AdamW":
        print("Using AdamW optimizer with full precision for training.")
        optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")

    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=num_workers)
    model.to(device=accelerator.device)

    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)
    ema = None
    if use_ema:
        unwrapped_model = accelerator.unwrap_model(model)
        ema_params = list(_get_trainable_params(unwrapped_model))
        ema = CPUEMA(ema_params, decay=ema_decay)
    initialize_deepspeed_gradient_checkpointing(accelerator)

    if accelerator.is_main_process:
        wandb.init(project=args.project_name, name=f"run-{datetime.now().strftime('%m-%d-%H')}")

    total_steps = len(dataloader) * num_epochs
    global_step = 0

    for epoch_id in range(num_epochs):
        for data in tqdm(dataloader):
            with accelerator.accumulate(model):
                loss_dict_for_log = None
                if getattr(args, "rollout", None):
                    rollout_losses = []
                    rollout_loss_dict = {}
                    rollout = args.rollout if hasattr(args, "rollout") else 1
                    prob_rollout_use_cache = args.prob_rollout_use_cache if hasattr(args, "prob_rollout_use_cache") else 0.0
                    single_clip_len = max(1, (len(data["video"]) - 1) // rollout)
                    vae = model.pipe.vae

                    prev_latents = None          
                    for rollout_step in range(rollout):
                        start_idx = rollout_step * single_clip_len
                        end_idx   = (rollout_step + 1) * single_clip_len + 1
                        print("🧬 rolling out step:", rollout_step, "data index from", start_idx, "to", end_idx)
                        data_slice = _slice_data(data, start_idx, end_idx)
                        
                        use_cache = (
                            rollout_step > 0
                            and prev_latents is not None
                            and random.random() < prob_rollout_use_cache
                        )

                        if use_cache:
                            print("🔁 Using cache for rollout step", rollout_step)
                            data_slice["prev_latents"] = prev_latents
                        else:
                            print("❄️ Using GT first frame for rollout step", rollout_step)
                            data_slice["prev_latents"] = None

                        loss_i, pred_x0 = model(data_slice)

                        rollout_losses.append(loss_i)
                        rollout_loss_dict[f"rollout_{rollout_step}"] = (loss_i.detach().float())

                        with torch.no_grad():
                            video = model.pipe.vae.tiled_decode(pred_x0.detach(), device=pred_x0.device,tile_size=(30, 52),tile_stride=(15, 26))
                            prev_latents = video[:,:,-1,:,:].unsqueeze(2)
                            video_np = ((video[0].float().clamp(-1, 1) + 1) / 2 * 255).byte().permute(1, 2, 3, 0).cpu().numpy()
                        if accelerator.is_main_process:
                            os.makedirs("debug", exist_ok=True)
                            imageio.mimsave(f"debug/rollout_{rollout_step}.mp4",video_np,fps=8,quality=8)   
                    
                    loss = torch.stack(rollout_losses).mean()
                    loss_dict_for_log = rollout_loss_dict
                else:
                    loss = model(data)
                
                accelerator.backward(loss)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                if accelerator.sync_gradients:
                    if ema is not None:
                        ema.step(ema_params)

                    global_step += 1

                    if accelerator.is_main_process:
                        log_data = {
                            "train/loss": loss.detach().float(),
                            "train/lr": optimizer.param_groups[0]["lr"],
                            "train/epoch": epoch_id,
                        }
                        if ema is not None:
                            log_data["train/ema_decay"] = ema_decay

                        if loss_dict_for_log is not None:
                            log_data.update(loss_dict_for_log)
                        wandb.log(log_data, step=global_step)

                    model_logger.on_step_end(
                        accelerator,
                        model,
                        save_steps,
                        optimizer=optimizer,
                        total_steps=total_steps,
                        loss=loss.detach(),
                        loss_dict=loss_dict_for_log,
                    )
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id, ema)
    model_logger.on_training_end(accelerator, model, save_steps)


def launch_data_process_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    num_workers: int = 8,
    args = None,
):
    if args is not None:
        num_workers = args.dataset_num_workers
        
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, collate_fn=lambda x: x[0], num_workers=num_workers)
    model.to(device=accelerator.device)
    model, dataloader = accelerator.prepare(model, dataloader)
    
    for data_id, data in enumerate(tqdm(dataloader)):
        with accelerator.accumulate(model):
            with torch.no_grad():
                folder = os.path.join(model_logger.output_path, str(accelerator.process_index))
                os.makedirs(folder, exist_ok=True)
                save_path = os.path.join(model_logger.output_path, str(accelerator.process_index), f"{data_id}.pth")
                data = model(data)
                torch.save(data, save_path)


def initialize_deepspeed_gradient_checkpointing(accelerator: Accelerator):
    if getattr(accelerator.state, "deepspeed_plugin", None) is not None:
        ds_config = accelerator.state.deepspeed_plugin.deepspeed_config
        if "activation_checkpointing" in ds_config:
            import deepspeed
            act_config = ds_config["activation_checkpointing"]
            deepspeed.checkpointing.configure(
                mpu_=None, 
                partition_activations=act_config.get("partition_activations", False),
                checkpoint_in_cpu=act_config.get("cpu_checkpointing", False),
                contiguous_checkpointing=act_config.get("contiguous_memory_optimization", False)
            )
        else:
            print("Do not find activation_checkpointing config in deepspeed config, skip initializing deepspeed gradient checkpointing.")
