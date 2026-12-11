import os
import json
import pickle
import cv2
import torch
import random
import numpy as np
from PIL import Image
from typing import Union, List, Dict
from tqdm import tqdm
import imageio
from decord import VideoReader, cpu
from .utils import resize_exact_pil, resize_keep_ratio_center_crop_pil
from .image_utils import concat_images_pil

PHYSFORCE_CONTROL_SPECS = {
    "localized_force_rgba_signed_v4": ("rgba", 4),
    "localized_force_rgba_signed_v5_image_y": ("rgba", 4),
    "localized_force_rgba_signed_v6_exact_resize": ("rgba", 4),
    "localized_force_rgba_signed_v7_early_acceleration": ("rgba", 4),
    "streamforce_six_channel_v1": ("force_control", 6),
    "streamforce_six_channel_v2_image_y": ("force_control", 6),
}

def wrap_text(text, max_chars=80):
    lines = []
    text = str(text).replace("\n", " ")
    while len(text) > max_chars:
        cut = text.rfind(" ", 0, max_chars)
        if cut <= 0:
            cut = max_chars
        lines.append(text[:cut])
        text = text[cut:].strip()
    if text:
        lines.append(text)
    return lines

def draw_info_on_video_frames(
    frames: list[Image.Image],
    info: dict,
):
    out_frames = []

    overlay_lines = [
        f"type={info.get('type')} | view={info.get('view_mode')}",
        f"size={info.get('target_width')}x{info.get('target_height')} | len={info.get('sample_vid_len')} | save_fps={info.get('save_fps')}",
        f"fps_downsample={info.get('fps_downsample')} | start={info.get('start_idx')} | end={info.get('end_idx')}",
    ]

    prompt = info.get("prompt", "")
    overlay_lines += wrap_text(f"prompt: {prompt}", max_chars=90)

    for pil_img in frames:
        img = np.array(pil_img.convert("RGB"))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 1
        line_h = 22

        box_h = line_h * len(overlay_lines) + 16
        box_w = min(img.shape[1] - 10, 1100)

        overlay = img.copy()
        cv2.rectangle(
            overlay,
            (5, 5),
            (box_w, box_h),
            (0, 0, 0),
            -1,
        )
        img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)

        y = 28
        for line in overlay_lines:
            cv2.putText(
                img,
                line,
                (12, y),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )
            y += line_h

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        out_frames.append(Image.fromarray(img))

    return out_frames

def is_main_process():
    return int(os.environ.get("LOCAL_RANK", -1)) in (-1, 0)


def resolve_path(root: str, path: str):
    if path is None:
        return None
    if not isinstance(path, str) or not path.strip():
        return path
    path = os.path.expanduser(path.strip())
    if os.path.isabs(path):
        return path

    root = os.path.abspath(root)
    candidate_bases = [
        root,
        os.path.dirname(root),
        os.path.dirname(os.path.dirname(root)),
    ]
    dataset_process_root = os.path.dirname(os.path.dirname(root))
    candidate_bases.append(os.path.join(dataset_process_root, "processing_code"))
    for base in candidate_bases:
        candidate = os.path.normpath(os.path.join(base, path))
        if os.path.exists(candidate):
            return candidate

    return os.path.normpath(os.path.join(root, path))


def find_prompt_by_idx(prompt_dict, idx, key="caption"):
    if prompt_dict is None:
        return ""

    if isinstance(prompt_dict, str):
        return prompt_dict

    if not isinstance(prompt_dict, dict):
        return ""

    for _, item in prompt_dict.items():
        if isinstance(item, str):
            return item

        if not isinstance(item, dict):
            continue

        if "start_idx" in item and "end_idx" in item:
            try:
                start_idx = int(item["start_idx"])
                end_idx = int(item["end_idx"])
                if start_idx <= idx <= end_idx:
                    return item.get(key, "")
            except Exception:
                pass

        if key in item and isinstance(item.get(key), str):
            return item.get(key, "")

    return ""


def save_pil_list_to_video(pil_frames: list[Image.Image], save_path: str, fps=20):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    frames = [np.array(pil_img) for pil_img in pil_frames]
    imageio.mimsave(save_path, frames, fps=fps)
    print(f"✅ 视频已保存：{save_path}")


class GigaBaseModelDatasetCtrl(torch.utils.data.Dataset):
    def __init__(
        self,
        data_root: Union[str, List[str]],
        video_len_prob: Dict[str, float] = None,
        video_res_prob: Dict[str, float] = None,
        video_fps_downsample_prob: Dict[str, float] = None,
        multi_view_prob=0.5,
        long_prompt_prob=0.5,
        repeat: int = 1,
        max_retry =20,
        random_start: bool = False,
        shuffle: bool = False,
        force_control_length_prob: Union[str, Dict[str, float]] = None,
        extend_force_control_to_end: bool = False,
        enable_wan_move_tracks: bool = False,
        wan_move_track_suffix: str = ".wanmove.npz",
        wan_move_max_tracks: int = 64,
        wan_move_require_tracks: bool = True,
        log_folder: str = "./data_config_logs/",
    ):
        super().__init__()

        self.data_roots = [data_root] if isinstance(data_root, str) else data_root
        self.repeat = repeat
        self.random_start = random_start
        self.shuffle = shuffle
        self.extend_force_control_to_end = bool(extend_force_control_to_end)
        self.enable_wan_move_tracks = bool(enable_wan_move_tracks)
        self.wan_move_track_suffix = str(wan_move_track_suffix)
        self.wan_move_max_tracks = int(wan_move_max_tracks)
        self.wan_move_require_tracks = bool(wan_move_require_tracks)
        if self.wan_move_max_tracks < 1:
            raise ValueError("wan_move_max_tracks must be positive")
        self.multi_view_prob = multi_view_prob
        self.max_retry = max_retry
        self.log_folder = log_folder
        if force_control_length_prob is None:
            force_control_length_prob = {"49": 1.0}
        if isinstance(force_control_length_prob, str):
            force_control_length_prob = json.loads(force_control_length_prob)
        if not isinstance(force_control_length_prob, dict):
            raise TypeError(
                "force_control_length_prob 必须是 dict 或 JSON 字符串"
            )
        self.force_control_length_prob = {
            int(length): float(prob)
            for length, prob in force_control_length_prob.items()
        }
        if any(length < 1 for length in self.force_control_length_prob):
            raise ValueError("force control 条件帧数必须 >= 1")
        if any(prob < 0 for prob in self.force_control_length_prob.values()):
            raise ValueError("force control 长度概率不能为负数")
        force_prob_sum = sum(self.force_control_length_prob.values())
        if force_prob_sum <= 0:
            raise ValueError("force_control_length_prob 概率和必须 > 0")
        self.force_control_length_prob = {
            length: prob / force_prob_sum
            for length, prob in self.force_control_length_prob.items()
        }
        self.force_control_lengths = sorted(self.force_control_length_prob)
        self.force_control_length_weights = [
            self.force_control_length_prob[length]
            for length in self.force_control_lengths
        ]

        self.video_len_prob = video_len_prob or {
            "17": 0.3,
            "33": 0.2,
            "49": 0.15,
            "65": 0.15,
            "73": 0.05,
            "81": 0.05,
        }

        self.video_res_prob = video_res_prob or {
            "720p": 0.4,
            "640x": 0.15,
            "540p": 0.1,
            "360p": 0.1,
            "224x": 0.1,
            "144p": 0.05,
        }

        self.video_fps_downsample_prob = video_fps_downsample_prob or {
            "1": 0.8,
            "2": 0.1,
            "4": 0.05,
        }

        self.max_video_length = max(int(x) for x in self.video_len_prob.keys())

        self.meta_list = self._load_all_metadata()
        self.dataset_len = len(self.meta_list) * self.repeat
        self.long_prompt_prob = long_prompt_prob


        if self.shuffle:
            random.shuffle(self.meta_list)
            random.shuffle(self.meta_list)
            random.shuffle(self.meta_list)

        if is_main_process():
            print(f"\n📊 有效 episode 数：{len(self.meta_list)}")
            print(f"📊 dataset_len={self.dataset_len}")
            print(f"📊 max_video_length={self.max_video_length}")
            print(f"📊 video_fps_downsample_prob={self.video_fps_downsample_prob}")

    def _infer_vidtype(self, root: str):
        config_path = os.path.join(root, "labels", "config.json")
        if os.path.isfile(config_path):
            with open(config_path, encoding="utf-8") as stream:
                explicit_type = json.load(stream).get("dataset_type")
            if explicit_type is not None:
                if explicit_type not in {"force", "giga", "agi", "egodex", "physical"}:
                    raise ValueError(f"Unsupported dataset_type {explicit_type!r} in {config_path}")
                return explicit_type
        root_lower = root.lower()
        if "egodex" in root_lower:
            return "egodex"
        if "agi" in root_lower or "agibot" in root_lower:
            return "agi"
        if (
            "goalforce" in root_lower
            or "force-prompting" in root_lower
            or "force_prompting" in root_lower
            or "forceprompting" in root_lower
            or "forcemap" in root_lower
            or "phyco" in root_lower
        ):
            return "force"
        if "physical" in root_lower:
            return "physical"
        return "giga"

    def _load_all_metadata(self):
        all_meta = []

        for root in self.data_roots:
            pkl_path = os.path.join(root, "labels", "data.pkl")

            if not os.path.exists(pkl_path):
                print(f"⚠️ 跳过：{pkl_path} 不存在")
                continue
            
            with open(pkl_path, "rb") as f:
                meta = pickle.load(f)

            valid_count = 0
            vidtype = self._infer_vidtype(root)

            for item in tqdm(meta, desc=f"Loading metadata from {root}"):
                video_length = item.get("video_length")
                video_height = item.get("video_height")
                video_width = item.get("video_width")

                if video_length is None or int(video_length) < self.max_video_length:
                    continue

                main_cam_video_path = item.get("cam_high_video_path")
                left_wrist_video_path = item.get("cam_left_wrist_video_path")
                right_wrist_video_path = item.get("cam_right_wrist_video_path")

                if main_cam_video_path is None:
                    continue

                if vidtype in ["agi", "giga"]:
                    if left_wrist_video_path is None or right_wrist_video_path is None:
                        continue

                if vidtype == "agi":
                    single_data = {
                        "type": vidtype,
                        "num_view": 3,
                        "long_prompt": item.get("long-prompt", {}),
                        "short_prompt": item.get("short-prompt", {}),
                        "video_length": int(video_length),
                        "video_height": video_height,
                        "video_width": video_width,
                        "cam_high_video_path": resolve_path(root, main_cam_video_path),
                        "cam_left_wrist_video_path": resolve_path(root, left_wrist_video_path),
                        "cam_right_wrist_video_path": resolve_path(root, right_wrist_video_path),
                    }

                elif vidtype == "physical":
                    single_data = {
                        "type": vidtype,
                        "num_view": 1,
                        "long_prompt": item.get("long-prompt", {}),
                        "short_prompt": item.get("short-prompt", {}),
                        "video_length": int(video_length),
                        "video_height": video_height,
                        "video_width": video_width,
                        "cam_high_video_path": resolve_path(root, main_cam_video_path),
                    }

                elif vidtype == "egodex":
                    single_data = {
                        "type": vidtype,
                        "num_view": 1,
                        "long_prompt": item.get("long-prompt", {}),
                        "short_prompt": item.get("short-prompt", {}),
                        "video_length": int(video_length),
                        "video_height": video_height,
                        "video_width": video_width,
                        "cam_high_video_path": resolve_path(root, main_cam_video_path),
                    }

                elif vidtype == "giga":
                    if not (item.get("sketch_video_path", "") and
                            item.get("sketch_overlay_video_path", "") and
                            item.get("left_plucker_direction_video_path", "") and
                            item.get("right_plucker_direction_video_path", "")):
                        continue
                    single_data = {
                        "type": vidtype,
                        "num_view": 3,
                        "long_prompt": item.get("long-prompt", {}),
                        "short_prompt": item.get("short-prompt", {}),
                        "video_length": int(video_length),
                        "video_height": video_height,
                        "video_width": video_width,
                        "cam_high_video_path": resolve_path(root, main_cam_video_path),
                        "force_map_path": resolve_path(root, item.get("force_map_path", "")),
                    }

                elif vidtype == "force":
                    force_ctrl_path = (
                        item.get("force_map_six_path", "")
                        or item.get("sketch_six_path", "")
                        or item.get("force_map_rgba_path", "")
                        or item.get("sketch_rgba_path", "")
                        or item.get("force_map_path", "")
                        or item.get("sketch_video_path", "")
                    )
                    if not force_ctrl_path:
                        continue
                    single_data = {
                        "type": vidtype,
                        "num_view": 1,
                        "long_prompt": item.get("long-prompt", {}),
                        "short_prompt": item.get("short-prompt", {}),
                        "video_length": int(video_length),
                        "video_height": video_height,
                        "video_width": video_width,
                        "cam_high_video_path": resolve_path(root, main_cam_video_path),
                        "force_map_path": (
                            resolve_path(root, force_ctrl_path)
                            if force_ctrl_path else ""
                        ),
                        "sketch_video_path": (
                            resolve_path(root, item.get("sketch_video_path", force_ctrl_path))
                            if force_ctrl_path else ""
                        ),
                        "sketch_overlay_video_path": resolve_path(root, item.get("sketch_overlay_video_path", "")),
                        "force_encoding_version": item.get("force_encoding_version", ""),
                        "force_map_storage": item.get("force_map_storage", ""),
                        "force_motion_frames": int(
                            item.get("force_motion_frames", 0) or 0
                        ),
                    }

                else:
                    continue

                if self.enable_wan_move_tracks:
                    explicit_track_path = item.get("wan_move_track_path", "")
                    if explicit_track_path:
                        track_path = resolve_path(root, explicit_track_path)
                    else:
                        video_path = single_data["cam_high_video_path"]
                        track_path = os.path.splitext(video_path)[0] + self.wan_move_track_suffix
                    if self.wan_move_require_tracks and not os.path.isfile(track_path):
                        continue
                    single_data["wan_move_track_path"] = track_path

                all_meta.append(single_data)
                valid_count += 1

            if is_main_process():
                print(f"📁 {vidtype} 从 {root} 原始 {len(meta)} 条，有效 {valid_count} 条")
        
        return all_meta
    def _load_video(self, video_path: str) -> list[Image.Image]:
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"❌ 视频不存在：{video_path}")

        try:
            vr = VideoReader(video_path, ctx=cpu(0))
            frames_np = vr.get_batch(list(range(len(vr)))).asnumpy()

            frames_pil = [
                Image.fromarray(frame)
                for frame in frames_np
            ]

            return frames_pil

        except Exception as e:
            raise RuntimeError(
                f"❌ decord 读取视频失败: {video_path}, err={repr(e)}"
            )

    def _load_wan_move_tracks(
        self,
        meta: dict,
        start_idx: int,
        sample_vid_len: int,
        fps_downsample: int,
        target_height: int,
        target_width: int,
    ):
        track_path = meta.get("wan_move_track_path", "")
        if not track_path or not os.path.isfile(track_path):
            if self.wan_move_require_tracks:
                raise FileNotFoundError(f"Wan-Move track sidecar missing: {track_path}")
            tracks = np.full(
                (sample_vid_len, self.wan_move_max_tracks, 2),
                -1.0,
                dtype=np.float64,
            )
            visibility = np.zeros(
                (sample_vid_len, self.wan_move_max_tracks), dtype=np.bool_
            )
            return torch.from_numpy(tracks), torch.from_numpy(visibility)

        with np.load(track_path, allow_pickle=False) as payload:
            tracks = np.asarray(payload["tracks"], dtype=np.float64)
            visibility = np.asarray(payload["visibility"], dtype=np.bool_)
            source_width = float(
                payload["width"] if "width" in payload else meta["video_width"]
            )
            source_height = float(
                payload["height"] if "height" in payload else meta["video_height"]
            )
        if tracks.ndim == 4 and tracks.shape[0] == 1:
            tracks = tracks[0]
        if visibility.ndim == 3 and visibility.shape[0] == 1:
            visibility = visibility[0]
        if tracks.ndim != 3 or tracks.shape[-1] != 2:
            raise ValueError(
                f"Wan-Move tracks must be [T,N,2], got {tracks.shape}: {track_path}"
            )
        if visibility.shape != tracks.shape[:-1]:
            raise ValueError(
                "Wan-Move visibility shape mismatch: "
                f"tracks={tracks.shape}, visibility={visibility.shape}: {track_path}"
            )

        frame_indices = start_idx + np.arange(sample_vid_len) * fps_downsample
        if int(frame_indices[-1]) >= tracks.shape[0]:
            raise ValueError(
                f"Wan-Move track sidecar has {tracks.shape[0]} frames but needs "
                f"index {int(frame_indices[-1])}: {track_path}"
            )
        tracks = tracks[frame_indices].copy()
        visibility = visibility[frame_indices].copy()
        tracks[..., 0] *= target_width / source_width
        tracks[..., 1] *= target_height / source_height

        track_count = min(tracks.shape[1], self.wan_move_max_tracks)
        padded_tracks = np.full(
            (sample_vid_len, self.wan_move_max_tracks, 2),
            -1.0,
            dtype=np.float64,
        )
        padded_visibility = np.zeros(
            (sample_vid_len, self.wan_move_max_tracks), dtype=np.bool_
        )
        padded_tracks[:, :track_count] = tracks[:, :track_count]
        padded_visibility[:, :track_count] = visibility[:, :track_count]
        return torch.from_numpy(padded_tracks), torch.from_numpy(padded_visibility)

    def _load_factorized_force_control(
        self,
        control_path: str,
        target_height: int,
        target_width: int,
        frame_indices: list[int],
    ) -> torch.Tensor:
        if not os.path.exists(control_path):
            raise FileNotFoundError(f"❌ factorized force control 不存在：{control_path}")
        if not control_path.endswith(".npz"):
            raise ValueError(f"factorized force control 必须是 .npz：{control_path}")

        with np.load(control_path, allow_pickle=False) as payload:
            version = str(payload["encoding_version"])
            if version not in PHYSFORCE_CONTROL_SPECS:
                raise ValueError(
                    "force 编码版本不支持："
                    f"supported={tuple(PHYSFORCE_CONTROL_SPECS)}, got={version}, "
                    f"path={control_path}"
                )
            array_key, expected_channels = PHYSFORCE_CONTROL_SPECS[version]
            if array_key not in payload:
                raise KeyError(f"{control_path} 缺少 {array_key} 数组")
            control_all = payload[array_key]
            if control_all.ndim != 4 or control_all.shape[-1] != expected_channels:
                raise ValueError(
                    f"force control 期望 [T,H,W,{expected_channels}]，"
                    f"实际 {control_all.shape}: "
                    f"{control_path}"
                )
            if control_all.dtype != np.float16:
                raise TypeError(
                    f"force control 期望 float16，实际 {control_all.dtype}: "
                    f"{control_path}"
                )
            if not frame_indices or max(frame_indices) >= control_all.shape[0]:
                raise IndexError(
                    f"force control 时间长度不足：T={control_all.shape[0]}, "
                    f"indices={frame_indices[:3]}...{frame_indices[-3:]}"
                )
            control = np.ascontiguousarray(control_all[frame_indices])
            if version == "localized_force_rgba_signed_v4":
                control[..., 2] *= -1
            elif version == "streamforce_six_channel_v1":
                control[..., 3] *= -1
                control[..., 5] *= -1

        source_height, source_width = control.shape[1:3]
        if source_width * target_height != source_height * target_width:
            raise ValueError(
                "factorized force control resize 必须保持严格宽高比："
                f"source={source_width}x{source_height}, "
                f"target={target_width}x{target_height}, path={control_path}"
            )
        if (source_height, source_width) != (target_height, target_width):
            resized = np.empty(
                (control.shape[0], target_height, target_width, expected_channels),
                dtype=np.float16,
            )
            interpolation = (
                cv2.INTER_AREA
                if target_height <= source_height and target_width <= source_width
                else cv2.INTER_LINEAR
            )
            for frame_id, frame in enumerate(control):
                resized[frame_id] = cv2.resize(
                    frame.astype(np.float32),
                    (target_width, target_height),
                    interpolation=interpolation,
                ).astype(np.float16)
            control = resized

        if not np.isfinite(control).all():
            raise ValueError(f"force control 包含 NaN/Inf：{control_path}")
        if version in {
            "localized_force_rgba_signed_v4",
            "localized_force_rgba_signed_v5_image_y",
            "localized_force_rgba_signed_v6_exact_resize",
            "localized_force_rgba_signed_v7_early_acceleration",
        }:
            if control[..., 0].min() < 0 or control[..., 0].max() > 1:
                raise ValueError(f"M 通道越界 [0,1]：{control_path}")
            if control[..., 1:3].min() < -1 or control[..., 1:3].max() > 1:
                raise ValueError(f"cos/sin 通道越界 [-1,1]：{control_path}")
            if control[..., 3].min() < 0 or control[..., 3].max() > 1:
                raise ValueError(f"S 通道越界 [0,1]：{control_path}")
        elif control.min() < -1.0001 or control.max() > 1.0001:
            raise ValueError(f"six-channel control 越界 [-1,1]：{control_path}")
        return torch.from_numpy(control).permute(3, 0, 1, 2).contiguous()

    def get_agi_prompt(self, long_prompt, short_prompt, start_idx):
        long_caption = find_prompt_by_idx(long_prompt, start_idx, key="caption")
        short_description = find_prompt_by_idx(short_prompt, start_idx, key="description")
        return long_caption, short_description

    def get_giga_prompt(self, long_prompt, short_prompt, start_idx):

        long_caption = find_prompt_by_idx(
            long_prompt,
            start_idx,
            key="caption",
        )

        short_description = find_prompt_by_idx(
            short_prompt,
            start_idx,
            key="description",
        )

        return long_caption, short_description
    
    def get_physical_prompt(self, prompt_dict, idx):
        return find_prompt_by_idx(prompt_dict, idx, key="caption")

    def get_egodex_prompt(self, long_prompt, short_prompt, start_idx):

        def extract_prompt(prompt_dict, idx):
            if prompt_dict is None:
                return ""

            if isinstance(prompt_dict, str):
                return prompt_dict

            if not isinstance(prompt_dict, dict):
                return ""

            for _, item in prompt_dict.items():
                if not isinstance(item, dict):
                    continue

                for range_key, text in item.items():
                    if not isinstance(range_key, str):
                        continue

                    if ":" not in range_key:
                        continue

                    try:
                        start, end = range_key.split(":")
                        start = int(start)
                        end = int(end)

                        if start <= idx <= end:
                            return text

                    except Exception:
                        continue

            return ""

        long_caption = extract_prompt(long_prompt, start_idx)
        short_description = extract_prompt(short_prompt, start_idx)

        return long_caption, short_description

    def __len__(self):
        return self.dataset_len

    def p_to_resolution(self, p: str):
        resolution_map = {
            "1080p": (1088, 1920),
            "720p": (736, 1280),
            "640x": (480, 640),
            "640p": (640, 1152),
            "540p": (544, 960),
            "480p": (480, 864),
            "480x": (480, 736),
            "360p": (384, 640),
            "224x": (224, 224),
            "224p": (224, 416),
            "144p": (160, 256),
        }

        p = str(p).lower().strip()

        if p.isdigit():
            p = f"{p}p"

        if "x" in p and p not in resolution_map:
            w, h = p.split("x")
            return int(h), int(w)

        if p not in resolution_map:
            raise ValueError(f"Unknown resolution: {p}")

        return resolution_map[p]

    def _sample_video_len(self):
        return int(
            random.choices(
                population=list(self.video_len_prob.keys()),
                weights=list(self.video_len_prob.values()),
                k=1,
            )[0]
        )

    def _sample_resolution(self):
        return random.choices(
            population=list(self.video_res_prob.keys()),
            weights=list(self.video_res_prob.values()),
            k=1,
        )[0]

    def _sample_fps_downsample(self, valid_video_len: int, sample_vid_len: int):
        valid_choices = []
        valid_weights = []

        for k, weight in self.video_fps_downsample_prob.items():
            downsample = int(k)
            required_frames = sample_vid_len * downsample

            if required_frames <= valid_video_len:
                valid_choices.append(downsample)
                valid_weights.append(weight)

        if len(valid_choices) == 0:
            raise RuntimeError(
                f"❌ 没有合法 fps_downsample: "
                f"valid_video_len={valid_video_len}, "
                f"sample_vid_len={sample_vid_len}, "
                f"video_fps_downsample_prob={self.video_fps_downsample_prob}"
            )

        return random.choices(
            population=valid_choices,
            weights=valid_weights,
            k=1,
        )[0]

    def _sample_start_end(self, valid_video_len: int, sample_vid_len: int, fps_downsample: int):
        required_frames = sample_vid_len * fps_downsample

        if valid_video_len < required_frames:
            raise RuntimeError(
                f"❌ 视频长度不足: "
                f"valid_video_len={valid_video_len}, "
                f"sample_vid_len={sample_vid_len}, "
                f"fps_downsample={fps_downsample}, "
                f"required_frames={required_frames}"
            )

        if self.random_start:
            start_idx = random.randint(0, valid_video_len - required_frames)
        else:
            start_idx = 0

        end_idx = start_idx + required_frames
        return start_idx, end_idx

    def _slice_video_with_downsample(self, video, start_idx: int, sample_vid_len: int, fps_downsample: int):
        indices = list(
            range(
                start_idx,
                start_idx + sample_vid_len * fps_downsample,
                fps_downsample,
            )
        )

        assert len(indices) == sample_vid_len, (
            f"len(indices)={len(indices)} != sample_vid_len={sample_vid_len}"
        )

        if torch.is_tensor(video):
            if video.ndim != 4:
                raise ValueError(
                    f"control tensor 期望 [C,T,H,W]，实际 {tuple(video.shape)}"
                )
            return video[:, indices].contiguous()
        return [video[i] for i in indices]

    def _sample_force_control_length(self) -> int:
        return random.choices(
            population=self.force_control_lengths,
            weights=self.force_control_length_weights,
            k=1,
        )[0]

    @staticmethod
    def _extend_force_control_frames(
        control_video: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        if control_video.ndim != 4 or control_video.shape[0] not in (4, 6):
            raise ValueError(
                "factorized force control tensor 期望 [C,T,H,W], "
                "C in {4,6}，实际 "
                f"{tuple(control_video.shape)}"
            )
        frame_has_control = (
            control_video[0].abs().amax(dim=(1, 2)) > float(eps)
        )
        active_indices = torch.nonzero(
            frame_has_control, as_tuple=False
        ).flatten()
        if active_indices.numel() == 0:
            raise ValueError("force control 不包含有效的非零 M 帧")

        output = control_video.clone()
        first_active = int(active_indices[0].item())
        if first_active > 0:
            output[:, :first_active] = output[
                :, first_active:first_active + 1
            ]
        for frame_idx in range(first_active + 1, output.shape[1]):
            if not bool(frame_has_control[frame_idx]):
                output[:, frame_idx] = output[:, frame_idx - 1]
        return output.contiguous()

    @staticmethod
    def _truncate_force_control_prefix(
        control_video,
        keep_frames: int,
    ):
        if torch.is_tensor(control_video):
            if control_video.ndim != 4 or control_video.shape[0] not in (4, 6):
                raise ValueError(
                    "factorized force control tensor 期望 [C,T,H,W], "
                    "C in {4,6}，实际 "
                    f"{tuple(control_video.shape)}"
                )
            temporal_length = int(control_video.shape[1])
            if temporal_length <= 0:
                raise ValueError("force control_video 不能为空")
            keep_frames = min(max(int(keep_frames), 1), temporal_length)
            output = control_video.clone()
            output[:, keep_frames:] = 0
            return output

        if not control_video:
            raise ValueError("force control_video 不能为空")
        keep_frames = min(max(int(keep_frames), 1), len(control_video))
        output = list(control_video[:keep_frames])
        output.extend(
            Image.new("RGB", control_video[0].size, (0, 0, 0))
            for _ in range(len(control_video) - keep_frames)
        )
        return output

    def _load_three_views(self, meta, target_height, target_width):
        right = self._load_video(meta["cam_right_wrist_video_path"])
        left = self._load_video(meta["cam_left_wrist_video_path"])
        high = self._load_video(meta["cam_high_video_path"])

        right = resize_keep_ratio_center_crop_pil(right, target_height, target_width)
        left = resize_keep_ratio_center_crop_pil(left, target_height, target_width)
        high = resize_keep_ratio_center_crop_pil(high, target_height, target_width)

        return high, left, right
    
    def _load_ctrl_three_views(self, meta, target_height, target_width):
        ctrl_high = self._load_video(meta["sketch_video_path"])
        ctrl_left = self._load_video(meta["left_plucker_direction_video_path"])
        ctrl_right = self._load_video(meta["right_plucker_direction_video_path"])

        ctrl_right = resize_keep_ratio_center_crop_pil(ctrl_right, target_height, target_width)
        ctrl_left = resize_keep_ratio_center_crop_pil(ctrl_left, target_height, target_width)
        ctrl_high = resize_keep_ratio_center_crop_pil(ctrl_high, target_height, target_width)

        return ctrl_high, ctrl_left, ctrl_right

    def _get_prompt_for_meta(self, meta, start_idx, long_prompt_prob):
        vidtype = meta["type"]

        if vidtype == "agi":
            long_caption, short_description = self.get_agi_prompt(
                meta["long_prompt"],
                meta["short_prompt"],
                start_idx,
            )
            prompt_candidates = [x for x in [long_caption, short_description] if x]

            if len(prompt_candidates) == 0:
                return ""
            if len(prompt_candidates) == 1:
                return prompt_candidates[0]

            return long_caption if random.random() < long_prompt_prob else short_description

        if vidtype == "physical":
            return self.get_physical_prompt(meta["long_prompt"], start_idx)

        if vidtype in ("giga", "force"):
            long_caption, short_description = self.get_giga_prompt(
                meta["long_prompt"],
                meta["short_prompt"],
                start_idx,
            )

            prompt_candidates = [
                x for x in [long_caption, short_description]
                if x
            ]

            if len(prompt_candidates) == 0:
                return ""

            if len(prompt_candidates) == 1:
                return prompt_candidates[0]

            return (
                long_caption
                if random.random() < long_prompt_prob
                else short_description
            )
        
        if vidtype == "egodex":

            long_caption, short_description = self.get_egodex_prompt(
                meta["long_prompt"],
                meta["short_prompt"],
                start_idx,
            )
            prompt_candidates = [x for x in [long_caption, short_description] if x]

            if len(prompt_candidates) == 0:
                return ""
            if len(prompt_candidates) == 1:
                return prompt_candidates[0]
            
            return long_caption if random.random() < long_prompt_prob else short_description

        return ""

    def __getitem__(self, idx: int):
        
        last_err = None

        for retry_i in range(self.max_retry):
            try:
                return self._get_item_once(idx)

            except Exception as e:
                last_err = e
                old_idx = idx
                idx = random.randint(0, len(self.meta_list) - 1)

                print(
                    f"⚠️ __getitem__ failed, retry {retry_i + 1}/{self.max_retry}: "
                    f"old_idx={old_idx}, new_idx={idx}, err={repr(e)}"
                )

        raise RuntimeError(
            f"❌ __getitem__ failed after {self.max_retry} retries. "
            f"last_err={repr(last_err)}"
        )

    def _get_item_once(self, idx: int):
        sample_vid_len = self._sample_video_len()
        sample_res = self._sample_resolution()


        target_height, target_width = self.p_to_resolution(sample_res)

        idx = idx % len(self.meta_list)
        meta = self.meta_list[idx]
        vidtype = meta["type"]

        output = {}

        if vidtype == "agi":
            high, left, right = self._load_three_views(meta, target_height, target_width)

            if random.random() < self.multi_view_prob:
                video = concat_images_pil([high, left, right], direction="horizontal")
                view_mode = "multi_view"
            else:
                video = random.choice([high, left, right])
                view_mode = "single_view"

        elif vidtype == "physical":
            high = self._load_video(meta["cam_high_video_path"])
            high = resize_keep_ratio_center_crop_pil(high, target_height, target_width)
            video = high
            view_mode = "single_view"

        elif vidtype == "egodex":
            high = self._load_video(meta["cam_high_video_path"])
            high = resize_keep_ratio_center_crop_pil(high, target_height, target_width)
            video = high
            view_mode = "single_view"

        elif vidtype == "giga":
            high = self._load_video(meta["cam_high_video_path"])
            high = resize_keep_ratio_center_crop_pil(high, target_height, target_width)

            ctrl_high = self._load_video(meta["sketch_video_path"])
            ctrl_high = resize_keep_ratio_center_crop_pil(
                ctrl_high,
                target_height,
                target_width,
            )

            video = high
            control_video = ctrl_high
            view_mode = "single_view"

        elif vidtype == "force":
            high = self._load_video(meta["cam_high_video_path"])
            high = resize_exact_pil(high, target_height, target_width)

            force_ctrl_path = meta.get("force_map_path", "") or meta.get("sketch_video_path", "")
            if force_ctrl_path.endswith(".npz"):
                ctrl_high = self._load_factorized_force_control(
                    force_ctrl_path,
                    target_height=target_height,
                    target_width=target_width,
                    frame_indices=list(range(sample_vid_len)),
                )
            else:
                raise ValueError(
                    "PhysForce force samples must use a canonical factorized .npz "
                    f"control file, got: {force_ctrl_path}"
                )

            video = high
            control_video = ctrl_high
            view_mode = "single_view"

        else:
            raise ValueError(f"Unknown vidtype: {vidtype}")

        valid_video_len = len(video)

        if vidtype == "force":
            fps_downsample = 1
        else:
            fps_downsample = self._sample_fps_downsample(
                valid_video_len=valid_video_len,
                sample_vid_len=sample_vid_len,
            )


        if vidtype == "force":
            start_idx = 0
            end_idx = sample_vid_len
        else:
            start_idx, end_idx = self._sample_start_end(
                valid_video_len=valid_video_len,
                sample_vid_len=sample_vid_len,
                fps_downsample=fps_downsample,
            )

        sampled_video = self._slice_video_with_downsample(
            video=video,
            start_idx=start_idx,
            sample_vid_len=sample_vid_len,
            fps_downsample=fps_downsample,
        )

        sampled_control_video = self._slice_video_with_downsample(
            video=control_video,
            start_idx=start_idx,
            sample_vid_len=sample_vid_len,
            fps_downsample=fps_downsample,
        )
        force_control_frames = None
        force_control_keep_frames = None
        if vidtype == "force":
            if self.extend_force_control_to_end:
                if not torch.is_tensor(sampled_control_video):
                    raise TypeError(
                        "extend_force_control_to_end 只支持 factorized force control"
                    )
                sampled_control_video = self._extend_force_control_frames(
                    sampled_control_video
                )
            force_control_keep_frames = self._sample_force_control_length()
            sampled_control_video = self._truncate_force_control_prefix(
                sampled_control_video,
                force_control_keep_frames,
            )
            if self.extend_force_control_to_end:
                force_control_frames = min(
                    force_control_keep_frames,
                    int(sampled_control_video.shape[1]),
                )
            else:
                stored_motion_frames = int(
                    meta.get("force_motion_frames", 0) or 0
                )
                force_control_frames = (
                    min(force_control_keep_frames, stored_motion_frames)
                    if stored_motion_frames > 0
                    else force_control_keep_frames
                )

        prompt = self._get_prompt_for_meta(meta, start_idx, self.long_prompt_prob)

        output["prompt"] = prompt
        output["video"] = sampled_video
        output["control_video"] = sampled_control_video
        output["start_idx"] = start_idx
        output["end_idx"] = end_idx
        output["type"] = vidtype
        output["view_mode"] = view_mode
        output["sample_vid_len"] = sample_vid_len
        output["sample_res"] = sample_res
        output["fps_downsample"] = fps_downsample
        output["target_height"] = target_height
        output["target_width"] = target_width
        output["valid_video_len"] = valid_video_len
        output["dataset_idx"] = idx
        output["force_control_frames"] = force_control_frames
        output["force_control_keep_frames"] = force_control_keep_frames
        output["force_control_extended_to_end"] = (
            self.extend_force_control_to_end if vidtype == "force" else False
        )
        output["control_channels"] = (
            int(sampled_control_video.shape[0])
            if torch.is_tensor(sampled_control_video)
            else 3
        )
        output["force_encoding_version"] = meta.get(
            "force_encoding_version", ""
        )
        if self.enable_wan_move_tracks:
            wan_move_tracks, wan_move_visibility = self._load_wan_move_tracks(
                meta=meta,
                start_idx=start_idx,
                sample_vid_len=sample_vid_len,
                fps_downsample=fps_downsample,
                target_height=target_height,
                target_width=target_width,
            )
            output["wan_move_tracks"] = wan_move_tracks
            output["wan_move_visibility"] = wan_move_visibility

        return output


if __name__ == "__main__":
    dataset = GigaBaseModelDatasetCtrl(
        data_root=os.environ.get("PHYSFORCE_DEBUG_DATA_ROOTS", "").split(os.pathsep),
        repeat=1,
        random_start=True,
        shuffle=True,
        video_len_prob={
            "17": 0.3,
            "33": 0.6,
            "49": 0.1,
        },
        video_res_prob={
            "640x": 0.15,
            "540p": 0.15,

        },
        video_fps_downsample_prob={
            "1": 0.7,
            "2": 0.2,
            "4": 0.1,
        },
        multi_view_prob=1.0,
        long_prompt_prob=0.5,
    )

    save_dir = os.environ.get("PHYSFORCE_DEBUG_VIDEO_DIR", "outputs/debug/control")
    os.makedirs(save_dir, exist_ok=True)

    num_debug_videos = 500
    save_fps = 20

    indices = random.sample(
        range(len(dataset)),
        k=min(num_debug_videos, len(dataset)),
    )

    for out_i, dataset_i in enumerate(tqdm(indices, desc="Saving debug videos")):
        try:
            data = dataset[dataset_i]

            info = {
                "type": data["type"],
                "view_mode": data["view_mode"],
                "target_height": data["target_height"],
                "target_width": data["target_width"],
                "sample_vid_len": data["sample_vid_len"],
                "fps_downsample": data["fps_downsample"],
                "start_idx": data["start_idx"],
                "end_idx": data["end_idx"],
                "prompt": data["prompt"],
                "save_fps": save_fps,
            }

            debug_frames = draw_info_on_video_frames(
                frames=data["video"],
                info=info,
            )
            
            control_debug_frames = draw_info_on_video_frames(
                frames=data["control_video"],
                info=info,
            )

            save_path = os.path.join(
                save_dir,
                f"debug_{out_i:03d}_{data['type']}_{data['view_mode']}_{data['target_width']}x{data['target_height']}_ds{data['fps_downsample']}.mp4",
            )

            save_pil_list_to_video(
                debug_frames,
                save_path,
                fps=save_fps,
            )

            control_save_path = os.path.join(
                save_dir,
                f"debug_control_{out_i:03d}_{data['type']}_{data['view_mode']}_{data['target_width']}x{data['target_height']}_ds{data['fps_downsample']}.mp4",
            )

            save_pil_list_to_video(
                control_debug_frames,
                control_save_path,  
                fps=save_fps,
            )

        except Exception as e:
            print(f"❌ debug sample failed: out_i={out_i}, dataset_i={dataset_i}, err={e}")
