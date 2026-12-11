from PIL import Image
import numpy as np
import math
from typing import Sequence, Any
from itertools import accumulate
import cv2
import time

from PIL import Image


def resize_exact_pil(
    images,
    target_height,
    target_width,
    interpolation=Image.BICUBIC,
):
    single_input = isinstance(images, Image.Image)
    if single_input:
        images = [images]

    out_images = []
    target_size = (target_width, target_height)
    for img in images:
        if img.size == target_size:
            out_images.append(img)
        else:
            out_images.append(img.resize(target_size, interpolation))

    if single_input:
        return out_images[0]
    return out_images


def resize_keep_ratio_center_crop_pil(
    images,
    target_height,
    target_width,
    interpolation=Image.BICUBIC,
):

    single_input = False

    if isinstance(images, Image.Image):
        images = [images]
        single_input = True

    out_images = []

    target_ratio = target_width / target_height

    for img in images:

        orig_w, orig_h = img.size
        orig_ratio = orig_w / orig_h

        if orig_ratio > target_ratio:
            new_h = target_height
            new_w = int(target_height * orig_ratio)

        else:
            new_w = target_width
            new_h = int(target_width / orig_ratio)

        img = img.resize((new_w, new_h), interpolation)

        left = (new_w - target_width) // 2
        top = (new_h - target_height) // 2
        right = left + target_width
        bottom = top + target_height

        img = img.crop((left, top, right, bottom))

        out_images.append(img)

    if single_input:
        return out_images[0]

    return out_images

def resize_with_pad_pil(images, target_height, target_width):
    if isinstance(images, Image.Image):
        images = [images]

    processed = []
    for img in images:
        w, h = img.size
        target_h, target_w = target_height, target_width

        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        padded = Image.new("RGB", (target_w, target_h), (0, 0, 0))
        paste_x = (target_w - new_w) // 2
        paste_y = (target_h - new_h) // 2
        padded.paste(resized, (paste_x, paste_y))

        processed.append(padded)

    return processed

def resize_with_pad(images, height, width):
    original_shape = images.shape
    images = images.reshape(-1, *original_shape[-3:])
    N, _, _, C = images.shape

    output = np.zeros((N, height, width, C), dtype=images.dtype)
    h, w = images.shape[1:3]
    scale = min(width / w, height / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    top = (height - new_h) // 2
    left = (width - new_w) // 2

    for i in range(N):
        img = images[i]
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        output[i, top:top+new_h, left:left+new_w] = resized

    result = output.reshape(*original_shape[:-3], height, width, -1)
    return result


def split_data(data: Sequence[Any], world_size: int = 1, rank: int = 0) -> list[Any]:
    data_size = len(data)
    local_size = math.floor(data_size / world_size)
    local_size_list = [local_size for _ in range(world_size)]
    for i in range(data_size - local_size * world_size):
        local_size_list[i] += 1
    assert sum(local_size_list) == data_size
    local_size_list = [0] + list(accumulate(local_size_list))
    begin = local_size_list[rank]
    end = local_size_list[rank + 1]
    data = data[begin:end]
    return data
