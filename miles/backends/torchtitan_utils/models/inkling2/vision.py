"""Frozen Inkling2 vision tower, image processor, and token-space processor adapter.

Follows SGLang's ``sglang.srt.models.inkling2_vision.Inkling2VisionEncoder`` and
``sglang.srt.multimodal.inkling2.image_processing.Inkling2ImageProcessor`` so images are
preprocessed and encoded identically to the rollout engine, while remaining self-contained
when running inside container images whose SGLang predates Inkling2 vision support.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import safetensors
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

IMAGE_PLACEHOLDER_TOKEN = "<|unused_200054|>"
IMAGE_PLACEHOLDER_TOKEN_ID = 200054

_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.2613026, 0.2757771], dtype=np.float32)
_VISION_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_VISION_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_POS_EMB_CHUNK_ROWS = 4096
_MAX_MERGED_PATCHES_PER_VISION_CHUNK = 16384


def is_inkling2_checkpoint_dir(path: str | os.PathLike) -> bool:
    config_path = Path(path) / "config.json"
    if not config_path.is_file():
        return False
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(cfg, dict) and cfg.get("model_type") in ("inkling2", "inkling2_loop", "inkling2_mm_model")


def _load_image_bytes(image: bytes | bytearray | memoryview | str | os.PathLike | Image.Image) -> bytes:
    if isinstance(image, (bytes, bytearray, memoryview)):
        return bytes(image)
    if isinstance(image, Image.Image):
        buffer = io.BytesIO()
        mode = "RGBA" if image.has_transparency_data else "RGB"
        with image.convert(mode) as pixels:
            pixels.save(buffer, format="PNG")
        return buffer.getvalue()
    if isinstance(image, os.PathLike):
        return Path(image).read_bytes()
    if not isinstance(image, str):
        raise TypeError("Expected image bytes, a PIL image, a path, or a data/file URL")
    if image.startswith("data:"):
        header, separator, payload = image.partition(",")
        if not separator or ";base64" not in header:
            raise ValueError("Expected a base64 data URI")
        return base64.b64decode(payload, validate=True)
    if "://" in image and not image.startswith("file://"):
        raise ValueError(f"Unsupported image URL scheme: {image.split('://', 1)[0]!r}")
    return Path(image.removeprefix("file://")).read_bytes()


def _decode_rgb(image_bytes: bytes) -> np.ndarray:
    if image_bytes.startswith(b"\xff\xd8") and not image_bytes.endswith(b"\xff\xd9"):
        image_bytes += b"\xff\xd9"
    with Image.open(io.BytesIO(image_bytes)) as image:
        image.load()
        if not image.has_transparency_data:
            return np.array(image.convert("RGB"), dtype=np.uint8)
        rgba = np.array(image.convert("RGBA"), dtype=np.uint16)
    height, width, _ = rgba.shape
    y, x = np.ogrid[:height, :width]
    background = np.where((x // 8 + y // 8) % 2 == 0, 204, 153).astype(np.uint16)
    alpha = rgba[:, :, 3:4]
    return ((rgba[:, :, :3] * alpha + background[:, :, None] * (255 - alpha) + 127) // 255).astype(np.uint8)


class Inkling2ImageProcessor:
    """Black-padded 40x40 image preprocessor matching SGLang's ``Inkling2ImageProcessor``."""

    patch_size = 40
    temporal_patch_size = 2

    def count_tokens_for_image(self, width: int, height: int) -> int:
        if width <= 0 or height <= 0:
            return 0
        return ((width + 39) // 40) * ((height + 39) // 40)

    def _encode_one(self, image: Any) -> tuple[torch.Tensor, torch.Tensor, int]:
        pixels = _decode_rgb(_load_image_bytes(image))
        height, width, _ = pixels.shape
        rows, columns = (height + 39) // 40, (width + 39) // 40
        padded = np.full((rows * 40, columns * 40, 3), -1.0, dtype=np.float32)
        padded[:height, :width] = pixels
        normalized = (padded / np.float32(255.0) - _CLIP_MEAN) / _CLIP_STD
        patches = (
            torch.from_numpy(normalized)
            .reshape(rows, 40, columns, 40, 3)
            .permute(0, 2, 1, 3, 4)
            .reshape(rows * columns, 1, 40, 40, 3)
            .to(torch.bfloat16)
            .expand(-1, 2, -1, -1, -1)
            .contiguous()
        )
        grid = torch.tensor([[1, rows, columns]], dtype=torch.int64)
        return patches, grid, rows * columns

    def preprocess(self, images: Sequence[Any]) -> dict[str, Any]:
        if not isinstance(images, (list, tuple)):
            images = [images]
        if not images:
            return {
                "vision_patches_bthwc": torch.empty((0, 2, 40, 40, 3), dtype=torch.bfloat16),
                "vision_grid_thw": torch.empty((0, 3), dtype=torch.int64),
                "num_tokens": [],
            }
        patches_list, grids_list, num_tokens = [], [], []
        for image in images:
            patches, grid, count = self._encode_one(image)
            patches_list.append(patches)
            grids_list.append(grid)
            num_tokens.append(count)
        return {
            "vision_patches_bthwc": torch.cat(patches_list, dim=0),
            "vision_grid_thw": torch.cat(grids_list, dim=0),
            "num_tokens": num_tokens,
        }


def _renormalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    rgb = x.float() * std.float() + mean.float()
    return (2.0 * rgb - 1.0).to(x.dtype)


def _position_embeddings(
    grid: torch.Tensor, y: torch.Tensor, x: torch.Tensor, heights: torch.Tensor, widths: torch.Tensor
) -> torch.Tensor:
    if grid.is_cuda:
        try:
            from sglang.kernels.ops.embeddings.inkling2_bilinear_interpolate import bilinear_interpolate_rows

            return bilinear_interpolate_rows(grid, y, x, heights, widths)
        except ImportError:
            pass

    h_grid, w_grid, dim = grid.shape
    grid_f = grid.float()
    grid_flat = grid_f.reshape(h_grid, w_grid * dim)
    dist_h = torch.arange(h_grid, device=grid.device, dtype=torch.float32)[None, :] + 0.5
    dist_w = torch.arange(w_grid, device=grid.device, dtype=torch.float32)[None, :] + 0.5

    def _weights(indices: torch.Tensor, targets: torch.Tensor, dist: torch.Tensor, size: int) -> torch.Tensor:
        center = (size / targets.float()) * (indices.float() + 0.5)
        w = (1.0 - (dist - center[:, None]).abs()).clamp(min=0.0)
        return w / w.sum(dim=1, keepdim=True)

    # Chunked 2-step contraction keeps memory O(chunk * G * D) instead of O(N * G^2 * D).
    out = torch.empty((y.shape[0], dim), device=grid.device, dtype=grid.dtype)
    for start in range(0, y.shape[0], _POS_EMB_CHUNK_ROWS):
        end = min(start + _POS_EMB_CHUNK_ROWS, y.shape[0])
        wy = _weights(y[start:end], heights[start:end], dist_h, h_grid)
        wx = _weights(x[start:end], widths[start:end], dist_w, w_grid)
        tmp = torch.matmul(wy, grid_flat).reshape(end - start, w_grid, dim)
        out[start:end] = (tmp * wx.unsqueeze(-1)).sum(dim=1).to(grid.dtype)
    return out


def _rotary(q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if q.is_cuda:
        try:
            from sglang.kernels.ops.attention.inkling2_vision_rope import apply_rotary_qk

            return apply_rotary_qk(q, k, positions)
        except ImportError:
            pass

    dim = q.shape[-1]
    frequencies = 1.0 / (10000.0 ** (torch.arange(0, dim, 4, device=q.device, dtype=torch.float32) / dim))
    angles = torch.cat((positions[:, 1, None].float() * frequencies, positions[:, 0, None].float() * frequencies), dim=-1)
    cos = angles.cos()[:, None, :]
    sin = angles.sin()[:, None, :]

    def _rotate(value: torch.Tensor) -> torch.Tensor:
        pairs = value.float().reshape(*value.shape[:-1], -1, 2)
        even, odd = pairs[..., 0], pairs[..., 1]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2).to(value.dtype)

    return _rotate(q), _rotate(k)


class Inkling2VisionAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.num_heads = heads
        self.head_dim = width // heads
        self.q_proj = nn.Linear(width, width, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(width, width, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(width, width, dtype=torch.bfloat16)
        self.out_proj = nn.Linear(width, width, dtype=torch.bfloat16)

    def forward(
        self, hidden: torch.Tensor, positions: torch.Tensor, lengths: list[int], cu_seqlens: torch.Tensor
    ) -> torch.Tensor:
        shape = (-1, self.num_heads, self.head_dim)
        q, k, v = (proj(hidden).reshape(shape) for proj in (self.q_proj, self.k_proj, self.v_proj))
        q, k = _rotary(q, k, positions)

        output = None
        if hidden.is_cuda and torch.cuda.get_device_capability(hidden.device)[0] in (9, 10, 12):
            try:
                from sglang.kernels.ops.attention.flash_attn.cute import flash_attn_varlen_func

                max_length = max(257, max(lengths))
                output, _ = flash_attn_varlen_func(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu_seqlens,
                    cu_seqlens_k=cu_seqlens,
                    max_seqlen_q=max_length,
                    max_seqlen_k=max_length,
                    softmax_scale=self.head_dim**-0.5,
                    causal=False,
                    deterministic=True,
                )
            except ImportError:
                output = None

        if output is None:
            output = torch.cat(
                [
                    F.scaled_dot_product_attention(
                        qi.transpose(0, 1).unsqueeze(0),
                        ki.transpose(0, 1).unsqueeze(0),
                        vi.transpose(0, 1).unsqueeze(0),
                        scale=self.head_dim**-0.5,
                    )
                    .squeeze(0)
                    .transpose(0, 1)
                    for qi, ki, vi in zip(q.split(lengths), k.split(lengths), v.split(lengths), strict=True)
                ],
                dim=0,
            )
        return self.out_proj(output.reshape(hidden.shape))


class Inkling2VisionMLP(nn.Module):
    def __init__(self, width: int, intermediate_size: int):
        super().__init__()
        self.c_fc = nn.Linear(width, intermediate_size, dtype=torch.bfloat16)
        self.c_proj = nn.Linear(intermediate_size, width, dtype=torch.bfloat16)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(hidden)))


class Inkling2VisionLayerScale(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(width, dtype=torch.bfloat16))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden * self.gamma


class Inkling2VisionLayer(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        width, eps = config["hidden_size"], config["layer_norm_eps"]
        self.ln_1 = nn.LayerNorm(width, eps=eps, dtype=torch.bfloat16)
        self.self_attn = Inkling2VisionAttention(width, config["num_attention_heads"])
        self.ln_2 = nn.LayerNorm(width, eps=eps, dtype=torch.bfloat16)
        self.mlp = Inkling2VisionMLP(width, int(width * config["mlp_ratio"]))
        self.ls_1 = Inkling2VisionLayerScale(width)
        self.ls_2 = Inkling2VisionLayerScale(width)

    def forward(
        self, hidden: torch.Tensor, positions: torch.Tensor, lengths: list[int], cu_seqlens: torch.Tensor
    ) -> torch.Tensor:
        hidden = hidden + self.ls_1(self.self_attn(self.ln_1(hidden), positions, lengths, cu_seqlens))
        return hidden + self.ls_2(self.mlp(self.ln_2(hidden)))


class Inkling2VisionEmbeddings(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        width = config["hidden_size"]
        self.patch_embedding = nn.Linear(3 * config["native_patch_size"] ** 2, width, bias=False, dtype=torch.bfloat16)
        self.position_embedding = nn.Parameter(torch.zeros(config["posemb_grid_size"] ** 2, width, dtype=torch.bfloat16))
        self.class_embedding = nn.Parameter(torch.zeros(width, dtype=torch.bfloat16))
        self.cls_position_embedding = nn.Parameter(torch.zeros(width, dtype=torch.bfloat16))

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.patch_embedding(pixels)


class Inkling2VisionBackbone(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.embeddings = Inkling2VisionEmbeddings(config)
        self.ln_pre = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"], dtype=torch.bfloat16)
        self.layers = nn.ModuleList([Inkling2VisionLayer(config) for _ in range(config["num_hidden_layers"])])


class Inkling2VisionEncoder(nn.Module):
    """Pure-PyTorch Inkling2 vision tower matching ``sglang.srt.models.inkling2_vision.Inkling2VisionEncoder``."""

    def __init__(self, vision_config: dict[str, Any], text_hidden_size: int):
        super().__init__()
        for key in (
            "temporal_patch_size",
            "native_patch_size",
            "adapter_merge_size",
            "projection_hidden_dim",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "posemb_grid_size",
        ):
            value = vision_config[key]
            if type(value) is not int or value <= 0:
                raise ValueError(f"vision_config.{key} must be a positive integer")
        if type(text_hidden_size) is not int or text_hidden_size <= 0:
            raise ValueError("text_hidden_size must be a positive integer")
        for key in ("mlp_ratio", "layer_norm_eps"):
            value = vision_config[key]
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"vision_config.{key} must be finite and positive")
        width, heads = vision_config["hidden_size"], vision_config["num_attention_heads"]
        if width % heads or width // heads not in (4, 8, 16, 32, 64, 128):
            raise ValueError("Vision head dimension must be one of 4, 8, 16, 32, 64, 128")
        intermediate_size = width * vision_config["mlp_ratio"]
        if not math.isfinite(intermediate_size) or intermediate_size != int(intermediate_size):
            raise ValueError("Vision MLP intermediate size must be an integer")
        if type(vision_config["projector_bias"]) is not bool:
            raise ValueError("vision_config.projector_bias must be a boolean")

        self.config = dict(vision_config)
        self.text_hidden_size = text_hidden_size
        self.patch_size = vision_config["native_patch_size"]
        self.merge_size = vision_config["adapter_merge_size"]
        self.temporal_patch_size = vision_config["temporal_patch_size"]
        self.backbone = Inkling2VisionBackbone(vision_config)
        proj_hidden = vision_config["projection_hidden_dim"]
        self.proj_in = nn.Linear(
            self.merge_size**2 * width, proj_hidden, bias=vision_config["projector_bias"], dtype=torch.bfloat16
        )
        self.proj_out = nn.Linear(
            proj_hidden, text_hidden_size, bias=vision_config["projector_bias"], dtype=torch.bfloat16
        )
        for name, values in (("_clip_mean", _VISION_CLIP_MEAN), ("_clip_std", _VISION_CLIP_STD)):
            self.register_buffer(
                name, torch.tensor(values, dtype=torch.float32).reshape(1, 1, 1, 1, 3), persistent=False
            )

    def _preprocess_patches(self, patches: torch.Tensor) -> torch.Tensor:
        x = _renormalize(patches, self._clip_mean, self._clip_std)
        x = x.mean(dim=1)
        return x.permute(0, 3, 1, 2).contiguous().to(self.proj_out.weight.dtype)

    def _embed_images(
        self, patches: torch.Tensor, grid: list[list[int]]
    ) -> tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor]:
        m, p = self.merge_size, self.patch_size
        pixels, positions, heights, widths = [], [], [], []
        for image, (_, height, width) in zip(patches.split([h * w for _, h, w in grid]), grid, strict=True):
            native = image.reshape(height, width, 3, m, p, m, p)
            native = native.permute(0, 3, 1, 5, 4, 6, 2).reshape(-1, p * p * 3)
            pixels.extend((native.new_zeros((1, native.shape[1])), native))
            rows = torch.arange(height * width * m * m, device=patches.device)
            coordinates = torch.stack((rows // (width * m), rows % (width * m)), -1)
            positions.extend((coordinates.new_zeros((1, 2)), coordinates))
            heights.append(rows.new_full((rows.numel() + 1,), height * m))
            widths.append(rows.new_full((rows.numel() + 1,), width * m))
        pixels_t = torch.cat(pixels)
        positions_t = torch.cat(positions)
        lengths = [h * w * m * m + 1 for _, h, w in grid]
        cu_seqlens = torch.tensor([0, *lengths], dtype=torch.int32, device=patches.device).cumsum(0, dtype=torch.int32)
        embeddings = self.backbone.embeddings
        hidden = embeddings(pixels_t)
        grid_size = self.config["posemb_grid_size"]
        hidden = hidden + _position_embeddings(
            embeddings.position_embedding.reshape(grid_size, grid_size, -1),
            positions_t[:, 0].contiguous(),
            positions_t[:, 1].contiguous(),
            torch.cat(heights),
            torch.cat(widths),
        )
        cls_rows = cu_seqlens[:-1].long()
        hidden[cls_rows] = embeddings.class_embedding + embeddings.cls_position_embedding
        positions_t = (positions_t + 1).to(torch.int32)
        positions_t[cls_rows] = 0
        return self.backbone.ln_pre(hidden), positions_t, lengths, cu_seqlens

    def _pool(self, hidden: torch.Tensor, grid: list[list[int]], lengths: list[int]) -> torch.Tensor:
        m, width = self.merge_size, hidden.shape[-1]
        return torch.cat(
            [
                image[1:]
                .reshape(h, m, w, m, width)
                .permute(0, 2, 1, 3, 4)
                .reshape(h * w, m * m * width)
                for image, (_, h, w) in zip(hidden.split(lengths), grid, strict=True)
            ],
            dim=0,
        )

    def _forward_chunk(self, patches: torch.Tensor, grid: list[list[int]]) -> torch.Tensor:
        prep = self._preprocess_patches(patches)
        hidden, positions, lengths, cu_seqlens = self._embed_images(prep, grid)
        for layer in self.backbone.layers:
            hidden = layer(hidden, positions, lengths, cu_seqlens)
        pooled = self._pool(hidden, grid, lengths)
        return self.proj_out(F.gelu(self.proj_in(pooled)))

    def forward(self, vision_patches_bthwc: torch.Tensor, vision_grid_thw: torch.Tensor) -> torch.Tensor:
        if vision_patches_bthwc.dtype != torch.bfloat16:
            raise ValueError("Inkling2 image patches must use bfloat16")
        side = self.patch_size * self.merge_size
        if vision_patches_bthwc.ndim != 5 or tuple(vision_patches_bthwc.shape[1:]) != (
            self.temporal_patch_size,
            side,
            side,
            3,
        ):
            raise ValueError("Unexpected Inkling2 image patch shape")
        if vision_grid_thw.device.type != "cpu" or vision_grid_thw.ndim != 2 or vision_grid_thw.shape[1] != 3:
            raise ValueError("vision_grid_thw must be a CPU tensor with shape [num_images, 3]")
        if vision_grid_thw.dtype not in (torch.int32, torch.int64):
            raise ValueError("vision_grid_thw must contain integer dimensions")
        grid = vision_grid_thw.tolist()
        if any(t != 1 or h <= 0 or w <= 0 for t, h, w in grid):
            raise ValueError("Inkling2 vision requires nonempty image grids with temporal size 1")
        if sum(h * w for _, h, w in grid) != vision_patches_bthwc.shape[0]:
            raise ValueError("Image grids do not match the number of image patches")
        if not grid:
            return self.proj_out.weight.new_empty((0, self.text_hidden_size))

        # ViT attention is strictly per-image; chunking across images bounds peak VRAM on 100+-image episodes.
        outputs: list[torch.Tensor] = []
        patch_offset = 0
        chunk_grid: list[list[int]] = []
        chunk_patches = 0
        for row in grid:
            n = row[1] * row[2]
            if chunk_grid and chunk_patches + n > _MAX_MERGED_PATCHES_PER_VISION_CHUNK:
                outputs.append(self._forward_chunk(vision_patches_bthwc[patch_offset : patch_offset + chunk_patches], chunk_grid))
                patch_offset += chunk_patches
                chunk_grid = []
                chunk_patches = 0
            chunk_grid.append(row)
            chunk_patches += n
        if chunk_grid:
            outputs.append(self._forward_chunk(vision_patches_bthwc[patch_offset : patch_offset + chunk_patches], chunk_grid))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


def _load_visual_state_dict(hf_checkpoint: str | os.PathLike) -> dict[str, torch.Tensor]:
    ckpt_dir = Path(hf_checkpoint)
    index_path = ckpt_dir / "model.safetensors.index.json"
    weights: dict[str, torch.Tensor] = {}
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        by_file: dict[str, list[str]] = {}
        for key, filename in weight_map.items():
            if key.startswith("model.visual."):
                by_file.setdefault(filename, []).append(key)
        for filename, keys in sorted(by_file.items()):
            with safetensors.safe_open(str(ckpt_dir / filename), framework="pt", device="cpu") as f:
                for key in keys:
                    weights[key.removeprefix("model.visual.")] = f.get_tensor(key)
    else:
        single_path = ckpt_dir / "model.safetensors"
        if not single_path.is_file():
            raise FileNotFoundError(f"No safetensors weights found in {ckpt_dir}")
        with safetensors.safe_open(str(single_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith("model.visual."):
                    weights[key.removeprefix("model.visual.")] = f.get_tensor(key)
    if not weights:
        raise ValueError(f"Checkpoint {ckpt_dir} contains no model.visual.* weights")
    return weights


def load_frozen_inkling2_vision_tower(
    hf_checkpoint: str | os.PathLike, *, device: torch.device | str | None = None
) -> nn.Module:
    """Instantiate and load the frozen Inkling2 vision tower from ``hf_checkpoint`` (strict=True)."""
    config_path = Path(hf_checkpoint) / "config.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    vision_config = cfg.get("vision_config")
    if not isinstance(vision_config, dict):
        raise ValueError(f"Checkpoint {hf_checkpoint} has no vision_config")
    text_hidden_size = int(cfg["text_config"]["hidden_size"])
    weights = _load_visual_state_dict(hf_checkpoint)

    tower: nn.Module
    try:
        from sglang.srt.models.inkling2_vision import Inkling2VisionEncoder as SGLangInkling2VisionEncoder

        tower = SGLangInkling2VisionEncoder(vision_config, text_hidden_size)
    except ImportError:
        tower = Inkling2VisionEncoder(vision_config, text_hidden_size)

    tower.load_state_dict(weights, strict=True)
    if device is not None:
        tower = tower.to(device=device)
    return tower.requires_grad_(False).eval()


def encode_images_chunked(
    vision_tower: nn.Module,
    vision_patches_bthwc: torch.Tensor,
    vision_grid_thw: torch.Tensor,
    *,
    max_patches: int = _MAX_MERGED_PATCHES_PER_VISION_CHUNK,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Run any Inkling2 vision tower in whole-image chunks bounded by ``max_patches`` merged patches.

    ViT attention is strictly per-image, so chunking across whole images is mathematically
    identical while capping peak activation VRAM (and host-to-device patch transfer when ``device``
    is supplied for CPU-staged patches) for both SGLang's encoder and the pure-PyTorch fallback.
    """
    if vision_grid_thw.device.type != "cpu" or vision_grid_thw.ndim != 2 or vision_grid_thw.shape[1] != 3:
        raise ValueError("vision_grid_thw must be a CPU tensor with shape [num_images, 3]")
    if vision_grid_thw.dtype not in (torch.int32, torch.int64):
        raise ValueError("vision_grid_thw must contain integer dimensions")

    def _to_target(chunk: torch.Tensor) -> torch.Tensor:
        if device is None and dtype is None:
            return chunk
        return chunk.to(device=device or chunk.device, dtype=dtype or chunk.dtype)

    grid = vision_grid_thw.tolist()
    if not grid:
        return vision_tower(_to_target(vision_patches_bthwc), vision_grid_thw)
    total_patches = sum(h * w for _, h, w in grid)
    if total_patches <= max_patches or len(grid) == 1:
        return vision_tower(_to_target(vision_patches_bthwc), vision_grid_thw)

    outputs: list[torch.Tensor] = []
    patch_offset = 0
    img_start = 0
    chunk_patches = 0
    for idx, row in enumerate(grid):
        n = row[1] * row[2]
        if idx > img_start and chunk_patches + n > max_patches:
            outputs.append(
                vision_tower(
                    _to_target(vision_patches_bthwc[patch_offset : patch_offset + chunk_patches]),
                    vision_grid_thw[img_start:idx],
                )
            )
            patch_offset += chunk_patches
            img_start = idx
            chunk_patches = 0
        chunk_patches += n
    if img_start < len(grid):
        outputs.append(
            vision_tower(
                _to_target(vision_patches_bthwc[patch_offset : patch_offset + chunk_patches]),
                vision_grid_thw[img_start:],
            )
        )
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


def _partition_placeholder_spans(
    token_ids: Sequence[int], target_id: int, counts: Sequence[int]
) -> list[tuple[int, int]]:
    """Partition all occurrences of ``target_id`` into contiguous spans matching ``counts``.

    Handles adjacent images cleanly (two consecutive placeholder runs without a separator token)
    while still rejecting split runs, extra placeholders, or mismatched token counts.
    """
    positions = [idx for idx, tid in enumerate(token_ids) if tid == target_id]
    expected_total = sum(counts)
    if len(positions) != expected_total:
        raise ValueError(
            f"Inkling2 image placeholder mismatch: found {len(positions)} token(s) in input_ids "
            f"for {len(counts)} image(s) expecting {expected_total} patches"
        )
    spans: list[tuple[int, int]] = []
    cursor = 0
    for idx, count in enumerate(counts):
        if count <= 0:
            raise ValueError(f"Inkling2 image {idx} has non-positive patch count {count}")
        chunk = positions[cursor : cursor + count]
        start = chunk[0]
        if chunk[-1] - start + 1 != count:
            raise ValueError(
                f"Inkling2 image {idx} placeholder span is not contiguous (expected {count} consecutive tokens)"
            )
        spans.append((start, start + count))
        cursor += count
    return spans


class Inkling2TokenSpaceCore:
    """Token-space processor adapter for Inkling2 / Inkling2-Loop checkpoints.

    Matches the ``TokenSpaceProcessor`` surface consumed by both ``MultimodalSftRollout``
    (CPU placeholder expansion) and ``token_space_media_process`` (trainer feature rebuild
    with ``mm_spans`` / ``mm_modalities``).
    """

    requires_sglang_placement = True
    stage_tensors_on_cpu = True

    def __init__(self, *, image_token_id: int = IMAGE_PLACEHOLDER_TOKEN_ID) -> None:
        try:
            from sglang.srt.multimodal.inkling2 import Inkling2ImageProcessor as SGLangInkling2ImageProcessor

            self._image_processor: Any = SGLangInkling2ImageProcessor()
        except ImportError:
            self._image_processor = Inkling2ImageProcessor()
        self.image_token_id = int(image_token_id)
        self.strategy = SimpleNamespace(
            mm_token_expansion_params={"image_token_id": self.image_token_id},
            compute_mrope_positions=lambda _inputs: (None, None),
        )

    def expand_image_tokens(self, paths: Sequence[Any]) -> list[list[int]]:
        """Lightweight header-only token expansion for ``MediaExpander`` (no full tensor allocation).

        The trainer's rebuild still decodes full pixels via ``process()`` and asserts every expanded
        span length matches ``Inkling2ImageProcessor.preprocess()`` exactly.
        """
        expanded: list[list[int]] = []
        for source in paths:
            raw = _load_image_bytes(source)
            if raw.startswith(b"\xff\xd8") and not raw.endswith(b"\xff\xd9"):
                raw += b"\xff\xd9"
            with Image.open(io.BytesIO(raw)) as img:
                width, height = img.size
            count = self._image_processor.count_tokens_for_image(width, height)
            if count <= 0:
                raise ValueError(f"Invalid Inkling2 image dimensions: {(width, height)}")
            expanded.append([self.image_token_id] * count)
        return expanded

    async def process(
        self,
        *,
        image_data: Sequence[Any] | None = None,
        video_data: Sequence[Any] | None = None,
        audio_data: Sequence[Any] | None = None,
        input_ids: Sequence[int],
        mm_token_expansion_start_len: int = 0,
        image_device: str | None = None,
        compute_mrope_positions: bool = False,
    ) -> dict[str, Any]:
        del image_device, compute_mrope_positions
        if video_data or audio_data:
            raise ValueError("Inkling2 supports images only (no video or audio)")
        from sglang.srt.multimodal.modality import Modality

        images = list(image_data or [])
        ids = [int(t) for t in input_ids]
        if mm_token_expansion_start_len < 0 or mm_token_expansion_start_len > len(ids):
            raise ValueError(
                f"mm_token_expansion_start_len ({mm_token_expansion_start_len}) out of bounds "
                f"for input_ids length {len(ids)}"
            )
        if not images:
            if self.image_token_id in ids:
                raise ValueError("Found Inkling2 image placeholder(s) with no image_data")
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "mm_modalities": [],
                "mm_spans": [],
            }

        features = self._image_processor.preprocess(images)
        counts = [int(c) for c in features["num_tokens"]]

        if mm_token_expansion_start_len < len(ids):
            # Expansion mode: expand every single placeholder at index >= mm_token_expansion_start_len.
            prefix = ids[:mm_token_expansion_start_len]
            tail = ids[mm_token_expansion_start_len:]
            tail_positions = [i for i, tid in enumerate(tail) if tid == self.image_token_id]
            num_prior = len(counts) - len(tail_positions)
            if num_prior < 0:
                raise ValueError(
                    f"Inkling2 expansion mismatch: found {len(tail_positions)} placeholder(s) after "
                    f"offset {mm_token_expansion_start_len}, exceeding total {len(counts)} image(s)"
                )
            prior_runs = _partition_placeholder_spans(prefix, self.image_token_id, counts[:num_prior])
            expanded = list(prefix)
            spans: list[list[tuple[int, int]]] = [[run] for run in prior_runs]
            new_cursor = num_prior
            for tid in tail:
                if tid == self.image_token_id:
                    n = counts[new_cursor]
                    new_cursor += 1
                    start = len(expanded)
                    expanded.extend([self.image_token_id] * n)
                    spans.append([(start, start + n)])
                else:
                    expanded.append(tid)
            ids = expanded
        else:
            # Trainer rebuild mode: input_ids already hold expanded runs of image_token_id.
            runs = _partition_placeholder_spans(ids, self.image_token_id, counts)
            spans = [[run] for run in runs]

        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "vision_patches_bthwc": features["vision_patches_bthwc"],
            "vision_grid_thw": features["vision_grid_thw"],
            "mm_modalities": [Modality.IMAGE] * len(counts),
            "mm_spans": spans,
        }
