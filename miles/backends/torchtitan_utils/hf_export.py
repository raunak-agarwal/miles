"""Write the trained model as an HF checkpoint the rollout engine can load (--save-hf)."""

import json
import logging
import os
import shutil
from collections import deque
from collections.abc import Iterator
from pathlib import Path

import safetensors
import torch
import torch.distributed as dist
from safetensors.torch import save_file

from miles.backends.torchtitan_utils.hf_weight_iterator import checkpoint_dtypes, checkpoint_shard_files, hf_weights
from miles.utils.distributed_utils import agree_on_failure_context

logger = logging.getLogger(__name__)

_SHARD_BYTES = 4 << 30


def _validate_export_target(target: Path) -> None:
    if not target.exists():
        return
    if not target.is_dir():
        raise ValueError(f"HF export target {target} exists and is not a directory")
    # Refuse to wipe a training-checkpoint root (e.g. --save-hf accidentally pointing at --save).
    forbidden = {"torchtitan", "rollout", "published_weight_version"}
    existing = {p.name for p in target.iterdir()}
    bad = sorted((existing & forbidden) | {n for n in existing if n.startswith("step-")})
    if bad:
        raise ValueError(
            f"Refusing to overwrite {target}: contains non-HF checkpoint entries {bad}; "
            "use a dedicated --save-hf directory separate from --save"
        )


def save_hf_checkpoint(trainer, *, hf_checkpoint: str, path: str) -> None:
    """Collective: every rank gathers the weights, rank 0 writes a complete checkpoint to ``path``.

    Trained tensors keep the source checkpoint's dtypes; tensors the trainer does not hold (frozen towers,
    MTP) and the non-weight files are copied from ``hf_checkpoint``.
    """
    target = Path(path).resolve()
    source = Path(hf_checkpoint).resolve()
    if target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError("HF export directory must be outside the source checkpoint and must not be an ancestor of it")
    _validate_export_target(target)
    weights = hf_weights(trainer, complete_across_pp=True)
    with agree_on_failure_context(context="HF checkpoint export"):
        try:
            if dist.get_rank() == 0:
                _write_hf_checkpoint(weights, hf_checkpoint=hf_checkpoint, path=path)
        finally:
            # Finish the same gathers on every rank even if the writer runs out of disk space.
            deque(weights, maxlen=0)


def _write_hf_checkpoint(weights: Iterator[tuple[str, torch.Tensor]], *, hf_checkpoint: str, path: str) -> None:
    target = Path(path).resolve()
    _validate_export_target(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Clean stale staging/backup dirs left by crashed earlier exports of this target.
    for stale in target.parent.glob(f".{target.name}.tmp.*"):
        shutil.rmtree(stale, ignore_errors=True)
    staging = target.parent / f".{target.name}.tmp.{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=False)
    try:
        source_dtypes = checkpoint_dtypes(hf_checkpoint)
        weight_map = _write_trained_shards(weights, dtypes=source_dtypes, path=str(staging))
        num_trained = len(weight_map)
        if num_trained == 0:
            raise RuntimeError("HF export produced 0 trained tensors; refusing to publish untouched source weights")
        # For multimodal Inkling2 checkpoints (model.llm.* + model.visual.*), verify every text-backbone
        # tensor in the source checkpoint was produced by the trainer rather than silently copied untouched.
        expected_llm = {name for name in source_dtypes if name.startswith("model.llm.")}
        if expected_llm:
            missing_llm = sorted(expected_llm - set(weight_map))
            if missing_llm:
                raise RuntimeError(
                    f"HF export missing {len(missing_llm)} trained model.llm.* tensor(s), "
                    f"first missing: {missing_llm[:5]}"
                )
        weight_map.update(_copy_untouched_tensors(hf_checkpoint, trained=set(weight_map), path=str(staging)))
        _copy_files_outside_the_index(hf_checkpoint, path=str(staging))
        with open(staging / "model.safetensors.index.json", "w") as f:
            json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=1)
        backup = target.parent / f".{target.name}.bak.{os.getpid()}"
        if backup.exists():
            shutil.rmtree(backup)
        if target.exists():
            os.replace(target, backup)
        try:
            os.replace(staging, target)
        except Exception:
            if backup.exists() and not target.exists():
                os.replace(backup, target)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
    logger.info(f"saved HF checkpoint to {path}: {num_trained} trained, {len(weight_map) - num_trained} copied")


def _write_trained_shards(
    weights: Iterator[tuple[str, torch.Tensor]], *, dtypes: dict[str, torch.dtype], path: str
) -> dict[str, str]:
    weight_map: dict[str, str] = {}
    shard: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    num_shards = 0
    for name, tensor in weights:
        shard[name] = tensor.detach().to(dtypes.get(name, tensor.dtype)).cpu().contiguous()
        shard_bytes += shard[name].nbytes
        if shard_bytes >= _SHARD_BYTES:
            weight_map.update(_save_shard(shard, path=path, file_name=f"model-trained-{num_shards:05d}.safetensors"))
            shard, shard_bytes, num_shards = {}, 0, num_shards + 1
    if shard:
        weight_map.update(_save_shard(shard, path=path, file_name=f"model-trained-{num_shards:05d}.safetensors"))
    return weight_map


def _copy_untouched_tensors(hf_checkpoint: str, *, trained: set[str], path: str) -> dict[str, str]:
    weight_map: dict[str, str] = {}
    for index, source_file in enumerate(checkpoint_shard_files(hf_checkpoint)):
        with safetensors.safe_open(os.path.join(hf_checkpoint, source_file), framework="pt") as source:
            untouched = {name: source.get_tensor(name) for name in source.keys() if name not in trained}
        if untouched:
            weight_map.update(_save_shard(untouched, path=path, file_name=f"model-frozen-{index:05d}.safetensors"))
    return weight_map


def _save_shard(tensors: dict[str, torch.Tensor], *, path: str, file_name: str) -> dict[str, str]:
    save_file(tensors, os.path.join(path, file_name), metadata={"format": "pt"})
    return {name: file_name for name in tensors}


def _copy_files_outside_the_index(hf_checkpoint: str, *, path: str) -> None:
    # a weight file the index does not list (the MTP head's mtp.safetensors) is copied whole
    indexed = {*checkpoint_shard_files(hf_checkpoint), "model.safetensors.index.json"}
    for entry in os.listdir(hf_checkpoint):
        if entry in indexed:
            continue
        source = os.path.join(hf_checkpoint, entry)
        if os.path.isdir(source):
            shutil.copytree(source, os.path.join(path, entry), dirs_exist_ok=True)
        else:
            shutil.copy2(source, os.path.join(path, entry))
