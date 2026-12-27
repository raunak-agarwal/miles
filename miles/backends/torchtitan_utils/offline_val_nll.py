"""In-trainer FSDP2/EP-safe offline validation NLL evaluation for Inkling2."""

from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

# Must match train/sft/eval_val_nll.py role_mask encoding.
ROLE_REASONING = 1
ROLE_TOOL_CALL = 2
ROLE_FINAL_TEXT = 3
ROLE_FRAMING = 4
ROLE_INTERMEDIATE_TEXT = 5

_BUCKETS = ("total", "action", "tool_call", "final_text", "intermediate_text", "reasoning", "framing")
_PAD_SEQ_LEN = 128


class OfflineValNllDataset:
    """Verified, cached read-only view of ``val_nll_dataset.{json,npz}``."""

    def __init__(self, val_dir: Path) -> None:
        self.val_dir = Path(val_dir)
        manifest_path = self.val_dir / "val_nll_dataset.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing offline val NLL manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        npz_path = self.val_dir / manifest["npz_file"]
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing offline val NLL payload: {npz_path}")
        expected_sha = manifest.get("npz_sha256")
        if not expected_sha:
            raise ValueError(f"Offline val NLL manifest {manifest_path} missing required npz_sha256")
        got_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
        if got_sha != expected_sha:
            raise ValueError(f"Offline val NLL NPZ sha256 mismatch for {npz_path}")
        with np.load(npz_path, allow_pickle=False) as arr:
            self.token_ids = arr["token_ids"]
            self.role_mask = arr["role_mask"]
            self.offsets = arr["offsets"]
        self.manifest = manifest
        self.episodes: list[dict[str, Any]] = manifest["episodes"]
        # Sort descending by length so every lockstep FSDP2/EP round pairs similarly long sequences.
        self.order = sorted(range(len(self.episodes)), key=lambda i: self.episodes[i]["total_tokens"], reverse=True)


def aggregate_val_nll_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "episodes": len(rows),
        "unique_tasks": len({r["task_name"] for r in rows}),
        "total_context_tokens": sum(r["total_tokens"] for r in rows),
    }
    for key in _BUCKETS:
        tok_nll_sum = sum(r[key][0] for r in rows)
        tok_cnt = sum(r[key][1] for r in rows)
        tok_corr = sum(r[key][2] for r in rows)
        w_sum = sum(r["row_weight"] for r in rows if r[key][1] > 0)
        ep_mean_num = sum(r["row_weight"] * (r[key][0] / r[key][1]) for r in rows if r[key][1] > 0)
        out[key] = {
            "tokens": tok_cnt,
            "tok_nll": (tok_nll_sum / tok_cnt) if tok_cnt > 0 else None,
            "sample_nll": (ep_mean_num / w_sum) if w_sum > 0 else None,
            "top1_acc": (tok_corr / tok_cnt) if tok_cnt > 0 else None,
        }
    return out


def flatten_val_nll_wandb_metrics(
    summary: dict[str, Any],
    *,
    step: int,
    epoch: float,
    wall_sec: float,
) -> dict[str, float | int]:
    metrics: dict[str, float | int] = {
        "eval/step": int(step),
        "eval/epoch": float(epoch),
        "eval/val_nll/wall_sec": float(wall_sec),
    }

    def _put(key: str, val: Any) -> None:
        if val is not None and math.isfinite(float(val)):
            metrics[key] = float(val)

    all_s = summary.get("all") or {}
    ns_s = summary.get("non_shortcut") or {}
    _put("eval/val_nll/action_sample_nll", (all_s.get("action") or {}).get("sample_nll"))
    _put("eval/val_nll/action_top1_acc", (all_s.get("action") or {}).get("top1_acc"))
    _put("eval/val_nll/total_sample_nll", (all_s.get("total") or {}).get("sample_nll"))
    _put("eval/val_nll/tool_call_tok_nll", (all_s.get("tool_call") or {}).get("tok_nll"))
    _put("eval/val_nll/final_text_tok_nll", (all_s.get("final_text") or {}).get("tok_nll"))
    _put("eval/val_nll/reasoning_tok_nll", (all_s.get("reasoning") or {}).get("tok_nll"))
    _put("eval/val_nll/non_shortcut_action_sample_nll", (ns_s.get("action") or {}).get("sample_nll"))

    for cat, cdata in (summary.get("by_category") or {}).items():
        _put(f"eval/val_nll/cat/{cat}", (cdata.get("action") or {}).get("sample_nll"))
    return metrics


class _HostStagedTensor:
    """Opaque wrapper so FSDP2 root pre-forward does not eagerly move CPU patches to CUDA."""

    __slots__ = ("tensor",)

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor


def _bucket_stats(nll_all: torch.Tensor, corr_all: torch.Tensor, mask_b: torch.Tensor) -> list[float | int]:
    cnt = int(mask_b.sum().item())
    if cnt == 0:
        return [0.0, 0, 0]
    return [float(nll_all[mask_b].sum().item()), cnt, int(corr_all[mask_b].sum().item())]


def evaluate_offline_val_nll(
    model,
    dataset: OfflineValNllDataset,
    *,
    device: torch.device,
    step: int,
    epoch: float,
    tile_size: int = 1024,
    out_dir: Path | None = None,
    max_context_length: int | None = None,
    parallelism=None,
    reshard_fn=None,
) -> dict[str, float | int] | None:
    """Evaluate ``model`` in lockstep across all ranks on ``dataset`` without mutating training state.

    Returns the flat W&B metric dictionary on rank 0 (and ``None`` on other ranks).
    """
    from miles.backends.torchtitan_utils.models.inkling2.vision import Inkling2ImageProcessor

    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0

    if max_context_length is not None:
        max_ep = max((int(ep["total_tokens"]) for ep in dataset.episodes), default=0)
        if max_ep > max_context_length:
            raise ValueError(
                f"Offline val NLL episode length {max_ep} exceeds --seq-length {max_context_length}"
            )

    my_indices = [idx for pos, idx in enumerate(dataset.order) if pos % world_size == rank]
    n_rounds = math.ceil(len(dataset.order) / world_size) if dataset.order else 0

    was_training = model.training
    orig_ckpt = getattr(model, "activation_checkpoint", False)
    saved_router_counts: list[tuple[torch.Tensor, torch.Tensor]] = []
    for mod in model.modules():
        buf = getattr(mod, "tokens_per_expert_E", None)
        if isinstance(buf, torch.Tensor):
            saved_router_counts.append((buf, buf.detach().clone()))

    cap = float(getattr(model, "final_logit_softcapping", 0.0) or 0.0)
    unpadded_vocab = int(getattr(model, "unpadded_vocab_size", model.config.vocab_size))
    img_proc = Inkling2ImageProcessor()
    local_rows: list[dict[str, Any]] = []

    t0 = time.monotonic()
    if device.type == "cuda":
        import gc

        gc.collect()
        torch.cuda.empty_cache()
    model.eval()
    if hasattr(model, "activation_checkpoint"):
        model.activation_checkpoint = False
    try:
        with contextlib.ExitStack() as stack:
            stack.enter_context(torch.no_grad())
            if parallelism is not None:
                stack.enter_context(parallelism.activate_spmd())
            for r_idx in range(n_rounds):
                if r_idx < len(my_indices):
                    ep_idx = my_indices[r_idx]
                    ep = dataset.episodes[ep_idx]
                    s0, s1 = int(dataset.offsets[ep_idx]), int(dataset.offsets[ep_idx + 1])
                    toks_np = dataset.token_ids[s0:s1]
                    roles_np = dataset.role_mask[s0:s1]
                    tokens = torch.from_numpy(toks_np.astype(np.int64)).to(device=device)
                    positions = torch.arange(tokens.numel(), dtype=torch.long, device=device)

                    mm_inputs = None
                    if ep["images"]:
                        proc = img_proc.preprocess(ep["images"])
                        mm_inputs = {
                            "vision_patches_bthwc": _HostStagedTensor(proc["vision_patches_bthwc"]),
                            "vision_grid_thw": proc["vision_grid_thw"],
                            "mm_image_positions": torch.tensor(ep["mm_vision_positions"], dtype=torch.long),
                        }

                    roles_t = torch.from_numpy(roles_np).to(device=device)
                    sup_pos = torch.nonzero(roles_t > 0, as_tuple=True)[0]
                    sup_pos = sup_pos[sup_pos >= 1]
                    tgt_sel = tokens.index_select(0, sup_pos)
                    role_sel = roles_t.index_select(0, sup_pos)

                    # Execute norm + tiled lm_head inside one root forward pass so FSDP2's grouped
                    # norm+lm_head unit completes cleanly under no_grad().
                    nll_all, corr_all = model(
                        tokens,
                        positions,
                        multimodal_train_inputs=mm_inputs,
                        tiled_eval_targets=(sup_pos, tgt_sel, tile_size),
                    )
                    local_rows.append(
                        {
                            "index": ep_idx,
                            "task_name": ep["task_name"],
                            "category": ep["category"],
                            "is_shortcut": ep["is_shortcut"],
                            "row_weight": ep["row_weight"],
                            "total_tokens": ep["total_tokens"],
                            "total": _bucket_stats(nll_all, corr_all, role_sel > 0),
                            "action": _bucket_stats(
                                nll_all,
                                corr_all,
                                (role_sel == ROLE_TOOL_CALL)
                                | (role_sel == ROLE_FINAL_TEXT)
                                | (role_sel == ROLE_INTERMEDIATE_TEXT),
                            ),
                            "tool_call": _bucket_stats(nll_all, corr_all, role_sel == ROLE_TOOL_CALL),
                            "final_text": _bucket_stats(nll_all, corr_all, role_sel == ROLE_FINAL_TEXT),
                            "intermediate_text": _bucket_stats(nll_all, corr_all, role_sel == ROLE_INTERMEDIATE_TEXT),
                            "reasoning": _bucket_stats(nll_all, corr_all, role_sel == ROLE_REASONING),
                            "framing": _bucket_stats(nll_all, corr_all, role_sel == ROLE_FRAMING),
                        }
                    )
                    del nll_all, corr_all, tokens, positions, mm_inputs, roles_t, sup_pos, tgt_sel, role_sel
                else:
                    # Lockstep dummy rank participation for FSDP2/EP=8 AllToAll + grouped norm/lm_head.
                    pad_tokens = torch.zeros((_PAD_SEQ_LEN,), dtype=torch.long, device=device)
                    pad_positions = torch.arange(_PAD_SEQ_LEN, dtype=torch.long, device=device)
                    empty_idx = torch.empty((0,), dtype=torch.long, device=device)
                    model(
                        pad_tokens,
                        pad_positions,
                        tiled_eval_targets=(empty_idx, empty_idx, tile_size),
                    )
                    del pad_tokens, pad_positions, empty_idx
    finally:
        try:
            from torch.distributed.fsdp import FSDPModule

            for mod in model.modules():
                if isinstance(mod, FSDPModule):
                    mod.reshard()
        except Exception:
            if reshard_fn is not None:
                reshard_fn()
        if hasattr(model, "activation_checkpoint"):
            model.activation_checkpoint = orig_ckpt
        for buf, orig_val in saved_router_counts:
            buf.copy_(orig_val)
        model.train(was_training)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if dist.is_initialized() and world_size > 1:
        gathered: list[list[dict[str, Any]]] = [None] * world_size  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_rows)
        all_rows = [row for part in gathered for row in part]
    else:
        all_rows = list(local_rows)
    wall_sec = time.monotonic() - t0

    if rank != 0:
        return None

    all_rows.sort(key=lambda r: r["index"])
    non_sc = [r for r in all_rows if not r["is_shortcut"]]
    by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in all_rows:
        by_cat[r["category"]].append(r)

    summary = {
        "step": int(step),
        "epoch": float(epoch),
        "val_dir": str(dataset.val_dir),
        "wall_sec": round(wall_sec, 2),
        "world_size": world_size,
        "all": aggregate_val_nll_rows(all_rows),
        "non_shortcut": aggregate_val_nll_rows(non_sc),
        "by_category": {c: aggregate_val_nll_rows(c_rows) for c, c_rows in sorted(by_cat.items())},
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / f"step_{step}.json"
        tmp = out_dir / f".step_{step}.json.tmp.{os.getpid()}"
        tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, dst)

    def _fmt(v: float | None) -> str:
        return f"{v:.4f}" if v is not None else "n/a"

    a = summary["all"]
    ns = summary["non_shortcut"]
    logger.info(
        "offline_val_nll step=%d epoch=%.2f wall=%.1fs | "
        "all: tot_sNLL=%s act_sNLL=%s act_tNLL=%s act_acc=%s tool_tNLL=%s fin_tNLL=%s rea_tNLL=%s | "
        "non_shortcut: act_sNLL=%s act_acc=%s",
        step,
        epoch,
        wall_sec,
        _fmt(a["total"]["sample_nll"]),
        _fmt(a["action"]["sample_nll"]),
        _fmt(a["action"]["tok_nll"]),
        _fmt(a["action"]["top1_acc"]),
        _fmt(a["tool_call"]["tok_nll"]),
        _fmt(a["final_text"]["tok_nll"]),
        _fmt(a["reasoning"]["tok_nll"]),
        _fmt(ns["action"]["sample_nll"]),
        _fmt(ns["action"]["top1_acc"]),
    )
    return flatten_val_nll_wandb_metrics(summary, step=step, epoch=epoch, wall_sec=wall_sec)
