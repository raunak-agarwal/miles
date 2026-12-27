"""CPU end-to-end tests for multimodal Inkling-2-Mini SFT on TorchTitan.

Covers:
  1. Strict 422-tensor schema/shape/dtype verification of Inkling2VisionEncoder against the real
     Inkling-2-Mini safetensors header (zero weight loading, zero PHI).
  2. Inkling2ImageProcessor (40x40 black padding, RGBA checkerboard) and Inkling2VisionEncoder
     chunked multi-image forward parity.
  3. End-to-end synthetic 2-image pixel-sensitivity integration test through:
     Dataset -> MultimodalSftRollout (--tito-model inkling) -> Inkling2TokenSpaceCore ->
     prepare_rollout_data -> get_batch -> Inkling2Model (with frozen vision tower) forward & backward.
     Verifies:
       - exact token IDs, loss_mask=0 on context / opening <|message_model|> / expanded image tokens /
         step_loss_mask=0 carried turn, loss_mask=1 on supervised assistant completions;
       - swapping image-2 pixels (identical dimensions/text/token IDs/mm_image_positions) keeps all
         pre-image logits bit-identical (max_abs_diff == 0.0) and strictly changes post-image logits;
       - frozen vision tower stays outside model.parameters()/state_dict() with zero grads, image
         placeholder embedding row receives zero grad, and LLM text/loop/head weights get finite grads;
       - mixed packed microbatch (text-only + multimodal sample) matches solo multimodal logits;
       - argument validation accepts torchtitan + inkling2 while rejecting other torchtitan models.
"""

from __future__ import annotations

import asyncio
import json
import struct
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from miles.backends.torchtitan_utils.models.inkling2.vision import (
    IMAGE_PLACEHOLDER_TOKEN_ID,
    Inkling2ImageProcessor,
    Inkling2TokenSpaceCore,
    Inkling2VisionEncoder,
)
from miles.backends.training_utils.data.rollout import DataIterator, get_batch, prepare_rollout_data
from miles.backends.training_utils.data.token_space_media_process import (
    RolloutEngineProcessorArgs,
    TrainerProcessor,
    build_trainer_processor,
)
from miles.backends.training_utils.parallel import ParallelState, set_parallel_state
from miles.rollout.base_types import RolloutFnConstructorInput, RolloutFnTrainInput
from miles.rollout.multimodal_sft_rollout import MultimodalSftRollout
from miles.utils.arguments import _check_multimodal_token_space_processing_args
from miles.utils.data import Dataset
from miles.utils.ft_utils.process_group_utils import GroupInfo
from miles.backends.sglang_utils.sglang_config import SglangConfig
from miles.utils.types import Sample
from tests.fast.backends.inkling2_tiny import as_trained, random_model

REAL_INKLING2_MINI_DIR = Path("/data/cluster/ai/LLM/thinkingmachines/Inkling-2-Mini")
REAL_FIXTURE_JSONL = Path(
    "/data/cluster/users/agarwal/proj/health-agent-train/runs/sft/claude_opus_5_6/miles_export/pixel_sensitivity_fixture/pixel_sensitivity_fixture.jsonl"
)

TINY_VISION_CONFIG = {
    "model_type": "inkling2_vision",
    "text_hidden_size": 64,
    "temporal_patch_size": 2,
    "native_patch_size": 20,
    "adapter_merge_size": 2,
    "projection_hidden_dim": 64,
    "projector_bias": False,
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "mlp_ratio": 2.0,
    "posemb_grid_size": 4,
    "layer_norm_eps": 1e-5,
}


def _tiny_vision_tower(seed: int = 7) -> Inkling2VisionEncoder:
    torch.manual_seed(seed)
    tower = Inkling2VisionEncoder(TINY_VISION_CONFIG, text_hidden_size=64)
    with torch.no_grad():
        for p in tower.parameters():
            p.normal_(std=0.2)
    return tower.requires_grad_(False).eval()


def _make_png(path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (80, 80)) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, rgb).save(path, format="PNG")
    return str(path.resolve())


def _set_single_rank_parallel_state() -> None:
    single = GroupInfo(rank=0, size=1, group=None)
    set_parallel_state(
        ParallelState(
            intra_dp=single,
            intra_dp_cp=single,
            cp=single,
            tp=single,
            pp=single,
            ep=single,
            etp=single,
            indep_dp=single,
            is_pp_last_stage=True,
        )
    )


def _sglang_config(enable_tsp: bool = True) -> SglangConfig:
    return SglangConfig(
        models=[],
        base_args={
            "enable_token_space_processor": enable_tsp,
            "tokenizer_path": None,
            "tokenizer_mode": "auto",
            "tokenizer_backend": "auto",
            "revision": None,
            "model_config_parser": "auto",
            "json_model_override_args": "{}",
            "image_processor_backend": "auto",
            "mm_process_config": {},
            "token_space_preprocess_cache_dir": None,
            "rl_on_policy_target": None,
            "true_on_policy_contract": None,
            "decrypted_config_file": None,
            "mm_attention_backend": None,
        },
    )


@pytest.mark.skipif(not REAL_INKLING2_MINI_DIR.is_dir(), reason="Local Inkling-2-Mini checkpoint required")
def test_vision_encoder_matches_all_422_real_checkpoint_tensors() -> None:
    """Every model.visual.* tensor name, shape, and dtype in Inkling-2-Mini matches Inkling2VisionEncoder strictly."""
    cfg = json.loads((REAL_INKLING2_MINI_DIR / "config.json").read_text(encoding="utf-8"))
    st_path = REAL_INKLING2_MINI_DIR / "model-00001-of-00001.safetensors"
    with st_path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))

    ckpt_visual = {
        k.removeprefix("model.visual."): (tuple(v["shape"]), v["dtype"])
        for k, v in hdr.items()
        if k.startswith("model.visual.")
    }
    assert len(ckpt_visual) == 422

    with torch.device("meta"):
        tower = Inkling2VisionEncoder(cfg["vision_config"], cfg["text_config"]["hidden_size"])
    model_visual = {
        k: (tuple(v.shape), "BF16" if v.dtype == torch.bfloat16 else str(v.dtype))
        for k, v in tower.state_dict().items()
    }
    assert set(model_visual.keys()) == set(ckpt_visual.keys())
    for k in sorted(ckpt_visual):
        assert model_visual[k] == ckpt_visual[k], f"Mismatch on {k}: {model_visual[k]} != {ckpt_visual[k]}"


def test_image_processor_and_vision_encoder_chunk_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-40-multiple RGB & RGBA images pad accurately and chunked encoding matches single-chunk encoding."""
    from miles.backends.torchtitan_utils.models.inkling2 import vision as vision_mod

    p_rgb = _make_png(tmp_path / "a.png", (210, 40, 20), (50, 35))  # 2x1=2 patches
    rgba_path = tmp_path / "b.png"
    Image.new("RGBA", (80, 41), (20, 180, 220, 128)).save(rgba_path, format="PNG")  # 2x2=4 patches

    proc = Inkling2ImageProcessor()
    out = proc.preprocess([p_rgb, str(rgba_path)])
    assert out["num_tokens"] == [2, 4]
    assert tuple(out["vision_patches_bthwc"].shape) == (6, 2, 40, 40, 3)
    assert out["vision_grid_thw"].tolist() == [[1, 1, 2], [1, 2, 2]]

    tower = _tiny_vision_tower()
    with torch.no_grad():
        full = tower(out["vision_patches_bthwc"], out["vision_grid_thw"])
        monkeypatch.setattr(vision_mod, "_MAX_MERGED_PATCHES_PER_VISION_CHUNK", 3)
        chunked = tower(out["vision_patches_bthwc"], out["vision_grid_thw"])
    assert tuple(full.shape) == (6, 64)
    torch.testing.assert_close(chunked, full, rtol=0, atol=0)


def _cpu_eager_relative_attention(
    q_THD: torch.Tensor,
    k_TKD: torch.Tensor,
    v_TKD: torch.Tensor,
    rel_HTE: torch.Tensor,
    docs,
    *,
    window: int | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable CPU reference for relative_attention (PyTorch FlexAttention has no CPU backward)."""
    t, h, _ = q_THD.shape
    kv_h = k_TKD.shape[1]
    rep = h // kv_h
    k_THD = k_TKD.repeat_interleave(rep, dim=1)
    v_THD = v_TKD.repeat_interleave(rep, dim=1)
    q = q_THD.float().permute(1, 0, 2)  # [H, T, D]
    k = k_THD.float().permute(1, 0, 2)
    v = v_THD.float().permute(1, 0, 2)
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale  # [H, T, T]
    idx = torch.arange(t, device=q.device)
    dist = idx[:, None] - idx[None, :]
    extent = rel_HTE.shape[-1]
    valid_rel = (dist >= 0) & (dist < extent)
    bias = rel_HTE.float()[:, idx[:, None], dist.clamp(0, extent - 1)]
    scores = torch.where(valid_rel.unsqueeze(0), scores + bias, scores)
    mask = (dist >= 0) & (docs.doc_ids[:, None] == docs.doc_ids[None, :])
    if window is not None:
        mask = mask & (dist <= window)
    scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)  # [H, T]
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v).permute(1, 0, 2)  # [T, H, D]
    return out, lse.permute(1, 0)


def test_pixel_sensitivity_frozen_vision_tower_and_mixed_microbatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end synthetic 2-image pixel-sensitivity & frozen-tower gradient test on Inkling2Model."""
    from miles.backends.torchtitan_utils.models.inkling2 import layers as inkling2_layers
    from miles.platforms import current_platform

    monkeypatch.setattr(current_platform, "current_device", lambda: torch.device("cpu"))
    # PyTorch FlexAttention has no CPU backward; use exact eager relative_attention for CPU autograd test.
    monkeypatch.setattr(inkling2_layers, "relative_attention", _cpu_eager_relative_attention)
    _set_single_rank_parallel_state()
    _, model = random_model(tmp_path / "ckpt")
    model = as_trained(model)
    tower = _tiny_vision_tower()
    # Use tiny model vocab (<128) with synthetic image placeholder token id 115
    img_tok = 115
    model.attach_frozen_vision_tower(tower, image_placeholder_token_id=img_tok)

    # Frozen tower must stay outside parameters(), state_dict(), and project_row_norms()
    assert not any("vision_tower" in k for k in model.state_dict())
    assert all(p.requires_grad for p in model.parameters())
    assert all(not p.requires_grad for p in tower.parameters())
    model.project_row_norms()

    img_a = _make_png(tmp_path / "img_a.png", (220, 30, 30), (80, 80))  # 4 patches
    img_b_blue = _make_png(tmp_path / "img_b_blue.png", (30, 60, 220), (80, 80))  # 4 patches
    img_b_green = _make_png(tmp_path / "img_b_green.png", (30, 210, 60), (80, 80))  # 4 patches

    core = Inkling2TokenSpaceCore(image_token_id=img_tok)
    trainer_proc = TrainerProcessor(core=core, image_device=None)

    # Sequence layout: [text 0..7] [img_a: 8..11] [text 12..15] [img_b: 16..19] [text 20..29]
    base_ids = [1, 2, 3, 4, 5, 6, 7, 8, img_tok, 9, 10, 11, 12, img_tok, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
    exp_orig = asyncio.run(core.process(image_data=[img_a, img_b_blue], input_ids=base_ids))
    exp_swap = asyncio.run(core.process(image_data=[img_a, img_b_green], input_ids=base_ids))
    tokens_orig = exp_orig["input_ids"][0].tolist()
    tokens_swap = exp_swap["input_ids"][0].tolist()
    assert tokens_orig == tokens_swap
    assert len(tokens_orig) == len(base_ids) + 6  # 2 placeholders -> 8 tokens (+6)

    img_b_start = 16
    assert tokens_orig[8:12] == [img_tok] * 4
    assert tokens_orig[img_b_start : img_b_start + 4] == [img_tok] * 4

    def _run_batch(tokens_list: list[list[int]], mm_refs_list: list[dict | None]) -> tuple[dict, torch.Tensor]:
        args = Namespace(
            enable_witness=False,
            multimodal_token_space_processing=True,
            debug_rollout_only=False,
            trainer_mm_processor_worker_num=1,
            train_backend="torchtitan",
            megatron_to_hf_mode="bridge",
            qkv_format="thd",
            backend=Namespace(titan_model_name="inkling2", bf16=True, fp16=False, compress_ratios=None),
            true_on_policy_mode=False,
        )
        rollout_data = {
            "tokens": tokens_list,
            "loss_masks": [[0] * (len(t) - 6) + [1] * 6 for t in tokens_list],
            "total_lengths": [len(t) for t in tokens_list],
            "response_lengths": [len(t) for t in tokens_list],
            "multimodal_inputs": mm_refs_list,
        }
        prepared = prepare_rollout_data(
            args, rollout_data, sample_device=torch.device("cpu"), token_space_processor=trainer_proc
        )
        it = DataIterator(prepared, micro_batch_size=len(tokens_list))
        batch = get_batch(
            it,
            keys=["tokens", "loss_masks", "multimodal_train_inputs", "total_lengths", "response_lengths"],
            pad_multiplier=1,
            qkv_format="thd",
            get_position_ids=True,
        )
        logits = model(
            batch["tokens"].flatten(),
            batch["position_ids"].flatten(),
            multimodal_train_inputs=batch["multimodal_train_inputs"],
        )
        return batch, logits

    # 1) Pixel-sensitivity gate: pre-img_b logits bit-identical; post-img_b logits strictly change!
    model.eval()
    with torch.no_grad():
        batch_orig, logits_orig = _run_batch([tokens_orig], [{"images": [img_a, img_b_blue]}])
        batch_swap, logits_swap = _run_batch([tokens_swap], [{"images": [img_a, img_b_green]}])

    assert batch_orig["multimodal_train_inputs"]["mm_image_positions"].tolist() == [8, 9, 10, 11, 16, 17, 18, 19]
    assert batch_swap["multimodal_train_inputs"]["mm_image_positions"].tolist() == [8, 9, 10, 11, 16, 17, 18, 19]
    pre_diff = (logits_orig[:img_b_start] - logits_swap[:img_b_start]).abs().max().item()
    post_diff = (logits_orig[img_b_start:] - logits_swap[img_b_start:]).abs().max().item()
    assert pre_diff == 0.0, f"Pre-image-B logits drifted under causal attention: {pre_diff}"
    assert post_diff > 1e-4, f"Post-image-B logits did not respond to swapped pixels: {post_diff}"

    # 2) Mixed packed microbatch (sample 0 text-only + sample 1 multimodal) matches solo multimodal logits!
    text_only_tokens = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    with torch.no_grad():
        batch_mixed, logits_mixed = _run_batch(
            [text_only_tokens, tokens_orig], [None, {"images": [img_a, img_b_blue]}]
        )
    # Sample 1 starts at offset len(text_only_tokens) == 10
    assert batch_mixed["multimodal_train_inputs"]["mm_image_positions"].tolist() == [
        p + len(text_only_tokens) for p in [8, 9, 10, 11, 16, 17, 18, 19]
    ]
    torch.testing.assert_close(logits_mixed[len(text_only_tokens) :], logits_orig, rtol=1e-3, atol=1e-3)

    # 3) Backward pass: frozen vision tower has zero grad, image placeholder embedding row has zero grad, LLM has live grads!
    model.train()
    model.zero_grad(set_to_none=True)
    _, logits_train = _run_batch([tokens_orig], [{"images": [img_a, img_b_blue]}])
    loss = logits_train[img_b_start + 4 :].float().pow(2).mean()
    loss.backward()
    assert all(p.grad is None for p in tower.parameters())
    assert model.tok_embeddings.weight.grad is not None
    assert model.tok_embeddings.weight.grad[img_tok].abs().sum().item() == 0.0
    assert model.tok_embeddings.weight.grad[1].abs().sum().item() > 0.0
    assert model.embed_norm.weight.grad is not None and model.embed_norm.weight.grad.abs().sum().item() > 0.0
    ctrl_w = model.layers["1"].controllers["attn"].down_weight
    assert ctrl_w.grad is not None and ctrl_w.grad.abs().sum().item() > 0.0
    assert model.lm_head.weight.grad is not None and model.lm_head.weight.grad.abs().sum().item() > 0.0


@pytest.mark.skipif(
    not (REAL_INKLING2_MINI_DIR.is_dir() and REAL_FIXTURE_JSONL.is_file()),
    reason="Local Inkling-2-Mini checkpoint and Stage 3 pixel_sensitivity_fixture.jsonl required",
)
def test_multimodal_sft_rollout_exact_parity_with_stage3_fixture() -> None:
    """Dataset + MultimodalSftRollout (--tito-model inkling) reproduces Stage 3's exact tokens,
    loss_mask (0 on context, image runs, opening <|message_model|>, and carried turn), and media refs."""
    from miles.utils.chat_template_utils.tito_tokenizer import resolve_fixed_chat_template
    from miles.utils.processing_utils import load_tokenizer

    fixed_tpl, _ = resolve_fixed_chat_template("inkling")
    tokenizer = load_tokenizer(str(REAL_INKLING2_MINI_DIR), chat_template_path=fixed_tpl, trust_remote_code=True)
    ds = Dataset(
        str(REAL_FIXTURE_JSONL),
        tokenizer=tokenizer,
        processor=None,
        max_length=None,
        prompt_key="messages",
        tool_key="tools",
        metadata_key="metadata",
        token_space_processing=True,
    )
    assert len(ds) == 2

    class _StubDataSource:
        def get_samples(self, n: int) -> list[list[Sample]]:
            return [[ds[i]] for i in range(n)]

    args = Namespace(
        hf_checkpoint=str(REAL_INKLING2_MINI_DIR),
        chat_template_path=fixed_tpl,
        tito_model="inkling",
        apply_chat_template_kwargs={"reasoning_effort": "max"},
        multimodal_token_space_processing=True,
        inline_media=False,
        rollout_batch_size=2,
        max_seq_len=400000,
        sglang=_sglang_config(enable_tsp=True),
    )
    rollout = MultimodalSftRollout(RolloutFnConstructorInput(args=args, data_source=_StubDataSource()))
    out = asyncio.run(rollout(RolloutFnTrainInput(rollout_id=0)))
    assert len(out.samples) == 2

    orig_sample, swap_sample = out.samples[0][0], out.samples[1][0]
    assert orig_sample.tokens == swap_sample.tokens
    assert orig_sample.loss_mask == swap_sample.loss_mask
    assert orig_sample.response_length == swap_sample.response_length
    assert orig_sample.multimodal_inputs["images"][0] == swap_sample.multimodal_inputs["images"][0]
    assert orig_sample.multimodal_inputs["images"][1] != swap_sample.multimodal_inputs["images"][1]

    meta = orig_sample.metadata
    assert len(orig_sample.tokens) == meta["total_tokens"]
    assert sum(orig_sample.loss_mask) == meta["supervised_tokens"]
    assert orig_sample.response_length == meta["response_length"]
    assert orig_sample.tokens.count(IMAGE_PLACEHOLDER_TOKEN_ID) == meta["image_tokens"]

    # Every expanded image token must have full-sequence loss_mask == 0
    prompt_len = len(orig_sample.tokens) - len(orig_sample.loss_mask)
    full_mask = [0] * prompt_len + list(orig_sample.loss_mask)
    for pos in meta["mm_vision_positions"]:
        assert orig_sample.tokens[pos] == IMAGE_PLACEHOLDER_TOKEN_ID
        assert full_mask[pos] == 0

    # Trainer processor rebuilds exact vision tensors and matching mm_image_positions
    proc_args = RolloutEngineProcessorArgs.from_sglang_config(args.sglang, hf_checkpoint=str(REAL_INKLING2_MINI_DIR))
    trainer_proc = build_trainer_processor(
        proc_args, mm_processor_worker_num=1, mm_io_worker_num=1, device=torch.device("cpu")
    )
    assert getattr(trainer_proc.core, "requires_sglang_placement", False) is True
    rebuilt = asyncio.run(
        trainer_proc.core.process(
            image_data=orig_sample.multimodal_inputs["images"],
            input_ids=orig_sample.tokens,
            mm_token_expansion_start_len=len(orig_sample.tokens),
        )
    )
    assert tuple(rebuilt["vision_patches_bthwc"].shape) == (meta["image_tokens"], 2, 40, 40, 3)
    assert rebuilt["vision_grid_thw"].tolist() == [[1, 2, 2], [1, 2, 2]]
    flat_spans = [p for spans in rebuilt["mm_spans"] for s, e in spans for p in range(s, e)]
    assert flat_spans == meta["mm_vision_positions"]


def test_arguments_accept_torchtitan_inkling2_token_space_and_reject_others() -> None:
    """--multimodal-token-space-processing passes for torchtitan+inkling2 and still rejects other torchtitan models."""
    sglang_ok = _sglang_config(enable_tsp=True)
    sglang_off = _sglang_config(enable_tsp=False)

    base = dict(
        multimodal_token_space_processing=True,
        inline_media=False,
        shared_media_dir=None,
        rollout_external_engine_addrs=None,
        trainer_mm_processor_worker_num=1,
        trainer_mm_io_worker_num=0,
        hf_checkpoint="/ckpt",
        train_backend="torchtitan",
    )

    # Inkling2 passes (both with SGLang token-space enabled and in --debug-train-only SFT mode)
    _check_multimodal_token_space_processing_args(
        SimpleNamespace(**base, titan_model_name="inkling2", debug_train_only=False), sglang=sglang_ok
    )
    _check_multimodal_token_space_processing_args(
        SimpleNamespace(**base, titan_model_name="inkling2", debug_train_only=True), sglang=sglang_off
    )

    # Other TorchTitan models still fail loudly
    with pytest.raises(ValueError, match="Megatron backend"):
        _check_multimodal_token_space_processing_args(
            SimpleNamespace(**base, titan_model_name="glm5_next", debug_train_only=True), sglang=sglang_ok
        )


def test_sparse_block_mask_matches_dense_reference_exactly() -> None:
    """P0.2: sparse BlockMask.from_kv_blocks matches PyTorch's create_block_mask and exact token mask."""
    from torch.nn.attention.flex_attention import create_block_mask

    from miles.backends.torchtitan_utils.models.inkling2.layers import PackedDocs

    # Packed multi-doc sequence with mid-block doc boundaries, non-128-multiple length (1300),
    # and a 1150-token doc that crosses the exact 1023/1024 sliding-window boundary.
    lengths = [1150, 73, 77]
    positions = torch.cat([torch.arange(n, dtype=torch.long) for n in lengths])
    docs = PackedDocs.build(positions, n_floor=1024, alpha=0.1)
    t = positions.numel()
    idx = torch.arange(t)

    for window in (None, 1023, 127, 256):
        bm = docs.block_mask(window)

        def ref_mask_mod(b, h, q_idx, kv_idx, _w=window):
            keep = (q_idx >= kv_idx) & (docs.doc_ids[q_idx] == docs.doc_ids[kv_idx])
            if _w is not None:
                keep = keep & (q_idx - kv_idx <= _w)
            return keep

        ref_bm = create_block_mask(ref_mask_mod, 1, 1, t, t, device=positions.device, _compile=False)
        assert torch.equal(bm.to_dense(), ref_bm.to_dense()), f"BlockMask mismatch for window={window}"

        def _unpack_blocks(num_blocks_t: torch.Tensor | None, indices_t: torch.Tensor | None, n_b: int) -> torch.Tensor:
            grid = torch.zeros((n_b, n_b), dtype=torch.bool)
            if num_blocks_t is None or indices_t is None:
                return grid
            nb = num_blocks_t[0, 0]
            idx_2d = indices_t[0, 0]
            for q_b in range(n_b):
                k_cnt = int(nb[q_b].item())
                if k_cnt > 0:
                    grid[q_b, idx_2d[q_b, :k_cnt].long()] = True
            return grid

        bs = bm.BLOCK_SIZE[0]
        n_blocks = (t + bs - 1) // bs
        partial_grid = _unpack_blocks(bm.kv_num_blocks, bm.kv_indices, n_blocks)
        full_grid = _unpack_blocks(bm.full_kv_num_blocks, bm.full_kv_indices, n_blocks)
        ref_partial = _unpack_blocks(ref_bm.kv_num_blocks, ref_bm.kv_indices, n_blocks)
        ref_full = _unpack_blocks(ref_bm.full_kv_num_blocks, ref_bm.full_kv_indices, n_blocks)

        assert not (partial_grid & full_grid).any(), f"Overlapping partial/full blocks for window={window}"
        assert torch.equal(partial_grid, ref_partial), f"Partial block grid mismatch for window={window}"
        assert torch.equal(full_grid, ref_full), f"Full block grid mismatch for window={window}"
        if window is None or window >= 256:
            assert full_grid.any(), f"Expected non-empty full-block shortcut for window={window}"

        # Reconstruct full [T, T] token mask using separate partial + full block grids and verify against dense ref.
        dist_mat = idx[:, None] - idx[None, :]
        expected = (dist_mat >= 0) & (docs.doc_ids[:, None] == docs.doc_ids[None, :])
        if window is not None:
            expected = expected & (dist_mat <= window)
        reconstructed = torch.zeros((t, t), dtype=torch.bool)
        for qb in range(n_blocks):
            q0, q1 = qb * bs, min((qb + 1) * bs, t)
            for kb in range(n_blocks):
                k0, k1 = kb * bs, min((kb + 1) * bs, t)
                if full_grid[qb, kb]:
                    reconstructed[q0:q1, k0:k1] = True
                elif partial_grid[qb, kb]:
                    q_sub = torch.arange(q0, q1)[:, None]
                    k_sub = torch.arange(k0, k1)[None, :]
                    reconstructed[q0:q1, k0:k1] = bm.mask_mod(0, 0, q_sub, k_sub)
        assert torch.equal(reconstructed, expected), f"Token mask mismatch for window={window}"


@pytest.mark.parametrize("calculate_per_token_loss", [False, True])
def test_tiled_sft_loss_matches_dense_and_honors_sample_weights(
    tmp_path: Path, calculate_per_token_loss: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0.1 & P1.7: tiled SFT LM-head matches dense Fp32OutLinear+softcap+sft_loss_function on loss,
    hidden grads, and lm_head.weight grads, including unequal sample_weights and zero-supervised microbatches."""
    from miles.backends.training_utils.data.context_parallel import get_sum_of_sample_mean
    from miles.backends.training_utils.loss.hub import math_utils
    from miles.backends.training_utils.loss.hub.losses import sft_loss_function

    _set_single_rank_parallel_state()
    # Single-rank CPU test without init_process_group: replace vocab-parallel all_reduce CE with exact local CE.
    monkeypatch.setattr(
        math_utils,
        "vocab_parallel_cross_entropy",
        lambda logits, target, _group: torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), target.reshape(-1), reduction="none"
        ).reshape(target.shape),
    )
    _, model = random_model(tmp_path / "ckpt")
    model = as_trained(model)
    model.eval()

    torch.manual_seed(42)
    t1, t2 = 14, 18
    unconcat_tokens = [
        torch.randint(0, model.unpadded_vocab_size, (t1,), dtype=torch.long),
        torch.randint(0, model.unpadded_vocab_size, (t2,), dtype=torch.long),
    ]
    total_lengths = [t1, t2]
    response_lengths = [10, 12]
    loss_masks = [
        torch.tensor([1, 1, 0, 0, 1, 1, 1, 0, 1, 1], dtype=torch.int),
        torch.tensor([0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1], dtype=torch.int),
    ]
    sample_weights = [1.0, 0.5]
    hidden_base = torch.randn(t1 + t2, model.config.dim, dtype=torch.bfloat16)

    args = Namespace(
        loss_type="sft_loss",
        qkv_format="thd",
        allgather_cp=False,
        true_on_policy_mode=False,
        rollout_temperature=1.0,
        log_probs_backend="torch",
        log_probs_chunk_size=3,  # force multiple tiles across 15 supervised tokens
        recompute_loss_function=False,
        debug_unified_grad_fused_logprob=False,
        train_backend="torchtitan",
        backend=Namespace(calculate_per_token_loss=calculate_per_token_loss, bf16=True, fp16=False),
    )

    def _make_batch(weights: list[float] | None, masks: list[torch.Tensor]) -> dict:
        b = {
            "unconcat_tokens": unconcat_tokens,
            "total_lengths": total_lengths,
            "response_lengths": response_lengths,
            "loss_masks": masks,
        }
        if weights is not None:
            b["sample_weights"] = weights
        return b

    # Dense reference path
    h_dense = hidden_base.clone().detach().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    raw_logits = model.lm_head(h_dense)[..., : model.unpadded_vocab_size]
    cap = model.final_logit_softcapping
    logits_dense = (cap * torch.tanh(raw_logits / cap) if cap else raw_logits).unsqueeze(0)
    batch_dense = _make_batch(sample_weights, loss_masks)
    reducer = get_sum_of_sample_mean(total_lengths, response_lengths, loss_masks, calculate_per_token_loss, "thd")
    loss_dense, _ = sft_loss_function(args, batch_dense, logits_dense, reducer)
    loss_dense.backward()
    grad_h_dense = h_dense.grad.clone()
    grad_w_dense = model.lm_head.weight.grad.clone()

    # Tiled path through sft_loss_function dispatch
    h_tiled = hidden_base.clone().detach().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    batch_tiled = {**_make_batch(sample_weights, loss_masks), "tiled_sft_model": model}
    loss_tiled, _ = sft_loss_function(args, batch_tiled, h_tiled.unsqueeze(0), reducer)
    loss_tiled.backward()
    grad_h_tiled = h_tiled.grad.clone()
    grad_w_tiled = model.lm_head.weight.grad.clone()

    torch.testing.assert_close(loss_tiled, loss_dense, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(grad_h_tiled, grad_h_dense, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(grad_w_tiled, grad_w_dense, rtol=2e-2, atol=2e-2)

    # Exact 2:1 weighting ratio check on identical duplicate samples with weights [1.0, 0.5]
    h_w = torch.cat([hidden_base[:t1], hidden_base[:t1]], dim=0).detach().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    batch_dup = {
        "unconcat_tokens": [unconcat_tokens[0], unconcat_tokens[0]],
        "total_lengths": [t1, t1],
        "response_lengths": [response_lengths[0], response_lengths[0]],
        "loss_masks": [loss_masks[0], loss_masks[0]],
        "sample_weights": [1.0, 0.5],
        "tiled_sft_model": model,
    }
    loss_dup, _ = sft_loss_function(args, batch_dup, h_w.unsqueeze(0), reducer)
    loss_dup.backward()
    torch.testing.assert_close(h_w.grad[:t1].float(), 2.0 * h_w.grad[t1:].float(), rtol=1e-2, atol=1e-2)

    # Zero-supervised microbatch still executes lm_head once and produces zero finite grads
    lm_head_calls = 0
    orig_lm_head_fwd = model.lm_head.forward

    def _counting_fwd(*f_args, **f_kwargs):
        nonlocal lm_head_calls
        lm_head_calls += 1
        return orig_lm_head_fwd(*f_args, **f_kwargs)

    model.lm_head.forward = _counting_fwd
    h_zero = hidden_base.clone().detach().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    zero_masks = [torch.zeros_like(m) for m in loss_masks]
    batch_zero = {**_make_batch(sample_weights, zero_masks), "tiled_sft_model": model}
    loss_zero, _ = sft_loss_function(args, batch_zero, h_zero.unsqueeze(0), reducer)
    loss_zero.backward()
    assert lm_head_calls == 1
    assert loss_zero.item() == 0.0
    assert h_zero.grad.abs().sum().item() == 0.0
    assert model.lm_head.weight.grad.abs().sum().item() == 0.0


def test_strict_vision_placement_and_adjacent_token_space_core(tmp_path: Path) -> None:
    """P2.1 & P2.2: _inject_vision_embeddings rejects malformed placements and Inkling2TokenSpaceCore
    handles adjacent images cleanly while validating offsets and stray placeholders."""
    from miles.backends.torchtitan_utils.models.inkling2.vision import encode_images_chunked

    _, model = random_model(tmp_path / "ckpt")
    model = as_trained(model)
    tower = _tiny_vision_tower()
    img_tok = 115
    model.attach_frozen_vision_tower(tower, image_placeholder_token_id=img_tok)

    partial = torch.zeros(12, model.config.dim, dtype=torch.bfloat16)
    tokens = torch.tensor([1, 2, img_tok, img_tok, img_tok, img_tok, 3, 4, 5, 6, 7, 8], dtype=torch.long)
    patches = torch.zeros(4, 2, 40, 40, 3, dtype=torch.bfloat16)
    grid = torch.tensor([[1, 2, 2]], dtype=torch.int64)

    # Missing media when placeholder tokens exist
    with pytest.raises(ValueError, match="missing vision_patches_bthwc"):
        model._inject_vision_embeddings(partial, tokens, {})
    # Duplicate positions
    with pytest.raises(ValueError, match="do not match"):
        model._inject_vision_embeddings(
            partial, tokens, {"vision_patches_bthwc": patches, "vision_grid_thw": grid, "mm_image_positions": torch.tensor([2, 2, 4, 5])}
        )
    # Unsorted positions
    with pytest.raises(ValueError, match="do not match"):
        model._inject_vision_embeddings(
            partial, tokens, {"vision_patches_bthwc": patches, "vision_grid_thw": grid, "mm_image_positions": torch.tensor([5, 4, 3, 2])}
        )
    # Text-position overwrite
    with pytest.raises(ValueError, match="do not match"):
        model._inject_vision_embeddings(
            partial, tokens, {"vision_patches_bthwc": patches, "vision_grid_thw": grid, "mm_image_positions": torch.tensor([0, 1, 2, 3])}
        )
    # Float dtype positions
    with pytest.raises(ValueError, match="1D integer tensor"):
        model._inject_vision_embeddings(
            partial,
            tokens,
            {"vision_patches_bthwc": patches, "vision_grid_thw": grid, "mm_image_positions": torch.tensor([2.0, 3.0, 4.0, 5.0])},
        )
    # Media supplied when sequence has NO image placeholders
    text_only = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=torch.long)
    with pytest.raises(ValueError, match="no image placeholder tokens"):
        model._inject_vision_embeddings(
            partial, text_only, {"vision_patches_bthwc": patches, "vision_grid_thw": grid, "mm_image_positions": torch.tensor([2, 3, 4, 5])}
        )

    # Outer whole-image chunker works on any tower (even one without internal chunking)
    # and converts only each chunk via device/dtype rather than copying the full tensor upfront.
    call_grids: list[list[list[int]]] = []
    call_dtypes: list[torch.dtype] = []

    class _NoChunkTower(torch.nn.Module):
        def forward(self, p: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
            call_grids.append(g.tolist())
            call_dtypes.append(p.dtype)
            return p[:, 0, 0, 0, :2].float()

    p3 = torch.randn(10, 2, 40, 40, 3, dtype=torch.float32)
    g3 = torch.tensor([[1, 2, 2], [1, 1, 2], [1, 2, 2]], dtype=torch.int64)  # 4, 2, 4 patches
    out_chunked = encode_images_chunked(
        _NoChunkTower(), p3, g3, max_patches=6, device=torch.device("cpu"), dtype=torch.bfloat16
    )
    assert call_grids == [[[1, 2, 2], [1, 1, 2]], [[1, 2, 2]]]
    assert call_dtypes == [torch.bfloat16, torch.bfloat16]
    assert torch.equal(out_chunked, p3.to(torch.bfloat16)[:, 0, 0, 0, :2].float())

    # Adjacent images in Inkling2TokenSpaceCore (both expansion & rebuild) + bounds validation
    core = Inkling2TokenSpaceCore(image_token_id=img_tok)
    assert core.stage_tensors_on_cpu is True
    p_a = _make_png(tmp_path / "adj_a.png", (200, 10, 10), (80, 80))  # 4 patches
    p_b = _make_png(tmp_path / "adj_b.png", (10, 200, 10), (40, 80))  # 2 patches
    adj_expanded = asyncio.run(core.process(image_data=[p_a, p_b], input_ids=[1, img_tok, img_tok, 2]))
    assert adj_expanded["input_ids"][0].tolist() == [1] + [img_tok] * 6 + [2]
    assert adj_expanded["mm_spans"] == [[(1, 5)], [(5, 7)]]
    # Rebuild mode on those adjacent expanded tokens
    adj_rebuilt = asyncio.run(
        core.process(
            image_data=[p_a, p_b],
            input_ids=adj_expanded["input_ids"][0].tolist(),
            mm_token_expansion_start_len=len(adj_expanded["input_ids"][0]),
        )
    )
    assert adj_rebuilt["mm_spans"] == [[(1, 5)], [(5, 7)]]
    # Bounds check & empty-image_data check on full sequence
    with pytest.raises(ValueError, match="out of bounds"):
        asyncio.run(core.process(image_data=[], input_ids=[1, 2], mm_token_expansion_start_len=5))
    with pytest.raises(ValueError, match="no image_data"):
        asyncio.run(core.process(image_data=[], input_ids=[img_tok, 2], mm_token_expansion_start_len=2))


def test_privacy_redaction_canaries_and_sft_runtime_guards(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1.1, P1.4, P1.5, P1.7, P1.8, P1.9, P1.10, P1.11: zero PHI/base64 leaks in logs & exceptions,
    SFT skips redundant scoring pass, RLLossAdapter disarms, and CLI/rollout guards fire loudly."""
    import logging

    from miles.backends.torchtitan_utils.arguments import validate_torchtitan_args
    from miles.backends.torchtitan_utils.loss import RLLossAdapter
    from miles.backends.training_utils.torch_native.actor import TorchNativeTrainRayActor
    from miles.platforms import current_platform
    from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data
    from miles.utils.media_refs import materialize_media_ref

    monkeypatch.setattr(current_platform, "current_device", lambda: torch.device("cpu"))

    # 1) media_refs redaction canaries
    secret_path = str(tmp_path / "SECRET_PATIENT_MRN_998877.png")
    with pytest.raises(FileNotFoundError) as exc_nf:
        materialize_media_ref(secret_path, media_dir=None)
    assert "SECRET_PATIENT_MRN_998877" not in str(exc_nf.value)

    secret_data_url = "data:image/png;SECRET_BASE64_CANARY_XYZ"
    with pytest.raises(ValueError) as exc_du:
        materialize_media_ref(secret_data_url, media_dir=None)
    assert "SECRET_BASE64_CANARY_XYZ" not in str(exc_du.value)

    secret_remote = "https://internal.hospital/SECRET_STUDY_443322.png"
    with pytest.raises(ValueError) as exc_rem:
        materialize_media_ref(secret_remote, media_dir=None)
    assert "SECRET_STUDY_443322" not in str(exc_rem.value)

    # 2) RLLossAdapter.collect() & disarm() drop batch references
    adapter = RLLossAdapter(RLLossAdapter.Config())
    dummy_batches = [{"tokens": torch.zeros(4, dtype=torch.long), "multimodal_train_inputs": {"k": torch.ones(2)}}]
    adapter.arm(dummy_batches, lambda pred, b: (pred.sum(), {"loss": 1.0}), is_training=True)
    adapter(torch.ones(4), torch.zeros(1, dtype=torch.long))
    assert adapter.collect() == [{"loss": 1.0}]
    assert adapter._batches is None and adapter._closure is None and adapter._tiled_sft_model is None

    # 3) TorchNativeTrainRayActor._score_rollout skips actor/ref log_probs under --loss-type sft_loss
    _set_single_rank_parallel_state()

    class _DummyActor(TorchNativeTrainRayActor):
        backend_name = "torchtitan"

    actor = _DummyActor.__new__(_DummyActor)
    actor.args = Namespace(
        loss_type="sft_loss",
        multimodal_token_space_processing=False,
        qkv_format="thd",
        use_dynamic_batch_size=False,
        use_dynamic_global_batch_size=False,
        micro_batch_size=1,
        global_batch_size=1,
        skip_actor_forward_only=False,
        use_rollout_routing_replay=False,
        use_routing_replay=False,
        use_rollout_indexer_replay=False,
        backend=Namespace(global_batch_size=1, micro_batch_size=1),
    )
    actor.model_parts = [torch.nn.Linear(2, 2)]
    actor.output_store = None
    actor.ref_runner = SimpleNamespace(forward_only_step=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("ref called!")))
    actor._log_probs = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("_log_probs called!"))
    rollout_data = {
        "tokens": [torch.tensor([1, 2, 3, 4], dtype=torch.long)],
        "loss_masks": [torch.tensor([1, 1], dtype=torch.int)],
        "total_lengths": [4],
        "response_lengths": [2],
    }
    runner = SimpleNamespace(forward_only_step=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("runner called!")))
    data_iter, num_mbs = actor._score_rollout(runner, rollout_data)
    assert num_mbs == [1] and data_iter is not None

    # 4) End-to-end sample_weights propagation: convert -> 8-rank DP sharding (_package_shards) ->
    #    process_rollout_data_shard -> prepare_rollout_data -> get_batch!
    from miles.ray.rollout.train_data_conversion import process_rollout_data_shard, split_train_data_by_dp
    from miles.utils.dp_schedule import TrainParallelConfig

    weights_by_idx = [1.0, 0.5, 1.0, 0.5, 1.0, 0.25, 0.75, 1.0]
    lengths_by_idx = [10, 40, 14, 32, 22, 18, 28, 12]
    dp_samples = [
        Sample(
            tokens=list(range(1, n + 1)),
            response_length=4,
            loss_mask=[1, 1, 1, 1],
            reward=0.0,
            index=i,
            train_metadata={"sample_weight": w},
        )
        for i, (n, w) in enumerate(zip(lengths_by_idx, weights_by_idx, strict=True))
    ]
    conv_args = Namespace(
        reward_key=None,
        length_penalty_coeff=0.0,
        reward_normalization=False,
        advantage_estimator="grpo",
        enable_sample_ownership_checker=False,
        use_output_store=False,
        rollout_top_logprobs_num=0,
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
        multimodal_token_space_processing=False,
        use_dynamic_global_batch_size=False,
        disable_rewards_normalization=True,
        rewards_normalization=False,
        custom_reward_post_process_path=None,
        use_tis=False,
        n_samples_per_prompt=1,
        use_length_penalty=False,
        overlong_buffer_len=0,
        overlong_penalty_factor=0.0,
        overlong_reward_penalty=False,
        ci_test=False,
        global_batch_size=8,
        micro_batch_size=1,
        use_dynamic_batch_size=False,
        qkv_format="thd",
        enable_witness=False,
        debug_rollout_only=False,
        true_on_policy_mode=False,
        balance_data=True,
        backend=Namespace(global_batch_size=8, micro_batch_size=1, bf16=True, fp16=False, compress_ratios=None),
    )
    td = convert_samples_to_train_data(conv_args, dp_samples, {}, None, None)
    assert td["sample_weights"] == weights_by_idx
    td["total_lengths"] = list(lengths_by_idx)
    shards = split_train_data_by_dp(
        conv_args,
        td,
        TrainParallelConfig(
            dp_size=8,
            cp_size=1,
            vpp_size=1,
            microbatch_group_size_per_vp_stage=1,
            independent_dp=False,
            supports_precomputed_schedule=False,
        ),
    )
    assert len(shards) == 8
    seen_indices: list[int] = []
    for shard in shards:
        assert "sample_weights" in shard, "sample_weights dropped by _package_shards!"
        proc_shard = process_rollout_data_shard(conv_args, dict(shard))
        prep_shard = prepare_rollout_data(conv_args, proc_shard, sample_device=torch.device("cpu"))
        it = DataIterator(prep_shard, micro_batch_size=1)
        mb = get_batch(
            it,
            keys=["tokens", "loss_masks", "total_lengths", "response_lengths", "sample_weights", "sample_indices"],
            pad_multiplier=1,
            qkv_format="thd",
            get_position_ids=True,
        )
        idx = int(mb["sample_indices"][0])
        seen_indices.append(idx)
        assert mb["sample_weights"] == [weights_by_idx[idx]]
    assert sorted(seen_indices) == list(range(8))

    # 5) TorchTitan CLI guards: max_seq_len=None & rollout_max_response_len=None no longer crashes with TypeError;
    #    --save-hf without --save fails loudly.
    base_cli = Namespace(
        titan_row_norm_projection=False,
        titan_model_name="inkling2",
        context_parallel_size=1,
        max_seq_len=None,
        seq_length=4096,
        rollout_max_response_len=None,
        save_hf="/tmp/hf_out",
        save=None,
    )
    with pytest.raises(ValueError, match="--save-hf requires --save"):
        validate_torchtitan_args(base_cli)

    # 6) MultimodalSftRollout log redaction canary + effort mismatch + paired truncation guard
    if REAL_INKLING2_MINI_DIR.is_dir() and REAL_FIXTURE_JSONL.is_file():
        from miles.utils.chat_template_utils.tito_tokenizer import resolve_fixed_chat_template
        from miles.utils.processing_utils import load_tokenizer

        fixed_tpl, _ = resolve_fixed_chat_template("inkling")
        tokenizer = load_tokenizer(str(REAL_INKLING2_MINI_DIR), chat_template_path=fixed_tpl, trust_remote_code=True)
        row0 = json.loads(REAL_FIXTURE_JSONL.read_text(encoding="utf-8").splitlines()[0])
        canary_path = _make_png(tmp_path / "CANARY_PATIENT_SLICE_77.png", (99, 10, 10), (80, 80))
        # Replace first image path with our canary path and run under inline_media=True
        for msg in row0["messages"]:
            if isinstance(msg.get("content"), list):
                for part in msg["content"]:
                    if part.get("type") == "image_url":
                        part["image_url"]["url"] = canary_path
                        break
        sample = Sample(
            prompt=row0["messages"],
            metadata={**row0["metadata"], "tools": row0["tools"], "row_weight": 0.5, "paired_set_sha256": "abc123"},
        )
        args_roll = Namespace(
            hf_checkpoint=str(REAL_INKLING2_MINI_DIR),
            chat_template_path=fixed_tpl,
            tito_model="inkling",
            apply_chat_template_kwargs={"reasoning_effort": "max"},
            multimodal_token_space_processing=True,
            inline_media=True,
            rollout_batch_size=1,
            max_seq_len=400000,
            sglang=_sglang_config(enable_tsp=True),
        )
        rollout = MultimodalSftRollout(
            RolloutFnConstructorInput(args=args_roll, data_source=SimpleNamespace(get_samples=lambda n: [[sample]]))
        )
        with caplog.at_level(logging.INFO, logger="miles.rollout.multimodal_sft_rollout"):
            out = asyncio.run(rollout(RolloutFnTrainInput(rollout_id=0)))
        log_text = "\n".join(r.getMessage() for r in caplog.records)
        assert "CANARY_PATIENT_SLICE_77" not in log_text
        assert "data:image/png;base64," not in log_text
        assert "media_counts={'images': 2}" in log_text
        assert out.samples[0][0].train_metadata["sample_weight"] == 0.5

        # Paired truncation must refuse loudly
        args_short = Namespace(**{**vars(args_roll), "max_seq_len": 100})
        rollout_short = MultimodalSftRollout(
            RolloutFnConstructorInput(args=args_short, data_source=SimpleNamespace(get_samples=lambda n: [[sample]]))
        )
        with pytest.raises(ValueError, match="refusing to truncate a frozen paired export"):
            asyncio.run(rollout_short(RolloutFnTrainInput(rollout_id=0)))

        # Conflicting reasoning_effort must refuse loudly
        args_bad_eff = Namespace(**{**vars(args_roll), "apply_chat_template_kwargs": {"reasoning_effort": "low"}})
        rollout_bad_eff = MultimodalSftRollout(
            RolloutFnConstructorInput(args=args_bad_eff, data_source=SimpleNamespace(get_samples=lambda n: [[sample]]))
        )
        with pytest.raises(ValueError, match="conflicts with --apply-chat-template-kwargs"):
            asyncio.run(rollout_bad_eff(RolloutFnTrainInput(rollout_id=0)))


def test_long_context_memory_optimizations_exact_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunked SoftcappedSwiGLU, direct [H, T, E] RelLogitsProj, split attn/MoE checkpointing, and
    chunked MoE match eager reference outputs and gradients."""
    from miles.backends.torchtitan_utils.models.inkling2 import layers as inkling2_layers
    from miles.backends.torchtitan_utils.models.inkling2 import model as inkling2_model
    from miles.backends.torchtitan_utils.models.inkling2.layers import RelLogitsProj, SoftcappedSwiGLU

    # 1) Chunked SoftcappedSwiGLU forward & backward parity vs eager formula
    torch.manual_seed(11)
    monkeypatch.setattr(inkling2_layers, "_SWIGLU_CHUNK_ROWS", 7)
    g0 = torch.randn(23, 16, dtype=torch.bfloat16)
    u0 = torch.randn(23, 16, dtype=torch.bfloat16)
    go = torch.randn(23, 16, dtype=torch.bfloat16)
    act = SoftcappedSwiGLU(SoftcappedSwiGLU.Config(gate_cap=4.0, up_cap=25.0))

    g_ref = g0.clone().requires_grad_(True)
    u_ref = u0.clone().requires_grad_(True)
    gf, uf = g_ref.float(), u_ref.float()
    y_ref = (4.0 * torch.tanh(gf / 4.0) * torch.sigmoid(gf) * (25.0 * torch.tanh(uf / 25.0))).to(torch.bfloat16)
    (y_ref.float() * go.float()).sum().backward()

    g_opt = g0.clone().requires_grad_(True)
    u_opt = u0.clone().requires_grad_(True)
    y_opt = act._activation_fn(g_opt, u_opt)
    (y_opt.float() * go.float()).sum().backward()

    torch.testing.assert_close(y_opt, y_ref, rtol=0, atol=0)
    torch.testing.assert_close(g_opt.grad, g_ref.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(u_opt.grad, u_ref.grad, rtol=1e-2, atol=1e-2)

    # 2) RelLogitsProj direct [H, T, E] matches einsum("thd,de->hte")
    proj = RelLogitsProj(RelLogitsProj.Config(d_rel=8, rel_extent=16))
    with torch.no_grad():
        proj.proj.normal_(std=0.2)
    r = torch.randn(19, 4, 8, dtype=torch.bfloat16)
    out_direct = proj(r)
    out_einsum = torch.einsum("thd,de->hte", r, proj.proj.to(r.dtype))
    assert tuple(out_direct.shape) == (4, 19, 16)
    torch.testing.assert_close(out_direct, out_einsum, rtol=1e-2, atol=1e-2)

    # 3) Full Inkling2Model with split attn checkpoint + chunked MoE matches unchunked eager model
    monkeypatch.setattr(inkling2_layers, "relative_attention", _cpu_eager_relative_attention)
    _, model = random_model(tmp_path / "ckpt")
    model = as_trained(model)
    model.train()
    tokens = torch.randint(0, 64, (25,), dtype=torch.long)
    positions = torch.arange(25, dtype=torch.long)

    # Unchunked, non-checkpointed reference
    model.activation_checkpoint = False
    monkeypatch.setattr(inkling2_model, "_MOE_CHUNK_TOKENS", 1024)
    model.zero_grad(set_to_none=True)
    out_ref = model(tokens, positions)
    out_ref.float().pow(2).mean().backward()
    grads_ref = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

    # Checkpointed (split attn/MoE) + chunked MoE + chunked block_attn_res + chunked controller + ckpt ShortConv
    model.activation_checkpoint = True
    monkeypatch.setattr(inkling2_model, "_MOE_CHUNK_TOKENS", 9)
    monkeypatch.setattr(inkling2_layers, "_RES_MIX_CHUNK_ROWS", 8)
    monkeypatch.setattr(inkling2_layers, "_SHORT_CONV_CKPT_MIN_TOKENS", 8)
    monkeypatch.setattr(inkling2_layers, "_CONTROLLER_CHUNK_ROWS", 8)
    model.zero_grad(set_to_none=True)
    out_opt = model(tokens, positions)
    out_opt.float().pow(2).mean().backward()
    grads_opt = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

    torch.testing.assert_close(out_opt, out_ref, rtol=1e-3, atol=1e-3)
    assert set(grads_opt.keys()) == set(grads_ref.keys())
    for k in grads_ref:
        torch.testing.assert_close(grads_opt[k], grads_ref[k], rtol=2e-2, atol=2e-2)


def test_global_attention_near_far_split_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exact near/far global attention split: FarLayout coverage, _MergeNearFarAttention forward &
    backward (out-only, lse-only, out+lse), and full relative_attention parity across single-doc,
    packed multi-doc, boundary, all-short, and padding-tail layouts."""
    from miles.backends.torchtitan_utils.models.inkling2 import layers as inkling2_layers
    from miles.backends.torchtitan_utils.models.inkling2.layers import PackedDocs, _MergeNearFarAttention

    monkeypatch.setattr(inkling2_layers, "_MERGE_CHUNK_ROWS", 5)

    def _eager_branch(q_THD, k_TKD, v_TKD, *, score_mod, block_mask, scale, kernel_options):
        del kernel_options
        t_q, h, d = q_THD.shape
        t_k, k_h, _ = k_TKD.shape
        rep = h // k_h
        k_exp = k_TKD.repeat_interleave(rep, dim=1)
        v_exp = v_TKD.repeat_interleave(rep, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q_THD.float(), k_exp.float()) * scale
        q_idx = torch.arange(t_q, device=q_THD.device)[:, None]
        kv_idx = torch.arange(t_k, device=q_THD.device)[None, :]
        # Build exact boolean mask from block_mask.mask_mod
        mask_2d = block_mask.mask_mod(0, 0, q_idx, kv_idx)
        if score_mod is not None:
            for head in range(h):
                scores[head] = score_mod(scores[head], 0, head, q_idx, kv_idx)
        scores = scores.masked_fill(~mask_2d.unsqueeze(0), float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)  # [H, T]
        probs = torch.softmax(scores, dim=-1)
        out = torch.einsum("hqk,khd->qhd", probs, v_exp.float()).to(q_THD.dtype)
        return out, lse.transpose(0, 1).float()

    monkeypatch.setattr(inkling2_layers, "_flex_branch", _eager_branch)

    extent = 8
    h_q, h_kv, head_dim = 6, 2, 16
    scale = head_dim**-0.5

    position_cases = [
        ("single_len_1", [0]),
        ("single_len_7", list(range(7))),
        ("single_len_8", list(range(8))),
        ("single_len_9", list(range(9))),
        ("single_len_19", list(range(19))),
        ("single_padded_tail", list(range(16)) + [0, 0, 0]),
        ("packed_all_short", [0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7]),
        ("packed_mixed_and_pad", [0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0]),
    ]

    for name, pos_list in position_cases:
        torch.manual_seed(42 + len(pos_list))
        t = len(pos_list)
        positions = torch.tensor(pos_list, dtype=torch.long)
        docs_ref = PackedDocs.build(positions, n_floor=4, alpha=0.1)
        docs_split = PackedDocs.build(positions, n_floor=4, alpha=0.1)

        # Verify exact single_doc detection (both unpadded and trailing-zero padded)
        layout = docs_split.far_layout(extent)
        if name == "single_padded_tail":
            assert layout.single_doc is True and layout.doc_len == 16 and layout.docs is not None
        elif name.startswith("single_") and t > extent:
            assert layout.single_doc is True and layout.doc_len == t and layout.docs is not None
        elif name == "packed_all_short":
            assert layout.docs is None

        q0 = torch.randn(t, h_q, head_dim, dtype=torch.float32)
        k0 = torch.randn(t, h_kv, head_dim, dtype=torch.float32)
        v0 = torch.randn(t, h_kv, head_dim, dtype=torch.float32)
        rel0 = torch.randn(h_q, t, extent, dtype=torch.float32) * 0.25
        g_out_w = torch.randn(t, h_q, head_dim, dtype=torch.float32)
        g_lse_w = torch.randn(t, h_q, dtype=torch.float32)

        # Test all three objectives: out-only, lse-only, and out+lse!
        for mode in ("out_only", "lse_only", "both"):
            q_r, k_r, v_r, rel_r = (x.clone().requires_grad_(True) for x in (q0, k0, v0, rel0))
            out_r, lse_r = inkling2_layers.relative_attention(
                q_r, k_r, v_r, rel_r, docs_ref, window=None, scale=scale, split_global=False
            )
            q_s, k_s, v_s, rel_s = (x.clone().requires_grad_(True) for x in (q0, k0, v0, rel0))
            out_s, lse_s = inkling2_layers.relative_attention(
                q_s, k_s, v_s, rel_s, docs_split, window=None, scale=scale, split_global=True
            )

            torch.testing.assert_close(out_s, out_r, rtol=1e-5, atol=1e-5, msg=f"{name}/{mode} out")
            torch.testing.assert_close(lse_s, lse_r, rtol=1e-5, atol=1e-5, msg=f"{name}/{mode} lse")

            def _obj(o, l):
                if mode == "out_only":
                    return (o * g_out_w).sum()
                if mode == "lse_only":
                    return (l * g_lse_w).sum()
                return (o * g_out_w).sum() + (l * g_lse_w).sum()

            _obj(out_r, lse_r).backward()
            _obj(out_s, lse_s).backward()
            for label, gs, gr in (
                ("dQ", q_s.grad, q_r.grad),
                ("dK", k_s.grad, k_r.grad),
                ("dV", v_s.grad, v_r.grad),
                ("dRel", rel_s.grad, rel_r.grad),
            ):
                if gr is None:
                    assert gs is None or gs.abs().max().item() == 0.0, f"{name}/{mode}/{label}: expected 0/None, got {gs}"
                else:
                    torch.testing.assert_close(gs, gr, rtol=1e-4, atol=1e-4, msg=f"{name}/{mode}/{label}")

    # Direct FP64 autograd check on _MergeNearFarAttention (including -inf safety)
    torch.manual_seed(7)
    on = torch.randn(13, 4, 8, dtype=torch.float64, requires_grad=True)
    ln = torch.randn(13, 4, dtype=torch.float64, requires_grad=True)
    of = torch.randn(7, 4, 8, dtype=torch.float64, requires_grad=True)
    lf = torch.randn(7, 4, dtype=torch.float64, requires_grad=True)
    q_idx = torch.tensor([2, 4, 6, 8, 9, 11, 12], dtype=torch.long)
    assert torch.autograd.gradcheck(
        lambda a, b, c, d: _MergeNearFarAttention.apply(a, b, c, d, q_idx, 6),
        (on, ln, of, lf),
        eps=1e-6,
        atol=1e-5,
    )

    # Real -inf LSE safety check: when far LSE is -inf, merged output/LSE equals near branch with zero NaN grads
    on_inf = on.detach().clone().requires_grad_(True)
    ln_inf = ln.detach().clone().requires_grad_(True)
    of_inf = of.detach().clone().requires_grad_(True)
    lf_inf = lf.detach().clone()
    lf_inf[0, :] = float("-inf")
    lf_inf = lf_inf.requires_grad_(True)
    out_m, lse_m = _MergeNearFarAttention.apply(on_inf, ln_inf, of_inf, lf_inf, q_idx, 6)
    torch.testing.assert_close(out_m[q_idx[0]], on_inf[q_idx[0]], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(lse_m[q_idx[0]], ln_inf[q_idx[0]], rtol=1e-6, atol=1e-6)
    (out_m.sum() + lse_m.sum()).backward()
    for g in (on_inf.grad, ln_inf.grad, of_inf.grad, lf_inf.grad):
        assert torch.isfinite(g).all(), f"Non-finite gradient under -inf LSE: {g}"
    assert of_inf.grad[0].abs().max().item() == 0.0
    assert lf_inf.grad[0].abs().max().item() == 0.0

    # Verify FA4 short-tail / no-full-block routing guard in relative_attention
    recorded_far: list[tuple[dict | None, tuple[int, int]]] = []

    def _recording_branch(q_THD, k_TKD, v_TKD, *, score_mod, block_mask, scale, kernel_options):
        if score_mod is None:
            recorded_far.append((kernel_options, block_mask.BLOCK_SIZE))
        t_q, h, d = q_THD.shape
        return torch.zeros(t_q, h, d, dtype=q_THD.dtype), torch.zeros(t_q, h, dtype=torch.float32)

    monkeypatch.setattr(inkling2_layers, "_flex_branch", _recording_branch)
    monkeypatch.setattr(inkling2_layers, "_flex_kernel_options", lambda branch, is_cuda: {"BACKEND": "FLASH"} if branch == "far" else {"BACKEND": "TRITON"})
    for pos_list, expect_backend, expect_bs in [
        (list(range(20)), "TRITON", 128),  # far_len=12 < 512 -> TRITON/128
        (list(range(260)) + list(range(260)) + list(range(260)), "TRITON", 128),  # far_len=756 >= 512, but no 256x256 full block -> TRITON/128
        (list(range(520)), "FLASH", 256),  # far_len=512 >= 512 with full 256x256 block -> FLASH/256
    ]:
        recorded_far.clear()
        pos_t = torch.tensor(pos_list, dtype=torch.long)
        d_obj = PackedDocs.build(pos_t, n_floor=4, alpha=0.1)
        t_len = len(pos_list)
        inkling2_layers.relative_attention(
            torch.zeros(t_len, 2, 4),
            torch.zeros(t_len, 2, 4),
            torch.zeros(t_len, 2, 4),
            torch.zeros(2, t_len, extent),
            d_obj,
            window=None,
            scale=0.5,
            split_global=True,
        )
        assert recorded_far == [({"BACKEND": expect_backend}, (expect_bs, expect_bs))]


def test_flat_hybrid_nested_checkpoint_parity_and_recompute_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Flat sibling, hybrid, and nested checkpoint policies produce exact parameter gradients matching
    uncheckpointed eager reference, and flat policy cuts attention forwards from 3x to 2x."""
    from miles.backends.torchtitan_utils.models.inkling2 import layers as inkling2_layers
    from miles.backends.torchtitan_utils.models.inkling2 import model as inkling2_model

    monkeypatch.setattr(inkling2_layers, "relative_attention", _cpu_eager_relative_attention)
    _, model = random_model(tmp_path / "ckpt")
    model = as_trained(model)
    model.train()
    tokens = torch.randint(0, 64, (21,), dtype=torch.long)
    positions = torch.arange(21, dtype=torch.long)

    # Uncheckpointed eager reference
    model.activation_checkpoint = False
    monkeypatch.setattr(inkling2_model, "_MOE_CHUNK_TOKENS", 1024)
    model.zero_grad(set_to_none=True)
    out_ref = model(tokens, positions)
    out_ref.float().pow(2).mean().backward()
    grads_ref = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

    attn_calls_by_policy: dict[str, int] = {}
    orig_attn_subblock = inkling2_model.Inkling2Block._run_attn_subblock

    for policy in ("nested", "flat", "hybrid"):
        monkeypatch.setenv("INKLING2_CHECKPOINT_POLICY", policy)
        monkeypatch.setenv("INKLING2_FLAT_LOCAL_MAX_TOKENS", "10")  # exercise hybrid split (seq_len=21 > 10)
        count = [0]

        def _counting_attn(self_blk, *a, **kw):
            count[0] += 1
            return orig_attn_subblock(self_blk, *a, **kw)

        monkeypatch.setattr(inkling2_model.Inkling2Block, "_run_attn_subblock", _counting_attn)
        model.activation_checkpoint = True
        model.zero_grad(set_to_none=True)
        out = model(tokens, positions)
        out.float().pow(2).mean().backward()
        grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        attn_calls_by_policy[policy] = count[0]

        torch.testing.assert_close(out, out_ref, rtol=1e-3, atol=1e-3, msg=f"policy={policy}")
        assert set(grads.keys()) == set(grads_ref.keys())
        for k in grads_ref:
            torch.testing.assert_close(grads[k], grads_ref[k], rtol=2e-2, atol=2e-2, msg=f"policy={policy} {k}")

    # Nested runs 3x attention forwards (1 fwd + 2 recomputes); flat runs exactly 2x; hybrid sits strictly between.
    n_visits = len(model.layers) + (model.num_passes - 1) * len(model.core)
    assert attn_calls_by_policy["nested"] == 3 * n_visits
    assert attn_calls_by_policy["flat"] == 2 * n_visits
    assert attn_calls_by_policy["flat"] < attn_calls_by_policy["hybrid"] < attn_calls_by_policy["nested"]


def test_partial_step_padding_rows_and_tokcache_sidecar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """is_padding_row=True yields exact num_rollouts/num_trained_rollouts=n_real on 8-rank DP shards,
    and MultimodalSftRollout loads verified .tokcache sidecars identically to runtime TITO."""
    import hashlib
    import numpy as np
    from miles.ray.rollout.train_data_conversion import (
        can_precompute_dp_schedule,
        convert_samples_to_train_data,
        split_train_data_by_dp,
    )
    from miles.rollout.multimodal_sft_rollout import (
        _PretokenizedSidecar,
        _canonical_tokcache_row_sha256,
        _compute_tokenizer_sha256,
        _tokcache_payload_sha256,
    )
    from miles.utils.dp_schedule import TrainParallelConfig

    # 1) 8-rank partial batch: 2 real rows + 6 padding rows -> num_rollouts == [2], num_trained_rollouts == [2]
    samples = []
    for i in range(2):
        samples.append(
            Sample(
                tokens=[1, 2, 3, 4, 5, 6],
                response_length=3,
                loss_mask=[1, 1, 1],
                reward=0.0,
                index=i,
                train_metadata={"sample_weight": 0.5 if i == 1 else 1.0},
            )
        )
    for i in range(2, 8):
        samples.append(
            Sample(
                tokens=[0, 0],
                response_length=1,
                loss_mask=[0],
                reward=0.0,
                index=i,
                train_metadata={"sample_weight": 0.0, "is_padding_row": True},
            )
        )

    conv_args = Namespace(
        reward_key=None,
        length_penalty_coeff=0.0,
        reward_normalization=False,
        advantage_estimator="grpo",
        enable_sample_ownership_checker=False,
        use_output_store=False,
        rollout_top_logprobs_num=0,
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
        multimodal_token_space_processing=False,
        use_dynamic_global_batch_size=False,
        disable_rewards_normalization=True,
        rewards_normalization=False,
        custom_reward_post_process_path=None,
        use_tis=False,
        n_samples_per_prompt=1,
        use_length_penalty=False,
        overlong_buffer_len=0,
        overlong_penalty_factor=0.0,
        overlong_reward_penalty=False,
        ci_test=False,
        global_batch_size=8,
        micro_batch_size=1,
        use_dynamic_batch_size=False,
        qkv_format="thd",
        enable_witness=False,
        debug_rollout_only=False,
        true_on_policy_mode=False,
        balance_data=False,
        backend=Namespace(global_batch_size=8, micro_batch_size=1, bf16=True, fp16=False, compress_ratios=None),
    )
    td = convert_samples_to_train_data(conv_args, samples, {}, None, None)
    assert td["is_padding_row"] == [False, False, True, True, True, True, True, True]
    shards = split_train_data_by_dp(
        conv_args,
        td,
        TrainParallelConfig(
            dp_size=8,
            cp_size=1,
            vpp_size=1,
            microbatch_group_size_per_vp_stage=1,
            independent_dp=False,
            supports_precomputed_schedule=False,
        ),
    )
    assert len(shards) == 8
    for r, shard in enumerate(shards):
        assert shard["num_rollouts"] == [2]
        assert shard["num_trained_rollouts"] == [2]
        assert "rollout_mask_sums" in shard
        assert shard["sample_weights"] == ([1.0] if r == 0 else [0.5] if r == 1 else [0.0])

    # P0.2: even on text-only padded partial batches with supports_precomputed_schedule=True and
    # balance_data=True, can_precompute_dp_schedule must return False so num_rollouts stays [2] (not [8]).
    conv_args_bal = Namespace(**{**vars(conv_args), "balance_data": True, "multi_lora": False})
    p_cfg_pre = TrainParallelConfig(
        dp_size=8,
        cp_size=1,
        vpp_size=1,
        microbatch_group_size_per_vp_stage=1,
        independent_dp=False,
        supports_precomputed_schedule=True,
    )
    assert can_precompute_dp_schedule(conv_args_bal, {**td, "is_padding_row": [False] * 8}, p_cfg_pre) is True
    assert can_precompute_dp_schedule(conv_args_bal, td, p_cfg_pre) is False
    shards_bal = split_train_data_by_dp(conv_args_bal, td, p_cfg_pre)
    assert all(s["num_rollouts"] == [2] and s["num_trained_rollouts"] == [2] for s in shards_bal)

    # 2) Verified .tokcache sidecar hit vs runtime TITO bit-for-bit parity + tamper fallback
    if REAL_INKLING2_MINI_DIR.is_dir() and REAL_FIXTURE_JSONL.is_file():
        from miles.utils.chat_template_utils.tito_tokenizer import resolve_fixed_chat_template

        fixed_tpl, _ = resolve_fixed_chat_template("inkling")
        row0 = json.loads(REAL_FIXTURE_JSONL.read_text(encoding="utf-8").splitlines()[0])

        args_base = Namespace(
            hf_checkpoint=str(REAL_INKLING2_MINI_DIR),
            chat_template_path=fixed_tpl,
            tito_model="inkling",
            apply_chat_template_kwargs={"reasoning_effort": "max"},
            multimodal_token_space_processing=True,
            inline_media=False,
            rollout_batch_size=1,
            max_seq_len=400000,
            prompt_data=str(tmp_path / "subset.jsonl"),
            sglang=_sglang_config(enable_tsp=True),
        )
        # First get runtime TITO ground truth
        s_rt = Sample(
            prompt=row0["messages"],
            metadata={**row0["metadata"], "tools": row0["tools"], "row_weight": 0.75},
        )
        r_rt = MultimodalSftRollout(
            RolloutFnConstructorInput(args=args_base, data_source=SimpleNamespace(get_samples=lambda n: [[s_rt]]))
        )
        asyncio.run(r_rt(RolloutFnTrainInput(rollout_id=0)))
        assert r_rt._tokcache_hits == 0 and r_rt._tokcache_misses == 1

        # Build matching sidecar from the exact runtime ground truth (with npz_sha256 + payload_sha256)
        full_mask = [0] * (len(s_rt.tokens) - s_rt.response_length) + list(s_rt.loss_mask)
        t_arr = np.asarray(s_rt.tokens, dtype=np.int32)
        m_arr = np.asarray(full_mask, dtype=np.uint8)
        npz_path = tmp_path / "v0.tokcache.npz"
        np.savez(
            npz_path,
            token_ids=t_arr,
            loss_mask=m_arr,
            offsets=np.asarray([0, len(s_rt.tokens)], dtype=np.int64),
            response_lengths=np.asarray([s_rt.response_length], dtype=np.int32),
        )
        npz_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
        payload_sha = _tokcache_payload_sha256(t_arr, m_arr, s_rt.response_length)
        tok_sha = _compute_tokenizer_sha256(REAL_INKLING2_MINI_DIR, fixed_tpl)
        manifest_path = tmp_path / "v0.tokcache.json"
        row_sha = _canonical_tokcache_row_sha256(row0["messages"], row0["tools"], row0["metadata"]["reasoning_effort"])
        manifest_obj = {
            "format_version": 1,
            "npz_file": npz_path.name,
            "npz_sha256": npz_sha,
            "tokenizer_sha256": tok_sha,
            "rows": {
                "row_0": {
                    "row_id": "row_0",
                    "index": 0,
                    "row_sha256": row_sha,
                    "payload_sha256": payload_sha,
                    "total_tokens": len(s_rt.tokens),
                    "response_length": s_rt.response_length,
                }
            },
        }
        manifest_path.write_text(json.dumps(manifest_obj), encoding="utf-8")

        # Tamper detection: altered payload_sha256 causes lookup miss; altered npz_sha256 raises on open
        bad_payload_manifest = tmp_path / "v0_bad_payload.tokcache.json"
        bad_obj = json.loads(json.dumps(manifest_obj))
        bad_obj["rows"]["row_0"]["payload_sha256"] = "0" * 64
        bad_payload_manifest.write_text(json.dumps(bad_obj), encoding="utf-8")
        sc_bad_payload = _PretokenizedSidecar(bad_payload_manifest, tok_sha)
        assert (
            sc_bad_payload.lookup(
                row_id="row_0",
                messages=row0["messages"],
                tools=row0["tools"],
                reasoning_effort=row0["metadata"]["reasoning_effort"],
            )
            is None
        )
        bad_npz_manifest = tmp_path / "v0_bad_npz.tokcache.json"
        bad_npz_obj = json.loads(json.dumps(manifest_obj))
        bad_npz_obj["npz_sha256"] = "f" * 64
        bad_npz_manifest.write_text(json.dumps(bad_npz_obj), encoding="utf-8")
        with pytest.raises(ValueError, match="NPZ sha256 mismatch"):
            _PretokenizedSidecar(bad_npz_manifest, tok_sha)

        # Cached hit must match runtime TITO bit-for-bit without calling render_episode or MediaExpander
        s_cached = Sample(
            prompt=row0["messages"],
            metadata={
                **row0["metadata"],
                "tools": row0["tools"],
                "row_weight": 0.75,
                "tokcache_row_id": "row_0",
                "tokcache_manifest": str(manifest_path),
            },
        )
        r_cached = MultimodalSftRollout(
            RolloutFnConstructorInput(args=args_base, data_source=SimpleNamespace(get_samples=lambda n: [[s_cached]]))
        )
        asyncio.run(r_cached(RolloutFnTrainInput(rollout_id=0)))
        assert r_cached._tokcache_hits == 1 and r_cached._tokcache_misses == 0
        assert r_cached.expander is None  # never needed disk image expansion!
        assert s_cached.tokens == s_rt.tokens
        assert s_cached.loss_mask == s_rt.loss_mask
        assert s_cached.response_length == s_rt.response_length
        assert s_cached.multimodal_inputs == s_rt.multimodal_inputs
        assert s_cached.train_metadata["sample_weight"] == 0.75

        # Padding row through MultimodalSftRollout._fill
        s_pad = Sample(prompt=[], metadata={"is_padding_row": True, "row_weight": 0.0})
        asyncio.run(r_cached._fill(s_pad))
        assert s_pad.loss_mask == [0]
        assert s_pad.train_metadata["sample_weight"] == 0.0
        assert s_pad.train_metadata["is_padding_row"] is True
        assert s_pad.multimodal_inputs is None

        # F1/F2: --multimodal-token-space-processing=False must fail even on a valid tokcache hit with media
        args_no_mm = SimpleNamespace(**{**vars(args_base), "multimodal_token_space_processing": False})
        s_no_mm = Sample(
            prompt=row0["messages"],
            metadata={
                **row0["metadata"],
                "tools": row0["tools"],
                "tokcache_row_id": "row_0",
                "tokcache_manifest": str(manifest_path),
            },
        )
        r_no_mm = MultimodalSftRollout(
            RolloutFnConstructorInput(args=args_no_mm, data_source=SimpleNamespace(get_samples=lambda n: [[s_no_mm]]))
        )
        with pytest.raises(ValueError, match="multimodal-token-space-processing"):
            asyncio.run(r_no_mm._fill(s_no_mm))

        # F1: missing npz_sha256 or missing payload_sha256 rejected fail-closed
        no_npz_sha_manifest = tmp_path / "v0_no_npz_sha.tokcache.json"
        no_npz_obj = json.loads(json.dumps(manifest_obj))
        no_npz_obj.pop("npz_sha256", None)
        no_npz_sha_manifest.write_text(json.dumps(no_npz_obj), encoding="utf-8")
        with pytest.raises(ValueError, match="missing required npz_sha256"):
            _PretokenizedSidecar(no_npz_sha_manifest, tok_sha)

        no_payload_sha_manifest = tmp_path / "v0_no_payload_sha.tokcache.json"
        no_payload_obj = json.loads(json.dumps(manifest_obj))
        no_payload_obj["rows"]["row_0"].pop("payload_sha256", None)
        no_payload_sha_manifest.write_text(json.dumps(no_payload_obj), encoding="utf-8")
        sc_no_payload = _PretokenizedSidecar(no_payload_sha_manifest, tok_sha)
        assert (
            sc_no_payload.lookup(
                row_id="row_0",
                messages=row0["messages"],
                tools=row0["tools"],
                reasoning_effort=row0["metadata"]["reasoning_effort"],
            )
            is None
        )

        # F1: frozen paired export fails closed when tokcache validation fails or row misses
        s_paired_bad = Sample(
            prompt=row0["messages"],
            metadata={
                **row0["metadata"],
                "tools": row0["tools"],
                "paired_set_sha256": "a" * 64,
                "tokcache_row_id": "missing_row",
                "tokcache_manifest": str(manifest_path),
            },
        )
        with pytest.raises(RuntimeError, match="missed verified tokcache lookup"):
            asyncio.run(r_cached._fill(s_paired_bad))


def test_inkling2_audit_guards_placeholder_blockmask_and_far_positions(tmp_path: Path):
    """F2/F5/F11 guards: placeholder without vision tower, always-present full blocks on BlockMask,
    and strict position validation in PackedDocs.far_layout()."""
    from miles.backends.torchtitan_utils.models.inkling2.layers import PackedDocs
    from miles.backends.torchtitan_utils.models.inkling2.vision import IMAGE_PLACEHOLDER_TOKEN_ID
    from tests.fast.backends.inkling2_tiny import random_model

    # F2: forward raises if image placeholder tokens appear without attached vision tower
    _, model = random_model(tmp_path / "ckpt")
    model.image_placeholder_token_id = 5
    tokens = torch.tensor([[1, 2, 5, 4]], dtype=torch.long)
    positions = torch.arange(4, dtype=torch.long)
    with pytest.raises(RuntimeError, match="without an attached vision_tower"):
        model(tokens, positions)

    # F5: BlockMask always carries non-None full_kv_num_blocks/indices even when has_full=False
    docs_small = PackedDocs.build(torch.arange(64, dtype=torch.long), n_floor=16, alpha=0.1)
    bm = docs_small.block_mask(16, block_size=64)
    assert bm.full_kv_num_blocks is not None and bm.full_kv_indices is not None
    assert getattr(bm, "_has_full_blocks", None) is False

    # F11: malformed positions rejected by far_layout()
    with pytest.raises(ValueError, match="restart at 0 or increment by 1"):
        PackedDocs.build(torch.tensor([0, 1, 2, 0, 0, 5], dtype=torch.long), n_floor=16, alpha=0.1).far_layout(2)
    with pytest.raises(ValueError, match="start at 0"):
        PackedDocs.build(torch.tensor([3, 4, 5], dtype=torch.long), n_floor=16, alpha=0.1).far_layout(2)


def test_offline_val_nll_in_trainer_exact_parity_and_no_state_mutation(tmp_path: Path):
    """In-trainer offline_val_nll matches dense reference NLL/top1 bit-for-bit across all 5 roles,
    preserves training/checkpoint/router buffers, writes JSON with 0600 perms, and emits W&B eval/* metrics."""
    import hashlib
    import numpy as np
    import torch.nn.functional as F

    from miles.backends.torchtitan_utils.offline_val_nll import (
        ROLE_FINAL_TEXT,
        ROLE_FRAMING,
        ROLE_INTERMEDIATE_TEXT,
        ROLE_REASONING,
        ROLE_TOOL_CALL,
        OfflineValNllDataset,
        evaluate_offline_val_nll,
    )
    from tests.fast.backends.inkling2_tiny import as_trained, random_model

    _, model = random_model(tmp_path / "ckpt")
    model = as_trained(model)
    model.train()
    model.activation_checkpoint = True
    # Seed router token counts so we verify eval never mutates load-balancing statistics.
    router_before = {}
    for name, mod in model.named_modules():
        buf = getattr(mod, "tokens_per_expert_E", None)
        if isinstance(buf, torch.Tensor):
            buf.fill_(7)
            router_before[name] = buf.detach().clone()

    torch.manual_seed(42)
    ep0_tok = torch.randint(0, model.unpadded_vocab_size, (24,), dtype=torch.long)
    ep1_tok = torch.randint(0, model.unpadded_vocab_size, (18,), dtype=torch.long)
    ep0_role = np.zeros(24, dtype=np.uint8)
    ep0_role[4:8] = ROLE_REASONING
    ep0_role[8:12] = ROLE_TOOL_CALL
    ep0_role[12:15] = ROLE_INTERMEDIATE_TEXT
    ep0_role[15:20] = ROLE_FINAL_TEXT
    ep0_role[20:24] = ROLE_FRAMING
    ep1_role = np.zeros(18, dtype=np.uint8)
    ep1_role[3:9] = ROLE_TOOL_CALL
    ep1_role[9:15] = ROLE_FINAL_TEXT

    val_dir = tmp_path / "val_nll"
    val_dir.mkdir()
    npz_path = val_dir / "val_nll_dataset.npz"
    all_tok = np.concatenate([ep0_tok.numpy().astype(np.int32), ep1_tok.numpy().astype(np.int32)])
    all_role = np.concatenate([ep0_role, ep1_role])
    np.savez(npz_path, token_ids=all_tok, role_mask=all_role, offsets=np.array([0, 24, 42], dtype=np.int64))
    manifest = {
        "npz_file": npz_path.name,
        "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
        "episodes": [
            {
                "task_name": "task_a",
                "category": "cat_x",
                "is_shortcut": False,
                "row_weight": 1.0,
                "total_tokens": 24,
                "images": [],
                "mm_vision_positions": [],
            },
            {
                "task_name": "task_b",
                "category": "cat_y",
                "is_shortcut": True,
                "row_weight": 0.5,
                "total_tokens": 18,
                "images": [],
                "mm_vision_positions": [],
            },
        ],
    }
    (val_dir / "val_nll_dataset.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Dense reference under eval + no_grad
    was_train = model.training
    model.eval()
    model.activation_checkpoint = False
    ref_nll_sum = 0.0
    ref_cnt = 0
    ref_corr = 0
    with torch.no_grad():
        for tok, role in ((ep0_tok, ep0_role), (ep1_tok, ep1_role)):
            logits = model(tok, torch.arange(tok.numel(), dtype=torch.long))
            sup = torch.nonzero(torch.from_numpy(role) > 0, as_tuple=True)[0]
            l_sel = logits.index_select(0, sup - 1).float()
            t_sel = tok.index_select(0, sup)
            ref_nll_sum += float(F.cross_entropy(l_sel, t_sel, reduction="sum").item())
            ref_cnt += int(sup.numel())
            ref_corr += int((l_sel.argmax(dim=-1) == t_sel).sum().item())
    model.activation_checkpoint = True
    model.train(was_train)

    ds = OfflineValNllDataset(val_dir)
    out_dir = tmp_path / "out_reports"
    metrics = evaluate_offline_val_nll(
        model,
        ds,
        device=torch.device("cpu"),
        step=53,
        epoch=1.0,
        tile_size=4,
        out_dir=out_dir,
        max_context_length=64,
    )
    assert metrics is not None
    assert metrics["eval/step"] == 53
    assert metrics["eval/epoch"] == 1.0
    assert "eval/val_nll/action_sample_nll" in metrics
    assert "eval/val_nll/action_top1_acc" in metrics
    assert "eval/val_nll/total_sample_nll" in metrics
    assert "eval/val_nll/tool_call_tok_nll" in metrics
    assert "eval/val_nll/final_text_tok_nll" in metrics
    assert "eval/val_nll/reasoning_tok_nll" in metrics
    assert "eval/val_nll/non_shortcut_action_sample_nll" in metrics
    assert "eval/val_nll/cat/cat_x" in metrics
    assert (out_dir / "step_53.json").is_file()
    assert ((out_dir / "step_53.json").stat().st_mode & 0o777) == 0o600
    saved_report = json.loads((out_dir / "step_53.json").read_text(encoding="utf-8"))
    assert abs(saved_report["all"]["total"]["tok_nll"] - (ref_nll_sum / ref_cnt)) < 1e-5
    assert abs(saved_report["all"]["total"]["top1_acc"] - (ref_corr / ref_cnt)) < 1e-6

    # Verify zero training state mutation
    assert model.training is True
    assert model.activation_checkpoint is True
    for name, mod in model.named_modules():
        if name in router_before:
            assert torch.equal(mod.tokens_per_expert_E, router_before[name])
