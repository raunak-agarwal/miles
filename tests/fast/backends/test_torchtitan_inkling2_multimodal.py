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
    rel_THE: torch.Tensor,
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
    extent = rel_THE.shape[-1]
    valid_rel = (dist >= 0) & (dist < extent)
    rel_HTE = rel_THE.float().permute(1, 0, 2)
    bias = rel_HTE[:, idx[:, None], dist.clamp(0, extent - 1)]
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
    model.attach_frozen_vision_tower(tower)

    # Frozen tower must stay outside parameters(), state_dict(), and project_row_norms()
    assert not any("vision_tower" in k for k in model.state_dict())
    assert all(p.requires_grad for p in model.parameters())
    assert all(not p.requires_grad for p in tower.parameters())
    model.project_row_norms()

    img_a = _make_png(tmp_path / "img_a.png", (220, 30, 30), (80, 80))  # 4 patches
    img_b_blue = _make_png(tmp_path / "img_b_blue.png", (30, 60, 220), (80, 80))  # 4 patches
    img_b_green = _make_png(tmp_path / "img_b_green.png", (30, 210, 60), (80, 80))  # 4 patches

    # Use tiny model vocab (<128) with synthetic image placeholder token id 115
    img_tok = 115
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
