import contextlib
import os
import re
import weakref
from collections import deque
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, OffloadPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.fsdp import get_fsdp_reshard_after_forward_policy, resolve_fsdp_mesh
from torchtitan.models.base.module import Module, ModuleDict
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.decoder_sharding import replicated_state_sharding_config
from torchtitan.models.common.flops import get_nparams_and_active_nparams
from torchtitan.models.common.moe import MoE

from miles.backends.torchtitan_utils.models.inkling2.layers import (
    Inkling2Attention,
    Inkling2RMSNorm,
    MessageController,
    PackedDocs,
    ResidualQuery,
    ShortConv,
    block_attn_res,
)
from miles.backends.torchtitan_utils.models.inkling2.state_dict_adapter import Inkling2StateDictAdapter

_LOOP_MODULES = ("attn", "k", "v", "mlp")
_MOE_CHUNK_TOKENS = 32768
_MOE_CHUNK_TOKENS_ULTRA_LONG = 16384  # Cap MoE chunk size above 262k tokens to preserve >15 GiB HBM headroom at 348k
_ULTRA_LONG_MIN_TOKENS = 262145
_CPU_OFFLOAD_MIN_TOKENS = 163840
_KEEP_SHARED_ON_GPU_MAX_TOKENS = 196608
_FLAT_LOCAL_MAX_TOKENS = 131072
_FLAT_GLOBAL_MAX_TOKENS = 262144
_OFFLOAD_PINNED_CHUNK_BYTES = 256 * 1024 * 1024  # Exact 256 MiB chunks avoid CachingHostAllocator 2x power-of-2 bloat
_OFFLOAD_TAIL_BUCKET_BYTES = 16 * 1024 * 1024  # Capacity-bucket tail slabs in 16 MiB steps for cross-length reuse
_OFFLOAD_FREELIST_MAX_BYTES = 128 * 1024 * 1024 * 1024  # Hard cap per rank (128 GiB) on recycled pinned buffers


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw is not None and raw.strip() else default


def _checkpoint_policy() -> str:
    return os.environ.get("INKLING2_CHECKPOINT_POLICY", "hybrid").strip().lower()


class _OffloadedActivation:
    """One pinned host copy (chunked into <=256 MiB capacity-bucketed slabs) of a checkpoint-saved CUDA activation."""

    __slots__ = (
        "chunks",
        "valid_elems",
        "shape",
        "dtype",
        "device",
        "d2h_ready",
        "last_h2d_done",
        "_recycle_state",
        "__weakref__",
    )

    def __init__(
        self,
        chunks: list[torch.Tensor],
        valid_elems: list[int],
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        d2h_ready: torch.cuda.Event,
    ):
        self.chunks = chunks
        self.valid_elems = valid_elems
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.d2h_ready = d2h_ready
        self.last_h2d_done: torch.cuda.Event | None = None
        self._recycle_state: list[torch.cuda.Event] = [d2h_ready]


class _AsyncActivationOffloadPool:
    """Per-forward async pinned CPU offload with FSDP2-safe data_ptr() deduplication and <=256 MiB chunking.

    Key subtlety with FSDP2: ``FSDPParamGroup.pre_forward`` wraps block inputs with a new Python tensor
    object (``RegisterPostBackwardFunction``) on every layer entry, changing ``id(tensor)`` while keeping
    the exact same ``data_ptr()``. We track live original tensors via ``weakref`` keyed by ``data_ptr()``
    so shared ``blocks``/``bank`` tensors are never redundantly offloaded and freed GPU addresses never
    falsely collide.
    """

    def __init__(
        self,
        device: torch.device,
        freelist: dict[tuple[int, torch.dtype], deque[tuple[torch.Tensor, torch.cuda.Event | None]]],
        freelist_bytes_box: list[int],
        streams: tuple[torch.cuda.Stream, torch.cuda.Stream],
        *,
        keep_shared_on_gpu: bool = True,
    ):
        self.device = device
        self.freelist = freelist
        self.freelist_bytes_box = freelist_bytes_box
        self.d2h_stream, self.h2d_stream = streams
        self.keep_shared_on_gpu = keep_shared_on_gpu
        # data_ptr -> (weakref(orig_tensor), version, storage_offset, shape, stride, dtype) for live blocks/bank
        self._shared_refs: dict[
            int, tuple[weakref.ref, int, int, tuple[int, ...], tuple[int, ...], torch.dtype]
        ] = {}
        # data_ptr -> _OffloadedActivation for shared tensors (only used when keep_shared_on_gpu=False)
        self._shared_offloaded: dict[int, _OffloadedActivation] = {}

    def mark_shared(self, *tensors: torch.Tensor) -> None:
        for t in tensors:
            if not t.is_cuda:
                continue
            ptr = t.data_ptr()
            prev = self._shared_refs.get(ptr)
            if (
                prev is None
                or prev[0]() is not t
                or prev[1] != t._version
                or prev[2] != t.storage_offset()
                or prev[3] != tuple(t.shape)
                or prev[4] != tuple(t.stride())
                or prev[5] != t.dtype
            ):
                # Evict any offloaded entry from an earlier tensor whose GPU address was freed and reused.
                self._shared_offloaded.pop(ptr, None)
            self._shared_refs[ptr] = (
                weakref.ref(t),
                t._version,
                t.storage_offset(),
                tuple(t.shape),
                tuple(t.stride()),
                t.dtype,
            )

    def _is_live_shared(self, tensor: torch.Tensor) -> bool:
        info = self._shared_refs.get(tensor.data_ptr())
        if info is None:
            return False
        ref, ver, offset, shape, stride, dtype = info
        orig = ref()
        return (
            orig is not None
            and orig._version == ver
            and tensor._version == ver
            and tensor.storage_offset() == offset
            and tuple(tensor.shape) == shape
            and tuple(tensor.stride()) == stride
            and tensor.dtype == dtype
        )

    @staticmethod
    def _bucket_elems(numel: int, element_size: int) -> int:
        # Round up tail slab capacity to 16 MiB multiples (capped at 256 MiB) so different sequence lengths
        # reuse the same pinned tail slabs instead of fragmenting the freelist per exact length.
        raw_bytes = numel * element_size
        if raw_bytes >= _OFFLOAD_PINNED_CHUNK_BYTES:
            cap_bytes = _OFFLOAD_PINNED_CHUNK_BYTES
        else:
            cap_bytes = ((raw_bytes + _OFFLOAD_TAIL_BUCKET_BYTES - 1) // _OFFLOAD_TAIL_BUCKET_BYTES) * _OFFLOAD_TAIL_BUCKET_BYTES
            cap_bytes = min(cap_bytes, _OFFLOAD_PINNED_CHUNK_BYTES)
        return max(numel, cap_bytes // element_size)

    def _acquire_chunk(self, numel: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        elem_size = torch.empty((), dtype=dtype).element_size()
        cap_elems = self._bucket_elems(numel, elem_size)
        key = (cap_elems, dtype)
        bucket = self.freelist.get(key)
        if bucket:
            buf, ev = bucket.popleft()
            self.freelist_bytes_box[0] = max(0, self.freelist_bytes_box[0] - buf.numel() * elem_size)
            return buf, ev
        try:
            return torch.empty((cap_elems,), dtype=dtype, pin_memory=True), None
        except RuntimeError:
            return torch.empty((cap_elems,), dtype=dtype, pin_memory=False), None

    def _register_recycle(self, entry: _OffloadedActivation) -> None:
        freelist = self.freelist
        bytes_box = self.freelist_bytes_box
        chunks = entry.chunks

        def _recycle(state_ref):
            ev = state_ref[0]
            for buf in chunks:
                b = buf.numel() * buf.element_size()
                if bytes_box[0] + b > _OFFLOAD_FREELIST_MAX_BYTES:
                    break
                freelist.setdefault((buf.numel(), buf.dtype), deque()).append((buf, ev))
                bytes_box[0] += b

        weakref.finalize(entry, _recycle, entry._recycle_state)

    def saved_tensors_hooks(self, local_dedup: dict[int, _OffloadedActivation] | None = None):
        return torch.autograd.graph.saved_tensors_hooks(
            lambda t: self.pack(t, local_dedup=local_dedup),
            self.unpack,
        )

    def pack(self, tensor: torch.Tensor, *, local_dedup: dict[int, _OffloadedActivation] | None = None):
        if not tensor.is_cuda or tensor.numel() < 1024:
            return (None, tensor.detach())

        ptr = tensor.data_ptr()
        is_shared = self._is_live_shared(tensor)
        if is_shared and self.keep_shared_on_gpu:
            return (None, tensor.detach())
        if is_shared and ptr in self._shared_offloaded:
            return (tensor.device, self._shared_offloaded[ptr])
        if local_dedup is not None and ptr in local_dedup:
            return (tensor.device, local_dedup[ptr])

        src = tensor.detach()
        if not src.is_contiguous():
            src = src.contiguous()
        flat = src.view(-1)
        chunk_elems = max(1, _OFFLOAD_PINNED_CHUNK_BYTES // flat.element_size())
        slices = flat.split(chunk_elems)

        producer = torch.cuda.current_stream(self.device)
        self.d2h_stream.wait_stream(producer)
        host_chunks: list[torch.Tensor] = []
        valid_elems: list[int] = []
        for s in slices:
            n = s.numel()
            buf, prev_event = self._acquire_chunk(n, s.dtype)
            if prev_event is not None:
                self.d2h_stream.wait_event(prev_event)
            with torch.cuda.stream(self.d2h_stream):
                buf[:n].copy_(s, non_blocking=True)
            host_chunks.append(buf)
            valid_elems.append(n)
        with torch.cuda.stream(self.d2h_stream):
            src.record_stream(self.d2h_stream)
            d2h_ready = self.d2h_stream.record_event()

        entry = _OffloadedActivation(host_chunks, valid_elems, tuple(src.shape), src.dtype, tensor.device, d2h_ready)
        self._register_recycle(entry)
        if is_shared:
            self._shared_offloaded[ptr] = entry
        elif local_dedup is not None:
            local_dedup[ptr] = entry
        return (tensor.device, entry)

    def unpack(self, packed):
        device, payload = packed
        if device is None:
            return payload
        entry: _OffloadedActivation = payload
        # Allocate on the main compute stream so freed activation blocks return to the main allocator pool
        # instead of being stranded on h2d_stream (prevents expandable_segments fragmentation at 348k).
        consumer = torch.cuda.current_stream(device)
        restored = torch.empty(entry.shape, dtype=entry.dtype, device=device)
        flat_out = restored.view(-1)
        # Ensure any prior compute-stream ops on reused allocator storage finish before H2D writes into it.
        self.h2d_stream.wait_stream(consumer)
        with torch.cuda.stream(self.h2d_stream):
            self.h2d_stream.wait_event(entry.d2h_ready)
            offset = 0
            for buf, n in zip(entry.chunks, entry.valid_elems, strict=True):
                flat_out[offset : offset + n].copy_(buf[:n], non_blocking=True)
                offset += n
            restored.record_stream(self.h2d_stream)
            h2d_done = self.h2d_stream.record_event()
        entry.last_h2d_done = h2d_done
        entry._recycle_state[0] = h2d_done
        consumer.wait_event(h2d_done)
        return restored
_ROW_NORM_PARAM = re.compile(
    r"(?:^tok_embeddings\.weight|^lm_head\.weight"
    r"|attn\.(?:wq_du|wk_dv|wv_dv|wr_du|gate_attn|attn_sink_proj|wo_ud)\.weight"
    r"|feed_forward\.router\.gate\.weight|routed_experts\.(?:w13|w2)\.weight"
    r"|controllers\.(?:attn|k|v|mlp)\.down_weight)$"
)


class LoopQueries(Module):
    """Queries that read the previous core pass's residual blocks: one pair per core layer for the
    (attention-Q, MoE) inputs and one pair for the (K, V) inputs."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        num_core_layers: int

    def __init__(self, config: Config):
        super().__init__()
        shape = (2 * config.num_core_layers, config.dim)
        self.queries = nn.Parameter(torch.zeros(shape, dtype=torch.float32))
        self.kv_queries = nn.Parameter(torch.zeros(shape, dtype=torch.float32))

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.queries)
        nn.init.zeros_(self.kv_queries)

    def forward(self, bank: list[torch.Tensor], core_index: int, module: str) -> torch.Tensor:
        queries = self.queries if module in ("attn", "mlp") else self.kv_queries
        return block_attn_res(bank, None, queries[2 * core_index + int(module in ("mlp", "v"))])


class _Fp32OutMatmul(torch.autograd.Function):
    """x @ w.T in bf16 with an fp32 result; torch.mm(out_dtype=...) has no autograd formula."""

    @staticmethod
    def forward(ctx, x_TD: torch.Tensor, w_VD: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x_TD, w_VD)
        return torch.mm(x_TD, w_VD.t(), out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad_TV: torch.Tensor):
        x_TD, w_VD = ctx.saved_tensors
        grad_TV = grad_TV.to(x_TD.dtype)
        grad_x = torch.mm(grad_TV, w_VD, out_dtype=torch.float32).to(x_TD.dtype)
        grad_w = torch.mm(grad_TV.t(), x_TD, out_dtype=torch.float32).to(w_VD.dtype)
        return grad_x, grad_w


class _TiledSoftcappedNLL(torch.autograd.Function):
    """Memory-bounded tiled LM-head projection + softcap + cross-entropy for SFT.

    Runs inside a single ``Fp32OutLinear.forward`` call so FSDP2 unshards ``lm_head.weight``
    once in forward and once in backward across every rank, even when ranks hold different
    numbers of supervised tokens (including zero). Never materializes ``[T, V]``.
    """

    @staticmethod
    def forward(
        ctx,
        x_ND: torch.Tensor,
        w_VD: torch.Tensor,
        targets_N: torch.Tensor,
        row_weights_N: torch.Tensor,
        unpadded_vocab_size: int,
        softcap: float,
        tile_size: int,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        ctx.save_for_backward(x_ND, w_VD, targets_N, row_weights_N)
        ctx.unpadded_vocab_size = int(unpadded_vocab_size)
        ctx.softcap = float(softcap)
        ctx.tile_size = max(1, int(tile_size))
        ctx.temperature = float(temperature) if temperature and temperature > 0 else 1.0
        n = x_ND.shape[0]
        if n == 0:
            return torch.zeros((), device=x_ND.device, dtype=torch.float32)

        w_valid = w_VD[: ctx.unpadded_vocab_size].to(x_ND.dtype)
        use_cuda_mm = x_ND.is_cuda
        total = torch.zeros((), device=x_ND.device, dtype=torch.float32)
        with torch.no_grad():
            for start in range(0, n, ctx.tile_size):
                end = min(start + ctx.tile_size, n)
                x_tile = x_ND[start:end]
                tgt_tile = targets_N[start:end]
                rw_tile = row_weights_N[start:end]
                if use_cuda_mm:
                    raw_logits = torch.mm(x_tile, w_valid.t(), out_dtype=torch.float32)
                else:
                    raw_logits = torch.nn.functional.linear(x_tile.float(), w_valid.float())
                logits = ctx.softcap * torch.tanh(raw_logits / ctx.softcap) if ctx.softcap else raw_logits
                if ctx.temperature != 1.0:
                    logits = logits / ctx.temperature
                nll = torch.nn.functional.cross_entropy(logits, tgt_tile, reduction="none")
                total = total + (nll * rw_tile).sum(dtype=torch.float32)
        return total

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_ND, w_VD, targets_N, row_weights_N = ctx.saved_tensors
        n = x_ND.shape[0]
        if n == 0:
            return torch.zeros_like(x_ND), torch.zeros_like(w_VD), None, None, None, None, None, None

        v_valid = ctx.unpadded_vocab_size
        cap = ctx.softcap
        tile_size = ctx.tile_size
        inv_temp = 1.0 / ctx.temperature
        w_valid = w_VD[:v_valid].to(x_ND.dtype)
        use_cuda_mm = x_ND.is_cuda

        grad_x = torch.empty_like(x_ND)
        grad_w_valid_fp32 = torch.zeros((v_valid, w_VD.shape[1]), device=w_VD.device, dtype=torch.float32)
        grad_scale = grad_out.to(torch.float32)

        with torch.no_grad():
            for start in range(0, n, tile_size):
                end = min(start + tile_size, n)
                x_tile = x_ND[start:end]
                tgt_tile = targets_N[start:end]
                rw_tile = row_weights_N[start:end]
                if use_cuda_mm:
                    raw_logits = torch.mm(x_tile, w_valid.t(), out_dtype=torch.float32)
                else:
                    raw_logits = torch.nn.functional.linear(x_tile.float(), w_valid.float())
                if cap:
                    tanh_val = torch.tanh(raw_logits / cap)
                    logits = cap * tanh_val
                else:
                    tanh_val = None
                    logits = raw_logits
                if inv_temp != 1.0:
                    logits = logits * inv_temp

                probs = torch.softmax(logits, dim=-1)
                row_idx = torch.arange(end - start, device=probs.device)
                probs[row_idx, tgt_tile] -= 1.0
                d_logits = probs * (grad_scale * inv_temp * rw_tile).unsqueeze(-1)
                if tanh_val is not None:
                    d_raw = d_logits * (1.0 - tanh_val * tanh_val)
                else:
                    d_raw = d_logits

                d_raw_in = d_raw.to(x_ND.dtype)
                del raw_logits, logits, tanh_val, probs, d_logits, d_raw
                if use_cuda_mm:
                    grad_x[start:end] = torch.mm(d_raw_in, w_valid, out_dtype=torch.float32).to(x_ND.dtype)
                    torch.addmm(
                        grad_w_valid_fp32,
                        d_raw_in.t(),
                        x_tile,
                        out_dtype=torch.float32,
                        out=grad_w_valid_fp32,
                    )
                else:
                    grad_x[start:end] = torch.mm(d_raw_in.float(), w_valid.float()).to(x_ND.dtype)
                    grad_w_valid_fp32.addmm_(d_raw_in.float().t(), x_tile.float())
                del d_raw_in

        grad_w = torch.zeros_like(w_VD)
        grad_w[:v_valid] = grad_w_valid_fp32.to(w_VD.dtype)
        return grad_x, grad_w, None, None, None, None, None, None


class Fp32OutLinear(Module):
    """bf16 GEMM with an fp32 output, as the checkpoint's unembedding requests."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        in_features: int
        out_features: int

    def __init__(self, config: Config):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(config.out_features, config.in_features))

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, std=self.weight.shape[1] ** -0.5)

    def forward(
        self,
        x: torch.Tensor,
        *,
        tiled_sft_spec: tuple | None = None,
        tiled_eval_spec: tuple | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if tiled_sft_spec is not None:
            targets, row_weights, unpadded_vocab_size, softcap, tile_size, temperature = tiled_sft_spec
            return _TiledSoftcappedNLL.apply(
                x.reshape(-1, x.shape[-1]),
                self.weight,
                targets,
                row_weights,
                unpadded_vocab_size,
                softcap,
                tile_size,
                temperature,
            )
        if tiled_eval_spec is not None:
            targets, unpadded_vocab_size, softcap, tile_size = tiled_eval_spec
            h2d = x.reshape(-1, x.shape[-1])
            n_sup = int(h2d.shape[0])
            if n_sup == 0:
                return (
                    torch.empty((0,), device=h2d.device, dtype=torch.float32),
                    torch.empty((0,), device=h2d.device, dtype=torch.bool),
                )
            w = self.weight.to(h2d.dtype)
            nll_chunks: list[torch.Tensor] = []
            corr_chunks: list[torch.Tensor] = []
            for start in range(0, n_sup, tile_size):
                end = min(start + tile_size, n_sup)
                h_c = h2d[start:end]
                if h_c.is_cuda:
                    raw_logits = _Fp32OutMatmul.apply(h_c, w)[..., :unpadded_vocab_size]
                else:
                    raw_logits = torch.nn.functional.linear(h_c.float(), w.float())[..., :unpadded_vocab_size]
                logits = softcap * torch.tanh(raw_logits / softcap) if softcap else raw_logits
                tgt_c = targets[start:end]
                nll_chunks.append(torch.nn.functional.cross_entropy(logits, tgt_c, reduction="none"))
                corr_chunks.append(logits.argmax(dim=-1) == tgt_c)
            return torch.cat(nll_chunks, dim=0), torch.cat(corr_chunks, dim=0)
        if not x.is_cuda:
            return torch.nn.functional.linear(x.float(), self.weight.to(x.dtype).float())
        return _Fp32OutMatmul.apply(x.reshape(-1, x.shape[-1]), self.weight.to(x.dtype)).view(*x.shape[:-1], -1)


class _ChainOrder(torch.autograd.Function):
    """Zero-cost autograd barrier enforcing strict reverse-sequential backward order across MoE chunks.

    Without this, ``torch.cat(outs)`` makes all chunked MoE checkpoint backward nodes ready
    simultaneously, allowing different EP ranks to execute ``all_to_all`` collectives for different
    chunks out of order.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, prev_anchor: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, torch.zeros((1,), device=grad_out.device, dtype=grad_out.dtype)


class Inkling2Block(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        layer_id: int
        is_local: bool
        block_size: int
        attention: Inkling2Attention.Config
        input_norm: Inkling2RMSNorm.Config
        mlp_norm: Inkling2RMSNorm.Config
        feed_forward: MoE.Config
        attn_sconv: ShortConv.Config
        mlp_sconv: ShortConv.Config
        attn_query: ResidualQuery.Config | None
        mlp_query: ResidualQuery.Config
        controller: MessageController.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.layer_id = config.layer_id
        self.is_local = config.is_local
        self.is_block_boundary = config.layer_id % config.block_size == 0
        self.attn = config.attention.build()
        if config.is_local:
            self.attn_norm = config.input_norm.build()
        else:
            self.q_input_norm = config.input_norm.build()
            self.k_input_norm = config.input_norm.build()
            self.v_input_norm = config.input_norm.build()
        self.mlp_norm = config.mlp_norm.build()
        self.feed_forward = config.feed_forward.build()
        self.attn_sconv = config.attn_sconv.build()
        self.mlp_sconv = config.mlp_sconv.build()
        self.attn_query = config.attn_query.build() if config.attn_query is not None else None
        self.mlp_query = config.mlp_query.build()
        self.controllers = None
        if config.controller is not None:
            self.controllers = ModuleDict({name: config.controller.build() for name in _LOOP_MODULES})

    def _attention_inputs(self, blocks: list[torch.Tensor], partial: torch.Tensor) -> list[torch.Tensor]:
        streams = 1 if self.is_local else 3
        if not blocks:
            return [partial] * streams
        query = self.attn_query()
        if self.is_local:
            return [block_attn_res(blocks, partial, query)]
        return [block_attn_res(blocks, partial, query[i]) for i in range(3)]

    def _run_attn_subblock(
        self,
        blocks: list[torch.Tensor],
        partial: torch.Tensor,
        docs: PackedDocs,
        messages: tuple[LoopQueries, list[torch.Tensor], int] | None = None,
    ) -> torch.Tensor:
        streams = self._attention_inputs(blocks, partial)
        if messages is not None:
            loop_queries, bank, core_index = messages
            if self.is_local:
                streams = streams * 3
            streams = [
                self.controllers[name](stream, loop_queries(bank, core_index, name))
                for name, stream in zip(("attn", "k", "v"), streams, strict=True)
            ]
        if self.is_local and messages is None:
            normed = self.attn_norm(streams[0])
            q_in = k_in = v_in = normed
        elif self.is_local:
            q_in, k_in, v_in = (self.attn_norm(stream) for stream in streams)
        else:
            q_in = self.q_input_norm(streams[0])
            k_in = self.k_input_norm(streams[1])
            v_in = self.v_input_norm(streams[2])
        return self.attn_sconv(self.attn(q_in, k_in, v_in, docs), docs.positions)

    def _run_feed_forward(self, mlp_normed: torch.Tensor, moe_chunks: int) -> torch.Tensor:
        if moe_chunks <= 1:
            return self.feed_forward(mlp_normed)
        chunks = torch.tensor_split(mlp_normed, moe_chunks, dim=0)
        if torch.is_grad_enabled():
            outs: list[torch.Tensor] = []
            prev_anchor: torch.Tensor | None = None
            for chunk in chunks:
                if prev_anchor is not None:
                    chunk = _ChainOrder.apply(chunk, prev_anchor)
                out = checkpoint(self.feed_forward, chunk, use_reentrant=False, preserve_rng_state=False)
                outs.append(out)
                prev_anchor = out[:1, :1].reshape(1)
        else:
            outs = [self.feed_forward(chunk) for chunk in chunks]
        return torch.cat(outs, dim=0)

    def _run_mlp_and_residual(
        self,
        blocks: list[torch.Tensor],
        partial: torch.Tensor,
        attention: torch.Tensor,
        docs: PackedDocs,
        messages: tuple[LoopQueries, list[torch.Tensor], int] | None,
        moe_chunks: int,
    ) -> torch.Tensor:
        if self.is_block_boundary:
            mlp_input = block_attn_res([*blocks, partial], attention, self.mlp_query())
        else:
            mlp_input = block_attn_res(blocks, partial, self.mlp_query(), partial_addend=attention)
        if messages is not None:
            loop_queries, bank, core_index = messages
            mlp_input = self.controllers["mlp"](mlp_input, loop_queries(bank, core_index, "mlp"))
        mlp = self.mlp_sconv(self._run_feed_forward(self.mlp_norm(mlp_input), moe_chunks), docs.positions)

        if self.is_block_boundary:
            return (attention.float() + mlp.float()).to(partial.dtype)
        return (partial.float() + attention.float() + mlp.float()).to(partial.dtype)

    def forward(
        self,
        blocks: list[torch.Tensor],
        partial: torch.Tensor,
        docs: PackedDocs,
        messages: tuple[LoopQueries, list[torch.Tensor], int] | None = None,
        *,
        split_attn_checkpoint: bool = False,
        flat_sibling_checkpoint: bool = False,
        moe_chunks: int = 1,
        offload_pool: _AsyncActivationOffloadPool | None = None,
        return_partial_only: bool = False,
    ) -> tuple[list[torch.Tensor], torch.Tensor] | torch.Tensor:
        if flat_sibling_checkpoint and torch.is_grad_enabled():
            count = len(blocks)
            loop_queries = None if messages is None else messages[0]
            bank = [] if messages is None else messages[1]
            core_index = 0 if messages is None else messages[2]

            def run_attn(partial_, *tensors):
                blocks_ = list(tensors[:count])
                messages_ = None if loop_queries is None else (loop_queries, list(tensors[count:]), core_index)
                return self._run_attn_subblock(blocks_, partial_, docs, messages_)

            def run_mlp(partial_, attention_, *tensors):
                blocks_ = list(tensors[:count])
                messages_ = None if loop_queries is None else (loop_queries, list(tensors[count:]), core_index)
                return self._run_mlp_and_residual(blocks_, partial_, attention_, docs, messages_, moe_chunks)

            # Deduplicate `partial` between the two sibling checkpoints of this layer without retaining
            # stale data_ptr entries across later layers.
            local_dedup: dict[int, _OffloadedActivation] | None = {} if offload_pool is not None else None
            ctx = (
                offload_pool.saved_tensors_hooks(local_dedup=local_dedup)
                if offload_pool is not None
                else contextlib.nullcontext()
            )
            with ctx:
                attention = checkpoint(run_attn, partial, *blocks, *bank, use_reentrant=False, preserve_rng_state=False)
            ctx2 = (
                offload_pool.saved_tensors_hooks(local_dedup=local_dedup)
                if offload_pool is not None
                else contextlib.nullcontext()
            )
            with ctx2:
                new_partial = checkpoint(
                    run_mlp, partial, attention, *blocks, *bank, use_reentrant=False, preserve_rng_state=False
                )
        else:
            if split_attn_checkpoint and torch.is_grad_enabled():
                count = len(blocks)
                # Extract scalar/module refs without capturing messages[1] (the GPU bank tensors).
                loop_queries = None if messages is None else messages[0]
                bank = [] if messages is None else messages[1]
                core_index = 0 if messages is None else messages[2]

                def run_attn(partial_, *tensors):
                    blocks_ = list(tensors[:count])
                    messages_ = None if loop_queries is None else (loop_queries, list(tensors[count:]), core_index)
                    return self._run_attn_subblock(blocks_, partial_, docs, messages_)

                attention = checkpoint(
                    run_attn, partial, *blocks, *bank, use_reentrant=False, preserve_rng_state=False
                )
            else:
                attention = self._run_attn_subblock(blocks, partial, docs, messages)

            new_partial = self._run_mlp_and_residual(blocks, partial, attention, docs, messages, moe_chunks)

        if return_partial_only:
            return new_partial
        if self.is_block_boundary:
            return [*blocks, partial], new_partial
        return blocks, new_partial


class Inkling2Model(Decoder):
    state_dict_adapter_cls = Inkling2StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        embed_norm: Inkling2RMSNorm.Config
        output_query: ResidualQuery.Config
        loop_queries: LoopQueries.Config | None
        core_start: int
        core_end: int
        num_passes: int
        unpadded_vocab_size: int
        final_logit_softcapping: float
        log_scaling_n_floor: int
        log_scaling_alpha: float
        activation_checkpoint: bool = True

        @property
        def first_full_attention(self) -> None:
            return None

        def get_nparams_and_flops(self, model: nn.Module, seq_len: int) -> tuple[int, int]:
            nparams, active_nparams = get_nparams_and_active_nparams(model)
            core = self.core_end - self.core_start
            visits = len(self.layers) + (self.num_passes - 1) * core
            per_layer_active = (active_nparams - 2 * self.dim * self.vocab_size) / len(self.layers)
            return nparams, 6 * (per_layer_active * visits + self.dim * self.vocab_size)

    def __init__(self, config: Config):
        super().__init__(config)
        self.embed_norm = config.embed_norm.build()
        self.output_query = config.output_query.build()
        self.loop_queries = config.loop_queries.build() if config.loop_queries is not None else None
        self.core = range(config.core_start, config.core_end)
        self.num_passes = config.num_passes
        self.unpadded_vocab_size = config.unpadded_vocab_size
        self.final_logit_softcapping = config.final_logit_softcapping
        self.log_scaling_n_floor = config.log_scaling_n_floor
        self.log_scaling_alpha = config.log_scaling_alpha
        self.activation_checkpoint = config.activation_checkpoint
        self._row_norm_targets: dict[str, torch.Tensor] = {}
        self._offload_freelist: dict[
            tuple[int, torch.dtype], deque[tuple[torch.Tensor, torch.cuda.Event | None]]
        ] = {}
        self._offload_freelist_bytes: list[int] = [0]
        self._offload_streams: dict[int, tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}

    def _parallelize(self, parallelism_context: ParallelismContext) -> None:
        for module in self.modules():
            if not isinstance(module, Module) or module._sharding_config is not None:
                continue
            states = [name for name, _ in module.named_parameters(recurse=False)]
            states += [name for name, _ in module.named_buffers(recurse=False)]
            if states:
                module._sharding_config = replicated_state_sharding_config(*states)
        super()._parallelize(parallelism_context)

    def _apply_fsdp(
        self,
        *,
        parallelism_context: ParallelismContext,
        training: TrainingConfig,
        parallelism: ParallelismConfig,
    ) -> None:
        dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
        fp32_policy = MixedPrecisionPolicy(
            param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=False
        )
        reshard_after_forward = get_fsdp_reshard_after_forward_policy(
            parallelism.fsdp_reshard_after_forward, parallelism_context.pp_enabled
        )
        offload_policy = CPUOffloadPolicy() if training.enable_cpu_offload else OffloadPolicy()
        fp32_modules = [self.output_query]
        if self.loop_queries is not None:
            fp32_modules.append(self.loop_queries)
        for block in self.layers.values():
            fp32_modules.append(block.mlp_query)
            if block.attn_query is not None:
                fp32_modules.append(block.attn_query)
        for module in fp32_modules:
            fully_shard(
                module,
                mesh=dp_mesh,
                dp_mesh_dims=dp_mesh_dims,
                mp_policy=fp32_policy,
                offload_policy=offload_policy,
                reshard_after_forward=reshard_after_forward,
            )
        super()._apply_fsdp(parallelism_context=parallelism_context, training=training, parallelism=parallelism)

    @torch.no_grad()
    def project_row_norms(self) -> None:
        """Rescale each pretrained-normalized projection row back to its norm at the first call.

        Rows are local under FSDP and EP (both shard dim 0), so this needs no communication.
        """
        targets = self._row_norm_targets
        for name, param in self.named_parameters():
            if not _ROW_NORM_PARAM.search(name):
                continue
            local = param.to_local() if isinstance(param, DTensor) else param
            if local.numel() == 0:
                continue
            norms = local.float().norm(dim=-1, keepdim=True)
            if name not in targets:
                targets[name] = norms
                continue
            local.mul_((targets[name] / norms.clamp(min=1e-12)).to(local.dtype))

    def _make_offload_pool(self, device: torch.device, *, keep_shared_on_gpu: bool) -> _AsyncActivationOffloadPool:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        streams = self._offload_streams.get(dev_idx)
        if streams is None:
            streams = (torch.cuda.Stream(device=device), torch.cuda.Stream(device=device))
            self._offload_streams[dev_idx] = streams
        return _AsyncActivationOffloadPool(
            device,
            self._offload_freelist,
            self._offload_freelist_bytes,
            streams,
            keep_shared_on_gpu=keep_shared_on_gpu,
        )

    def _use_flat_checkpoint(self, layer, seq_len: int) -> bool:
        policy = _checkpoint_policy()
        if policy == "nested":
            return False
        if policy == "flat":
            return True
        # Default "hybrid" policy: all 48 visits flat up to 131k; 131k-262k keeps the 8 expensive
        # global attention visits flat (2x fwd instead of 3x) while local layers stay nested;
        # above 262k (e.g. 348k), global layers also switch to nested so peak HBM stays comfortably
        # below 178 GiB without allocator retries.
        if not layer.is_local:
            return seq_len <= _env_int("INKLING2_FLAT_GLOBAL_MAX_TOKENS", _FLAT_GLOBAL_MAX_TOKENS)
        return seq_len <= _env_int("INKLING2_FLAT_LOCAL_MAX_TOKENS", _FLAT_LOCAL_MAX_TOKENS)

    def _run_layer(
        self,
        layer,
        blocks,
        partial,
        docs,
        messages=None,
        *,
        seq_len: int,
        moe_chunks: int = 1,
        offload_pool: _AsyncActivationOffloadPool | None = None,
    ):
        if offload_pool is not None:
            if blocks:
                offload_pool.mark_shared(*blocks)
            if messages is not None:
                offload_pool.mark_shared(*messages[1])
            if layer.is_block_boundary:
                offload_pool.mark_shared(partial)

        next_blocks = [*blocks, partial] if layer.is_block_boundary else blocks

        if not (self.activation_checkpoint and torch.is_grad_enabled()):
            new_partial = layer(blocks, partial, docs, messages, moe_chunks=moe_chunks, return_partial_only=True)
            return next_blocks, new_partial

        if self._use_flat_checkpoint(layer, seq_len):
            # Invoke the FSDP-wrapped block directly so FSDP2 pre/post hooks run normally and only
            # return new_partial (avoiding the FSDP2 view-tensor warning from returning input blocks).
            new_partial = layer(
                blocks,
                partial,
                docs,
                messages,
                flat_sibling_checkpoint=True,
                moe_chunks=moe_chunks,
                offload_pool=offload_pool,
                return_partial_only=True,
            )
            return next_blocks, new_partial

        count = len(blocks)
        # Do not capture `messages` directly in the checkpoint closure: messages[1] holds the original
        # GPU bank tensors, which would prevent saved_tensors_hooks CPU offload from freeing them.
        loop_queries = None if messages is None else messages[0]
        bank = [] if messages is None else messages[1]
        core_index = 0 if messages is None else messages[2]

        def run(partial_, *tensors):
            blocks_ = list(tensors[:count])
            messages_ = None if loop_queries is None else (loop_queries, list(tensors[count:]), core_index)
            # Inside backward recompute, split attention checkpoint so attention's rel_HTE/FlexAttention
            # activations never coexist in GPU HBM with MoE recompute/backward.
            return layer(
                blocks_,
                partial_,
                docs,
                messages_,
                split_attn_checkpoint=True,
                moe_chunks=moe_chunks,
                return_partial_only=True,
            )

        offload_ctx = offload_pool.saved_tensors_hooks() if offload_pool is not None else contextlib.nullcontext()
        with offload_ctx:
            new_partial = checkpoint(run, partial, *blocks, *bank, use_reentrant=False, preserve_rng_state=False)
        return next_blocks, new_partial

    def attach_frozen_vision_tower(
        self, vision_tower: nn.Module, *, image_placeholder_token_id: int | None = None
    ) -> None:
        """Keep the frozen vision tower outside ``_modules`` so FSDP, optimizers, DCP checkpoints,
        row-norm projection and HF weight sync never see it (``--save-hf`` copies ``model.visual.*``
        untouched from the source checkpoint)."""
        self.__dict__["vision_tower"] = vision_tower.requires_grad_(False).eval()
        if image_placeholder_token_id is not None:
            self.image_placeholder_token_id = int(image_placeholder_token_id)

    def _inject_vision_embeddings(
        self,
        partial: torch.Tensor,
        tokens: torch.Tensor,
        multimodal_train_inputs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        from miles.backends.torchtitan_utils.models.inkling2.vision import (
            IMAGE_PLACEHOLDER_TOKEN_ID,
            encode_images_chunked,
        )

        image_token_id = getattr(self, "image_placeholder_token_id", IMAGE_PLACEHOLDER_TOKEN_ID)
        expected_positions = torch.nonzero(tokens == image_token_id, as_tuple=True)[0]
        patches = multimodal_train_inputs.get("vision_patches_bthwc")
        # Allow host-staged non-Tensor wrapper so FSDP2 root pre-forward does not eagerly move all patches to CUDA.
        if hasattr(patches, "tensor"):
            patches = patches.tensor
        raw_positions = multimodal_train_inputs.get("mm_image_positions")
        has_patches = patches is not None and patches.numel() > 0
        has_positions = raw_positions is not None and raw_positions.numel() > 0

        if expected_positions.numel() == 0:
            if has_patches or has_positions:
                raise ValueError(
                    "Inkling2Model received multimodal image inputs for a sequence with no image placeholder tokens"
                )
            return partial

        if not has_patches or not has_positions:
            raise ValueError(
                f"Inkling2Model sequence has {expected_positions.numel()} image placeholder token(s) "
                "but multimodal_train_inputs is missing vision_patches_bthwc or mm_image_positions"
            )
        if raw_positions.dtype not in (torch.int32, torch.int64) or raw_positions.ndim != 1:
            raise ValueError(
                f"Inkling2 mm_image_positions must be a 1D integer tensor, got dtype={raw_positions.dtype} shape={tuple(raw_positions.shape)}"
            )
        positions = raw_positions.to(device=partial.device, dtype=torch.long)
        if not torch.equal(positions, expected_positions):
            raise ValueError(
                "Inkling2 mm_image_positions do not match the ordered image placeholder positions in tokens "
                f"(got {positions.numel()} position(s) vs {expected_positions.numel()} placeholder(s))"
            )

        vision_tower = self.__dict__.get("vision_tower")
        if vision_tower is None:
            raise RuntimeError(
                "Inkling2Model received multimodal_train_inputs but no frozen vision_tower is attached; "
                "enable --multimodal-token-space-processing or call attach_frozen_vision_tower()."
            )
        grid_thw = multimodal_train_inputs["vision_grid_thw"]
        if next(vision_tower.parameters()).device != partial.device:
            vision_tower.to(device=partial.device)
        with torch.no_grad():
            image_embeds = encode_images_chunked(
                vision_tower,
                patches,
                grid_thw.detach().cpu(),
                device=partial.device,
                dtype=torch.bfloat16,
            )
        if image_embeds.shape[0] != positions.numel():
            raise ValueError(
                f"Inkling2 vision tower emitted {image_embeds.shape[0]} rows for {positions.numel()} image positions"
            )
        # Like the serving engine and Megatron Inkling2GPTModel, image rows take the raw vision
        # output without embed_norm; out-of-place index_put keeps text-token autograd intact.
        return partial.index_put((positions,), image_embeds.to(dtype=partial.dtype))

    supports_tiled_sft_loss = True

    def compute_tiled_sft_loss(
        self,
        hidden: torch.Tensor,
        batch: dict,
        *,
        calculate_per_token_loss: bool,
        tile_size: int = 512,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Compute exact shifted SFT negative log-likelihood via a single FSDP2-safe tiled LM-head call."""
        unconcat_tokens = batch["unconcat_tokens"]
        total_lengths = batch["total_lengths"]
        response_lengths = batch["response_lengths"]
        loss_masks = batch["loss_masks"]
        denominators = batch.get("rollout_mask_sums")
        sample_weights = batch.get("sample_weights")

        hidden_indices: list[torch.Tensor] = []
        target_chunks: list[torch.Tensor] = []
        weight_chunks: list[torch.Tensor] = []

        seq_start = 0
        for i, (tokens, total_len, resp_len, mask) in enumerate(
            zip(unconcat_tokens, total_lengths, response_lengths, loss_masks, strict=True)
        ):
            prompt_len = int(total_len) - int(resp_len)
            mask_f = mask.to(device=hidden.device, dtype=torch.float32)
            # Target token at position (prompt_len + j) is predicted by hidden[seq_start + prompt_len + j - 1].
            local_j = torch.nonzero(mask_f != 0, as_tuple=True)[0]
            if local_j.numel() > 0:
                valid = (prompt_len + local_j) >= 1
                local_j = local_j[valid]
            if local_j.numel() > 0:
                h_idx = seq_start + prompt_len - 1 + local_j
                t_idx = (prompt_len + local_j).to(device=tokens.device)
                tgt = tokens[t_idx].to(device=hidden.device, dtype=torch.long)
                sw = float(sample_weights[i]) if sample_weights is not None else 1.0
                if calculate_per_token_loss:
                    rw_scale = sw
                else:
                    if denominators is not None:
                        d_item = denominators[i]
                        denom = float(d_item.item()) if isinstance(d_item, torch.Tensor) else float(d_item)
                    else:
                        denom = float(mask_f.sum().item())
                    rw_scale = sw / max(denom, 1.0)
                hidden_indices.append(h_idx)
                target_chunks.append(tgt)
                weight_chunks.append(mask_f[local_j] * rw_scale)
            seq_start += int(total_len)

        if hidden_indices:
            sel_idx = torch.cat(hidden_indices, dim=0)
            hidden_sel = hidden.index_select(0, sel_idx)
            targets = torch.cat(target_chunks, dim=0)
            row_weights = torch.cat(weight_chunks, dim=0)
        else:
            hidden_sel = hidden[:0]
            targets = torch.empty((0,), device=hidden.device, dtype=torch.long)
            row_weights = torch.empty((0,), device=hidden.device, dtype=torch.float32)

        loss = self.lm_head(
            hidden_sel,
            tiled_sft_spec=(
                targets,
                row_weights,
                self.unpadded_vocab_size,
                self.final_logit_softcapping,
                tile_size,
                temperature,
            ),
        )
        # Keep hidden connected to the graph even when this microbatch has 0 supervised tokens.
        if not hidden_indices:
            loss = loss + 0.0 * hidden.sum(dtype=torch.float32)
        return loss

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata=None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
        multimodal_train_inputs: dict[str, Any] | None = None,
        return_hidden: bool = False,
        tiled_eval_targets: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        assert positions is not None and positions.ndim == 1, "Inkling2 trains on one packed sequence"
        docs = PackedDocs.build(positions, n_floor=self.log_scaling_n_floor, alpha=self.log_scaling_alpha)
        seq_len = int(tokens.shape[0])
        max_seq_len = seq_len
        if dist.is_initialized() and dist.get_world_size() > 1:
            len_t = torch.tensor([seq_len], dtype=torch.int64, device=tokens.device)
            dist.all_reduce(len_t, op=dist.ReduceOp.MAX)
            max_seq_len = int(len_t.item())
        moe_chunk_tokens = _env_int("INKLING2_MOE_CHUNK_TOKENS", _MOE_CHUNK_TOKENS)
        if max_seq_len >= _ULTRA_LONG_MIN_TOKENS:
            moe_chunk_tokens = min(
                moe_chunk_tokens, _env_int("INKLING2_MOE_CHUNK_TOKENS_ULTRA_LONG", _MOE_CHUNK_TOKENS_ULTRA_LONG)
            )
        moe_chunks = max(1, (max_seq_len + moe_chunk_tokens - 1) // moe_chunk_tokens)
        if moe_chunks > seq_len:
            raise ValueError(
                f"Synchronized moe_chunks={moe_chunks} exceeds local seq_len={seq_len} "
                f"(max_seq_len={max_seq_len}); increase padding or INKLING2_MOE_CHUNK_TOKENS"
            )
        offload_min_tokens = _env_int("INKLING2_CPU_OFFLOAD_MIN_TOKENS", _CPU_OFFLOAD_MIN_TOKENS)
        keep_shared_max_tokens = _env_int("INKLING2_KEEP_SHARED_ON_GPU_MAX_TOKENS", _KEEP_SHARED_ON_GPU_MAX_TOKENS)
        offload_pool = (
            self._make_offload_pool(tokens.device, keep_shared_on_gpu=seq_len <= keep_shared_max_tokens)
            if (tokens.is_cuda and seq_len >= offload_min_tokens)
            else None
        )
        partial = self.embed_norm(self.tok_embeddings(tokens))
        if multimodal_train_inputs is not None or self.__dict__.get("vision_tower") is not None:
            partial = self._inject_vision_embeddings(partial, tokens, multimodal_train_inputs or {})
        else:
            from miles.backends.torchtitan_utils.models.inkling2.vision import IMAGE_PLACEHOLDER_TOKEN_ID

            img_tok = getattr(self, "image_placeholder_token_id", IMAGE_PLACEHOLDER_TOKEN_ID)
            if self.config.vocab_size > img_tok and bool((tokens == img_tok).any().item()):
                raise RuntimeError(
                    "Inkling2Model received image placeholder tokens without an attached vision_tower; "
                    "enable --multimodal-token-space-processing."
                )
        blocks: list[torch.Tensor] = []
        layers = list(self.layers.values())
        for layer in layers[: self.core.start]:
            blocks, partial = self._run_layer(
                layer, blocks, partial, docs, seq_len=max_seq_len, moe_chunks=moe_chunks, offload_pool=offload_pool
            )
        prelude_blocks, prelude_partial = list(blocks), partial
        for pass_idx in range(self.num_passes):
            bank = None
            if pass_idx:
                bank = [*blocks[len(prelude_blocks) + 1 :], partial]
                blocks, partial = list(prelude_blocks), prelude_partial
            for core_index, layer in enumerate(layers[self.core.start : self.core.stop]):
                messages = None if bank is None else (self.loop_queries, bank, core_index)
                blocks, partial = self._run_layer(
                    layer,
                    blocks,
                    partial,
                    docs,
                    messages,
                    seq_len=max_seq_len,
                    moe_chunks=moe_chunks,
                    offload_pool=offload_pool,
                )
        for layer in layers[self.core.stop :]:
            blocks, partial = self._run_layer(
                layer, blocks, partial, docs, seq_len=max_seq_len, moe_chunks=moe_chunks, offload_pool=offload_pool
            )
        hidden = self.norm(block_attn_res(blocks, partial, self.output_query()))
        if tiled_eval_targets is not None:
            sup_pos, tgt_sel, tile_size = tiled_eval_targets
            h_sel = hidden.index_select(0, sup_pos - 1) if sup_pos.numel() > 0 else hidden[:0]
            return self.lm_head(
                h_sel,
                tiled_eval_spec=(tgt_sel, self.unpadded_vocab_size, self.final_logit_softcapping, tile_size),
            )
        if self._skip_lm_head or return_hidden:
            return hidden
        logits = self.lm_head(hidden)[..., : self.unpadded_vocab_size]
        cap = self.final_logit_softcapping
        return cap * torch.tanh(logits / cap) if cap else logits
