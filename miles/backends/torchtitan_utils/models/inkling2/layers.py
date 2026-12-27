import os
from dataclasses import dataclass
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import (
    AuxRequest,
    BlockMask,
    _DEFAULT_SPARSE_BLOCK_SIZE,
    flex_attention,
)
from torch.utils.checkpoint import checkpoint
from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import BinaryActivationFn
from torchtitan.models.common.linear import Linear

_RMS_EPS = 1e-6
_MAX_BMM_ELEMENTS = 2**31 - 1
_RES_MIX_CHUNK_ROWS = 16384
_SHORT_CONV_CKPT_MIN_TOKENS = 16384
_CONTROLLER_CHUNK_ROWS = 16384
_MERGE_CHUNK_ROWS = 32768
_FAR_FLASH_MIN_TOKENS = 512  # Blackwell FA4 requires >=2 full 256-token blocks (has_full=True)


class Inkling2RMSNorm(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        eps: float

    def __init__(self, config: Config):
        super().__init__()
        self.eps = config.eps
        self.weight = nn.Parameter(torch.ones(config.dim))

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(self, x: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(out_dtype)


def _rms_normalize(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + _RMS_EPS)


def block_attn_res(
    blocks: list[torch.Tensor],
    partial: torch.Tensor | None,
    query: torch.Tensor,
    *,
    partial_addend: torch.Tensor | None = None,
) -> torch.Tensor:
    """Depth-wise softmax over the completed residual blocks and the current partial one.

    Keys are the RMS-normalized sources, values are the RMS-normalized sources too
    (``attn_res_normalize_values``); the output is fp32.
    """
    sources = [*blocks, partial] if partial is not None else list(blocks)
    # Torch 2.13/2.14 can index the einsum backward's outer product with int32
    # offsets, and eager fp32 stacking across 5-6 sources at 348k tokens retains
    # >100 GiB across Q/K/V and loop-bank mixes. Chunk and checkpoint per slice.
    tokens, dim = sources[0].shape
    max_rows_int32 = max(1, _MAX_BMM_ELEMENTS // max(1, len(sources) * dim))
    needs_grad = torch.is_grad_enabled() and (
        query.requires_grad
        or any(s.requires_grad for s in sources)
        or (partial_addend is not None and partial_addend.requires_grad)
    )
    chunk_rows = min(max_rows_int32, _RES_MIX_CHUNK_ROWS) if (needs_grad or sources[0].is_cuda) else max_rows_int32
    if ((needs_grad or sources[0].is_cuda) and tokens > chunk_rows) or (
        len(sources) > 1 and len(sources) * tokens * dim > _MAX_BMM_ELEMENTS
    ):
        use_ckpt = needs_grad and tokens >= _RES_MIX_CHUNK_ROWS

        def _run_chunk(q: torch.Tensor, has_addend: bool, *tensors: torch.Tensor) -> torch.Tensor:
            if has_addend:
                return _mix_residuals(list(tensors[:-1]), q, tensors[-1])
            return _mix_residuals(list(tensors), q, None)

        has_addend = partial_addend is not None
        # Single torch.split() per source avoids K independent SliceBackward full-length zero-grad allocations.
        split_sources = [torch.split(source, chunk_rows, dim=0) for source in sources]
        split_addend = torch.split(partial_addend, chunk_rows, dim=0) if has_addend else None
        chunks = []
        for idx in range(len(split_sources[0])):
            slice_sources = [src_chunks[idx] for src_chunks in split_sources]
            if has_addend:
                assert split_addend is not None
                slice_args = (*slice_sources, split_addend[idx])
            else:
                slice_args = tuple(slice_sources)
            if use_ckpt:
                chunks.append(
                    checkpoint(
                        lambda q_, *ts, _ha=has_addend: _run_chunk(q_, _ha, *ts),
                        query,
                        *slice_args,
                        use_reentrant=False,
                    )
                )
            else:
                chunks.append(_run_chunk(query, has_addend, *slice_args))
        return torch.cat(chunks, dim=0)
    return _mix_residuals(sources, query, partial_addend)


def _mix_residuals(
    sources: list[torch.Tensor], query: torch.Tensor, partial_addend: torch.Tensor | None
) -> torch.Tensor:
    values = torch.stack([source.float() for source in sources])
    if partial_addend is not None:
        values = torch.cat([values[:-1], (values[-1] + partial_addend.float()).unsqueeze(0)])
    inv_rms = torch.rsqrt(values.square().mean(dim=-1) + _RMS_EPS)
    if values.shape[0] == 1:
        return values[0] * inv_rms[0].unsqueeze(-1)
    effective_query = query.float() * (values.shape[-1] ** -0.5)
    logits = torch.einsum("ntd,d,nt->tn", values, effective_query, inv_rms)
    probabilities = torch.softmax(logits, dim=-1)
    return torch.einsum("tn,ntd->td", probabilities, values * inv_rms.unsqueeze(-1))


class ResidualQuery(Module):
    """A Block Attention Residual query (or ``count`` of them for full-attention Q/K/V inputs), kept in fp32."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        count: int = 1

    def __init__(self, config: Config):
        super().__init__()
        shape = (config.dim,) if config.count == 1 else (config.count, config.dim)
        self.query = nn.Parameter(torch.zeros(shape, dtype=torch.float32))

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.query)

    def forward(self) -> torch.Tensor:
        # read through a call so FSDP unshards the query first; clone because FSDP frees the unsharded
        # storage as soon as this module's forward returns
        return self.query.clone()


class ShortConv(Module):
    """Causal depthwise convolution with a residual tap, scaled by ``(taps + 1) ** -0.5``.

    The dynamic variant (full-attention K/V) adds a per-token, per-head kernel predicted
    from the layer's normalized input to a static per-channel kernel.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        channels: int
        kernel_size: int
        dynamic: bool = False
        n_heads: int = 1
        dynamic_input_dim: int = 0

    def __init__(self, config: Config):
        super().__init__()
        self.kernel_size = config.kernel_size
        self.dynamic = config.dynamic
        self.n_heads = config.n_heads
        if config.dynamic:
            self.static_w = nn.Parameter(torch.empty(config.kernel_size, config.channels))
            self.weight_proj = nn.Parameter(torch.empty(config.n_heads * config.kernel_size, config.dynamic_input_dim))
            self.scale = (2 * config.kernel_size + 1) ** -0.5
        else:
            self.weight = nn.Parameter(torch.empty(config.channels, 1, config.kernel_size))
            self.scale = (config.kernel_size + 1) ** -0.5

    def reset_parameters(self) -> None:
        if self.dynamic:
            nn.init.zeros_(self.static_w)
            nn.init.zeros_(self.weight_proj)
        else:
            nn.init.zeros_(self.weight)

    def _forward_impl(
        self, x: torch.Tensor, positions: torch.Tensor, dynamic_input: torch.Tensor | None = None
    ) -> torch.Tensor:
        x_f = x.float()
        width = self.kernel_size
        if self.dynamic:
            dynamic = F.linear(dynamic_input.to(x.dtype), self.weight_proj.to(x.dtype)).float()
            dynamic = dynamic.view(x.shape[0], self.n_heads, width)
            static = self.static_w.float()
            head_dim = x.shape[-1] // self.n_heads
        else:
            static = self.weight.squeeze(1).to(x.dtype).float()
        acc = x_f
        for lag in range(width):
            shifted = x_f if lag == 0 else F.pad(x_f, (0, 0, lag, 0))[: x.shape[0]]
            shifted = shifted * (positions >= lag).unsqueeze(-1)
            if self.dynamic:
                kernel = static[lag] + dynamic[:, :, lag].repeat_interleave(head_dim, dim=-1)
            else:
                kernel = static[:, width - 1 - lag]
            acc = acc + shifted * kernel
        return (acc * self.scale).to(x.dtype)

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, dynamic_input: torch.Tensor | None = None
    ) -> torch.Tensor:
        if torch.is_grad_enabled() and x.shape[0] >= _SHORT_CONV_CKPT_MIN_TOKENS:
            if dynamic_input is not None:
                return checkpoint(
                    lambda x_, di_: self._forward_impl(x_, positions, di_),
                    x,
                    dynamic_input,
                    use_reentrant=False,
                )
            return checkpoint(
                lambda x_: self._forward_impl(x_, positions, None),
                x,
                use_reentrant=False,
            )
        return self._forward_impl(x, positions, dynamic_input)


class QKL2Clip(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_heads: int
        head_dim: int
        threshold: float
        learnable_scale: bool

    def __init__(self, config: Config):
        super().__init__()
        self.threshold = config.threshold
        if config.learnable_scale:
            self.scale = nn.Parameter(torch.ones(config.num_heads, config.head_dim))
        else:
            self.scale = None

    def reset_parameters(self) -> None:
        if self.scale is not None:
            nn.init.ones_(self.scale)

    def forward(self, x_THD: torch.Tensor, output_scale_T: torch.Tensor | None = None) -> torch.Tensor:
        value = x_THD.float()
        if self.scale is not None:
            value = value * self.scale.float()
        norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
        out = (value * (self.threshold / (norm + _RMS_EPS)).clamp(max=1.0)).to(x_THD.dtype)
        if output_scale_T is not None:
            out = (out.float() * output_scale_T.view(-1, 1, 1)).to(x_THD.dtype)
        return out


class RelLogitsProj(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        d_rel: int
        rel_extent: int

    def __init__(self, config: Config):
        super().__init__()
        self.proj = nn.Parameter(torch.empty(config.d_rel, config.rel_extent))

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.proj)

    def forward(self, r_THR: torch.Tensor) -> torch.Tensor:
        # Emit [H, T, E] directly via batched GEMM so relative_attention needs no [T, H, E] -> [H, T, E] copy.
        return torch.matmul(r_THR.transpose(0, 1), self.proj.to(r_THR.dtype))


@cache
def _compiled_flex():
    # Fail closed (fullgraph=True) so FlexAttention can never silently fall back to dense eager O(T^2) attention,
    # with headroom (recompile_limit=32) for mixed grad-on/off RL/eval + near/far/short-seq variants.
    return torch.compile(flex_attention, dynamic=True, fullgraph=True, recompile_limit=32)


def _split_global_attn_enabled() -> bool:
    return os.environ.get("INKLING2_SPLIT_GLOBAL_ATTN", "1").strip().lower() not in ("0", "false", "no", "off")


def _flex_kernel_options(branch: str, *, is_cuda: bool) -> dict | None:
    if not is_cuda:
        return None
    env_key = "INKLING2_FAR_FLEX_BACKEND" if branch == "far" else "INKLING2_NEAR_FLEX_BACKEND"
    backend = os.environ.get(env_key, "TRITON").strip().upper()
    if not backend or backend == "AUTO":
        return None
    return {"BACKEND": backend}


@dataclass
class FarLayout:
    """Cached shifted-causal far-attention layout for global attention outside the relative band."""

    single_doc: bool
    extent: int
    doc_len: int
    q_indices: torch.Tensor | None
    kv_indices: torch.Tensor | None
    docs: "PackedDocs | None"


@dataclass
class PackedDocs:
    """Document layout of one packed sequence: positions restart at 0 at every document."""

    positions: torch.Tensor
    doc_ids: torch.Tensor
    log_scaling_tau: torch.Tensor
    _masks: dict
    _far_layouts: dict | None = None

    @classmethod
    def build(cls, positions: torch.Tensor, *, n_floor: int, alpha: float) -> "PackedDocs":
        doc_ids = torch.cumsum((positions == 0).int(), dim=0) - 1
        tau = 1.0 + alpha * torch.log(torch.clamp((positions + 1).float() / n_floor, min=1.0))
        return cls(positions=positions, doc_ids=doc_ids, log_scaling_tau=tau, _masks={}, _far_layouts={})

    def far_layout(self, extent: int) -> FarLayout:
        if self._far_layouts is None:
            self._far_layouts = {}
        layout = self._far_layouts.get(extent)
        if layout is not None:
            return layout

        length = int(self.positions.shape[0])
        if length > 0:
            if int(self.positions[0].item()) != 0:
                raise ValueError(
                    f"Inkling2 packed positions must start at 0, got {int(self.positions[0].item())}"
                )
            if length > 1:
                pos_next = self.positions[1:]
                pos_prev = self.positions[:-1]
                if not bool(((pos_next == 0) | (pos_next == pos_prev + 1)).all().item()):
                    raise ValueError(
                        "Inkling2 packed positions must restart at 0 or increment by 1 within each document"
                    )
        if length <= extent:
            layout = FarLayout(single_doc=True, extent=extent, doc_len=length, q_indices=None, kv_indices=None, docs=None)
            self._far_layouts[extent] = layout
            return layout

        # Detect both unpadded single doc [0..T-1] and single doc + trailing zero-position padding
        # [0..L-1, 0, ..., 0] (the common case under data_pad_size_multiplier) for zero-copy slices.
        if int(self.positions[0].item()) == 0:
            zero_after_0 = torch.nonzero(self.positions[1:] == 0, as_tuple=True)[0]
            if zero_after_0.numel() == 0:
                doc_len = length
                tail_all_pad = True
            else:
                doc_len = int(zero_after_0[0].item()) + 1
                tail_all_pad = bool((self.positions[doc_len:] == 0).all().item())
            if (
                tail_all_pad
                and int(self.positions[doc_len - 1].item()) == doc_len - 1
                and (doc_len == 1 or bool((self.positions[1:doc_len] == self.positions[: doc_len - 1] + 1).all().item()))
            ):
                if doc_len <= extent:
                    layout = FarLayout(
                        single_doc=True, extent=extent, doc_len=doc_len, q_indices=None, kv_indices=None, docs=None
                    )
                    self._far_layouts[extent] = layout
                    return layout
                far_len = doc_len - extent
                far_docs = PackedDocs(
                    positions=self.positions[:far_len],
                    doc_ids=self.doc_ids[:far_len],
                    log_scaling_tau=self.log_scaling_tau[:far_len],
                    _masks={},
                    _far_layouts={},
                )
                layout = FarLayout(
                    single_doc=True, extent=extent, doc_len=doc_len, q_indices=None, kv_indices=None, docs=far_docs
                )
                self._far_layouts[extent] = layout
                return layout

        valid_q = torch.nonzero(self.positions >= extent, as_tuple=True)[0]
        if valid_q.numel() == 0:
            layout = FarLayout(
                single_doc=False, extent=extent, doc_len=0, q_indices=valid_q, kv_indices=valid_q, docs=None
            )
            self._far_layouts[extent] = layout
            return layout

        valid_kv = valid_q - extent
        far_positions = self.positions.index_select(0, valid_q) - extent
        far_docs = PackedDocs.build(far_positions, n_floor=1, alpha=0.0)
        layout = FarLayout(
            single_doc=False,
            extent=extent,
            doc_len=0,
            q_indices=valid_q,
            kv_indices=valid_kv,
            docs=far_docs,
        )
        self._far_layouts[extent] = layout
        return layout

    def block_mask(self, window: int | None, *, block_size: int = _DEFAULT_SPARSE_BLOCK_SIZE):
        cache_key = (window, block_size)
        if cache_key not in self._masks:
            doc_ids = self.doc_ids
            length = int(doc_ids.shape[0])
            device = doc_ids.device

            def mask_mod(b, h, q_idx, kv_idx):
                keep = (q_idx >= kv_idx) & (doc_ids[q_idx] == doc_ids[kv_idx])
                if window is not None:
                    keep = keep & (q_idx - kv_idx <= window)
                return keep

            # Build block-level sparse metadata directly in O((T / B)^2) memory (~30 MB at 348k)
            # instead of eager create_block_mask's dense O(T^2) token mask (~485 GB at 348k).
            num_blocks = (length + block_size - 1) // block_size
            full_blocks = length // block_size
            b_idx = torch.arange(num_blocks, device=device, dtype=torch.int64)
            lo = b_idx * block_size
            hi = (lo + block_size - 1).clamp(max=length - 1)
            # doc_ids is monotonically non-decreasing across packed documents.
            doc_min = doc_ids[lo]
            doc_max = doc_ids[hi]

            qb = b_idx[:, None]
            kb = b_idx[None, :]
            any_valid = (kb <= qb) & (doc_max[None, :] >= doc_min[:, None]) & (doc_min[None, :] <= doc_max[:, None])
            if window is not None:
                any_valid = any_valid & (hi[None, :] >= lo[:, None] - window)

            single_doc = doc_min == doc_max
            all_valid = (
                (kb < qb)
                & (qb < full_blocks)
                & (kb < full_blocks)
                & single_doc[:, None]
                & single_doc[None, :]
                & (doc_min[:, None] == doc_min[None, :])
            )
            if window is not None:
                all_valid = all_valid & (hi[:, None] - lo[None, :] <= window)
            partial = any_valid & ~all_valid

            def _pack_bool_grid(mask_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                counts = mask_2d.sum(dim=-1, dtype=torch.int32)
                # PyTorch's BlockMask expects kv_indices trailing dim == num_kv_blocks (~30 MB at 348k tokens).
                indices = torch.zeros((num_blocks, num_blocks), dtype=torch.int32, device=device)
                q_coords, k_coords = mask_2d.nonzero(as_tuple=True)
                if q_coords.numel():
                    row_offsets = torch.cumsum(counts, dim=0) - counts
                    slot = torch.arange(q_coords.numel(), device=device, dtype=torch.int64) - row_offsets[q_coords]
                    indices[q_coords, slot] = k_coords.to(torch.int32)
                return counts.view(1, 1, num_blocks), indices.view(1, 1, num_blocks, num_blocks)

            kv_num_blocks, kv_indices = _pack_bool_grid(partial)
            full_kv_num_blocks, full_kv_indices = _pack_bool_grid(all_valid)
            has_full = int(full_kv_num_blocks.max().item()) > 0
            # Always pass full-block tensors (even all-zero counts) to avoid Tensor vs NoneType dynamo recompiles.
            bm = BlockMask.from_kv_blocks(
                kv_num_blocks,
                kv_indices,
                full_kv_num_blocks,
                full_kv_indices,
                BLOCK_SIZE=block_size,
                mask_mod=mask_mod,
                seq_lengths=(length, length),
                compute_q_blocks=True,
            )
            bm._has_full_blocks = has_full
            self._masks[cache_key] = bm
        return self._masks[cache_key]


class _MergeNearFarAttention(torch.autograd.Function):
    """Exact, chunked LSE merge of disjoint near [T,H,D] and far [M,H,D] attention branches.

    Saves only the native-dtype branch outputs and FP32 LSEs (zero extra multi-GB FP32 intermediates)
    and propagates exact gradients through both merged ``out`` and merged ``lse``.
    """

    @staticmethod
    def forward(
        ctx,
        near_out: torch.Tensor,
        near_lse: torch.Tensor,
        far_out: torch.Tensor,
        far_lse: torch.Tensor,
        q_indices: torch.Tensor | None,
        extent: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = int(far_out.shape[0])
        work_dtype = torch.float64 if near_out.dtype == torch.float64 else torch.float32
        out = near_out.clone() if near_out.dtype == work_dtype else near_out.to(work_dtype)
        lse = near_lse.clone() if near_lse.dtype == work_dtype else near_lse.to(work_dtype)
        with torch.no_grad():
            for start in range(0, m, _MERGE_CHUNK_ROWS):
                end = min(start + _MERGE_CHUNK_ROWS, m)
                if q_indices is None:
                    dst = slice(extent + start, extent + end)
                    on = near_out[dst].to(work_dtype)
                    ln = near_lse[dst].to(work_dtype)
                else:
                    idx = q_indices[start:end]
                    on = near_out.index_select(0, idx).to(work_dtype)
                    ln = near_lse.index_select(0, idx).to(work_dtype)
                of = far_out[start:end].to(work_dtype)
                lf = far_lse[start:end].to(work_dtype)
                lm = torch.logaddexp(ln, lf)
                wn = torch.where(torch.isfinite(ln), torch.exp(ln - lm), torch.zeros_like(ln))
                wf = torch.where(torch.isfinite(lf), torch.exp(lf - lm), torch.zeros_like(lf))
                om = wn.unsqueeze(-1) * on + wf.unsqueeze(-1) * of
                if q_indices is None:
                    out[dst] = om
                    lse[dst] = lm
                else:
                    out.index_copy_(0, idx, om)
                    lse.index_copy_(0, idx, lm)

        ctx.set_materialize_grads(False)
        ctx.extent = extent
        ctx.has_indices = q_indices is not None
        ctx.work_dtype = work_dtype
        if q_indices is not None:
            ctx.save_for_backward(near_out, near_lse, far_out, far_lse, q_indices)
        else:
            ctx.save_for_backward(near_out, near_lse, far_out, far_lse)
        return out, lse

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None, grad_lse: torch.Tensor | None):
        if ctx.has_indices:
            near_out, near_lse, far_out, far_lse, q_indices = ctx.saved_tensors
        else:
            near_out, near_lse, far_out, far_lse = ctx.saved_tensors
            q_indices = None
        extent = ctx.extent
        work_dtype = ctx.work_dtype
        m = int(far_out.shape[0])

        d_near_out = grad_out.to(near_out.dtype).clone() if grad_out is not None else None
        d_near_lse = (
            grad_lse.to(work_dtype).clone()
            if grad_lse is not None
            else torch.zeros_like(near_lse, dtype=work_dtype)
        )
        d_far_out = torch.empty_like(far_out) if grad_out is not None else None
        d_far_lse = torch.empty_like(far_lse, dtype=work_dtype)

        with torch.no_grad():
            for start in range(0, m, _MERGE_CHUNK_ROWS):
                end = min(start + _MERGE_CHUNK_ROWS, m)
                if q_indices is None:
                    dst = slice(extent + start, extent + end)
                    on = near_out[dst].to(work_dtype)
                    ln = near_lse[dst].to(work_dtype)
                    go = grad_out[dst].to(work_dtype) if grad_out is not None else None
                    gl = grad_lse[dst].to(work_dtype) if grad_lse is not None else None
                else:
                    idx = q_indices[start:end]
                    on = near_out.index_select(0, idx).to(work_dtype)
                    ln = near_lse.index_select(0, idx).to(work_dtype)
                    go = grad_out.index_select(0, idx).to(work_dtype) if grad_out is not None else None
                    gl = grad_lse.index_select(0, idx).to(work_dtype) if grad_lse is not None else None

                of = far_out[start:end].to(work_dtype)
                lf = far_lse[start:end].to(work_dtype)
                lm = torch.logaddexp(ln, lf)
                wn = torch.where(torch.isfinite(ln), torch.exp(ln - lm), torch.zeros_like(ln))
                wf = torch.where(torch.isfinite(lf), torch.exp(lf - lm), torch.zeros_like(lf))

                if go is not None:
                    d_no_chunk = (wn.unsqueeze(-1) * go).to(near_out.dtype)
                    d_fo_chunk = (wf.unsqueeze(-1) * go).to(far_out.dtype)
                    delta = (go * (on - of)).sum(dim=-1)
                    if q_indices is None:
                        d_near_out[dst] = d_no_chunk
                    else:
                        d_near_out.index_copy_(0, idx, d_no_chunk)
                    d_far_out[start:end] = d_fo_chunk
                else:
                    delta = torch.zeros_like(lm)

                gl_base = gl if gl is not None else torch.zeros_like(lm)
                d_nl_chunk = wn * (gl_base + wf * delta)
                d_fl_chunk = wf * (gl_base - wn * delta)
                if q_indices is None:
                    d_near_lse[dst] = d_nl_chunk
                else:
                    d_near_lse.index_copy_(0, idx, d_nl_chunk)
                d_far_lse[start:end] = d_fl_chunk

        return (
            d_near_out,
            d_near_lse.to(near_lse.dtype),
            d_far_out,
            d_far_lse.to(far_lse.dtype),
            None,
            None,
        )


def _flex_branch(
    q_THD: torch.Tensor,
    k_TKD: torch.Tensor,
    v_TKD: torch.Tensor,
    *,
    score_mod,
    block_mask,
    scale: float,
    kernel_options: dict | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    flex_fn = _compiled_flex() if q_THD.is_cuda else flex_attention
    out, aux = flex_fn(
        q_THD.permute(1, 0, 2).unsqueeze(0),
        k_TKD.permute(1, 0, 2).unsqueeze(0),
        v_TKD.permute(1, 0, 2).unsqueeze(0),
        score_mod=score_mod,
        block_mask=block_mask,
        scale=scale,
        enable_gqa=True,
        return_aux=AuxRequest(lse=True),
        kernel_options=kernel_options,
    )
    return out[0].permute(1, 0, 2), aux.lse[0].permute(1, 0).float()


def relative_attention(
    q_THD: torch.Tensor,
    k_TKD: torch.Tensor,
    v_TKD: torch.Tensor,
    rel_HTE: torch.Tensor,
    docs: PackedDocs,
    *,
    window: int | None,
    scale: float,
    split_global: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """softmax(scale * q.k + rel[h, q, q - k]) v over causal same-document keys; returns (out fp32 [T,H,D], lse [T,H])."""
    extent = rel_HTE.shape[-1]
    if not rel_HTE.is_contiguous():
        rel_HTE = rel_HTE.contiguous()

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        bias = rel_HTE[h, q_idx, distance.clamp(0, extent - 1)]
        return torch.where((distance >= 0) & (distance < extent), score + bias.to(score.dtype), score)

    use_split = _split_global_attn_enabled() if split_global is None else split_global
    is_cuda = q_THD.is_cuda

    if window is not None or not use_split:
        out, lse = _flex_branch(
            q_THD,
            k_TKD,
            v_TKD,
            score_mod=score_mod,
            block_mask=docs.block_mask(window),
            scale=scale,
            kernel_options=_flex_kernel_options("near", is_cuda=is_cuda),
        )
        return out.float(), lse

    # Global attention exact near/far decomposition:
    # - Near branch (0 <= q - k < extent): O(T * extent) FlexAttention with trainable rel_HTE score_mod.
    # - Far branch (q - k >= extent, same doc): shifted plain causal FlexAttention with score_mod=None,
    #   removing captured-tensor atomic gradient scatter from >99% of global attention pairs at 128k-348k.
    near_out, near_lse = _flex_branch(
        q_THD,
        k_TKD,
        v_TKD,
        score_mod=score_mod,
        block_mask=docs.block_mask(extent - 1),
        scale=scale,
        kernel_options=_flex_kernel_options("near", is_cuda=is_cuda),
    )

    layout = docs.far_layout(extent)
    if layout.docs is None:
        return near_out.float(), near_lse

    if layout.single_doc:
        far_len = layout.doc_len - extent
        q_far = q_THD[extent : layout.doc_len]
        k_far = k_TKD[:far_len]
        v_far = v_TKD[:far_len]
    else:
        assert layout.q_indices is not None and layout.kv_indices is not None
        q_far = q_THD.index_select(0, layout.q_indices)
        k_far = k_TKD.index_select(0, layout.kv_indices)
        v_far = v_TKD.index_select(0, layout.kv_indices)

    far_opts = _flex_kernel_options("far", is_cuda=is_cuda)
    # Blackwell FA4 (BACKEND="FLASH") requires block_size=256 and at least one full 256x256 block
    # (has_full=True); tiny/unfilled far tails (<512 tokens or short packed docs) fail FA4 launch
    # and run in microseconds on TRITON.
    far_block_mask = None
    if far_opts is not None and far_opts.get("BACKEND") == "FLASH":
        if int(q_far.shape[0]) >= _FAR_FLASH_MIN_TOKENS:
            candidate_bm = layout.docs.block_mask(None, block_size=256)
            if getattr(candidate_bm, "_has_full_blocks", False):
                far_block_mask = candidate_bm
        if far_block_mask is None:
            far_opts = {"BACKEND": "TRITON"}
    if far_block_mask is None:
        far_block_mask = layout.docs.block_mask(None, block_size=_DEFAULT_SPARSE_BLOCK_SIZE)

    far_out, far_lse = _flex_branch(
        q_far,
        k_far,
        v_far,
        score_mod=None,
        block_mask=far_block_mask,
        scale=scale,
        kernel_options=far_opts,
    )

    return _MergeNearFarAttention.apply(
        near_out,
        near_lse,
        far_out,
        far_lse,
        None if layout.single_doc else layout.q_indices,
        extent,
    )


class Inkling2Attention(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        n_heads: int
        n_kv_heads: int
        head_dim: int
        d_rel: int
        is_local: bool
        sliding_window: int
        log_scaling_n_floor: int
        log_scaling_alpha: float
        wq_du: Linear.Config
        wk_dv: Linear.Config
        wv_dv: Linear.Config
        wr_du: Linear.Config
        gate_attn: Linear.Config
        attn_sink_proj: Linear.Config
        wo_ud: Linear.Config
        k_sconv: ShortConv.Config
        v_sconv: ShortConv.Config
        q_l2_clip: QKL2Clip.Config
        k_l2_clip: QKL2Clip.Config
        rel_l2_clip: QKL2Clip.Config
        rel_logits_proj: RelLogitsProj.Config
        v_norm_eps: float

    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.d_rel = config.d_rel
        self.is_local = config.is_local
        self.window = config.sliding_window - 1 if config.is_local else None
        self.v_norm_eps = config.v_norm_eps
        self.wq_du = config.wq_du.build()
        self.wk_dv = config.wk_dv.build()
        self.wv_dv = config.wv_dv.build()
        self.wr_du = config.wr_du.build()
        self.gate_attn = config.gate_attn.build()
        self.attn_sink_proj = config.attn_sink_proj.build()
        self.wo_ud = config.wo_ud.build()
        self.k_sconv = config.k_sconv.build()
        self.v_sconv = config.v_sconv.build()
        self.q_l2_clip = config.q_l2_clip.build()
        self.k_l2_clip = config.k_l2_clip.build()
        self.rel_l2_clip = config.rel_l2_clip.build()
        self.rel_logits_proj = config.rel_logits_proj.build()

    def forward(self, q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, docs: PackedDocs) -> torch.Tensor:
        tokens = q_in.shape[0]
        q = self.wq_du(q_in)
        k = self.wk_dv(k_in)
        v = self.wv_dv(v_in)
        r = self.wr_du(q_in)
        gate = self.gate_attn(q_in)
        sinks = self.attn_sink_proj(q_in)
        dynamic_k, dynamic_v = (None, None) if self.is_local else (k_in, v_in)
        k = self.k_sconv(k, docs.positions, dynamic_k)
        v = self.v_sconv(v, docs.positions, dynamic_v)
        tau = None if self.is_local else docs.log_scaling_tau
        q = self.q_l2_clip(q.view(tokens, self.n_heads, self.head_dim), tau)
        k = self.k_l2_clip(k.view(tokens, self.n_kv_heads, self.head_dim))
        v = v.view(tokens, self.n_kv_heads, self.head_dim)
        v = F.rms_norm(v.float(), (self.head_dim,), eps=self.v_norm_eps).to(v.dtype)
        r = self.rel_l2_clip(r.view(tokens, self.n_heads, self.d_rel), tau)
        rel = self.rel_logits_proj(r)
        out, lse = relative_attention(q, k, v, rel, docs, window=self.window, scale=self.head_dim**-0.5)
        sink_scale = torch.sigmoid(lse.float() - sinks.float())
        out = out * torch.sigmoid(gate.float()).view_as(out) * sink_scale.unsqueeze(-1)
        return self.wo_ud(out.reshape(tokens, -1).to(q_in.dtype))


_SWIGLU_CHUNK_ROWS = 65536


class _ChunkedSoftcappedSwiGLU(torch.autograd.Function):
    """Exact fp32 SoftcappedSwiGLU saving only native-dtype (gate, up) and chunking rows to bound VRAM."""

    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        ctx.save_for_backward(gate, up)
        ctx.gate_cap = float(gate_cap)
        ctx.up_cap = float(up_cap)
        orig_shape = gate.shape
        g2 = gate.reshape(-1, orig_shape[-1])
        u2 = up.reshape(-1, orig_shape[-1])
        out = torch.empty_like(g2)
        n = g2.shape[0]
        with torch.no_grad():
            for start in range(0, n, _SWIGLU_CHUNK_ROWS):
                end = min(start + _SWIGLU_CHUNK_ROWS, n)
                gf = g2[start:end].float()
                uf = u2[start:end].float()
                cg = ctx.gate_cap * torch.tanh(gf / ctx.gate_cap) if ctx.gate_cap > 0 else gf
                cu = ctx.up_cap * torch.tanh(uf / ctx.up_cap) if ctx.up_cap > 0 else uf
                out[start:end] = (cg * torch.sigmoid(gf) * cu).to(gate.dtype)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        gate_cap, up_cap = ctx.gate_cap, ctx.up_cap
        orig_shape = gate.shape
        g2 = gate.reshape(-1, orig_shape[-1])
        u2 = up.reshape(-1, orig_shape[-1])
        go2 = grad_out.reshape(-1, orig_shape[-1])
        dg = torch.empty_like(g2)
        du = torch.empty_like(u2)
        n = g2.shape[0]
        with torch.no_grad():
            for start in range(0, n, _SWIGLU_CHUNK_ROWS):
                end = min(start + _SWIGLU_CHUNK_ROWS, n)
                gf = g2[start:end].float()
                uf = u2[start:end].float()
                gof = go2[start:end].float()
                sig = torch.sigmoid(gf)
                if gate_cap > 0:
                    tg = torch.tanh(gf / gate_cap)
                    cg = gate_cap * tg
                    dcg = 1.0 - tg * tg
                else:
                    cg = gf
                    dcg = 1.0
                if up_cap > 0:
                    tu = torch.tanh(uf / up_cap)
                    cu = up_cap * tu
                    dcu = 1.0 - tu * tu
                else:
                    cu = uf
                    dcu = 1.0
                cg_sig = cg * sig
                dg[start:end] = (gof * cu * (dcg * sig + cg_sig * (1.0 - sig))).to(gate.dtype)
                du[start:end] = (gof * cg_sig * dcu).to(up.dtype)
        return dg.view(orig_shape), du.view(orig_shape), None, None


class SoftcappedSwiGLU(BinaryActivationFn):
    """softcap(gate) * sigmoid(gate) * softcap(up); the sigmoid sees the uncapped gate."""

    @dataclass(kw_only=True, slots=True)
    class Config(BinaryActivationFn.Config):
        gate_cap: float
        up_cap: float

    def __init__(self, config: Config) -> None:
        self.gate_cap = config.gate_cap
        self.up_cap = config.up_cap

    def _activation_fn(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return _ChunkedSoftcappedSwiGLU.apply(gate, up, self.gate_cap, self.up_cap)


class MessageController(Module):
    """Mixes a cross-pass message into a core layer input: x = (1 - tanh(forget)) x + tanh(gain) m."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        rank: int

    def __init__(self, config: Config):
        super().__init__()
        self.down_weight = nn.Parameter(torch.empty(config.rank, 2 * config.dim))
        self.gain_weight = nn.Parameter(torch.empty(config.dim, config.rank))
        self.forget_weight = nn.Parameter(torch.empty(config.dim, config.rank))

    def reset_parameters(self) -> None:
        nn.init.normal_(self.down_weight, std=0.02)
        nn.init.zeros_(self.gain_weight)
        nn.init.zeros_(self.forget_weight)

    def _forward_chunk(self, destination: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        normalized = _rms_normalize(torch.stack((destination.float(), message.float()), dim=1))
        hidden = F.linear(normalized.flatten(1).bfloat16(), self.down_weight.bfloat16())
        gain = F.linear(hidden, self.gain_weight.bfloat16()).float()
        forget = F.linear(hidden, self.forget_weight.bfloat16()).float()
        return (1.0 - torch.tanh(forget)) * destination.float() + torch.tanh(gain) * message.float()

    def forward(self, destination: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        n = destination.shape[0]
        if n > _CONTROLLER_CHUNK_ROWS:
            use_ckpt = torch.is_grad_enabled()
            d_chunks = torch.split(destination, _CONTROLLER_CHUNK_ROWS, dim=0)
            m_chunks = torch.split(message, _CONTROLLER_CHUNK_ROWS, dim=0)
            chunks = []
            for d_c, m_c in zip(d_chunks, m_chunks, strict=True):
                if use_ckpt:
                    chunks.append(checkpoint(self._forward_chunk, d_c, m_c, use_reentrant=False))
                else:
                    chunks.append(self._forward_chunk(d_c, m_c))
            return torch.cat(chunks, dim=0)
        return self._forward_chunk(destination, message)
