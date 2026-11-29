# SPDX-License-Identifier: Apache-2.0
"""Ring Attention, optionally combined with Ulysses as the USP hybrid.

Ring is a distributed strategy layered above the local-kernel backends, so it
calls the vendored Ring FlashAttention kernel directly instead of going
through ``AttentionImpl``; ``AttentionImpl.forward`` would only attend within
the local shard and does not return the softmax LSE that Ring merges.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fastvideo.attention.ring import ring_flash_attn_func
from fastvideo.attention.ring.capabilities import HAS_FLASH_ATTN as HAS_FLASH_ATTN_2
from fastvideo.distributed.communication_op import ulysses_all_to_all_4D
from fastvideo.distributed.parallel_state import (get_ring_group, get_ring_rank, get_ring_size, get_sp_world_size,
                                                  get_ulysses_group)
from fastvideo.layers.rotary_embedding import _apply_rotary_emb
from fastvideo.logger import init_logger
from fastvideo.platforms import AttentionBackendEnum

logger = init_logger(__name__)


class RingAttention:
    """Ring Attention (and its USP hybrid with Ulysses) for one attention layer.

    This integration requires FA2 even when local FLASH_ATTN layers select
    FA3/FA4. The dependency is checked when an enabled Ring layer is built;
    ring_size=1 does not require FA2 through this delegate.
    """

    @classmethod
    def create_if_enabled(
        cls,
        *,
        num_heads: int,
        num_kv_heads: int,
        softmax_scale: float,
        causal: bool,
        backend: AttentionBackendEnum,
    ) -> RingAttention | None:
        """Return a ``RingAttention``, or ``None`` when ``ring_size == 1``."""
        if get_ring_size() <= 1:
            return None
        return cls(num_heads=num_heads,
                   num_kv_heads=num_kv_heads,
                   softmax_scale=softmax_scale,
                   causal=causal,
                   backend=backend)

    def __init__(
        self,
        *,
        num_heads: int,
        num_kv_heads: int,
        softmax_scale: float,
        causal: bool,
        backend: AttentionBackendEnum,
    ) -> None:
        self.ring_size = get_ring_size()
        sp_world_size = get_sp_world_size()
        if sp_world_size % self.ring_size != 0:
            raise RuntimeError("Ring Attention requires ring_size to evenly divide the SP world size. "
                               f"Got ring_size={self.ring_size}, sp_world_size={sp_world_size}.")
        if backend != AttentionBackendEnum.FLASH_ATTN:
            raise NotImplementedError("The initial Ring Attention implementation only supports the "
                                      f"FlashAttention backend, got backend={backend}.")
        if num_heads != num_kv_heads:
            raise NotImplementedError("The initial Ring Attention implementation does not support GQA. "
                                      f"num_heads={num_heads}, num_kv_heads={num_kv_heads}.")
        ulysses_size = sp_world_size // self.ring_size
        if ulysses_size > 1 and num_heads % ulysses_size != 0:
            raise NotImplementedError("The Ring+Ulysses (USP) hybrid requires num_heads to be divisible by the Ulysses "
                                      f"subgroup size. Got num_heads={num_heads}, ulysses_size={ulysses_size} "
                                      f"(sp_world_size={sp_world_size} // ring_size={self.ring_size}).")
        # FLASH_ATTN identifies a backend family, not the installed FA version.
        # The vendored Ring kernel currently calls FA2's private interface.
        if not HAS_FLASH_ATTN_2:
            raise RuntimeError("Ring Attention currently requires FlashAttention-2 "
                               "(flash_attn.flash_attn_interface). The FLASH_ATTN backend may use FA3/FA4, "
                               "but those implementations are not supported by this Ring kernel. "
                               "Install a compatible FlashAttention-2 package or disable Ring Attention "
                               "with ring_size=1.")
        logger.info_once("Ring Attention uses FlashAttention-2, independently of the local FLASH_ATTN implementation.")
        self.softmax_scale = softmax_scale
        self.causal = causal

    def _validate_ring_inputs(
        self,
        q: torch.Tensor,
        *,
        training: bool,
        original_seq_len: int | None,
        replicated_q: torch.Tensor | None,
        replicated_k: torch.Tensor | None,
        replicated_v: torch.Tensor | None,
    ) -> None:
        if training:
            raise NotImplementedError("Ring Attention training/backward is not supported in the initial "
                                      "FastVideo integration.")

        if replicated_q is not None or replicated_k is not None or replicated_v is not None:
            raise NotImplementedError("Ring Attention does not yet support replicated Q/K/V tokens "
                                      "(e.g. text tokens concatenated onto the visual sequence).")

        if self.causal:
            raise NotImplementedError("The initial Ring Attention integration only supports non-causal "
                                      "self-attention.")

        if original_seq_len is not None:
            local_seq_len = q.shape[1]
            global_seq_len = local_seq_len * get_sp_world_size()
            if not 0 < original_seq_len <= global_seq_len:
                raise ValueError("original_seq_len must be positive and no larger than the padded SP sequence. "
                                 f"Got original_seq_len={original_seq_len}, padded_seq_len={global_seq_len}.")

        if q.dtype not in (torch.float16, torch.bfloat16):
            raise NotImplementedError(
                f"Ring Attention requires fp16/bf16 inputs (the underlying FlashAttention kernel does not "
                f"support fp32), got {q.dtype}. Cast Q/K/V before calling this layer instead of relying on "
                f"a silent cast here.")

    @staticmethod
    def _slice_local_rope(
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        local_seq_len: int,
        original_seq_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Slice global RoPE tables down to this rank's contiguous token range.

        ``freqs_cis`` (as produced by ``get_rotary_pos_embed``) covers the full,
        unsharded global sequence with shape ``[global_seq_len, head_size]``.
        Ulysses can apply it unsliced because the all-to-all gathers the full
        sequence before RoPE is applied. Ring Attention (pure, or the Ring
        side of the Ring+Ulysses/USP hybrid) never gathers the sequence, so
        each rank must rotate only its own contiguous chunk.

        ``local_seq_len`` here is the length of that Ring chunk (equal to the
        SP shard length in pure Ring, since ring rank == SP rank there; equal
        to ``sp_shard_len * ulysses_size`` in the hybrid, since each Ring
        chunk is first assembled from ``ulysses_size`` contiguous SP shards
        by the pre-Ring Ulysses all-to-all). ``get_ring_rank()`` indexes that
        chunk directly, so it is used regardless of which case is active
        (it degenerates to the SP rank in pure Ring, and to 0 when Ring is
        disabled entirely).
        """
        rank = get_ring_rank()
        start = rank * local_seq_len
        end = start + local_seq_len

        cos, sin = freqs_cis
        # Padding has no position in the original RoPE table. Require every
        # real token to be present, then use the identity rotation for padding.
        required_end = end if original_seq_len is None else min(end, original_seq_len)
        if cos.shape[0] < required_end or sin.shape[0] < required_end:
            raise ValueError("RoPE tables are shorter than the required global token range. "
                             f"rank={rank}, local_seq_len={local_seq_len}, required_end={required_end}, "
                             f"cos_shape={tuple(cos.shape)}, sin_shape={tuple(sin.shape)}.")

        local_cos, local_sin = cos[start:required_end], sin[start:required_end]
        pad = local_seq_len - local_cos.shape[0]
        if pad:
            local_cos = F.pad(local_cos, (0, 0, 0, pad), value=1.0)
            local_sin = F.pad(local_sin, (0, 0, 0, pad))
        return local_cos, local_sin

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        training: bool,
        original_seq_len: int | None,
        replicated_q: torch.Tensor | None,
        replicated_k: torch.Tensor | None,
        replicated_v: torch.Tensor | None,
        freqs_cis: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, None]:
        """Ring Attention, optionally combined with Ulysses (USP hybrid).

        When ``ulysses_size == 1`` (``ring_size == sp_world_size``) this is
        pure Ring Attention: every SP rank is a Ring rank, and the Ulysses
        all-to-all below is a no-op. When ``ulysses_size > 1``, each SP
        replica is arranged as a ``ring_size x ulysses_size`` mesh: the
        Ulysses all-to-all first redistributes heads -> sequence *within*
        this rank's Ulysses subgroup, assembling one full contiguous "Ring
        chunk" (``ulysses_size`` SP shards' worth of tokens) held on a
        reduced number of heads. Ring Attention then runs across the
        ``ring_size`` Ring ranks that each hold a different chunk but the
        same head subset, and a final Ulysses all-to-all redistributes
        sequence -> heads back to the original per-rank shard shape.
        """
        self._validate_ring_inputs(
            q,
            training=training,
            original_seq_len=original_seq_len,
            replicated_q=replicated_q,
            replicated_k=replicated_k,
            replicated_v=replicated_v,
        )

        batch_size, local_seq_len, _, _ = q.shape

        # Skip the cat/chunk copy in pure Ring, where there is no Ulysses group.
        if get_ulysses_group() is not None:
            qkv = torch.cat([q, k, v], dim=0)
            qkv = ulysses_all_to_all_4D(qkv, scatter_dim=2, gather_dim=1)
            q, k, v = qkv.chunk(3, dim=0)

        ring_local_seq_len = q.shape[1]

        if freqs_cis is not None:
            local_cos, local_sin = self._slice_local_rope(freqs_cis, ring_local_seq_len, original_seq_len)
            q = _apply_rotary_emb(q, local_cos, local_sin, is_neox_style=False)
            k = _apply_rotary_emb(k, local_cos, local_sin, is_neox_style=False)

        # Skipping attn_impl's preprocess_qkv/postprocess_output is safe: both
        # are identity for FLASH_ATTN, the only backend allowed in __init__.
        ring_group = get_ring_group()
        if ring_group is None:
            raise RuntimeError("Ring Attention is enabled, but the Ring process group is not initialized.")

        output = ring_flash_attn_func(
            q,
            k,
            v,
            dropout_p=0.0,
            softmax_scale=self.softmax_scale,
            causal=False,
            group=ring_group.device_group,
            original_seq_len=original_seq_len,
        )

        output = ulysses_all_to_all_4D(output, scatter_dim=1, gather_dim=2)

        if output.shape[:2] != (batch_size, local_seq_len):
            raise RuntimeError("Ring Attention must preserve the local sequence shard. Expected output "
                               f"prefix {(batch_size, local_seq_len)}, got {tuple(output.shape)}.")

        return output, None


class H3DenseRingAttention(torch.nn.Module):
    """H3 eager pure-Ring adapter over the phase-driven FA2 executor."""

    def __init__(self, num_heads, head_size, causal=False, **kwargs):
        super().__init__()
        if causal or get_ring_size() != get_sp_world_size():
            raise NotImplementedError('H3 phased dense execution requires noncausal pure Ring')
        if not HAS_FLASH_ATTN_2:
            raise RuntimeError('Dense H3 Ring requires FlashAttention-2')
        self.attn_impl = None
        self.use_ring_attention = True

    @torch.compiler.disable
    def forward(self, q, k, v, original_seq_len=None, freqs_cis=None):
        from fastvideo.attention.heterosp.executor import dense_ring
        from fastvideo.attention.heterosp.transport import run_nccl
        if self.training or (torch.is_grad_enabled() and any(x is not None and x.requires_grad for x in (q, k, v))):
            raise NotImplementedError('H3 phased Ring is inference-only')
        if freqs_cis is not None or original_seq_len is None or original_seq_len <= 0:
            raise ValueError('H3 must supply the unpadded length and apply partial RoPE before attention')
        group = get_ring_group()
        if group is None:
            raise RuntimeError('Ring group is not initialized')
        lengths = [max(0, min(q.shape[1], original_seq_len - rank * q.shape[1])) for rank in range(group.world_size)]
        length = lengths[group.rank_in_group]
        program = dense_ring(q[:, :length], k[:, :length], v[:, :length], group.rank_in_group, lengths, kernel='fa2')
        output = run_nccl(program, group.device_group)
        result = torch.zeros_like(q)
        result[:, :length] = output
        return result, None


class H3SparseRingAttention(torch.nn.Module):
    """H3 VSA pure-Ring adapter using the same executor as the simulator."""

    def __init__(self, num_heads, head_size, causal=False, prefix='', **kwargs):
        super().__init__()
        from fastvideo.attention.backends.video_sparse_attn_h3 import MiniMaxH3VSAImpl
        if causal or get_ring_size() != get_sp_world_size():
            raise NotImplementedError('H3 sparse attention requires noncausal pure Ring')
        self.attn_impl = MiniMaxH3VSAImpl(num_heads, head_size, False, head_size**-0.5, prefix=prefix)
        self.use_ring_attention = True
        self.last_stats = {}
        self.token_owner = None
        self.variant = "naive"
        self.runtime = None
        self.layout = None
        self.check_mask = False
        self.native_fine = True
        self.full_kv = False

    @torch.compiler.disable
    def forward(self, q, k, v, original_seq_len=None, freqs_cis=None, gate_compress=None, projector=None):
        from fastvideo.attention.heterosp.layout import LayoutCache
        from fastvideo.attention.heterosp.sparse import vsa_program
        from fastvideo.models.dits.minimax_h3_vsa_fp4 import STAGES
        from fastvideo.attention.heterosp.transport import run_nccl
        from fastvideo.forward_context import get_forward_context
        if self.training or (torch.is_grad_enabled() and any(x is not None and x.requires_grad for x in (q, k, v))):
            raise NotImplementedError('H3 sparse Ring is inference-only')
        meta = get_forward_context().attn_metadata
        if original_seq_len != meta.total_seq_length or freqs_cis is not None:
            raise ValueError('H3 must supply matching packed metadata and pre-rotated Q/K')
        group = get_ring_group()
        if group is None:
            raise RuntimeError('Ring group is not initialized')
        layout = self.layout
        if (layout is None or layout.meta is not meta or layout.rank != group.rank_in_group
                or layout.ranks != group.world_size
                or (self.token_owner is not None and layout.token_owner is not self.token_owner)):
            owner = self.token_owner
            if owner is None:
                owner = torch.arange(original_seq_len, device=q.device) // q.shape[1]
            layout = self.layout = LayoutCache(meta, owner, group.rank_in_group, group.world_size)
        owner = layout.token_owner
        length = layout.length
        gate = gate_compress[:, :length] if gate_compress is not None else None

        def local_projector():
            value, projected_gate = projector()
            return value[:, :length], projected_gate[:, :length] if projected_gate is not None else None

        diagnostics: dict = {}
        program = vsa_program(
            q[:, :length],
            k[:, :length],
            v[:, :length] if v is not None else None,
            gate,
            meta,
            group.rank_in_group,
            owner,
            group.world_size,
            self.attn_impl.layer_idx,
            variant=self.variant,
            projector=local_projector if projector is not None else None,
            runtime=self.runtime,
            diagnostics=diagnostics,
            layout=layout,
            check_mask=self.check_mask,
            native_fine=self.native_fine if self.runtime is None else self.runtime.options.native_fine,
            full_kv=self.full_kv if self.runtime is None else self.runtime.options.full_kv,
            span=STAGES.span)
        self.last_stats = dict(bytes_sent=0, bytes_recv=0)
        output = run_nccl(program, group.device_group, self.last_stats)
        self.last_stats.update(diagnostics)
        if length == q.shape[1]:
            return output, None
        result = torch.zeros_like(q)
        result[:, :length] = output
        return result, None
