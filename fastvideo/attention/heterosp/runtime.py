# SPDX-License-Identifier: Apache-2.0
"""Validated experimental options and immutable offline placement artifacts."""
from dataclasses import dataclass, field, replace
import hashlib
import json
import numpy as np
import torch
from .layout import balanced_owner
from .planner import CostModel, make_plan, evaluate, requirements, layout_traffic
from .analysis import prior_metrics


def geometry_digest(meta) -> str:
    payload = dict(sizes=meta.variable_block_sizes.cpu().tolist(),
                   slots=meta.untile_combined_index.cpu().tolist(),
                   prefix=int(meta.num_prefix_tiles))
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Options:
    variant: str = 'balanced'
    native_fine: bool = True
    full_kv: bool = False
    tile_aligned_prefix: bool = False
    early_kv: bool = False
    early_kv_split_prefix: bool = False
    planner_mode: str = 'incremental'
    artifact: str | None = None
    cost_model: dict = field(default_factory=dict)
    modality: bool = True
    use_prior: bool = True
    pretransfer: bool = True
    ignore_communication: bool = False
    threshold: float | None = None
    delta: float = 0.05
    max_corrections: int = 4
    candidate_budget: int = 64

    def __post_init__(self):
        if self.variant not in ('naive', 'balanced', 'lockstep', 'direct', 'alltoallv', 'overlap', 'planned'):
            raise ValueError('Unknown HeteroSP variant')
        if self.early_kv and (self.variant != 'overlap' or not self.native_fine or not self.tile_aligned_prefix):
            raise ValueError('Early full KV requires indexed overlap and tile-aligned ownership')
        if self.early_kv_split_prefix and (not self.early_kv or self.full_kv):
            raise ValueError('Early FA2 prefix requires split early KV execution')
        if self.planner_mode not in ('modality_static', 'prior_static', 'global', 'incremental'):
            raise ValueError('Unknown HeteroSP planner')
        if self.threshold is not None and not 0 <= self.threshold <= 1:
            raise ValueError('Prior threshold must lie in [0, 1]')
        if self.max_corrections < 0 or self.candidate_budget < 1 or self.delta < 0:
            raise ValueError('Invalid deterministic planning budget')
        if self.variant == 'planned' and not self.cost_model:
            raise ValueError('Planned execution requires explicit cost_model coefficients')


class Runtime:

    def __init__(self, options: dict):
        self.options = Options(**options)
        self.artifact: dict = {}
        if self.options.artifact:
            with np.load(self.options.artifact, allow_pickle=False) as data:
                self.artifact = {key: data[key] for key in data.files}
        self.validated_meta = None
        self.validated_ranks: int | None = None

    def owner(self, meta, ranks: int, device) -> torch.Tensor:
        if self.artifact:
            if self.validated_meta is not meta or self.validated_ranks != ranks:
                if str(self.artifact['geometry_sha256']) != geometry_digest(meta):
                    raise ValueError('Offline placement geometry mismatch')
                if int(self.artifact['ranks']) != ranks:
                    raise ValueError('Offline placement rank count mismatch')
                owner = self.artifact['token_owner']
                if owner.shape != (meta.total_seq_length, ) or np.any(owner < 0) or np.any(owner >= ranks):
                    raise ValueError('Invalid offline token ownership')
                self.validated_meta, self.validated_ranks = meta, ranks
            return torch.as_tensor(self.artifact['token_owner'], device=device, dtype=torch.long)
        if not self.options.modality:
            return torch.arange(meta.total_seq_length, device=device) // ((meta.total_seq_length + ranks - 1) // ranks)
        return balanced_owner(meta, ranks, device, tile_aligned_prefix=self.options.tile_aligned_prefix)

    def prior(self, meta, layer: int, ranks: int) -> np.ndarray | None:
        if not self.options.use_prior or not self.artifact:
            return None
        key = f'prior_s{int(meta.current_timestep)}_l{layer}'
        if key not in self.artifact:
            raise ValueError(f'Missing offline step/layer prior: {key}')
        probability = self.artifact[key]
        if probability.shape != (ranks, len(meta.variable_block_sizes)) or not np.isfinite(probability).all():
            raise ValueError('Invalid offline rank x KV prior')
        return probability

    def push(self, meta, layer: int, ranks: int) -> np.ndarray:
        prior = self.prior(meta, layer, ranks)
        if (prior is None or not self.options.pretransfer
                or self.options.planner_mode not in ('prior_static', 'incremental')):
            return np.zeros((ranks, len(meta.variable_block_sizes)), dtype=bool)
        return prior >= self.threshold

    @property
    def threshold(self) -> float:
        if self.options.threshold is not None:
            return self.options.threshold
        return float(self.artifact.get('threshold', 0.8))

    def plan(self, mask, meta, layer, tile_owner, token_owner, ranks, head_dim, element_bytes) -> tuple:
        model = CostModel(**self.options.cost_model)
        model = replace(model,
                        head_dim=head_dim,
                        element_bytes=element_bytes,
                        ignore_communication=self.options.ignore_communication)
        sizes = meta.variable_block_sizes.cpu().numpy()
        if mask.shape[0] != 1:
            raise ValueError('Planned execution supports batch size one')
        overhead_sent, overhead_recv = layout_traffic(token_owner.cpu().numpy(),
                                                      (meta.untile_combined_index // meta.tile_elems).cpu().numpy(),
                                                      tile_owner.cpu().numpy(), ranks, mask.shape[1], head_dim,
                                                      element_bytes)
        static_work = None
        if self.options.use_prior and self.options.planner_mode in ('prior_static', 'incremental'):
            static_work = self.artifact.get(f'work_s{int(meta.current_timestep)}_l{layer}')
        plan = make_plan(mask[0].cpu().numpy(),
                         tile_owner.cpu().numpy(),
                         sizes,
                         ranks,
                         meta.num_prefix_tiles,
                         self.options.planner_mode,
                         model,
                         self.prior(meta, layer, ranks),
                         self.threshold,
                         self.options.max_corrections,
                         self.options.candidate_budget,
                         self.options.delta,
                         self.options.modality,
                         self.options.pretransfer,
                         token_counts=np.bincount(token_owner.cpu().numpy(), minlength=ranks),
                         overhead_sent=overhead_sent,
                         overhead_recv=overhead_recv,
                         static_work=static_work)
        cost = evaluate(plan, sizes, model)
        _, need = requirements(plan)
        remote = plan.token_owner[None, :] != np.arange(ranks)[:, None]
        metrics = prior_metrics(need & remote, plan.push & remote,
                                sizes * (2 * head_dim * element_bytes * mask.shape[1]))
        stats = dict(plan_ms=plan.plan_ms,
                     corrections=plan.corrections,
                     estimated_critical_ms=cost['critical_ms'],
                     estimated_bytes_sent=cost['bytes_sent'].tolist(),
                     estimated_bytes_recv=cost['bytes_recv'].tolist(),
                     **metrics)
        return plan, stats
