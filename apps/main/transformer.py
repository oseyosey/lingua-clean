# Copyright (c) Meta Platforms, Inc. and affiliates.

from dataclasses import dataclass
from typing import Optional, Tuple, Union, List

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask, BlockMask

from torch.distributed._tensor import Replicate, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    SequenceParallel,
    PrepareModuleInput,
    parallelize_module,
)

from xformers.ops import fmha, AttentionBias
from lingua.transformer import (
    BaseTransformer,
    BaseTransformerArgs,
    RMSNorm,
    TiedLinear,
    cross_entropy,
    routed_norm,
)
from lingua.linear_ce import linear_cross_entropy
import pdb

# Try to import flash attention for varlen support
try:
    from flash_attn import flash_attn_varlen_func
    from flash_attn.bert_padding import unpad_input, pad_input
    HAS_FLASH_ATTN = True
except ImportError:
    HAS_FLASH_ATTN = False
    flash_attn_varlen_func = None

### JH Add ###
# This is a block mask that disables cross-document attention.
# @dynamo.disable
# def create_doc_causal_block_mask(doc_ids: torch.Tensor,
#                                  sliding_window: int | None) -> BlockMask:
#     # doc_ids: [B, S] (int32/int64) on the same device as tokens
#     B, S = int(doc_ids.size(0)), int(doc_ids.size(1))

#     def _pred(b: int, h: int, q: int, k: int):
#         same = (doc_ids[b, q] == doc_ids[b, k])
#         if sliding_window is None:
#             return same & (q >= k)
#         else:
#             return same & (q >= k) & ((q - k) < sliding_window)

#     return create_block_mask(_pred, B, None, S, S)                   # [B,1,S,S]

## Claude suggested - this avoids dynamo error:
# def create_doc_causal_block_mask(doc_ids: torch.Tensor,
#                                  sliding_window: Optional[int] = None) -> BlockMask:
#     doc_ids = doc_ids.to(dtype=torch.int32)

#     # Don't use closure; pass parameters explicitly
#     if sliding_window is not None:
#         def _predicate(b, h, q_idx, kv_idx):
#             same = (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
#             causal = (q_idx >= kv_idx)
#             return same & causal & ((q_idx - kv_idx) < sliding_window)
#     else:
#         def _predicate(b, h, q_idx, kv_idx):
#             same = (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
#             causal = (q_idx >= kv_idx)
#             return same & causal

#     return create_block_mask(_predicate, B, None, S, S)

##
# def create_doc_causal_block_mask(doc_ids: torch.Tensor,
#                                  sliding_window: Optional[int] = None):
#     # doc_ids: [B, S] int
#     B, S = doc_ids.shape
#     i = torch.arange(S, device=doc_ids.device)
#     causal = i.view(1, S, 1) >= i.view(1, 1, S)     # [1,S,S] lower-tri bool
#     same_doc = doc_ids.unsqueeze(2).eq(doc_ids.unsqueeze(1))  # [B,S,S]
#     mask = same_doc & causal
#     if sliding_window is not None:
#         delta = i.view(1, S, 1) - i.view(1, 1, S)   # [1,S,S]
#         mask = mask & (delta < sliding_window)
#     return mask.unsqueeze(1)                        # [B,1,S,S]

def create_causal_mask(seqlen, attn_impl, sliding_window):
    if sliding_window is not None and attn_impl == "xformers":
        return fmha.attn_bias.LocalAttentionFromBottomRightMask(
            window_left=sliding_window - 1, window_right=0
        )
    elif attn_impl == "xformers":
        return fmha.attn_bias.LowerTriangularMask()
    elif attn_impl == "sdpa":
        return "causal"
    elif attn_impl == "flex_attention":
        return create_block_mask(causal_mask, None, None, seqlen, seqlen)
    else:
        raise NotImplementedError(
            f"Attention {attn_impl} with {sliding_window} sliding window not implemented"
        )


def attention_flops_per_token(n_layers, seq_len, dim, causal):
    # Formula from https://github.com/Dao-AILab/flash-attention/blob/main/benchmarks/benchmark_flash_attention.py#L27-L30
    return 3.5 * (4 * n_layers * seq_len * dim // (2 if causal else 1))


def get_num_flop_per_token(
    num_non_embed_params: int, n_layers: int, dim: int, seq_len: int
) -> int:
    return 6 * num_non_embed_params + attention_flops_per_token(
        n_layers, seq_len, dim, True
    )


def causal_mask(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


class OutputHead(nn.Linear):
    """The (untied) LM head. Given targets it returns the mean cross-entropy computed by linear_cross_entropy, which
    keeps the head's GEMM and the loss inside this module so FSDP gathers / reduces its weight as usual."""

    def forward(self, x: torch.Tensor, target: Optional[torch.Tensor] = None,
                loss_rows: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
                wgrad_row_mask: Optional[torch.Tensor] = None, n_norm: Optional[int] = None) -> torch.Tensor:
        if target is None:
            return super().forward(x)
        if loss_rows is not None or wgrad_row_mask is not None or n_norm is not None:  # lingua/linear_ce.py
            return linear_cross_entropy(x, self.weight, target, row_weight=None if loss_rows is None else loss_rows[0],
                                        row_tau=None if loss_rows is None else loss_rows[1],
                                        row_form=None if loss_rows is None else loss_rows[2],
                                        wgrad_row_mask=wgrad_row_mask, n_norm=n_norm)
        return linear_cross_entropy(x, self.weight, target)


@dataclass
class LMTransformerArgs(BaseTransformerArgs):

    seed: int = 42

    vocab_size: int = -1
    weight_tying: bool = False

    sliding_window: Optional[int] = None


class LMTransformer(BaseTransformer):
    def __init__(self, args: LMTransformerArgs):
        super().__init__(args)
        self.weight_tying = args.weight_tying
        self.sliding_window = args.sliding_window

        assert args.vocab_size > 0

        self.tok_embeddings = torch.nn.Embedding(args.vocab_size, args.dim)

        self.norm = RMSNorm(args.dim, eps=args.norm_eps)

        if args.weight_tying:
            self.output = TiedLinear(self.tok_embeddings)
        else:
            self.output = OutputHead(
                args.dim,
                args.vocab_size,
                bias=False,
        )
        if args.weight_tying:
            # TiedLinear reads tok_embeddings.weight; there is no separate output.weight.
            # Checkpoints from before this change also stored an `output.weight` (FSDP had
            # made it a separate, never-trained copy); drop it when loading them.
            self.register_load_state_dict_pre_hook(_drop_legacy_tied_output_weight)

        self.init_weights()

    def forward(
        self,
        token_values: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        tok_idx: Optional[torch.Tensor] = None,
        mask: Optional[Union[BlockMask, AttentionBias, torch.Tensor, str]] = None,
        attn_impl: str = "sdpa",
        cu_seqlens: Optional[torch.Tensor] = None,  # For FA2 varlen cross-doc masking
        max_seqlen: Optional[int] = None,  # For FA2 varlen
        fused_ce: bool = False,  # with a target: LM head + loss via linear_cross_entropy (no fp32 logits)
        fa4_attn: bool = False,  # with cu_seqlens: FlashAttention 4 kernels (lingua/fa4_attention.py, fa4_available())
        fa3_attn: bool = False,  # with cu_seqlens: FlashAttention 3 kernels (lingua/fa3_attention.py, fa3_available())
        loss_rows: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,  # fused_ce only: per-token
        # (weight, tau, form) loss reshaping, see lingua/linear_ce.py
        unlearn_ctx: Optional[dict] = None,  # fused_ce only (specs/unlearn): {"route_mask": bool [B, S] (gradient
        # routing, needs args.route_units), "lens": {idx, layers, tau, weight, scale} (logit-lens hinge, _unlearn_head)}
    ):
        bsz, seqlen = token_values.shape

        h = self.tok_embeddings(token_values)
        route_mask = lens = None
        if unlearn_ctx is not None:
            lens = unlearn_ctx.get("lens")
            if unlearn_ctx.get("route_mask") is not None:
                route_mask = unlearn_ctx["route_mask"].reshape(bsz, seqlen, 1)
                h = torch.where(route_mask, h.detach(), h)  # routed tokens don't update the input embedding

        # Use FA4 / FA3 (if requested) or FA2 varlen if cu_seqlens is provided — masking is handled internally
        if cu_seqlens is not None and fa4_attn:
            attn_impl = "fa4_varlen"
            mask = None
        elif cu_seqlens is not None and fa3_attn:
            attn_impl = "fa3_varlen"
            mask = None
        elif cu_seqlens is not None and HAS_FLASH_ATTN:
            attn_impl = "fa2_varlen"
            mask = None
        else:
            mask = (
                mask
                if mask is not None
                else create_causal_mask(seqlen, attn_impl, self.sliding_window)
            )

        if unlearn_ctx is None:
            h = super().forward(h, tok_idx=tok_idx, mask=mask, attn_impl=attn_impl,
                               cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
        else:
            rmu = unlearn_ctx.get("rmu")
            capture = tuple(sorted(set((lens or {}).get("layers", ())) | set((rmu or {}).get("layers", ())))) or None
            out = super().forward(h, tok_idx=tok_idx, mask=mask, attn_impl=attn_impl, cu_seqlens=cu_seqlens,
                                  max_seqlen=max_seqlen, route_mask=route_mask, capture_layers=capture)
            h, captured = out if capture is not None else (out, None)
            if target is None or not fused_ce or self.weight_tying:
                raise ValueError("unlearn_ctx needs a target, fused_ce and an untied output head")
            return self._unlearn_head(h, captured, target, loss_rows, route_mask, lens, rmu)

        if target is not None and fused_ce and not self.weight_tying:
            return self.output(self.norm(h), target, loss_rows=loss_rows)
        if loss_rows is not None:
            raise ValueError("loss_rows needs fused_ce and an untied output head")
        logits = self.output(self.norm(h))
        if target is not None:
            return cross_entropy(logits, target)
        else:
            return logits

    def _rmu_dir(self, layer: int, dim: int, device) -> torch.Tensor:
        """Fixed random unit direction per layer (same seed on every rank) for the RMU loss."""
        cache = self.__dict__.setdefault("_rmu_dirs", {})
        if layer not in cache:
            g = torch.Generator().manual_seed(1000 + layer)
            u = torch.randn(dim, generator=g)
            cache[layer] = (u / u.norm()).to(device)
        return cache[layer]

    @torch._dynamo.disable
    def _unlearn_head(self, h, captured, target, loss_rows, route_mask, lens, rmu=None):
        """Final norm + fused LM head / loss for TrainArgs.unlearn (eager: the logit-lens rows vary in number).

        Gradient routing: routed rows use a detached final-norm weight and don't update the head. Logit-lens hinge
        (lens = {idx, layers, tau (per layer), weight, scale}): the residual stream after each lens layer at the
        positions idx goes through the final norm and the same head call as extra rows with the hinge form, so the
        FSDP-wrapped head runs once; the loss stays normalized by the number of real targets."""
        D = h.shape[-1]
        x = (self.norm(h) if route_mask is None else routed_norm(self.norm, h, route_mask)).reshape(-1, D)
        t = target.reshape(-1)
        n_main = t.numel()
        wmask = None if route_mask is None else ~route_mask.reshape(-1)
        rows = loss_rows
        if lens is not None and lens["idx"].numel() > 0:
            assert rows is not None and route_mask is None, "the logit-lens hinge needs loss_rows and no routing"
            idx, n = lens["idx"], lens["idx"].numel()
            xs, ts, ws, taus, forms = [x], [t], [rows[0]], [rows[1]], [rows[2]]
            for l, tau in zip(lens["layers"], lens["tau"]):
                xs.append(self.norm(captured[l].reshape(-1, D)[idx]))
                ts.append(t[idx])
                ws.append(torch.full((n,), lens["weight"] * lens["scale"], dtype=rows[0].dtype, device=t.device))
                taus.append(torch.full((n,), tau, dtype=rows[1].dtype, device=t.device))
                forms.append(torch.ones(n, dtype=rows[2].dtype, device=t.device))  # hinge
            x, t = torch.cat(xs), torch.cat(ts)
            rows = (torch.cat(ws), torch.cat(taus), torch.cat(forms))
        loss = self.output(x, t, loss_rows=rows, wgrad_row_mask=wmask, n_norm=n_main)
        if rmu is not None and rmu["idx"].numel() > 0:
            # RMU (UnlearnClassArgs.rmu_layers): pull the tagged tokens' residual stream toward coef x (mean residual
            # norm of the micro-batch) x a fixed random unit direction; relative squared error per token.
            extra = torch.zeros((), device=h.device, dtype=torch.float32)
            for l in rmu["layers"]:
                hl = captured[l].reshape(-1, D)
                tgt = rmu["coef"] * hl.detach().float().norm(dim=-1).mean() * self._rmu_dir(l, D, hl.device)
                extra = extra + ((hl[rmu["idx"]].float() - tgt) ** 2).sum(-1).sum() / tgt.pow(2).sum()
            loss = loss + rmu["weight"] * extra / n_main
        return loss

    def reset_parameters(self, init_std=None):
        # Either use fixed base std or sqrt model dim
        super().reset_parameters()
        init_std = init_std or (self.dim ** (-0.5))
        self.norm.reset_parameters()
        nn.init.trunc_normal_(
            self.tok_embeddings.weight,
            mean=0.0,
            std=init_std,
            a=-3 * init_std,
            b=3 * init_std,
        )
        if not self.weight_tying:
            nn.init.trunc_normal_(
                self.output.weight,
                mean=0.0,
                std=init_std,
                a=-3 * init_std,
                b=3 * init_std,
            )


# Optional policy for activation checkpointing. With None, we stick to the default (defined distributed.py: default_no_recompute_ops)
def get_no_recompute_ops():
    return None


# Optional and only used for fully shard options (fsdp) is choose. Highly recommanded for large models
def _drop_legacy_tied_output_weight(module, state_dict, prefix, *args):
    state_dict.pop(prefix + "output.weight", None)


def build_fsdp_grouping_plan(model_args: LMTransformerArgs):
    group_plan: Tuple[int, bool] = []

    # Grouping and output seperately
    group_plan.append(("tok_embeddings", False))

    # Grouping by layers
    for i in range(model_args.n_layers):
        group_plan.append((f"layers.{i}", False))

    # Keep the gathered head until backward instead of all-gathering it again (memory is plentiful at these sizes).
    group_plan.append(("output", False))

    return group_plan


# Optional and only used for model/tensor parallelism when tp_size > 1
def tp_parallelize(model, tp_mesh, model_args: LMTransformerArgs, distributed_args):
    assert model_args.dim % distributed_args.tp_size == 0
    assert model_args.vocab_size % distributed_args.tp_size == 0
    assert model_args.n_heads % distributed_args.tp_size == 0
    assert (model_args.n_kv_heads or 0) % distributed_args.tp_size == 0
    assert model_args.n_heads % (model_args.n_kv_heads or 1) == 0

    # Embedding layer tp
    main_plan = {}
    main_plan["tok_embeddings"] = ColwiseParallel(
        input_layouts=Replicate(), output_layouts=Shard(1)
    )
    main_plan["norm"] = SequenceParallel()
    main_plan["output"] = ColwiseParallel(
        input_layouts=Shard(1), output_layouts=Replicate()
    )

    parallelize_module(
        model,
        tp_mesh,
        main_plan,
    )

    # Attention layers tp
    for layer in model.layers:
        layer_plan = {}

        layer_plan["attention"] = PrepareModuleInput(
            input_layouts=(Shard(1), None),
            desired_input_layouts=(Replicate(), None),
        )
        layer_plan["attention_norm"] = SequenceParallel()
        layer_plan["attention.wq"] = ColwiseParallel()
        layer_plan["attention.wk"] = ColwiseParallel()
        layer_plan["attention.wv"] = ColwiseParallel()
        layer_plan["attention.wo"] = RowwiseParallel(output_layouts=Shard(1))

        # Feedforward layers tp
        layer_plan["feed_forward"] = PrepareModuleInput(
            input_layouts=(Shard(1),),
            desired_input_layouts=(Replicate(),),
        )
        layer_plan["ffn_norm"] = SequenceParallel()
        layer_plan["feed_forward.w1"] = ColwiseParallel()
        layer_plan["feed_forward.w3"] = ColwiseParallel()
        layer_plan["feed_forward.w2"] = RowwiseParallel(output_layouts=Shard(1))

        parallelize_module(
            layer,
            tp_mesh,
            layer_plan,
        )

        # Adjusting the number of heads and kv heads according to the tp size
        attn_layer = layer.attention
        attn_layer.n_heads = attn_layer.n_heads // distributed_args.tp_size
        attn_layer.n_kv_heads = attn_layer.n_kv_heads // distributed_args.tp_size
