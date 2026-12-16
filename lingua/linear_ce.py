"""Linear (LM head) + cross-entropy with the softmax gradient computed in the forward pass.

    loss = mean_{i: target_i != ignore_index} [ logsumexp(x_i W^T) - (x_i W^T)[target_i] ]

The bf16 logits x W^T are materialized as usual, then one Triton kernel per row computes the loss (fp32 math) and
overwrites the logits with d loss / d logits = (softmax - onehot) / n_valid in bf16, so the backward is just the two
GEMMs. Same precision as `cross_entropy(F.linear(x, W), target)` (bf16 logits, fp32 log-softmax, bf16 logit
gradients) but one read + one write of the logits instead of the several passes the unfused version makes.

Optional per-row loss reshaping (specs/unlearn): with row_weight / row_tau / row_form, the gradient of row i is
multiplied by
    form 0 ("ce"):           w_i                                  (1 = plain, 0 = no gradient, -1 = gradient ascent)
    form 1 ("hinge"):        w_i while NLL_i < tau_i, else 0      (e.g. ascent that stops once a token is unlikely)
    form 2 ("unlikelihood"): w_i * min(p_i / (1 - p_i), tau_i)    (p_i = exp(-NLL_i); w = -1 gives the gradient of
                                                                   -log(1 - p_i), unlikelihood training, odds capped)
and the returned loss is mean_i [multiplier_i * NLL_i] (for form 2 a surrogate with the right gradient). The
per-row NLLs and multipliers of the last call are left in LAST_ROWS for logging.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _ce_fwd_bwd_kernel(logits_ptr, stride_row, target_ptr, loss_ptr, inv_n_ptr, n_cols, ignore_index,
                       w_ptr, tau_ptr, form_ptr, mult_ptr, HAS_W: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    ptr = logits_ptr + row * stride_row
    tgt = tl.load(target_ptr + row)
    valid = tgt != ignore_index
    # pass 1: online max / sum of exponentials (one exp per element)
    m = float("-inf")
    s = 0.0
    for off in range(0, n_cols, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        z = tl.load(ptr + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(z, 0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(z - m_new), 0)
        m = m_new
    lse = m + tl.log(s)
    z_t = tl.load(ptr + tl.where(valid, tgt, 0)).to(tl.float32)
    loss = tl.where(valid, lse - z_t, 0.0)
    tl.store(loss_ptr + row, loss)
    # pass 2: gradient, in place
    scale = tl.where(valid, tl.load(inv_n_ptr), 0.0)
    if HAS_W:
        w = tl.load(w_ptr + row)
        tau = tl.load(tau_ptr + row)
        form = tl.load(form_ptr + row)
        p_t = tl.exp(-loss)
        odds = p_t / tl.maximum(1.0 - p_t, 1e-6)
        mult = tl.where(form == 1, tl.where(loss < tau, w, 0.0), tl.where(form == 2, w * tl.minimum(odds, tau), w))
        mult = tl.where(valid, mult, 0.0)
        tl.store(mult_ptr + row, mult)
        scale = scale * mult
    for off in range(0, n_cols, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        z = tl.load(ptr + cols, mask=cols < n_cols, other=0.0).to(tl.float32)
        p = tl.exp(z - lse)
        g = tl.where(cols == tgt, p - 1.0, p) * scale
        tl.store(ptr + cols, g.to(logits_ptr.dtype.element_ty), mask=cols < n_cols)


class _LinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, target, ignore_index, row_weight=None, row_tau=None, row_form=None,
                wgrad_row_mask=None, n_norm=None):
        global LAST_ROWS
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        t = target.reshape(-1)
        logits = torch.mm(x2, weight.t())
        n_valid = (t != ignore_index).sum().float() if n_norm is None else torch.tensor(float(n_norm), device=x.device)
        inv_n = 1.0 / n_valid
        losses = torch.empty(t.numel(), device=x.device, dtype=torch.float32)
        has_w = row_weight is not None
        if has_w:
            assert row_tau is not None and row_form is not None
            row_weight, row_tau = row_weight.reshape(-1).float().contiguous(), row_tau.reshape(-1).float().contiguous()
            row_form = row_form.reshape(-1).to(torch.int32).contiguous()
            assert row_weight.numel() == row_tau.numel() == row_form.numel() == t.numel()
            mult = torch.empty_like(losses)
        else:
            row_weight = row_tau = mult = losses  # unused (HAS_W=False)
            row_form = t
        _ce_fwd_bwd_kernel[(t.numel(),)](logits, logits.stride(0), t, losses, inv_n, logits.shape[1], ignore_index,
                                         row_weight, row_tau, row_form, mult, HAS_W=has_w, BLOCK=4096, num_warps=4)
        ctx.save_for_backward(x2, weight, logits)  # logits now hold d loss / d logits
        ctx.x_shape = shape
        ctx.wgrad_row_mask = wgrad_row_mask  # rows (bool) that contribute to d loss / d weight; None = all
        LAST_ROWS = (losses, mult if has_w else None)
        if has_w:
            return (losses * mult).sum() / n_valid
        return losses.sum() / n_valid

    @staticmethod
    def backward(ctx, grad_out):
        x2, weight, grad_logits = ctx.saved_tensors
        grad_x = grad_w = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.mm(grad_logits, weight)
            grad_x = (grad_x * grad_out.to(grad_x.dtype)).reshape(ctx.x_shape)
        if ctx.needs_input_grad[1]:
            if ctx.wgrad_row_mask is not None:  # gradient routing: some rows must not update the head
                x2 = x2 * ctx.wgrad_row_mask.reshape(-1, 1).to(x2.dtype)
            grad_w = torch.mm(grad_logits.t(), x2)
            grad_w = grad_w * grad_out.to(grad_w.dtype)
        return grad_x, grad_w, None, None, None, None, None, None, None


LAST_ROWS = None  # (per-row NLL [N] fp32, per-row gradient multiplier [N] fp32 or None) of the last forward


@torch._dynamo.disable
def linear_cross_entropy(x: torch.Tensor, weight: torch.Tensor, target: torch.Tensor,
                         ignore_index: int = -100, row_weight: torch.Tensor = None, row_tau: torch.Tensor = None,
                         row_form: torch.Tensor = None, wgrad_row_mask: torch.Tensor = None,
                         n_norm: int = None) -> torch.Tensor:
    """Mean cross-entropy of the logits x @ weight.T against target (tokens equal to ignore_index excluded),
    optionally reshaped per row (row_weight, row_tau: float, row_form: int 0/1/2; see the module docstring).
    wgrad_row_mask (bool per row): only these rows contribute to the gradient of `weight` (gradient routing).
    n_norm: divide by this instead of the number of valid targets (extra rows that shouldn't count)."""
    return _LinearCrossEntropy.apply(x, weight, target, ignore_index, row_weight, row_tau, row_form, wgrad_row_mask,
                                     n_norm)
