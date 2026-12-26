import torch
from torch import nn

from kestrel.model.expert import SwiGLUExpert


def route(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Выбор top-k экспертов для каждого токена.

    logits: [N, E] -- логиты роутера. Возвращает (weights [N, k], indices [N, k]); weights[n, j]
    -- вес эксперта indices[n, j], веса токена в сумме дают 1. Формулы: TECH_REPORT.md, раздел 2.4;
    приложение A.3.
    """
    selected_logits, indices = logits.topk(top_k, dim=-1)
    return selected_logits.softmax(dim=-1), indices


def switch_aux_loss(logits: torch.Tensor, indices: torch.Tensor, alpha: float) -> torch.Tensor:
    """Балансировочный лосс Switch Transformer -- скаляр.

    logits: [N, E] -- логиты роутера; indices: [N, k] -- выбранные эксперты (из route).
    Формулы: TECH_REPORT.md, раздел 2.4; приложение A.3.
    """
    loss, _ = _switch_aux_and_load(logits, indices, alpha)
    return loss


def _switch_aux_and_load(
    logits: torch.Tensor, indices: torch.Tensor, alpha: float
) -> tuple[torch.Tensor, torch.Tensor]:
    n_experts = logits.shape[-1]
    mean_probs = logits.softmax(dim=-1).mean(dim=0)
    counts = torch.bincount(indices.flatten(), minlength=n_experts)
    load = counts.to(mean_probs.dtype) / indices.numel()
    return alpha * n_experts * (load * mean_probs).sum(), load


class MoE(nn.Module):
    """Смесь из E SwiGLU-экспертов с top-k роутингом (без capacity, токены не выбрасываются).

    Готовые атрибуты (имена не менять): router (Linear(D, E) без bias), experts (ModuleList из
    SwiGLUExpert), last_load (None до первого forward). Описание: TECH_REPORT.md, раздел 2.4;
    приложение A.3.
    """

    def __init__(self, d_model: int, d_ff: int, n_experts: int, top_k: int, aux_alpha: float):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.aux_alpha = aux_alpha
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLUExpert(d_model, d_ff) for _ in range(n_experts)])
        self.last_load = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [B, T, D] -> (y [B, T, D], aux_loss -- скаляр).

        Побочный эффект: self.last_load = [E] -- доля токен-слотов у каждого эксперта на этом
        forward (detached, сумма равна 1). Логиты роутера считаются минимум в fp32. Алгоритм:
        TECH_REPORT.md, раздел 2.4 и приложение A.3.
        """
        tokens = x.reshape(-1, x.shape[-1])
        logits = self.router(tokens)
        logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
        weights, indices = route(logits, self.top_k)

        output = torch.zeros_like(tokens)
        for expert_idx, expert in enumerate(self.experts):
            token_idx, slot_idx = (indices == expert_idx).nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue
            expert_output = expert(tokens[token_idx])
            expert_weight = weights[token_idx, slot_idx, None].to(expert_output.dtype)
            weighted_output = (expert_weight * expert_output).to(output.dtype)
            output.index_add_(0, token_idx, weighted_output)

        aux_loss, load = _switch_aux_and_load(logits, indices, self.aux_alpha)
        self.last_load = load.detach()
        return output.reshape_as(x), aux_loss
