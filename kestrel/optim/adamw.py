import math

import torch


class AdamW(torch.optim.Optimizer):
    """AdamW с декаплированным weight decay. Аргументы и значения по умолчанию как у torch.optim.AdamW.

    `__init__` готов: он проверяет аргументы и складывает lr, betas, eps, weight_decay в `defaults`
    (у каждой param group они свои). Вам нужно написать `step`.

    Состояние на параметр создаётся лениво при первом шаге: 'step', 'exp_avg', 'exp_avg_sq'.
    Контракт: совпадает с torch.optim.AdamW(foreach=False) с точностью до 1e-6 (fp32).

    Формулы и порядок действий: TECH_REPORT.md, раздел 4.1; приложение A.4.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        if lr < 0.0:
            raise ValueError(f"Некорректный lr: {lr}")
        if eps < 0.0:
            raise ValueError(f"Некорректный eps: {eps}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Некорректные betas: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Некорректный weight_decay: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Один шаг оптимизации. closure -- функция, заново считающая loss и градиенты (необязательна);
        если она передана, шаг возвращает её значение, иначе None.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("AdamW не поддерживает разреженные градиенты")

                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)

                state["step"] += 1
                step = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                param.mul_(1.0 - lr * weight_decay)
                exp_avg.lerp_(grad, 1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                step_size = lr / (1.0 - beta1 ** step)
                denom = exp_avg_sq.sqrt().div_(math.sqrt(1.0 - beta2 ** step)).add_(eps)
                param.addcdiv_(exp_avg, denom, value=-step_size)

        return loss
