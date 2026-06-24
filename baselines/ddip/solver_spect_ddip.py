import math
from typing import Optional

import torch

from baselines.ddip.lora.lora import adapt_model


def compute_alpha(beta: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    beta = torch.cat([torch.zeros(1, device=beta.device), beta], dim=0)
    return (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)


class SpectDDIPSolver:
    """Minimal conditional DDIP solver for slice-triplet SPECT reconstruction."""

    def __init__(
        self,
        model,
        diffusion,
        device: str,
        t_sampling: int = 100,
        start_t: int = 200,
        end_t: int = 0,
        eta: float = 0.85,
        lr: float = 5e-5,
        num_steps: int = 1,
        lora_rank: int = 4,
        adaptation: bool = False,
        adapt_target_weight: float = 1.0,
    ) -> None:
        self.model = model
        self.diffusion = diffusion
        self.device = device
        self.t_sampling = t_sampling
        self.start_t = start_t
        self.end_t = end_t
        self.eta = eta
        self.lr = lr
        self.num_steps = num_steps
        self.lora_rank = lora_rank
        self.adaptation = adaptation
        self.adapt_target_weight = adapt_target_weight
        self.betas = torch.from_numpy(diffusion.betas).float().to(device)

        if adaptation and int(lora_rank) > 0:
            adapt_model(self.model, adapt_kwargs={"r": int(lora_rank)})

    def _model_eps(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        et = self.model(x, t, low_res=cond)
        if et.shape[1] == x.shape[1] * 2:
            et = et[:, : x.shape[1]]
        return et

    def _schedule(self):
        skip = max(1, (self.start_t - self.end_t) // self.t_sampling)
        times = list(range(self.end_t, self.start_t, skip))
        times_next = [-1] + times[:-1]
        return list(zip(reversed(times), reversed(times_next)))

    def reconstruct(
        self,
        cond_triplets: torch.Tensor,
        teacher_triplets: Optional[torch.Tensor] = None,
        batch_size: int = 4,
    ) -> torch.Tensor:
        cond_triplets = cond_triplets.to(self.device).float()
        teacher_triplets = None if teacher_triplets is None else teacher_triplets.to(self.device).float()
        n = cond_triplets.shape[0]

        schedule = self._schedule()
        init_i, init_j = schedule[0]
        next_t = torch.full((n,), init_j, device=self.device, dtype=torch.long)
        at_next = compute_alpha(self.betas, next_t)
        x = at_next.sqrt() * cond_triplets + (1 - at_next).sqrt() * torch.randn_like(cond_triplets)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr) if self.adaptation else None
        xs = [x.detach().cpu()]

        for i, j in schedule:
            t = torch.full((n,), i, device=self.device, dtype=torch.long)
            next_t = torch.full((n,), j, device=self.device, dtype=torch.long)
            at = compute_alpha(self.betas, t)
            at_next = compute_alpha(self.betas, next_t)

            if self.adaptation and teacher_triplets is not None and optimizer is not None:
                sample_count = min(batch_size, n)
                sample_idx = torch.randperm(n, device=self.device)[:sample_count]
                xt = xs[-1][sample_idx.detach().cpu()].to(self.device)
                cond_batch = cond_triplets[sample_idx]
                teacher_batch = teacher_triplets[sample_idx]
                t_batch = torch.full((sample_count,), i, device=self.device, dtype=torch.long)
                at_batch = compute_alpha(self.betas, t_batch)
                for _ in range(self.num_steps):
                    optimizer.zero_grad(set_to_none=True)
                    et = self._model_eps(xt, t_batch, cond_batch)
                    x0_t = (xt - et * (1 - at_batch).sqrt()) / at_batch.sqrt()
                    loss = torch.mean((x0_t - teacher_batch) ** 2) * self.adapt_target_weight
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()

            x_curr = xs[-1].to(self.device)
            x_next_batches = []
            with torch.no_grad():
                for batch_start in range(0, n, batch_size):
                    batch_end = min(batch_start + batch_size, n)
                    xt = x_curr[batch_start:batch_end]
                    cond_batch = cond_triplets[batch_start:batch_end]
                    t_batch = torch.full((xt.shape[0],), i, device=self.device, dtype=torch.long)
                    next_t_batch = torch.full((xt.shape[0],), j, device=self.device, dtype=torch.long)
                    at_batch = compute_alpha(self.betas, t_batch)
                    at_next_batch = compute_alpha(self.betas, next_t_batch)
                    et = self._model_eps(xt, t_batch, cond_batch)
                    x0_t = (xt - et * (1 - at_batch).sqrt()) / at_batch.sqrt()
                    x0_t = torch.clamp(x0_t, 0.0, 1.0)
                    c1 = (1 - at_next_batch).sqrt() * self.eta
                    c2 = (1 - at_next_batch).sqrt() * math.sqrt(max(1e-8, 1 - self.eta ** 2))
                    if j != 0:
                        xt_next = at_next_batch.sqrt() * x0_t + c1 * torch.randn_like(x0_t) + c2 * et
                    else:
                        xt_next = x0_t
                    x_next_batches.append(xt_next.detach().cpu())
            xs.append(torch.cat(x_next_batches, dim=0))

        return xs[-1]
