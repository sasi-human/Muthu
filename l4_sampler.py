from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class StructuredConceptField(nn.Module):
    """
    Time-conditioned gated residual vector field over concept embeddings.
    """

    def __init__(self, dim: int = 1024, hidden_dim: int = 1024) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim + 1, hidden_dim)
        self.block1 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Linear(hidden_dim, dim)

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            t = t.unsqueeze(-1)
        if t.shape[0] == 1 and z.shape[0] > 1:
            t = t.expand(z.shape[0], -1)
        h = self.in_proj(torch.cat([z, t.to(dtype=z.dtype, device=z.device)], dim=-1))
        h = h + self.gate(h) * self.block1(h)
        return self.out_proj(h)


class FewStepStudentSampler(nn.Module):
    """
    Distilled few-step sampler over unit-norm concept vectors.
    """

    def __init__(self, dim: int = 1024, hidden_dim: int = 1024, num_steps: int = 1) -> None:
        super().__init__()
        self.num_steps = max(1, min(2, int(num_steps)))
        self.field = StructuredConceptField(dim=dim, hidden_dim=hidden_dim)
        self.step_scale = nn.Parameter(torch.full((self.num_steps,), 1.0 / float(self.num_steps)))

    def forward(self, z: torch.Tensor, normalize_output: bool = True) -> torch.Tensor:
        cur = F.normalize(z, dim=-1, eps=1e-8)
        dt = 1.0 / float(self.num_steps)

        for step_idx in range(self.num_steps):
            t_mid = torch.full(
                (cur.shape[0], 1),
                fill_value=(step_idx + 0.5) * dt,
                device=cur.device,
                dtype=cur.dtype,
            )
            v = self.field(cur, t_mid)
            scale = torch.clamp(self.step_scale[step_idx], min=0.0, max=2.0)
            cur = cur + scale * v
            if normalize_output:
                cur = F.normalize(cur, dim=-1, eps=1e-8)

        return cur


class MuthuFastConceptSampler:
    """
    Runtime wrapper for loading and running a distilled L4 student sampler
    inside Muthu without Lightning or training dependencies.
    """

    def __init__(
        self,
        ckpt_path: str,
        device: str | torch.device = "cpu",
    ) -> None:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Distilled sampler checkpoint not found: {ckpt_path}")

        self.device = torch.device(device)
        payload: dict[str, Any] = torch.load(ckpt_path, map_location="cpu", weights_only=True)

        self.dim = int(payload["dim"])
        self.hidden_dim = int(payload["hidden_dim"])
        self.steps = int(payload["steps"])
        self.teacher_steps = int(payload.get("teacher_steps", 5))
        self.benchmark = payload.get("benchmark", {})

        self.model = FewStepStudentSampler(
            dim=self.dim,
            hidden_dim=self.hidden_dim,
            num_steps=self.steps,
        )
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def step(self, z: torch.Tensor, normalize_output: bool = True) -> torch.Tensor:
        z_in = z.to(device=self.device, dtype=torch.float32)
        squeeze_1d = z_in.ndim == 1
        if squeeze_1d:
            z_in = z_in.unsqueeze(0)
        out = self.model(z_in, normalize_output=normalize_output)
        return out.squeeze(0) if squeeze_1d else out

    @torch.no_grad()
    def __call__(self, z: torch.Tensor, normalize_output: bool = True) -> torch.Tensor:
        return self.step(z, normalize_output=normalize_output)
