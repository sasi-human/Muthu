from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from typing import Any

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split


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


class TeacherODESampler(nn.Module):
    """
    4-6 step Heun (2nd-order predictor-corrector) ODE teacher over unit-norm
    concept vectors.
    """

    def __init__(self, dim: int = 1024, hidden_dim: int = 1024, num_steps: int = 5) -> None:
        super().__init__()
        self.num_steps = max(4, min(6, int(num_steps)))
        self.field = StructuredConceptField(dim=dim, hidden_dim=hidden_dim)

    @torch.no_grad()
    def forward(self, z_start: torch.Tensor, num_steps: int | None = None) -> torch.Tensor:
        steps = self.num_steps if num_steps is None else int(num_steps)
        z = F.normalize(z_start, dim=-1, eps=1e-8)
        dt = 1.0 / float(steps)

        for i in range(steps):
            t0 = torch.full((z.shape[0], 1), i * dt, device=z.device, dtype=z.dtype)
            t1 = torch.full((z.shape[0], 1), (i + 1) * dt, device=z.device, dtype=z.dtype)

            k1 = self.field(z, t0)
            z_euler = F.normalize(z + dt * k1, dim=-1, eps=1e-8)
            k2 = self.field(z_euler, t1)

            z = F.normalize(z + 0.5 * dt * (k1 + k2), dim=-1, eps=1e-8)

        return z


class FewStepStudentSampler(nn.Module):
    """
    1-step or 2-step student sampler distilled from TeacherODESampler.
    """

    def __init__(self, dim: int = 1024, hidden_dim: int = 1024, num_steps: int = 2) -> None:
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


class L4DistillLightningModule(L.LightningModule):
    def __init__(
        self,
        dim: int = 1024,
        hidden_dim: int = 1024,
        num_steps: int = 2,
        lr: float = 1e-3,
        max_epochs: int = 25,
        cosine_weight: float = 4.0,
        mse_weight: float = 20.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.student = FewStepStudentSampler(
            dim=dim,
            hidden_dim=hidden_dim,
            num_steps=num_steps,
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.student(z, normalize_output=True)

    def _compute_metrics(
        self, z_in: torch.Tensor, z_teacher: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_student = self(z_in)
        cos_sim = F.cosine_similarity(z_student, z_teacher, dim=-1).mean()
        cos_loss = 1.0 - cos_sim
        mse_loss = F.mse_loss(z_student, z_teacher)
        loss = self.hparams.cosine_weight * cos_loss + self.hparams.mse_weight * mse_loss
        return loss, cos_sim, mse_loss

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        z_in, z_teacher = batch
        loss, cos_sim, mse_loss = self._compute_metrics(z_in, z_teacher)
        self.log("train/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("train/cos_sim", cos_sim, prog_bar=True, on_step=False, on_epoch=True)
        self.log("train/mse", mse_loss, prog_bar=False, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        z_in, z_teacher = batch
        loss, cos_sim, mse_loss = self._compute_metrics(z_in, z_teacher)
        self.log("val/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val/cos_sim", cos_sim, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val/mse", mse_loss, prog_bar=False, on_step=False, on_epoch=True)

    def configure_optimizers(self) -> Any:
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, int(self.hparams.max_epochs)), eta_min=1e-6
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


@torch.no_grad()
def build_teacher_rollout_dataset(
    teacher: TeacherODESampler,
    num_samples: int,
    dim: int,
    seed: int,
    batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
) -> TensorDataset:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z_start_all = F.normalize(torch.randn((num_samples, dim), generator=gen), dim=-1, eps=1e-8)
    z_target_chunks: list[torch.Tensor] = []

    teacher = teacher.to(device).eval()
    for start in range(0, num_samples, batch_size):
        chunk = z_start_all[start : start + batch_size].to(device)
        out = teacher(chunk).cpu()
        z_target_chunks.append(out)

    z_target_all = torch.cat(z_target_chunks, dim=0)
    return TensorDataset(z_start_all, z_target_all)


@torch.no_grad()
def benchmark_teacher_vs_student(
    teacher: TeacherODESampler,
    model: L4DistillLightningModule,
    dataset: Dataset,
    batch_size: int = 64,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    teacher = teacher.to(device).eval()
    student_model = model.to(device).eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    cos_scores: list[torch.Tensor] = []
    mse_scores: list[torch.Tensor] = []
    cos_err_scores: list[torch.Tensor] = []
    brier_scores: list[torch.Tensor] = []

    teacher_time_s = 0.0
    student_time_s = 0.0
    num_batches = 0

    for z_in, z_target in loader:
        z_in = z_in.to(device)
        z_target = z_target.to(device)

        t0 = time.perf_counter()
        _ = teacher(z_in)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        teacher_time_s += time.perf_counter() - t0

        t1 = time.perf_counter()
        z_stud = student_model(z_in)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        student_time_s += time.perf_counter() - t1

        per_cos = F.cosine_similarity(z_stud, z_target, dim=-1)
        per_mse = ((z_stud - z_target) ** 2).mean(dim=-1)
        per_cos_err = torch.clamp(1.0 - per_cos, 0.0, 2.0)

        prob_pass = torch.clamp((per_cos - 0.90) / 0.10, 0.0, 1.0)
        actual_pass = (per_cos >= 0.99).float()
        per_brier = (prob_pass - actual_pass) ** 2

        cos_scores.append(per_cos.cpu())
        mse_scores.append(per_mse.cpu())
        cos_err_scores.append(per_cos_err.cpu())
        brier_scores.append(per_brier.cpu())
        num_batches += 1

    all_cos = torch.cat(cos_scores, dim=0)
    all_mse = torch.cat(mse_scores, dim=0)
    all_cos_err = torch.cat(cos_err_scores, dim=0)
    all_brier = torch.cat(brier_scores, dim=0)

    mean_cos = float(all_cos.mean().item())
    min_cos = float(all_cos.min().item())
    mean_mse = float(all_mse.mean().item())
    mean_cos_err = float(all_cos_err.mean().item())
    mean_brier = float(all_brier.mean().item())
    pass_rate_099 = float((all_cos >= 0.99).float().mean().item())

    teacher_ms_per_batch = (teacher_time_s / max(1, num_batches)) * 1000.0
    student_ms_per_batch = (student_time_s / max(1, num_batches)) * 1000.0
    speedup = teacher_ms_per_batch / max(1e-6, student_ms_per_batch)

    return {
        "mean_cosine": mean_cos,
        "min_cosine": min_cos,
        "pass_rate_0.99": pass_rate_099,
        "mean_cos_err": mean_cos_err,
        "mean_mse": mean_mse,
        "brier_pass099": mean_brier,
        "teacher_ms_per_batch": teacher_ms_per_batch,
        "student_ms_per_batch": student_ms_per_batch,
        "speedup_x": speedup,
        "gate_1pct_cos_pass": mean_cos >= 0.99,
    }


def verify_exported_checkpoint(path: str, dim: int, hidden_dim: int, steps: int) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    probe = FewStepStudentSampler(dim=dim, hidden_dim=hidden_dim, num_steps=steps)
    probe.load_state_dict(payload["state_dict"], strict=True)
    probe.eval()
    with torch.no_grad():
        dummy = F.normalize(torch.randn((2, dim)), dim=-1, eps=1e-8)
        out = probe(dummy)
    assert out.shape == (2, dim), f"Unexpected output shape: {out.shape}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="L4 Few-Step Sampler Distillation vs Multi-Step ODE Teacher")
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=1, choices=[1, 2])
    parser.add_argument("--teacher-steps", type=int, default=5)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--teacher-ckpt", type=str, default="checkpoints/l4/teacher_ode_5step.pt")
    parser.add_argument("--ckpt-dir", type=str, default=os.environ.get("MUTHU_CKPT_DIR", "checkpoints/l4"))
    parser.add_argument("--ckpt-path", type=str, default=None)
    parser.add_argument("--log-file", type=str, default="checkpoints/l4/benchmarks.jsonl")
    parser.add_argument("--accelerator", type=str, default="auto")
    parser.add_argument("--devices", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    L.seed_everything(args.seed, workers=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.teacher_ckpt)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.log_file)), exist_ok=True)

    runtime_device = torch.device("cuda" if torch.cuda.is_available() and args.accelerator != "cpu" else "cpu")

    teacher = TeacherODESampler(
        dim=args.dim,
        hidden_dim=args.hidden_dim,
        num_steps=args.teacher_steps,
    )
    if os.path.exists(args.teacher_ckpt):
        t_payload = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=True)
        teacher.load_state_dict(t_payload["state_dict"], strict=True)
        print(f"Loaded fixed teacher from {args.teacher_ckpt}")
    else:
        torch.save(
            {
                "dim": args.dim,
                "hidden_dim": args.hidden_dim,
                "teacher_steps": args.teacher_steps,
                "seed": args.seed,
                "state_dict": teacher.state_dict(),
            },
            args.teacher_ckpt,
        )
        print(f"Created & saved fixed {args.teacher_steps}-step teacher to {args.teacher_ckpt}")

    if args.data_path and os.path.exists(args.data_path):
        payload = torch.load(args.data_path, map_location="cpu", weights_only=True)
        z_start_all = F.normalize(payload["z_start"].float(), dim=-1, eps=1e-8)
        z_target_all = F.normalize(payload["z_teacher_target"].float(), dim=-1, eps=1e-8)
        full_dataset = TensorDataset(z_start_all, z_target_all)
        print(f"Loaded rollout dataset from {args.data_path} ({len(full_dataset)} samples)")
    else:
        full_dataset = build_teacher_rollout_dataset(
            teacher=teacher,
            num_samples=args.samples,
            dim=args.dim,
            seed=args.seed,
            batch_size=max(64, args.batch_size),
            device=runtime_device,
        )

    val_len = max(1, int(len(full_dataset) * args.val_split)) if len(full_dataset) > 1 else 0
    train_len = len(full_dataset) - val_len
    if val_len > 0 and train_len > 0:
        train_ds, val_ds = random_split(
            full_dataset,
            [train_len, val_len],
            generator=torch.Generator().manual_seed(args.seed),
        )
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    else:
        train_ds = full_dataset
        val_loader = None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = L4DistillLightningModule(
        dim=args.dim,
        hidden_dim=args.hidden_dim,
        num_steps=args.steps,
        lr=args.lr,
        max_epochs=args.max_epochs,
    )
    model.student.field.load_state_dict(teacher.field.state_dict(), strict=True)
    devices: int | str = "auto" if args.devices == "auto" else int(args.devices)
    trainer = L.Trainer(
        default_root_dir=args.ckpt_dir,
        accelerator=args.accelerator,
        devices=devices,
        max_epochs=args.max_epochs,
        enable_checkpointing=True,
        logger=False,
    )

    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=args.ckpt_path)

    eval_device = next(model.parameters()).device
    bench = benchmark_teacher_vs_student(
        teacher=teacher,
        model=model,
        dataset=val_ds if val_len > 0 else full_dataset,
        batch_size=args.batch_size,
        device=eval_device,
    )
    print(
        "Bench summary | "
        f"steps={args.steps} vs teacher={args.teacher_steps} | "
        f"cos={bench['mean_cosine']:.4f} (min={bench['min_cosine']:.4f}, pass@0.99={bench['pass_rate_0.99']*100:.1f}%) | "
        f"cos_err={bench['mean_cos_err']:.6f} | "
        f"mse={bench['mean_mse']:.6f} | "
        f"brier={bench['brier_pass099']:.4f} | "
        f"teacher={bench['teacher_ms_per_batch']:.2f}ms | "
        f"student={bench['student_ms_per_batch']:.2f}ms ({bench['speedup_x']:.2f}x) | "
        f"gate_cos>=0.99={bench['gate_1pct_cos_pass']}"
    )

    out_pt = os.path.join(args.ckpt_dir, f"l4_student_{args.steps}step_from_{args.teacher_steps}step.pt")
    torch.save(
        {
            "steps": args.steps,
            "teacher_steps": args.teacher_steps,
            "dim": args.dim,
            "hidden_dim": args.hidden_dim,
            "state_dict": model.student.state_dict(),
            "benchmark": bench,
        },
        out_pt,
    )
    verify_exported_checkpoint(path=out_pt, dim=args.dim, hidden_dim=args.hidden_dim, steps=args.steps)
    print(f"Saved & verified student weights: {out_pt}")

    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "steps": args.steps,
        "teacher_steps": args.teacher_steps,
        "samples": len(full_dataset),
        "epochs": args.max_epochs,
        "lr": args.lr,
        "data_path": args.data_path,
        "checkpoint": out_pt,
        **bench,
    }
    with open(args.log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"Appended benchmark record to {args.log_file}")


if __name__ == "__main__":
    main()