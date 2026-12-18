# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Faithful SuperMimic (World-Model + Imagined APG) algorithm from emoPointer/supermimic_manipulation.

Preserves every core design principle of ``src/clab/algorithms/supermimic/``:
- Residual LayerNorm+SiLU world model with RunningNorm input/output & zero-init head
- 8-step open-loop world-model rollout loss with exact SO(3) tangent rotation targets
- Ring replay buffer storing physical states & episode-start rows (``reset_start_fraction=0.25``)
- 16-step imagined rollouts through frozen WM + frozen Critic using exact analytic task
  observations (FK) and exact analytic task rewards (zero learned reward head!)
- Imagined TD(lambda) critic regression + Adam with cosine LR schedule + BF16 MLP autocast
- Clean evaluation hook compatible with per-category OmniReset benchmarking & checkpointing.
"""

from __future__ import annotations

import copy
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn


@contextmanager
def _freeze(*modules: nn.Module):
    saved = [(p, p.requires_grad) for m in modules for p in m.parameters()]
    try:
        for p, _ in saved:
            p.requires_grad_(False)
        yield
    finally:
        for p, flag in saved:
            p.requires_grad_(flag)


class RunningNorm(nn.Module):
    """Parallel running moments matching clab/algorithms/supermimic/networks.py."""

    def __init__(self, dim: int, eps: float = 1e-2, max_count: float = 2e8) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.eps = float(eps)
        self.max_count = float(max_count)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.detach().reshape(-1, self.mean.numel()).float()
        if x.shape[0] == 0 or not bool(torch.isfinite(x).all()):
            return
        if float(self.count.item()) >= self.max_count:
            return
        n = float(x.shape[0])
        m = x.mean(0)
        v = x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        comb_var = (
            self.var * self.count + v * n + delta.square() * self.count * n / tot
        ) / tot
        comb_mean = self.mean + delta * n / tot
        if bool(torch.isfinite(comb_var).all() & torch.isfinite(comb_mean).all()):
            self.mean.copy_(comb_mean)
            self.var.copy_(comb_var.clamp_min(0.0))
            self.count.copy_(tot)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps * self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std()


def _build_mlp(
    in_dim: int,
    hidden: tuple[int, ...],
    out_dim: int,
    *,
    activation: type[nn.Module] = nn.ELU,
    layer_norm: bool = False,
    last_tanh: bool = False,
    last_scale: float | None = None,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(activation())
        d = h
    head = nn.Linear(d, out_dim)
    if last_scale == 0.0:
        nn.init.zeros_(head.weight)
    elif last_scale is not None:
        nn.init.orthogonal_(head.weight, gain=last_scale)
    nn.init.zeros_(head.bias)
    layers.append(head)
    if last_tanh:
        layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class SuperMimicWorldModel(nn.Module):
    def __init__(
        self,
        state_dim: int,
        act_dim: int,
        delta_dim: int,
        hidden: tuple[int, ...] = (512, 512, 512, 512),
        *,
        use_bf16: bool = True,
    ) -> None:
        super().__init__()
        self.use_bf16 = bool(use_bf16)
        self.in_norm = RunningNorm(state_dim + act_dim, eps=1e-2)
        self.out_norm = RunningNorm(delta_dim, eps=1e-4)
        self.net = _build_mlp(
            state_dim + act_dim,
            hidden,
            delta_dim,
            activation=nn.SiLU,
            layer_norm=True,
            last_scale=0.0,
        )

    def predict_delta(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = self.in_norm(torch.cat((s, a), dim=-1))
        if self.use_bf16:
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
                raw = self.net(x).float()
        else:
            raw = self.net(x)
        return raw * self.out_norm.std() + self.out_norm.mean


class SuperMimicActor(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: tuple[int, ...] = (256, 256, 128),
        *,
        use_bf16: bool = True,
    ) -> None:
        super().__init__()
        self.use_bf16 = bool(use_bf16)
        self.obs_norm = RunningNorm(obs_dim, eps=1e-2)
        self.net = _build_mlp(
            obs_dim,
            hidden,
            act_dim,
            activation=nn.ELU,
            layer_norm=False,
            last_tanh=True,
            last_scale=0.05,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.obs_norm(obs)
        if self.use_bf16:
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
                return self.net(x).float()
        return self.net(x)

    # Compatibility shim for shared evaluation helper
    def get_action(
        self, td: Any, deterministic: bool = True
    ) -> dict[str, torch.Tensor]:
        del deterministic
        return {"action": self.forward(td["obs"])}


class SuperMimicCritic(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: tuple[int, ...] = (256, 256, 128),
        *,
        use_bf16: bool = True,
    ) -> None:
        super().__init__()
        self.use_bf16 = bool(use_bf16)
        self.norm = RunningNorm(in_dim, eps=1e-2)
        self.net = _build_mlp(
            in_dim,
            hidden,
            1,
            activation=nn.ELU,
            layer_norm=False,
            last_tanh=False,
            last_scale=1.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        if self.use_bf16:
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
                return self.net(xn).float().squeeze(-1)
        return self.net(xn).squeeze(-1)


class TrajectoryRingBuffer:
    """Time x World GPU ring replay buffer supporting W-step windows and reset-start sampling."""

    def __init__(
        self,
        capacity_steps: int,
        num_envs: int,
        state_dim: int,
        act_dim: int,
        device: torch.device,
    ) -> None:
        self.T = int(capacity_steps)
        self.B = int(num_envs)
        self.device = device
        self.s = torch.zeros(
            (self.T, self.B, state_dim), dtype=torch.float32, device=device
        )
        self.a = torch.zeros(
            (self.T, self.B, act_dim), dtype=torch.float32, device=device
        )
        self.prev_a = torch.zeros(
            (self.T, self.B, act_dim), dtype=torch.float32, device=device
        )
        self.s1 = torch.zeros(
            (self.T, self.B, state_dim), dtype=torch.float32, device=device
        )
        self.done = torch.zeros((self.T, self.B), dtype=torch.bool, device=device)
        self.is_reset = torch.zeros((self.T, self.B), dtype=torch.bool, device=device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add(
        self,
        s: torch.Tensor,
        a: torch.Tensor,
        prev_a: torch.Tensor,
        s1: torch.Tensor,
        done: torch.Tensor,
        is_reset: torch.Tensor,
    ) -> None:
        idx = self.ptr
        self.s[idx].copy_(s)
        self.a[idx].copy_(a)
        self.prev_a[idx].copy_(prev_a)
        self.s1[idx].copy_(s1)
        self.done[idx].copy_(done)
        self.is_reset[idx].copy_(is_reset)
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    @torch.no_grad()
    def sample_windows(self, batch_size: int, window: int) -> dict[str, torch.Tensor]:
        assert self.size >= window
        max_start = self.size - window
        # Sample contiguous ranges avoiding wrap seam
        if self.size < self.T:
            t0 = torch.randint(0, max_start + 1, (batch_size,), device=self.device)
        else:
            # Avoid crossing self.ptr seam
            offset = torch.randint(
                0, self.T - window + 1, (batch_size,), device=self.device
            )
            t0 = (self.ptr + offset) % self.T
        env_i = torch.randint(0, self.B, (batch_size,), device=self.device)
        t_idx = (
            t0[:, None] + torch.arange(window, device=self.device)[None, :]
        ) % self.T
        e_idx = env_i[:, None].expand(batch_size, window)

        s_w = self.s[t_idx, e_idx]
        a_w = self.a[t_idx, e_idx]
        s1_w = self.s1[t_idx, e_idx]
        done_w = self.done[t_idx, e_idx]
        # Mask out any step whose s1 was auto-reset (done_w) and all subsequent steps in the window
        mask = (~done_w[:, 0]).float().unsqueeze(-1).expand(batch_size, window).clone()
        for k in range(1, window):
            mask[:, k] = mask[:, k - 1] * (~done_w[:, k]).float()
        return {"s": s_w, "a": a_w, "s1": s1_w, "mask": mask}

    @torch.no_grad()
    def sample_starts(
        self, batch_size: int, reset_fraction: float = 0.25
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_reset = int(round(batch_size * reset_fraction))
        n_uni = batch_size - n_reset
        # Uniform samples
        t_u = torch.randint(0, self.size, (n_uni,), device=self.device)
        e_u = torch.randint(0, self.B, (n_uni,), device=self.device)
        s_u = self.s[t_u, e_u]
        pa_u = self.prev_a[t_u, e_u]

        if n_reset > 0:
            rst_mask = self.is_reset[: self.size]
            rst_coords = rst_mask.nonzero(as_tuple=False)
            if rst_coords.shape[0] > 0:
                pick = torch.randint(
                    0, rst_coords.shape[0], (n_reset,), device=self.device
                )
                rc = rst_coords[pick]
                s_r = self.s[rc[:, 0], rc[:, 1]]
                pa_r = self.prev_a[rc[:, 0], rc[:, 1]]
                return torch.cat((s_u, s_r), dim=0), torch.cat((pa_u, pa_r), dim=0)

        # Fallback if no reset rows yet
        t_f = torch.randint(0, self.size, (n_reset,), device=self.device)
        e_f = torch.randint(0, self.B, (n_reset,), device=self.device)
        return torch.cat((s_u, self.s[t_f, e_f]), dim=0), torch.cat(
            (pa_u, self.prev_a[t_f, e_f]), dim=0
        )


def _td_lambda_targets(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    H = rewards.shape[0]
    ret = values[-1]
    outs = []
    for t in range(H - 1, -1, -1):
        ret = rewards[t] + gamma * (1.0 - dones[t]) * (
            (1.0 - lam) * values[t + 1] + lam * ret
        )
        outs.append(ret)
    return torch.stack(outs[::-1], dim=0)


@dataclass
class SuperMimicTrainCfg:
    total_steps: int = 400_000
    eval_interval_steps: int = 50_000
    collect_steps_per_iter: int = 16  # 16 * B real transitions per outer iter
    wm_window: int = 8
    fit_real_values: bool = False
    horizon: int = 16
    wm_batch_size: int = 512
    wm_updates_per_iter: int = 12
    wm_warmup_fraction: float = 0.10
    policy_batch_size: int = 512
    policy_updates_per_iter: int = 2
    reset_start_fraction: float = 0.25
    wm_hidden: tuple[int, ...] = (512, 512, 512, 512)
    policy_hidden: tuple[int, ...] = (256, 256, 128)
    critic_hidden: tuple[int, ...] = (256, 256, 128)
    wm_lr: float = 4e-4
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    critic_epochs: int = 5
    critic_minibatches: int = 4
    action_noise: float = 0.12
    max_grad_norm: float = 1.0
    policy_grad_value_clip: float = 0.1
    buffer_steps: int = 600
    use_bf16: bool = True
    seed: int = 0


def train_supermimic(
    env: Any,
    eval_fn: Callable[[nn.Module], dict[str, Any]],
    cfg: SuperMimicTrainCfg,
    log_fn: Callable[[dict[str, Any]], None] | None = None,
    *,
    auxiliary_update: Callable[[nn.Module, Any], None] | None = None,
    training_state_callback: Callable[[dict[str, Any]], None] | None = None,
    fit_error: (
        Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None
    ) = None,
    loss_weights: torch.Tensor | None = None,
) -> tuple[SuperMimicActor, list[dict[str, Any]], dict[str, Any]]:
    """Train SuperMimic (World-Model + Imagined APG) on a manipulation environment."""
    torch.manual_seed(cfg.seed)
    device = env.device
    s_dim = env.wm_state_dim
    d_dim = env.wm_delta_dim
    obs_dim = env.obs_dim
    act_dim = env.action_dim

    wm = SuperMimicWorldModel(
        s_dim, act_dim, d_dim, hidden=cfg.wm_hidden, use_bf16=cfg.use_bf16
    ).to(device)
    actor = SuperMimicActor(
        obs_dim, act_dim, hidden=cfg.policy_hidden, use_bf16=cfg.use_bf16
    ).to(device)
    critic = SuperMimicCritic(
        s_dim + obs_dim, hidden=cfg.critic_hidden, use_bf16=cfg.use_bf16
    ).to(device)

    wm_opt = torch.optim.Adam(wm.parameters(), lr=cfg.wm_lr)
    act_opt = torch.optim.Adam(actor.parameters(), lr=cfg.actor_lr, betas=(0.9, 0.95))
    cri_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)

    steps_per_iter = cfg.collect_steps_per_iter * env.num_envs
    total_iters = max(1, math.ceil(cfg.total_steps / steps_per_iter))
    warmup_iters = max(2, int(round(total_iters * cfg.wm_warmup_fraction)))

    wm_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        wm_opt, T_max=total_iters, eta_min=cfg.wm_lr * 0.05
    )
    act_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        act_opt, T_max=max(1, total_iters - warmup_iters), eta_min=cfg.actor_lr * 0.05
    )
    cri_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        cri_opt, T_max=max(1, total_iters - warmup_iters), eta_min=cfg.critic_lr * 0.05
    )

    buf = TrajectoryRingBuffer(cfg.buffer_steps, env.num_envs, s_dim, act_dim, device)
    error_floor = torch.full((d_dim,), 5e-3, dtype=torch.float32, device=device)

    # Warmup env once before wall-clock timer
    obs, _ = env.reset(seed=cfg.seed)
    prev_done = torch.ones(env.num_envs, dtype=torch.bool, device=device)
    prev_a = torch.zeros((env.num_envs, act_dim), dtype=torch.float32, device=device)

    def evaluate():
        if training_state_callback is not None:
            training_state_callback(
                dict(
                    wm=wm.state_dict(),
                    replay=dict(
                        ptr=buf.ptr,
                        size=buf.size,
                        s=buf.s,
                        a=buf.a,
                        prev_a=buf.prev_a,
                        s1=buf.s1,
                        done=buf.done,
                        is_reset=buf.is_reset,
                    ),
                    prev_done=prev_done,
                    prev_action=prev_a,
                    critic=critic.state_dict(),
                    optimizers=[opt.state_dict() for opt in (wm_opt, act_opt, cri_opt)],
                    schedules=[
                        sched.state_dict() for sched in (wm_sched, act_sched, cri_sched)
                    ],
                )
            )
        return eval_fn(actor)

    ev0 = evaluate()
    records: list[dict[str, Any]] = []
    rec0 = {"env_steps": 0, "wall_sec": 0.0, "pure_train_sec": 0.0, "iter": 0, **ev0}
    records.append(rec0)
    if log_fn is not None:
        log_fn(rec0)

    best_score = rec0["eval_return"] + 300.0 * rec0["eval_success"]
    best_snap = copy.deepcopy(actor.state_dict())
    best_rec = rec0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pure_train_sec = 0.0
    env_steps = 0
    next_eval = cfg.eval_interval_steps

    for it in range(1, total_iters + 1):
        torch.cuda.synchronize()
        ts = time.perf_counter()

        # 1. Real environment collection (no_grad)
        with torch.no_grad():
            real_feats, real_rewards, real_dones = [], [], []
            for _ in range(cfg.collect_steps_per_iter):
                s_pre = env.extract_wm_state(env._phys_state)
                if it <= warmup_iters:
                    act = (
                        0.65 * torch.randn((env.num_envs, act_dim), device=device)
                    ).clamp(-1.0, 1.0)
                else:
                    mu = actor(obs)
                    act = (mu + cfg.action_noise * torch.randn_like(mu)).clamp(
                        -1.0, 1.0
                    )
                next_obs, reward, terminated, truncated, _ = env.step(act)
                done = terminated | truncated
                if cfg.fit_real_values:
                    real_feats.append(torch.cat((s_pre, obs), dim=-1))
                    real_rewards.append(reward)
                    real_dones.append(done.float())
                # Capture post-step state BEFORE reset (when done, extract from terminal or skip mask)
                # Note: done masks subsequent open-loop window steps in buf.sample_windows!
                s_post = env.extract_wm_state(env._phys_state)
                # Only update normalizers on non-done transitions so reset jumps never pollute delta stats!
                ok = ~done
                if bool(ok.any()):
                    wm.in_norm.update(torch.cat((s_pre[ok], act[ok]), dim=-1))
                    wm.out_norm.update(env.wm_targets(s_pre[ok], s_post[ok]))
                actor.obs_norm.update(next_obs)
                buf.add(s_pre, act, prev_a, s_post, done, prev_done)
                prev_done = done
                prev_a = torch.where(done.unsqueeze(-1), torch.zeros_like(act), act)
                obs = next_obs
                env_steps += env.num_envs

            if cfg.fit_real_values and it > warmup_iters:
                # Actual timeouts stop bootstrapping across resets. Use the
                # latest real rollout to anchor the imagined critic targets.
                real_feats.append(torch.cat((s_post, obs), dim=-1))
                batch = torch.stack(real_feats)
                real_x = batch[:-1].flatten(0, 1)
                real_y = _td_lambda_targets(
                    torch.stack(real_rewards),
                    torch.stack(real_dones),
                    critic(batch.flatten(0, 1)).view(batch.shape[:2]),
                    cfg.gamma,
                    cfg.gae_lambda,
                ).flatten()

        # 2. World-model open-loop fitting
        wm_loss_val = 0.0
        if buf.size >= cfg.wm_window + 2:
            scale = torch.maximum(wm.out_norm.std(), error_floor).detach()
            for _ in range(cfg.wm_updates_per_iter):
                win = buf.sample_windows(cfg.wm_batch_size, cfg.wm_window)
                s_cur = win["s"][:, 0]
                tot = torch.zeros((), device=device)
                for k in range(cfg.wm_window):
                    mk = win["mask"][:, k]
                    delta_p = wm.predict_delta(s_cur, win["a"][:, k])
                    s_pred = env.wm_integrate(s_cur, delta_p)
                    target = win["s1"][:, k]
                    err = (
                        fit_error(target, s_pred, delta_p)
                        if fit_error is not None
                        else env.wm_targets(target, s_pred)
                    )
                    terms = (err / scale).square()
                    if loss_weights is not None:
                        terms = terms * loss_weights
                    step_mse = (terms.mean(dim=-1) * mk).sum()
                    tot = tot + step_mse
                    s_cur = torch.where(mk.unsqueeze(-1) > 0.5, s_pred, win["s"][:, k])
                loss = tot / win["mask"].sum().clamp_min(1.0)
                if bool(torch.isfinite(loss)):
                    wm_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(wm.parameters(), cfg.max_grad_norm)
                    wm_opt.step()
                    wm_loss_val = float(loss.detach().item())
            wm_sched.step()

        # 3. Imagined 16-step APG policy & TD(lambda) critic updates
        if it > warmup_iters and buf.size >= cfg.wm_window + 2:
            for _ in range(cfg.policy_updates_per_iter):
                s_cur, pa_cur = buf.sample_starts(
                    cfg.policy_batch_size, cfg.reset_start_fraction
                )
                obs_cur, _, _ = env.wm_obs_and_reward(s_cur, pa_cur, pa_cur, s_cur)
                feats, rews, dones = [], [], []
                with _freeze(wm, critic):
                    for _h in range(cfg.horizon):
                        feats.append(torch.cat((s_cur, obs_cur), dim=-1))
                        a_im = actor(obs_cur)
                        delta_im = wm.predict_delta(s_cur, a_im)
                        s_next = env.wm_integrate(s_cur, delta_im)
                        obs_next, r_im, d_im = env.wm_obs_and_reward(
                            s_cur, a_im, pa_cur, s_next
                        )
                        rews.append(r_im)
                        dones.append(d_im.float().clamp(0.0, 1.0))
                        s_cur, pa_cur, obs_cur = s_next, a_im, obs_next
                    feats.append(torch.cat((s_cur, obs_cur), dim=-1))
                    rew_t = torch.stack(rews, dim=0)
                    done_t = torch.stack(dones, dim=0)
                    alive = torch.cumprod(1.0 - done_t, dim=0)
                    before = torch.cat((torch.ones_like(alive[:1]), alive[:-1]), dim=0)
                    disc = (
                        cfg.gamma
                        ** torch.arange(cfg.horizon, device=device, dtype=torch.float32)
                    )[:, None]
                    obj = (disc * before * rew_t).sum(0) + (
                        cfg.gamma**cfg.horizon
                    ) * alive[-1] * critic(feats[-1])
                    p_loss = -obj.mean()
                    if bool(torch.isfinite(p_loss)):
                        act_opt.zero_grad(set_to_none=True)
                        p_loss.backward()
                        gn = nn.utils.clip_grad_norm_(
                            actor.parameters(), cfg.max_grad_norm
                        )
                        if bool(torch.isfinite(gn)):
                            nn.utils.clip_grad_value_(
                                actor.parameters(), cfg.policy_grad_value_clip
                            )
                            act_opt.step()

                # Fit critic on detached imagined TD(lambda) targets
                with torch.no_grad():
                    x_all = torch.stack([f.detach() for f in feats], dim=0)
                    w_flat = before.detach().reshape(-1)
                    valid = w_flat > 0.0
                    x_in = x_all[:-1].reshape(-1, x_all.shape[-1])[valid]
                    if x_in.shape[0] >= 16:
                        critic.norm.update(x_in)
                        v_all = critic(x_all.reshape(-1, x_all.shape[-1])).reshape(
                            cfg.horizon + 1, -1
                        )
                        y_all = _td_lambda_targets(
                            rew_t.detach(),
                            done_t.detach(),
                            v_all,
                            cfg.gamma,
                            cfg.gae_lambda,
                        )
                        y_in = y_all.reshape(-1)[valid]
                        w_in = w_flat[valid]
                        if cfg.fit_real_values:
                            idx = torch.randint(
                                len(real_x), (len(x_in),), device=device
                            )
                            x_in = torch.cat((x_in, real_x[idx]))
                            y_in = torch.cat((y_in, real_y[idx]))
                            w_in = torch.cat((w_in, torch.ones_like(w_in)))
                if x_in.shape[0] >= 16:
                    for _ep in range(cfg.critic_epochs):
                        perm = torch.randperm(x_in.shape[0], device=device)
                        for mb in perm.tensor_split(
                            min(cfg.critic_minibatches, x_in.shape[0])
                        ):
                            c_err = (critic(x_in[mb]) - y_in[mb]).square()
                            c_loss = (c_err * w_in[mb]).sum() / w_in[
                                mb
                            ].sum().clamp_min(1e-6)
                            if bool(torch.isfinite(c_loss)):
                                cri_opt.zero_grad(set_to_none=True)
                                c_loss.backward()
                                nn.utils.clip_grad_norm_(
                                    critic.parameters(), cfg.max_grad_norm
                                )
                                cri_opt.step()
            act_sched.step()
            cri_sched.step()
            if auxiliary_update is not None:
                auxiliary_update(actor, None)

        torch.cuda.synchronize()
        pure_train_sec += time.perf_counter() - ts

        if env_steps >= next_eval or it == total_iters:
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            ev = evaluate()
            rec = {
                "env_steps": int(env_steps),
                "wall_sec": round(wall, 3),
                "pure_train_sec": round(pure_train_sec, 3),
                "iter": it,
                "wm_loss": round(wm_loss_val, 5),
                **ev,
            }
            records.append(rec)
            if log_fn is not None:
                log_fn(rec)
            score = ev["eval_return"] + 300.0 * ev["eval_success"]
            if score > best_score:
                best_score = score
                best_snap = copy.deepcopy(actor.state_dict())
                best_rec = rec
            next_eval += cfg.eval_interval_steps

    actor.load_state_dict(best_snap)
    return (
        actor,
        records,
        {
            "best_score": best_score,
            "best_rec": best_rec,
            "pure_train_sec": round(pure_train_sec, 3),
        },
    )
