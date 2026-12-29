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
"""Historical SuperMimic control with imagined APG and real-value fitting.

This local implementation keeps the real-rollout timeout behavior used by
the reported trials. See SPEC.md before adapting the objective to a new task.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn as nn

from embodichain.learning.rl.algo.apg_actor_critic import differentiable_lambda_returns
from embodichain.utils import configclass

from ..algorithms.world_model import (
    LocomotionActor,
    LocomotionCritic,
    LocomotionResidualWM,
    LocoReplayBuffer,
)
from .progress import RunRecorder

if TYPE_CHECKING:
    from ..envs.env import IsaacVelocityDiffEnv

__all__ = ["train_model", "SuperMimicLocoCfg"]


@contextmanager
def _freeze(*modules: nn.Module) -> Iterator[None]:
    saved = [(p, p.requires_grad) for m in modules for p in m.parameters()]
    try:
        for p, _ in saved:
            p.requires_grad_(False)
        yield
    finally:
        for p, flag in saved:
            p.requires_grad_(flag)


def _td_lambda(
    rewards: torch.Tensor,
    cont: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    # Historical control. Only continuation stopped these returns. Do not infer
    # truncations from the auto-reset value sequence (see SPEC.md).
    return differentiable_lambda_returns(
        rewards,
        values[1:],
        cont,
        torch.zeros_like(cont, dtype=torch.bool),
        gamma=gamma,
        gae_lambda=lam,
    )


@configclass
class SuperMimicLocoCfg:
    """Learned dynamics, imagined rollout, and optimizer settings."""

    wm_hidden: tuple[int, ...] = (512, 512, 512)
    buffer_capacity_steps: int = 1024
    collect_steps_per_iter: int = 16
    warmup_collect_steps: int = 32
    wm_warmup_fraction: float = 0.10
    wm_window: int = 4
    wm_batch_size: int = 1024
    wm_updates_per_iter: int = 16
    wm_lr: float = 4e-4
    wm_error_floor: float = 5e-3
    imagine_batch_size: int = 512
    imagine_horizon: int = 16
    policy_updates_per_iter: int = 4
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    critic_epochs: int = 5
    critic_minibatches: int = 4
    fit_real_values: bool = True
    action_tanh_bound: float = 3.0
    policy_grad_value_clip: float = 0.5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    explore_std_start: float = 0.30
    explore_std_end: float = 0.05
    grad_clip: float = 1.0


class _ImaginedBatch(NamedTuple):
    """The policy objective and detached data for a subsequent value update."""

    loss: torch.Tensor
    features: list[torch.Tensor]
    rewards: torch.Tensor
    terminals: torch.Tensor
    active: torch.Tensor


class _Learner:
    """One world model, one policy and an independent replay buffer per run."""

    def __init__(
        self, env: IsaacVelocityDiffEnv, cfg: SuperMimicLocoCfg, seed: int
    ) -> None:
        self.env = env
        self.cfg = cfg
        device = env.device
        hidden = env.spec.policy_hidden
        self.action_bound = min(
            float(env.spec.action_clip), float(cfg.action_tanh_bound)
        )
        self.wm = LocomotionResidualWM(env, hidden=cfg.wm_hidden).to(device)
        self.actor = LocomotionActor(
            env.obs_dim,
            env.action_dim,
            hidden,
            env.spec.action_clip,
            action_tanh_bound=self.action_bound,
        ).to(device)
        self.critic_in_dim = self.wm.state_feat_dim + env.obs_dim
        self.critic = LocomotionCritic(self.critic_in_dim, hidden).to(device)
        self.target_critic = copy.deepcopy(self.critic).to(device)

        self.wm_opt = torch.optim.Adam(self.wm.parameters(), lr=cfg.wm_lr)
        self.actor_opt = torch.optim.Adam(
            self.actor.parameters(), lr=cfg.actor_lr, betas=(0.9, 0.95)
        )
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.buf = LocoReplayBuffer(
            capacity_steps=cfg.buffer_capacity_steps,
            num_envs=env.num_envs,
            state_dim=env.nq + env.nv,
            act_dim=env.action_dim,
            device=device,
        )
        self.error_floor = torch.full(
            (self.wm.delta_dim,),
            float(cfg.wm_error_floor),
            dtype=torch.float32,
            device=device,
        )

        self.obs, _ = env.reset(seed=seed)
        self.prev_was_reset = torch.ones(env.num_envs, dtype=torch.bool, device=device)

        self.env_steps = 0
        self.skipped_updates = 0
        self.nan_count = 0

    @torch.no_grad()
    def _collect(
        self, n_steps: int, explore_std: float, *, record_real_critic: bool = False
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Collect physical transitions and optionally compute real TD targets."""
        env, cfg = self.env, self.cfg
        real_feats: list[torch.Tensor] = []
        real_rews: list[torch.Tensor] = []
        real_conts: list[torch.Tensor] = []
        for _ in range(n_steps):
            s_cur = env._phys_state.detach().clone()
            cmd_cur = env._vel_cmd.detach().clone()
            pa_cur = env._prev_action.detach().clone()
            self.actor.obs_norm.update(self.obs)
            if record_real_critic:
                sf_cur = self.wm.extract_state_features(s_cur)
                real_feats.append(torch.cat((sf_cur, self.obs), dim=-1))
            mean_a = self.actor(self.obs)
            act = (mean_a + explore_std * torch.randn_like(mean_a)).clamp(
                -self.action_bound, self.action_bound
            )
            next_obs, rew, term, trunc, _ = env.step(act)
            done = term | trunc
            if record_real_critic:
                real_rews.append(rew)
                # Historical control. After a timeout the environment auto-resets.
                # This mask lets the new episode enter the previous return.
                # See SPEC.md before using these real-value targets elsewhere.
                real_conts.append((~term).float())
            s_next = env._phys_state.detach().clone()
            valid_mask = (
                (~done)
                & torch.isfinite(s_cur).all(dim=-1)
                & torch.isfinite(s_next).all(dim=-1)
            )
            if bool(valid_mask.any()):
                self.wm.in_norm.update(
                    self.wm._extract_features(s_cur[valid_mask], act[valid_mask])
                )
                self.wm.out_norm.update(
                    self.wm.compute_target_delta(s_cur[valid_mask], s_next[valid_mask])
                )
            self.buf.add(s_cur, cmd_cur, pa_cur, act, s_next, done, self.prev_was_reset)
            self.prev_was_reset = done.clone()
            self.obs = next_obs
            self.env_steps += env.num_envs

        if not record_real_critic or not real_feats:
            return None, None
        sf_end = self.wm.extract_state_features(env._phys_state.detach())
        real_feats.append(torch.cat((sf_end, self.obs), dim=-1))
        feat_seq = torch.stack(real_feats, dim=0)  # (T+1, B, D)
        rew_seq = torch.stack(real_rews, dim=0)
        cont_seq = torch.stack(real_conts, dim=0)
        v_seq = self.target_critic(feat_seq.reshape(-1, self.critic_in_dim)).reshape(
            feat_seq.shape[:2]
        )
        y_seq = _td_lambda(rew_seq, cont_seq, v_seq, cfg.gamma, cfg.gae_lambda)
        rx = feat_seq[:-1].reshape(-1, self.critic_in_dim)
        ry = y_seq.reshape(-1)
        ok = torch.isfinite(rx).all(dim=-1) & torch.isfinite(ry)
        if not bool(ok.any()):
            return None, None
        return rx[ok], ry[ok]

    def _fit_model(self) -> float:
        """Fit masked open-loop windows on a fixed per-coordinate error scale."""
        cfg, device = self.cfg, self.env.device
        wm_loss_val = 0.0
        scale = torch.maximum(self.wm.out_norm.std(), self.error_floor).detach()
        for _ in range(cfg.wm_updates_per_iter):
            win = self.buf.sample_windows(cfg.wm_batch_size, cfg.wm_window)
            s_pred = win["s"][:, 0]
            loss_wm = torch.zeros((), device=device)
            valid_tot = torch.zeros((), device=device)
            for k in range(cfg.wm_window):
                ak = win["a"][:, k]
                s1_gt = win["s1"][:, k]
                mk = win["mask"][:, k]
                pred_d = self.wm.predict_delta(s_pred, ak)
                gt_d = self.wm.compute_target_delta(s_pred.detach(), s1_gt)
                err = (pred_d - gt_d) / scale
                step_l = (err.square().mean(dim=-1) * mk).sum()
                loss_wm = loss_wm + step_l
                valid_tot = valid_tot + mk.sum()
                s_next_pred = self.wm.integrate(s_pred, pred_d)
                # Reset-boundary re-anchoring so masked rows never drift
                s_pred = torch.where(
                    mk.unsqueeze(-1) > 0.5, s_next_pred, win["s"][:, k]
                )
            loss_wm = loss_wm / valid_tot.clamp_min(1.0)
            if torch.isfinite(loss_wm):
                self.wm_opt.zero_grad(set_to_none=True)
                loss_wm.backward()
                torch.nn.utils.clip_grad_norm_(self.wm.parameters(), cfg.grad_clip)
                self.wm_opt.step()
                wm_loss_val = float(loss_wm.item())
            else:
                self.nan_count += 1
        return wm_loss_val

    def _imagine(self) -> _ImaginedBatch:
        """Differentiate rewards through the frozen dynamics on sampled starts."""
        env, cfg = self.env, self.cfg
        device = env.device
        s0, cmd0, pa0 = self.buf.sample_starts(
            cfg.imagine_batch_size, reset_fraction=0.25
        )
        s = s0.detach()
        pa = pa0.detach()
        xpos, xmat = env._run_fk(s[:, : env.nq])

        rew_list: list[torch.Tensor] = []
        feat_list: list[torch.Tensor] = []
        done_list: list[torch.Tensor] = []

        with _freeze(self.wm, self.target_critic):
            for _t in range(cfg.imagine_horizon):
                obs_t = env._compute_obs(
                    s, xpos, xmat, pa, vel_cmd=cmd0, add_noise=False
                )
                sf_t = self.wm.extract_state_features(s)
                feat_list.append(torch.cat((sf_t, obs_t), dim=-1).detach())
                act_t = self.actor(obs_t)
                s_next = self.wm.step(s, act_t)
                xpos_n, xmat_n = env._run_fk(s_next[:, : env.nq])
                rew_t, term_t, _ = env._compute_reward_and_done(
                    prev_state=s,
                    next_state=s_next,
                    prev_xpos=xpos,
                    prev_xmat=xmat,
                    xpos=xpos_n,
                    xmat=xmat_n,
                    action=act_t,
                    prev_action=pa,
                    con_out=None,
                    vel_cmd=cmd0,
                    update_gait_buffers=False,
                )
                rew_list.append(rew_t)
                done_list.append(term_t.float().detach())

                s = s_next
                pa = act_t
                xpos, xmat = xpos_n, xmat_n

            obs_last = env._compute_obs(
                s, xpos, xmat, pa, vel_cmd=cmd0, add_noise=False
            )
            sf_last = self.wm.extract_state_features(s)
            feat_last = torch.cat((sf_last, obs_last), dim=-1)
            feat_list.append(feat_last.detach())
            v_boot = self.target_critic(feat_last)

            rew_t_stack = torch.stack(rew_list, dim=0)  # (H, B_img)
            done_t_stack = torch.stack(done_list, dim=0)  # (H, B_img)
            alive_hard = torch.cumprod(1.0 - done_t_stack, dim=0)
            before_hard = torch.cat(
                (torch.ones_like(alive_hard[:1]), alive_hard[:-1]), dim=0
            )
            disc = (
                cfg.gamma
                ** torch.arange(cfg.imagine_horizon, device=device, dtype=torch.float32)
            )[:, None]
            # The bootstrap contributes only for surviving trajectories.
            obj = (disc * before_hard * rew_t_stack).sum(0) + (
                cfg.gamma**cfg.imagine_horizon
            ) * alive_hard[-1] * v_boot
            actor_loss = -obj.mean()
        return _ImaginedBatch(
            actor_loss, feat_list, rew_t_stack.detach(), done_t_stack, before_hard
        )

    def _fit_actor(self, actor_loss: torch.Tensor) -> float | None:
        """Apply one actor update, recording failed proposals separately."""
        cfg = self.cfg
        if torch.isfinite(actor_loss):
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.grad_clip)
            if torch.isfinite(grad_norm):
                nn.utils.clip_grad_value_(
                    self.actor.parameters(), float(cfg.policy_grad_value_clip)
                )
                self.actor_opt.step()
                return float(actor_loss.item())
        self.skipped_updates += 1
        self.nan_count += 1
        return None

    def _fit_critic(
        self,
        imagined: _ImaginedBatch,
        real_x: torch.Tensor | None,
        real_y: torch.Tensor | None,
    ) -> float | None:
        """Fit values on alive steps and an optional equal number of real rows."""
        cfg, device = self.cfg, self.env.device
        critic_loss_val = None
        with torch.no_grad():
            x_all = torch.stack(imagined.features, dim=0)  # (H+1, B_img, D)
            w_flat = imagined.active.reshape(-1)
            x_flat = x_all[:-1].reshape(-1, self.critic_in_dim)
            v_all = self.target_critic(x_all.reshape(-1, self.critic_in_dim)).reshape(
                cfg.imagine_horizon + 1, -1
            )
            y_all = _td_lambda(
                imagined.rewards,
                1.0 - imagined.terminals,
                v_all,
                cfg.gamma,
                cfg.gae_lambda,
            )
            y_flat = y_all.reshape(-1)
            valid = (
                (w_flat > 0.0)
                & torch.isfinite(x_flat).all(dim=-1)
                & torch.isfinite(y_flat)
            )
            x_in = x_flat[valid]
            y_in = y_flat[valid]
            w_in = w_flat[valid]
            if x_in.shape[0] >= 16:
                self.critic.norm.update(x_in)
                if real_x is not None and real_y is not None and real_x.shape[0] >= 16:
                    idx = torch.randint(
                        real_x.shape[0], (x_in.shape[0],), device=device
                    )
                    x_in = torch.cat((x_in, real_x[idx]), dim=0)
                    y_in = torch.cat((y_in, real_y[idx]), dim=0)
                    w_in = torch.cat((w_in, torch.ones_like(w_in)), dim=0)

        if x_in.shape[0] >= 16:
            n_mb = min(int(cfg.critic_minibatches), x_in.shape[0] // 16)
            n_mb = max(1, n_mb)
            for _ in range(cfg.critic_epochs):
                perm = torch.randperm(x_in.shape[0], device=device)
                for mb in perm.tensor_split(n_mb):
                    v_pred = self.critic(x_in[mb])
                    c_err = (v_pred - y_in[mb]).square()
                    c_loss = (
                        0.5 * (c_err * w_in[mb]).sum() / w_in[mb].sum().clamp_min(1e-6)
                    )
                    if torch.isfinite(c_loss):
                        self.critic_opt.zero_grad(set_to_none=True)
                        c_loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            self.critic.parameters(), cfg.grad_clip
                        )
                        self.critic_opt.step()
                        critic_loss_val = float(c_loss.item())

        # Soft update target critic
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.target_critic.parameters()):
                tp.lerp_(p, 0.2)
            for b, tb in zip(self.critic.buffers(), self.target_critic.buffers()):
                tb.copy_(b)
        return critic_loss_val

    def _update_policies(
        self, real_x: torch.Tensor | None, real_y: torch.Tensor | None
    ) -> tuple[float, float]:
        """Alternate imagined actor updates and value regression."""
        actor_loss = critic_loss = 0.0
        for _ in range(self.cfg.policy_updates_per_iter):
            imagined = self._imagine()
            actor = self._fit_actor(imagined.loss)
            critic = self._fit_critic(imagined, real_x, real_y)
            del imagined
            if actor is not None:
                actor_loss = actor
            if critic is not None:
                critic_loss = critic
        return actor_loss, critic_loss


def train_model(record: RunRecorder, total_steps: int, eval_interval: int) -> None:
    """Collect real data and alternate model fitting with imagined rollouts.

    Args:
        record: Recorder bound to the separate training and evaluation environments.
        total_steps: Budget in real environment transitions.
        eval_interval: Transitions between evaluations.
    """
    args = record.args
    env = record.env
    cfg = SuperMimicLocoCfg(
        wm_hidden=(512, 512, 512),
        buffer_capacity_steps=args.sm_buffer_steps,
        collect_steps_per_iter=args.sm_collect_steps,
        warmup_collect_steps=args.sm_warmup_steps,
        wm_warmup_fraction=args.sm_wm_warmup_frac,
        wm_window=args.sm_wm_window,
        wm_batch_size=args.sm_wm_batch,
        wm_updates_per_iter=args.sm_wm_updates,
        wm_lr=args.sm_wm_lr,
        wm_error_floor=args.sm_error_floor,
        imagine_batch_size=args.sm_imagine_batch,
        imagine_horizon=args.horizon,
        policy_updates_per_iter=args.sm_policy_updates,
        actor_lr=args.sm_actor_lr,
        critic_lr=args.sm_critic_lr,
        fit_real_values=not args.sm_no_fit_real_values,
        action_tanh_bound=args.sm_action_bound,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
    )
    learner = _Learner(env, cfg, args.seed)
    next_eval = eval_interval
    scale_factor = min(1.0, 0.25 / max(float(env.spec.action_scale), 0.1))
    exp_start = float(cfg.explore_std_start) * (0.65 + 0.35 * scale_factor)
    exp_end = float(cfg.explore_std_end)
    record.evaluate(learner.actor, None, 0, 0, {"wm_loss": 0.0})
    learner._collect(max(cfg.warmup_collect_steps, cfg.wm_window + 2), exp_start)
    steps_per_iter = cfg.collect_steps_per_iter * env.num_envs
    est_iters = max(1, math.ceil(total_steps / steps_per_iter))
    warmup_iters = max(2, int(round(est_iters * float(cfg.wm_warmup_fraction))))

    wm_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        learner.wm_opt, T_max=est_iters, eta_min=cfg.wm_lr * 0.05
    )
    actor_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        learner.actor_opt,
        T_max=max(1, est_iters - warmup_iters),
        eta_min=cfg.actor_lr * 0.05,
    )
    critic_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        learner.critic_opt,
        T_max=max(1, est_iters - warmup_iters),
        eta_min=cfg.critic_lr * 0.05,
    )

    it = 0
    while learner.env_steps < total_steps:
        it += 1
        in_warmup = it <= warmup_iters
        frac = min(1.0, learner.env_steps / max(1, total_steps))
        exp_std = exp_start + frac * (exp_end - exp_start)
        real_x, real_y = learner._collect(
            cfg.collect_steps_per_iter,
            exp_start if in_warmup else exp_std,
            record_real_critic=(cfg.fit_real_values and not in_warmup),
        )

        wm_loss_val = learner._fit_model()
        wm_sched.step()
        actor_loss_val = critic_loss_val = 0.0
        if not in_warmup:
            actor_loss_val, critic_loss_val = learner._update_policies(real_x, real_y)
            actor_sched.step()
            critic_sched.step()

        if learner.env_steps >= next_eval or learner.env_steps >= total_steps:
            torch.cuda.synchronize()
            record.evaluate(
                learner.actor,
                None,
                learner.env_steps,
                it,
                {
                    "wm_loss": wm_loss_val,
                    "actor_loss": actor_loss_val,
                    "critic_loss": critic_loss_val,
                    "skipped_updates": learner.skipped_updates,
                    "nan_count": learner.nan_count,
                },
            )

            next_eval += eval_interval
            if record.stopped:
                break
    record.skipped_updates = learner.skipped_updates
    record.nan_count = learner.nan_count
