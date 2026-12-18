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

"""BlinkMimic main learner with EmbodiChain G1 transitions.

The update kernels and CUDA graph helper are adapted from BlinkMimic d264658
(src/blinkmimic/train.py). See blinkmimic.LICENSE for the MIT notice.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

from embodichain.utils import configclass
from _newton_stream import NewtonStream, horizontal_error
from blinkmimic.optim import MuonAdam
import torch
import torch.nn as nn

from blinkmimic.buffer import ReplayBuffer
from blinkmimic.dr import XiLayout
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, inv_dim, unflatten_state
from blinkmimic.motion import CONTROL_DT, MotionLib
import blinkmimic.networks as networks
import blinkmimic.rotations as rotations
from blinkmimic.networks import Critic, Policy, WorldModel, policy_kwargs
from blinkmimic.mirror import Mirror
from blinkmimic.objective import actor_objective
from blinkmimic.mdp import flatten_state
from blinkmimic.robot import get_robot

__all__ = ["run"]


@configclass
class _Preset:
    """Learner parameters of the G1 main recipe. Resets belong to the collector."""

    robot: str = "g1"
    num_envs: int = 4096
    iterations: int = 24000
    buffer_steps: int = 1000
    utd: float = 0.4
    horizon: int = 32
    goal_frames: int = 10
    hist: int = 10
    wm_window: int = 8
    wm_batches: int = 5
    wm_batch: int = 2048
    pi_batch: int = 2048
    lr: float = 0.0004
    gamma: float = 0.99
    lam: float = 0.95
    action_noise: float = 0.1
    critic_epochs: int = 5
    critic_minibatches: int = 4
    wm_hidden: str = "1024,1024,1024"
    enc_hidden: str = "2048,1024,512,256"
    dec_hidden: str = "2048,1024,512,256"
    no_sync: bool = True
    fused_adam: bool = True
    pi_beta1: float = 0.9
    pi_clip_value: float = 0.1
    fused_rot: bool = True
    compile_more: bool = True
    pi_ema: float = 0.995
    warmup_steps: int = 64
    contact_reward: float = 0.25
    wm_structured: bool = True
    wm_mirror: float = 0.5
    pi_opt: str = "muon"
    wm_opt: str = "muon"
    pi_lr_mult: float = 4.0
    lr_decay_ret: float = 0.75
    lr_decay_len: int = 300
    lr_decay_by: int = 1400
    ref_contact_fix: bool = True
    pi_ref_skip: bool = True
    cuda_graph: bool = True
    lr_decay_iters: int = 250000
    ckpt_every: int = 100
    log_every: int = 50
    seed: int = 0
    amp: str = "bf16"


class Graphed:
    """Run ``fn`` eagerly until ``ready()``; then eagerly on a side stream for ``warmup`` calls, capture it as a CUDA
    graph on the next call and replay it from then on. Each call is one update; outputs are cloned out of the graph pool.
    """

    def __init__(
        self, fn: Callable, ready: Callable[[], bool], warmup: int = 3
    ) -> None:
        self.fn, self.ready, self.warmup, self.calls, self.graph, self.out = (
            fn,
            ready,
            warmup,
            0,
            None,
            None,
        )

    def __call__(self) -> tuple[torch.Tensor, ...]:
        if self.graph is None and not self.ready():
            return self.fn()
        self.calls += 1
        if self.calls <= self.warmup:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                out = self.fn()
            torch.cuda.current_stream().wait_stream(side)
            return out
        if self.graph is None:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # return the eager phase's cached blocks before the graph takes its own pool
            t0 = time.time()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self.fn()
            torch.cuda.synchronize()
            print(f"cuda_graph: captured {self.fn.__name__} in {time.time() - t0:.1f} s, "
                  f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserved", flush=True)  # fmt: skip
        self.graph.replay()
        return tuple(x.clone() for x in self.out)


def run(config: dict[str, Any], output: Path, motion_dir: Path) -> None:
    """Train the G1 actor from random initialization in one Newton simulator."""
    args = _Preset(
        num_envs=config["num_envs"],
        iterations=config["iterations"] * 2 // 5,
        seed=config["seed"],
    )
    xy_feedback = config.get("xy_feedback", False)
    meta = dict(
        vars(args),
        motion_dir=str(motion_dir),
        collector="newton",
        learner="blinkmimic",
        obs_dim=101 if xy_feedback else 99,
        xy_feedback="robot_heading_v1" if xy_feedback else None,
        randomize_com_once=True,
    )
    (output / "args.json").write_text(json.dumps(meta, indent=2))
    stream = NewtonStream(config)
    try:
        _learn(args, stream, output, meta)
    finally:
        stream.close()


def _learn(
    args: _Preset, stream: NewtonStream, output: Path, meta: dict[str, Any]
) -> None:
    started = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
    dev = "cuda:0"
    robot = get_robot(args.robot)
    J = robot.num_joints
    kin = Kinematics(robot, dev)
    motion = MotionLib.from_dir(meta["motion_dir"], robot, kin, dev)
    layout = XiLayout(robot, dev)
    normalize_xi = layout.normalize
    mdp = MDP(
        kin,
        motion,
        torch.tensor(robot.default_joint_pos_list(), device=dev),
        layout.dim,
        robot.sensing,
    )
    K, Hh, HZ = args.goal_frames, args.hist, args.horizon
    xy_feedback = meta["xy_feedback"] is not None
    obs_dim = meta["obs_dim"]

    def observe(
        state: tuple[torch.Tensor, ...],
        previous: torch.Tensor,
        xi: torch.Tensor,
        frame: torch.Tensor,
    ) -> torch.Tensor:
        # Keep the original sensor noise model. XY is a measured tracking error.
        o = mdp.add_noise(mdp.obs(state, previous, xi, frame))
        if not xy_feedback:
            return o
        xy = horizontal_error(state[0], state[1], motion.root_p[frame])
        return torch.cat((o, xy), -1)

    GOAL_DIM = motion.goal_dim(K)
    CRITIC_IN = inv_dim(J) + mdp.critic_extra + GOAL_DIM

    widths = lambda s: tuple(int(x) for x in s.split(","))  # noqa: E731
    networks.RunningNorm.no_sync = args.no_sync
    rotations.ELEMENTWISE = args.fused_rot

    wm = WorldModel(J, layout.dim, use_prev_action=robot.has_action_delay, hidden=widths(args.wm_hidden),
                    structured=args.wm_structured, dt=CONTROL_DT).to(dev)  # fmt: skip
    pi = Policy(
        obs_dim,
        GOAL_DIM,
        J,
        hist=Hh,
        enc_hidden=widths(args.enc_hidden),
        dec_hidden=widths(args.dec_hidden),
        **policy_kwargs(vars(args), robot),
    ).to(dev)
    critic = Critic(CRITIC_IN).to(dev)
    GRAPH = args.cuda_graph
    opt_wm = MuonAdam(
        wm,
        [wm.net],
        lr=args.lr,
        betas=(0.9, 0.999),
        fused=args.fused_adam,
        capturable=GRAPH,
    )
    opt_pi = MuonAdam(
        pi,
        [pi.enc, pi.dec],
        lr=args.lr,
        betas=(args.pi_beta1, 0.95),
        fused=args.fused_adam,
        capturable=GRAPH,
    )
    NONFINITE = torch.zeros(
        (), dtype=torch.long, device=dev
    )  # --no_sync: skipped non-finite policy updates
    pi_avg = torch.optim.swa_utils.AveragedModel(pi, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.pi_ema),
                                                 use_buffers=True) if args.pi_ema > 0 else None  # fmt: skip

    opt_v = torch.optim.Adam(
        critic.parameters(),
        lr=torch.tensor(args.lr, device=dev),
        fused=True,
        capturable=True,
    )
    stream.validate(
        robot.joint_names,
        motion.names,
        motion.clip_len.tolist(),
        robot.default_joint_pos_list(),
        robot.action_scale_list(),
        motion.q,
    )
    buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev, J, layout.dim)
    buffer.use_device_ptr(device_size=True)
    # per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)
    ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                           torch.full((J,), 3e-3), torch.full((J,), 5e-2))).to(dev)  # fmt: skip

    def _wm_rollout(s, a, a_prev, xi):
        S = unflatten_state(s[:, 0])
        preds = []
        for j in range(args.wm_window):
            S = wm.step(S, a[:, j], a_prev[:, j], normalize_xi(xi[:, j]))
            preds.append(S)
        return tuple(
            torch.stack([P[i] for P in preds], 1) for i in range(6)
        )  # (B, k, ...)

    FEET = (
        [
            robot.tracked_bodies.index(b)
            for b in ("left_ankle_roll_link", "right_ankle_roll_link")
        ]
        if robot.name == "g1"
        else []
    )
    mdp.feet = FEET
    assert args.contact_reward == 0 or FEET, "--contact_reward needs foot bodies (g1)"
    if args.ref_contact_fix:
        motion.set_ref_contact(FEET)

    def _wm_err(S_hat, s1, mask):
        std = torch.maximum(wm.inc_norm.std(), ERR_FLOOR)
        S1 = unflatten_state(s1)
        e = (wm.state_error(S_hat, S1) / std) ** 2  # (B, k, D)
        e = e.mean(-1)
        return (e * mask).sum() / s1.shape[0], e[:, -1]

    def _imag_step(S, o_hist, a_prev, f, xi, xi_n, g):
        a = pi(o_hist, g)
        S1 = wm.step(S, a, a_prev, xi_n)
        f1 = f + 1
        o1 = observe(S1, a, xi, f1)
        o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
        return S1, a, o_hist, f1, motion.goal(f1, K)

    def _reward_term(S, f, a, a_prev):
        return mdp.reward(
            S, f, a, a_prev, w_contact=args.contact_reward
        ), mdp.soft_termination(S, f)

    def _gae_targets(V, rews, dones):
        """GAE(lambda) returns over the imagined transitions; V is (H+1, B), bootstrapped from V[-1]."""
        R = V[-1]
        targets = []
        for t in range(HZ - 1, -1, -1):
            R = rews[t] + args.gamma * (1 - dones[t]) * (
                (1 - args.lam) * V[t + 1] + args.lam * R
            )
            targets.append(R)
        return torch.stack(targets[::-1])

    def _critic_loss(X, Y):
        return ((critic(X) - Y) ** 2).mean()

    def _wm_norm_data(S0, S1, a, a_prev, xi):
        return (
            wm.inputs(S0, a, a_prev, normalize_xi(xi)),
            wm.targets(S0, S1),
            WorldModel.increments(S0, S1),
        )

    def _critic_input(S, f, xi_n, g):
        return torch.cat((mdp.critic_features(S, f, xi_n), g), -1)

    wm_rollout = torch.compile(_wm_rollout)
    wm_err = torch.compile(_wm_err)
    imag_step = torch.compile(_imag_step)
    reward_term = torch.compile(_reward_term)
    critic_input_c = torch.compile(_critic_input)
    wm_norm_data_c = torch.compile(_wm_norm_data)
    gae_targets_c = torch.compile(_gae_targets)
    critic_loss_c = torch.compile(_critic_loss)

    def lr_at(it: int) -> float:
        if it >= args.lr_decay_iters:
            return args.lr * 0.03
        return args.lr * (
            0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / args.lr_decay_iters))
        )

    def set_requires_grad(m: nn.Module, flag: bool):
        for p in m.parameters():
            p.requires_grad_(flag)

    # ------------------------------------------------------------------------------------------------
    mirror = Mirror(robot, layout.slices, dev) if args.wm_mirror > 0 else None

    def _mirror_windows(w: dict, n: int) -> dict:
        """Replace the first n windows by their mirror images (states, actions, sim context)."""
        out = dict(w)
        ms = lambda x: flatten_state(mirror.state(unflatten_state(x)))  # noqa: E731
        for k, fn in (
            ("s", ms),
            ("s1", ms),
            ("a", mirror.joints),
            ("a_prev", mirror.joints),
            ("xi", mirror.xi),
        ):
            out[k] = torch.cat((fn(w[k][:n]), w[k][n:]))
        return out

    def wm_update():
        w = buffer.sample_windows(args.wm_batch, args.wm_window)
        if mirror is not None:
            w = _mirror_windows(w, int(args.wm_batch * args.wm_mirror))
        S_hat = wm_rollout(w["s"], w["a"], w["a_prev"], w["xi"])
        loss, e_last = wm_err(S_hat, w["s1"], w["mask"])
        opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt_wm.step()
        m = w["mask"][:, -1]
        return loss.detach() / args.wm_window, (
            e_last.detach() * m
        ).sum() / m.sum().clamp(min=1)

    def sample_valid_starts(B: int):
        # fixed-size selection without reading the valid count on the host: stable-sort the valid
        # candidates first (only starts within H frames of a clip end are invalid, < 1%)
        s, h = buffer.sample_starts(2 * B, Hh)
        f = s["f"]
        ok = f + HZ <= motion.clip_end[motion.clip_id[f]]
        idx = torch.sort((~ok).to(torch.uint8), stable=True).indices[:B]
        return {k: v[idx] for k, v in s.items()}, {k: v[idx] for k, v in h.items()}

    @torch.no_grad()
    def ema_update():
        """The EMA step of ``AveragedModel.update_parameters`` (same lerp) without its host-side first-call test; the
        host-side counter n_averaged is advanced by the training loop."""
        avg = list(pi_avg.module.parameters()) + list(pi_avg.module.buffers())
        live = [t.detach() for t in list(pi.parameters()) + list(pi.buffers())]
        assert all(t.is_floating_point() for t in avg)
        torch._foreach_lerp_(avg, live, 1 - args.pi_ema)

    def policy_update():
        s, h = sample_valid_starts(args.pi_batch)
        S = unflatten_state(s["s"])
        xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
        xi_n = normalize_xi(xi)
        with torch.no_grad():
            o_hist = observe(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"])
        set_requires_grad(wm, False)
        set_requires_grad(critic, False)
        B = args.pi_batch
        g0 = motion.goal(f, K)
        g = g0
        S0 = S
        Ss, As, Aps, Fs, Gs = [], [], [], [], []
        for t in range(HZ):
            Aps.append(a_prev)
            S, a_prev, o_hist, f, g = imag_step(S, o_hist, a_prev, f, xi, xi_n, g)
            Ss.append(S), As.append(a_prev), Fs.append(f), Gs.append(g)
        flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
        S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
        f_all = flat(Fs)
        r, d = reward_term(S_all, f_all, flat(As), flat(Aps))
        r, d = r.view(HZ, B), d.view(HZ, B)
        v_boot = critic(
            (critic_input_c if args.compile_more else _critic_input)(S, f, xi_n, g)
        )
        # --cuda_graph: survival products as a loop (cumprod's backward reads the host)
        J, c_t, c = actor_objective(r, d, v_boot, args.gamma, loop_cumprod=GRAPH)
        r_sum = (c_t * r).detach().sum(0)
        rews, dones = r.detach(), d.detach()
        loss = -J.mean()
        opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
        if args.pi_clip_value > 0:
            nn.utils.clip_grad_value_(pi.parameters(), args.pi_clip_value)
        finite = torch.isfinite(gn)
        NONFINITE.add_((~finite).long())
        for p in pi.parameters():
            if p.grad is not None:
                p.grad.copy_(torch.where(finite, p.grad, 0.0))
        opt_pi.step(ok=finite)
        if pi_avg is not None:
            if GRAPH and int(pi_avg.n_averaged) > 0:
                ema_update()
            else:
                pi_avg.update_parameters(pi)
        set_requires_grad(wm, True)
        set_requires_grad(critic, True)
        # ---------------- critic: GAE(lambda) targets over the imagined transitions ----------------

        with torch.no_grad():
            S_c = tuple(
                torch.cat(
                    (S0[i].unsqueeze(0), torch.stack([St[i].detach() for St in Ss])), 0
                ).flatten(0, 1)
                for i in range(6)
            )
            f_c = torch.cat((s["f"].unsqueeze(0), torch.stack(Fs)), 0).flatten()
            g_c = torch.cat((g0.unsqueeze(0), torch.stack(Gs)), 0).flatten(0, 1)
            xi_c = xi_n.unsqueeze(0).expand(HZ + 1, -1, -1).flatten(0, 1)
            X = critic_input_c(S_c, f_c, xi_c, g_c).view(HZ + 1, B, -1)
        critic.norm.update(X)
        with torch.no_grad():
            targets = (gae_targets_c if args.fused_adam else _gae_targets)(
                critic(X), rews, dones
            )  # (H, B)
        Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
        n = Xf.shape[0]
        mb = n // args.critic_minibatches
        for _ in range(args.critic_epochs):
            perm = torch.randperm(n, device=dev)
            for i in range(args.critic_minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                v_loss = (critic_loss_c if args.fused_adam else _critic_loss)(
                    Xf[idx], Yf[idx]
                )
                opt_v.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_v.step()
        return (
            loss.detach(),
            v_loss.detach(),
            (r_sum / HZ / 0.1).mean(),
            gn.detach(),
            c.mean().detach(),
        )

    update_model = Graphed(wm_update, lambda: True)
    update_policy = Graphed(policy_update, lambda: int(pi_avg.n_averaged) > 0)
    obs_hist = torch.zeros(args.num_envs, Hh, obs_dim, device=dev)
    prev = torch.zeros(args.num_envs, J, device=dev)
    age = torch.zeros(args.num_envs, dtype=torch.int32, device=dev)
    returns = []

    @torch.no_grad()
    def collect(n: int) -> None:
        nonlocal obs_hist, prev, age
        for _ in range(n):
            S0, f, xi = stream.start()
            o = observe(S0, prev, xi, f)
            obs_hist = torch.where(
                (age == 0)[:, None, None],
                o[:, None],
                torch.cat((obs_hist[:, 1:], o[:, None]), 1),
            )
            g = motion.goal(f, K)
            pi.obs_norm.update(o)
            pi.goal_norm.update(g)
            a = pi(obs_hist, g)
            a = torch.clamp(a + args.action_noise * torch.randn_like(a), -20, 20)
            S1, done, r, completed = stream.step(a)
            if completed is not None:
                returns.append(completed)
            buffer.add(
                dict(
                    s=flatten_state(S0),
                    s1=flatten_state(S1),
                    a=a,
                    a_prev=prev,
                    xi=xi,
                    f=f,
                    r=r,
                    done=done,
                    cut=done,
                    ep_step=age,
                )
            )
            inputs, targets, inc = wm_norm_data_c(S0, S1, a, prev, xi)
            wm.in_norm.update(inputs)
            wm.out_norm.update(targets)
            wm.inc_norm.update(inc)
            prev = torch.where(done[:, None], 0.0, a)
            age = torch.where(done, 0, age + 1)

    collect(args.warmup_steps)
    returns.clear()
    decay_at = args.lr_decay_by
    print("Newton replay prefilled", buffer.size, flush=True)
    with (output / "train_log.csv").open("w", buffering=1) as log:
        writer = csv.writer(log)
        writer.writerow(
            [
                "iteration",
                "wall_time",
                "sim_steps",
                "wm",
                "wm8",
                "pi",
                "critic",
                "imag_reward",
                "grad",
                "survival",
                "pi_lr",
                "nonfinite",
                "invalid",
            ]
        )
        for it in range(args.iterations):
            lr = lr_at(it)
            progress = min(1.0, max(0.0, (it - decay_at) / args.lr_decay_len))
            pi_lr = lr * (args.pi_lr_mult + (1 - args.pi_lr_mult) * progress)
            for opt in (opt_wm, opt_pi, opt_v):
                for group in opt.param_groups:
                    group["lr"].fill_(pi_lr if opt is opt_pi else lr)
            collect(2 + it % 2)
            for _ in range(args.wm_batches):
                wm_metrics = update_model()
            policy_metrics = update_policy()
            if it:
                pi_avg.n_averaged += 1
            step = it + 1
            physical = (args.warmup_steps + step * 5 // 2) * args.num_envs
            if step % args.log_every == 0 or step == args.iterations:
                metrics = [float(x) for x in (*wm_metrics, *policy_metrics)]
                if returns and float(torch.cat(returns).mean()) >= args.lr_decay_ret:
                    decay_at = min(step, decay_at)
                returns.clear()
                wall = time.perf_counter() - started
                writer.writerow(
                    [
                        step,
                        wall,
                        physical,
                        *metrics,
                        pi_lr,
                        int(NONFINITE),
                        int(stream.invalid),
                    ]
                )
                print(
                    f"{step}/{args.iterations}  {wall:.2f}s  wm={metrics[0]:.5f}  policy={metrics[2]:.4f}",
                    flush=True,
                )
                if (
                    int(NONFINITE)
                    or int(stream.invalid)
                    or not all(map(math.isfinite, metrics))
                ):
                    raise FloatingPointError(
                        "Invalid Newton transition or learner update"
                    )
            if step % args.ckpt_every == 0 or step == args.iterations:
                weights = {
                    k: v.detach().cpu() for k, v in pi_avg.module.state_dict().items()
                }
                torch.save(
                    dict(
                        pi=weights,
                        iteration=step,
                        sim_steps=physical,
                        wall_time=time.perf_counter() - started,
                        args=meta,
                    ),
                    output / f"ckpt_{step:06d}.pt",
                )
