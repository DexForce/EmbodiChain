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

"""XMimic v2 fast learner with EmbodiChain Newton collection.

Initialization, normalizers and failure statistics adapt xmimic/algorithm.py
and sim.py at 7f99ee2. See xmimic-v2.LICENSE for the MIT notice.
"""

from __future__ import annotations

import csv
from dataclasses import asdict
from functools import partial
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
import numpy as np
from _newton_stream import NewtonStream

# XLA reads these switches when its backend is initialized.
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.48")
os.environ.setdefault("XMIMIC_FAST_OPTS", "ffistep,stacksum,cbsplit4,goaltab,ffiwm")
os.environ.setdefault("XMIMIC_TAIL_LEAN", "1")
if "--xla_gpu_enable_triton_gemm" not in os.getenv("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (
        os.getenv("XLA_FLAGS", "") + " --xla_gpu_enable_triton_gemm=false"
    ).strip()

import jax
import jax.numpy as jnp
from xmimic import buffer as rb, nets, optim, sym
from xmimic.algorithm import Mirror, widths, ERR_FLOOR_PARTS
from xmimic.config import Config
from xmimic.fast import FastXMimic
from xmimic.kin import Kinematics
from xmimic.mdp import MDP, flatten_state, inv_dim, obs_dim, state_dim
from xmimic.model import load_meta
from xmimic.motion import CONTROL_DT, GOAL_Q_OFFSET, load_motion
from xmimic.runtime import export_policy
from xmimic.sim import XiLayout, _bin_ema_w

__all__ = ["run"]


def _array(t: torch.Tensor) -> jax.Array:
    return jax.dlpack.from_dlpack(t.detach().contiguous())


class _Learner(FastXMimic):
    """Initialize only the G1 learner, without creating a second simulator."""

    def __init__(self, c: Config) -> None:
        self.cfg = c
        self.probes = False
        nets.MM_OUT = jnp.bfloat16
        nets.configure(c)
        self.meta = meta = load_meta()
        self.J = J = len(meta["joint_names"])
        self.kin = Kinematics(meta)
        feet = [
            meta["tracked_bodies"].index(b)
            for b in ("left_ankle_roll_link", "right_ankle_roll_link")
        ]
        self.layout = XiLayout(meta)
        self.mdp = MDP(self.kin, meta["default_joint_pos"], feet, self.layout.dim)
        self.motion = load_motion(c.motion_dir, self.kin, feet).with_goal_tab(
            c.goal_frames
        )
        self.goal_dim = self.motion.goal_dim(c.goal_frames)
        self.obs_dim = obs_dim(J)
        self.critic_in = inv_dim(J) + self.mdp.critic_extra + self.goal_dim
        self.wm_in = inv_dim(J) + J + self.layout.dim
        self.wm_out = 12 + 2 * J
        self.ref = (
            GOAL_Q_OFFSET,
            np.asarray(meta["default_joint_pos"], np.float32),
            np.asarray(meta["action_scale"], np.float32),
        )
        self.mirror = Mirror(meta["joint_names"], self.layout)
        self.sym = sym.build(self)
        self.err_floor = np.concatenate(
            [
                np.full((n,), v, np.float32)
                for n, v in (*ERR_FLOOR_PARTS, (J, 3e-3), (J, 5e-2))
            ]
        )
        self.n_mirror = int(c.wm_batch * c.wm_mirror)
        clips = np.asarray(self.motion.bin_clip)
        i = np.arange(len(clips), dtype=np.int32)
        self._previous = np.where((i > 0) & (clips == np.roll(clips, 1)), i - 1, i)

    def _follow_w(self, env: dict[str, jax.Array]) -> jax.Array:
        # Spread failure statistics backwards within a clip for hard windows.
        total = w = env["bin_fail"]
        for _ in range(6):
            w = jnp.zeros_like(w).at[self._previous].add(w)
            total = total + w
        return total / jnp.maximum(total.max(), 1e-9)

    def initialize(self, key: jax.Array) -> dict[str, Any]:
        """Initialize replay, symmetry-tied policy, dynamics model and critic."""
        c = self.cfg
        ks = jax.random.split(key, 6)
        pi, pi_b = nets.pi_init(
            ks[1],
            self.obs_dim,
            self.goal_dim,
            self.J,
            c.hist,
            z_dim=c.z_dim,
            enc_hidden=widths(c.enc_hidden),
            dec_hidden=widths(c.dec_hidden),
            norm=c.pi_norm,
            out_gain=c.pi_out_gain,
        )
        wm, wm_b = nets.wm_init(
            ks[2], self.wm_in, self.wm_out, widths(c.wm_hidden), norm=c.wm_norm
        )
        critic, critic_b = nets.critic_init(ks[3], self.critic_in, norm=c.critic_norm)
        sym.check(self, self.sym)
        pi = sym.proj_tree(pi, self.sym["pi"], init=True)
        self.pi_mask = {
            "enc": nets.muon_mask(pi["enc"]),
            "dec": nets.muon_mask(pi["dec"]),
        }
        self.wm_mask = {"net": nets.muon_mask(wm["net"])}
        self.critic_mask = jax.tree.map(lambda _: False, critic)
        carry = dict(
            buf=rb.init(
                c.buffer_steps, c.num_envs, state_dim(self.J), self.J, self.layout.dim
            ),
            pi=pi,
            pi_b=pi_b,
            avg=jax.tree.map(jnp.copy, (pi, pi_b)),
            avg_n=jnp.zeros((), jnp.int32),
            wm=wm,
            wm_b=wm_b,
            critic=critic,
            critic_b=critic_b,
            opt_pi=optim.init(pi, self.pi_mask),
            opt_wm=optim.init(wm, self.wm_mask),
            opt_v=optim.init(critic, self.critic_mask),
            key=ks[4],
            nonfinite=jnp.zeros((), jnp.int32),
            it=jnp.zeros((), jnp.int32),
            env={"bin_fail": jnp.zeros(self.motion.num_bins)},
        )
        return jax.tree.map(
            lambda x: jnp.asarray(x, dtype=x.dtype) if x.weak_type else x, carry
        )


def run(config: dict[str, Any], output: Path, motion_dir: Path) -> None:
    """Train the G1 policy with the single-GPU best1 learner."""
    c = Config(
        num_envs=config["num_envs"],
        seed=config["seed"],
        iterations=config["iterations"] * 3 // 10,
        log_dir=str(output),
        motion_dir=str(motion_dir),
        ckpt_every=150,
        utd=0.3,
        wm_lr_mult=2.0,
        critic_lr_mult=2.0,
        enc_hidden="1024,512,256",
        fail_decay=0.99,
        hard_slots=0.25,
        hard_pi_p=0.0,
        hard_follow=1.0,
        pi_ema=0.99,
        term_rot=1.5,
        lr_decay_ret=5.0,
        lr_decay_by=700,
        lr_decay_len=200,
        wm_norm="rms",
        pi_gclip=2.0,
        pi_gam=1.02,
        pi_sym=1,
        eprobe_share=0.0,
        eprobe_async=0,
        physics="newton",
        probe_physics="disabled",
    )
    meta = dict(asdict(c), collector="newton", preset="xmimic-v2-best1")
    (output / "args.json").write_text(json.dumps(meta, indent=2))
    stream = NewtonStream(config)
    try:
        _learn(c, stream, output, meta)
    finally:
        stream.close()


def _learn(c: Config, stream: NewtonStream, output: Path, meta: dict[str, Any]) -> None:
    started = time.perf_counter()
    if jax.default_backend() != "gpu" or jax.local_device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device to both JAX and Newton.")
    learner = _Learner(c)
    mo = learner.motion
    stream.validate(
        learner.meta["joint_names"],
        mo.names,
        (mo.clip_end - mo.clip_start + 1).tolist(),
        learner.meta["default_joint_pos"],
        learner.meta["action_scale"],
        torch.from_dlpack(mo.q),
    )
    key = jax.random.PRNGKey(c.seed)
    train = learner.initialize(key)
    hist = jnp.zeros((c.num_envs, c.hist, learner.obs_dim))
    prev = jnp.zeros((c.num_envs, learner.J))
    age = jnp.zeros(c.num_envs, jnp.int32)
    noise_key = jax.random.fold_in(key, 101)

    @jax.jit
    def act(motion, pi, norm, history, state, previous, ep_step, xi, f, rng):
        rng, ko, ka = jax.random.split(rng, 3)
        obs = learner.mdp.add_noise(ko, learner.mdp.obs(motion, state, previous, xi, f))
        history = jnp.where(
            (ep_step == 0)[:, None, None],
            obs[:, None],
            jnp.concatenate((history[:, 1:], obs[:, None]), 1),
        )
        g = motion.goal(f, c.goal_frames)
        stats = nets.rn_update_packed(
            (norm["obs_norm"], norm["goal_norm"]), (obs, g), norm["obs_norm"]["count"]
        )
        norm = {
            "obs_norm": sym.rn(stats[0], learner.sym["obs"]),
            "goal_norm": sym.rn(stats[1], learner.sym["goal"]),
        }
        a = nets.pi_apply(pi, norm, history, g, learner.ref)
        a = jnp.clip(a + c.action_noise * jax.random.normal(ka, a.shape), -20, 20)
        return a, history, norm, rng

    @partial(jax.jit, donate_argnums=(0,))
    def record(
        buf, norm, env, motion, s0, s1, previous, ep_step, xi, f, a, done, failed
    ):
        tr = dict(
            s=flatten_state(s0),
            s1=flatten_state(s1),
            a=a,
            a_prev=previous,
            xi=xi,
            f=f,
            ep_step=ep_step,
            cut=done,
        )
        buf = rb.add(buf, tr)
        values = (
            nets.wm_inputs(s0, a, learner.layout.normalize(xi)),
            nets.wm_targets(s0, s1, CONTROL_DT),
            nets.increments(s0, s1),
        )
        labels = ("in_norm", "out_norm", "inc_norm")
        stats = nets.rn_update_packed(
            [norm[k] for k in labels], values, norm["in_norm"]["count"]
        )
        fail = env["bin_fail"]
        fail = jnp.where(done.any(), fail * c.fail_decay, fail)
        fail = _bin_ema_w(
            fail,
            motion.frame_bin[f],
            failed.astype(jnp.float32),
            done.astype(jnp.float32),
            0.9,
        )
        return (
            buf,
            dict(zip(labels, stats)),
            {"bin_fail": fail},
            jnp.where(done[:, None], 0.0, a),
            jnp.where(done, 0, ep_step + 1),
        )

    @partial(jax.jit, donate_argnums=(0,))
    def update(carry, motion):
        key, kw, kp = jax.random.split(carry["key"], 3)
        it = carry["it"].astype(jnp.float32)
        lr = learner.lr_at(it)
        # The best1 return threshold is 5.0. Its deadline controls the ramp.
        pi_lr = lr * learner.pi_mult(
            it, jnp.where(it >= c.lr_decay_by, c.lr_decay_by, -1)
        )
        carry, wm = learner.wm_updates(carry, kw, learner.wm_lr(lr))
        carry, metrics = learner.policy_update(
            {"motion": motion}, carry, kp, learner.critic_lr(lr), pi_lr
        )
        return dict(carry, key=key, it=carry["it"] + 1), (
            wm["wm"][-1],
            wm["wm8"][-1],
            metrics["pi"],
            metrics["v"],
            metrics["ir"],
            metrics["gn"],
            metrics["surv"],
            pi_lr,
        )

    def collect(count: int) -> None:
        nonlocal noise_key, hist, prev, age
        for _ in range(count):
            state, frame, context = stream.start()
            s0 = tuple(map(_array, state))
            xi, f = _array(context), _array(frame.int())
            a, hist, train["pi_b"], noise_key = act(
                mo, train["pi"], train["pi_b"], hist, s0, prev, age, xi, f, noise_key
            )
            after, done, failed = stream.step(torch.from_dlpack(a))
            train["buf"], train["wm_b"], train["env"], prev, age = record(
                train["buf"],
                train["wm_b"],
                train["env"],
                mo,
                s0,
                tuple(map(_array, after)),
                prev,
                age,
                xi,
                f,
                a,
                _array(done),
                _array(failed),
            )

    collect(c.warmup_steps)
    jax.block_until_ready(train)
    print("Newton replay prefilled. Compiling XMimic v2 update.", flush=True)
    t0 = time.perf_counter()
    compiled = update.lower(train, mo).compile()
    compile_s = time.perf_counter() - t0
    (output / "compile.json").write_text(
        json.dumps(dict(compile_s=compile_s, scope="learner update"))
    )
    print(f"Compiled learner in {compile_s:.2f}s", flush=True)
    test_h = 0.5 * jax.random.normal(
        jax.random.PRNGKey(91), (4, c.hist, learner.obs_dim)
    )
    test_g = mo.goal(
        jnp.linspace(0, mo.num_frames - 2, 4, dtype=jnp.int32), c.goal_frames
    )
    test_act = jax.jit(lambda avg, h, g: nets.pi_apply(*avg, h, g, learner.ref))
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
        for step in range(1, c.iterations + 1):
            collect(4 if step % 3 == 0 else 3)
            train, metrics = compiled(train, mo)
            physical = (c.warmup_steps + step * 10 // 3) * c.num_envs
            if step % c.log_every == 0 or step == c.iterations:
                values = list(map(float, metrics))
                wall = time.perf_counter() - started
                writer.writerow(
                    [
                        step,
                        wall,
                        physical,
                        *values,
                        int(train["nonfinite"]),
                        int(stream.invalid),
                    ]
                )
                print(
                    f"{step}/{c.iterations}  {wall:.2f}s  wm={values[0]:.5f}  policy={values[2]:.4f}",
                    flush=True,
                )
                if (
                    int(train["nonfinite"])
                    or int(stream.invalid)
                    or not all(map(math.isfinite, values))
                ):
                    raise FloatingPointError(
                        "Invalid Newton transition or learner update"
                    )
            if step % c.ckpt_every == 0 or step == c.iterations:
                avg = train["avg"]
                test = (test_h, test_g, test_act(avg, test_h, test_g))
                export_policy(
                    str(output / f"ckpt_{step:06d}.npz"),
                    avg,
                    dict(
                        iteration=step,
                        wall_time=time.perf_counter() - started,
                        sim_steps=physical,
                        args=meta,
                    ),
                    test,
                )
