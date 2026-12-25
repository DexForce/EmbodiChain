# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure a clay imprint under load, after release and after a selective reset."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

from embodichain.lab.sim import SimulationManager

if not __package__ and Path(__file__).with_name("clay_stamp.py").is_file():
    # The three downloads are siblings outside the checkout.
    import _scene
    import clay_stamp
else:
    if not __package__:  # Direct execution from scripts/tutorials/advanced/.
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from examples.sim.plasticity import _scene, clay_stamp

__all__ = ["main"]


def _report(stage: str, depth: torch.Tensor) -> None:
    """Print both materials side by side so the unselected arena stays visible."""
    for arena, (elastic, clay) in enumerate(depth.T.tolist()):
        print(f"{stage:<16} {arena:>5} {elastic:>12.3f} {clay:>10.3f}")


def main() -> None:
    """Vary the yield strain while keeping the loading cycle fixed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yield-strain",
        type=float,
        default=clay_stamp.YIELD_STRAIN,
        help="Dimensionless yield threshold of the clay (default %(default)s).",
    )
    args = parser.parse_args()
    if not math.isfinite(args.yield_strain) or args.yield_strain < 0:
        parser.error("--yield-strain must be finite and nonnegative.")
    if not torch.cuda.is_available():
        parser.error("This lesson needs CUDA. See the recording in Advanced physics.")

    cfg = _scene.simulation_config(
        dt=clay_stamp.DT,
        substeps=clay_stamp.SUBSTEPS,
        iterations=clay_stamp.ITERATIONS,
        headless=True,
    )
    cfg.startup_summary = "off"
    with SimulationManager(cfg, requires_native_renderer=False) as sim:
        elastic, clay, drive, indentation = clay_stamp.build_scene(
            sim, args.yield_strain
        )
        sim.prepare()
        print(f"Yield strain = {args.yield_strain:g}")
        print("Stage            Arena Elastic (mm)  Clay (mm)")
        for step in range(1, clay_stamp.STEPS + 1):
            drive(step)
            sim.update(step=1, render_final_step=False)
            if step == 360:  # At 0.60 s both dies are holding their lowest position.
                _report("Under load", indentation())
        _report("After release", indentation())

        elastic_before = elastic.data.nodal_state_w
        other_arena = clay.data.nodal_state_w[1]
        clock = sim.simulation_time
        clay.reset(env_ids=[0])
        _report("After reset", indentation())

        restored = clay.data.nodal_state_w
        torch.testing.assert_close(restored[0], clay.data.default_nodal_state_w[0])
        torch.testing.assert_close(restored[1], other_arena)
        torch.testing.assert_close(elastic.data.nodal_state_w, elastic_before)
        if sim.simulation_time != clock:
            raise RuntimeError("The object reset advanced the simulation clock.")
        print(f"Simulation time stayed at {clock:.2f} s during reset.")


if __name__ == "__main__":
    main()
