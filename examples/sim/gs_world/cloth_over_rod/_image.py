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

"""Render the marked cloth in 3D and send its image-space VJP to physics."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

# The reference runtime predates the renderer module move in newer SDK builds.
if importlib.util.find_spec("dexsim.gaussian") is None:
    from dexsim.render import gaussian

    sys.modules["dexsim.gaussian"] = gaussian

runtime = Path(os.environ["TRI_NDM"]) / "scripts/gs_world_tabletop/runtime"
sys.path.insert(0, str(runtime / "dual-franka-cloth-drape"))
import drape_rgb

# Sample the same rest-material points in the renderer and the video.
MARKS = (46, 71, 52)
drape_rgb.MARKS = MARKS
drape_rgb.COLORS = ((0.97, 0.09, 0.93), (0.08, 0.98, 0.15), (0.07, 0.16, 1.0))


class RodCamera(drape_rgb.ClothCamera):
    def heatmaps(self, image):
        red, green, blue = (image - self.background).unbind(-1)
        return torch.stack(
            (
                (torch.minimum(red, blue) - green - 0.16).relu(),
                (green - torch.maximum(red, blue) - 0.16).relu(),
                (blue - torch.maximum(red, green) - 0.16).relu(),
            )
        )


class ImageObjective:
    def __init__(self, root):
        self.camera = RodCamera(root)
        self.goal = None

    def render(self, vertices):
        return self.camera.compose(vertices.reshape(13, 11, 3)[::2].reshape(77, 3))

    def set_goal(self, vertices, filename):
        with torch.no_grad():
            self.camera.save(self.render(self.camera.tensor(vertices)), filename)
            target = self.camera.read(filename)
            if bool((self.camera.heatmaps(target).sum((1, 2)) < 1.0).any()):
                raise RuntimeError(
                    "All three fabric marks must be visible in the target image"
                )
            self.goal = self.camera.feature(target)
        return dict(goal_centers_px=self.goal[0].tolist())

    def evaluate(self, vertices, gradients, filename=None):
        points = self.camera.tensor(vertices).requires_grad_(gradients)
        image = self.render(points)
        centers, silhouette = self.camera.feature(image)
        target_centers, target_silhouette = self.goal
        squared_error = (centers - target_centers).square().sum(-1).mean()
        silhouette_error = (silhouette - target_silhouette).square().sum()
        silhouette_error = (
            silhouette_error / target_silhouette.square().sum().clamp_min(1e-4)
        )
        loss = 0.5 * squared_error / (24.0**2) + 0.08 * silhouette_error
        result = dict(
            loss=float(loss.detach()),
            marker_rms_px=float(squared_error.detach().sqrt()),
            silhouette_error=float(silhouette_error.detach()),
            centers_px=centers.detach().tolist(),
        )
        if gradients:
            result["adjoint"] = torch.autograd.grad(loss, points)[0].tolist()
        if filename:
            self.camera.save(image, filename)
        return result


def main():
    root = Path(sys.argv[1])
    objective = ImageObjective(root)
    for line in sys.stdin:
        request = json.loads(line)
        op = request["op"]
        if op == "goal":
            result = objective.set_goal(
                np.asarray(request["vertices"]), request["image"]
            )
        elif op == "read_goal":
            objective.goal = objective.camera.feature(
                objective.camera.read(request["image"])
            )
            result = dict(goal_centers_px=objective.goal[0].tolist())
        elif op == "render":
            with torch.no_grad():
                image = objective.render(objective.camera.tensor(request["vertices"]))
                objective.camera.save(image, request["image"])
            result = {}
        else:
            result = objective.evaluate(
                request["vertices"], request["gradients"], request.get("image")
            )
        print("RESULT " + json.dumps(result, allow_nan=False), flush=True)
    objective.camera.close()


if __name__ == "__main__":
    main()
