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

"""Display measured poses from the native World in the authored MJCF scene."""

from __future__ import annotations

from time import monotonic, sleep
from typing import Any

__all__: list[str] = []


class SceneViewer:
    """Render the authored MJCF and measured poses on the calling thread.

    Owning the GLFW context synchronously ensures that its renderer is released
    before DexSim or the Python process shuts down. Only the native World steps.
    """

    def __init__(
        self, model: Any, *, azimuth: float, elevation: float, distance: float
    ) -> None:
        import glfw
        import mujoco

        self.glfw = glfw
        self.mj = mujoco
        self.model = model
        self.data = mujoco.MjData(model)
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth = azimuth
        self.camera.elevation = elevation
        self.camera.distance = distance
        self.options = mujoco.MjvOption()
        self.options.sitegroup[:] = 0
        self.options.geomgroup[3] = 0
        self.scene = mujoco.MjvScene(model, maxgeom=model.ngeom + 1000)
        self.start: float | None = None
        if not glfw.init():
            raise RuntimeError(
                "Cannot initialize GLFW. Use --headless without a desktop."
            )
        self.previous = glfw.get_current_context()
        self.window = glfw.create_window(960, 600, "EmbodiChain Playground", None, None)
        if not self.window:
            raise RuntimeError("Cannot open the Playground window. Use --headless.")
        self.renderer = None
        try:
            glfw.make_context_current(self.window)
            self.renderer = mujoco.MjrContext(
                model, mujoco.mjtFontScale.mjFONTSCALE_100
            )
            glfw.swap_interval(1)
            glfw.set_scroll_callback(self.window, self._zoom)
            glfw.set_key_callback(self.window, self._key)
            self._cursor = glfw.get_cursor_pos(self.window)
        except BaseException:
            self.close()
            raise

    def _zoom(self, window: Any, x: float, y: float) -> None:
        self.camera.distance = max(0.1, min(50, self.camera.distance * 0.9**y))

    def _key(self, window: Any, key: int, scan: int, action: int, mods: int) -> None:
        if key == self.glfw.KEY_ESCAPE and action == self.glfw.PRESS:
            self.glfw.set_window_should_close(window, True)

    def is_running(self) -> bool:
        return not self.glfw.window_should_close(self.window)

    def show(self, seconds: float, lookat: Any) -> bool:
        """Follow a measured body and allow the viewer to orbit with the mouse."""
        glfw, mj = self.glfw, self.mj
        glfw.poll_events()
        if not self.is_running():
            return False
        x, y = glfw.get_cursor_pos(self.window)
        if glfw.get_mouse_button(self.window, glfw.MOUSE_BUTTON_LEFT):
            self.camera.azimuth += (x - self._cursor[0]) * 0.3
            self.camera.elevation = max(
                -89, min(89, self.camera.elevation + (y - self._cursor[1]) * 0.3)
            )
        self._cursor = x, y
        self.data.time = seconds
        self.camera.lookat[:] = lookat
        mj.mj_forward(self.model, self.data)
        mj.mjv_updateScene(
            self.model,
            self.data,
            self.options,
            None,
            self.camera,
            mj.mjtCatBit.mjCAT_ALL,
            self.scene,
        )
        viewport = mj.MjrRect(0, 0, *glfw.get_framebuffer_size(self.window))
        mj.mjr_render(viewport, self.scene, self.renderer)
        glfw.swap_buffers(self.window)
        if self.start is None:
            self.start = monotonic() - seconds
        sleep(max(0.0, self.start + seconds - monotonic()))
        return True

    def close(self) -> None:
        """Release OpenGL while this window still owns the current context."""
        if self.renderer is not None:
            self.renderer.free()
        self.glfw.make_context_current(self.previous)
        self.glfw.destroy_window(self.window)
