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

"""Present a native DexSim camera without recreating the scene in another engine."""

from __future__ import annotations

import math
from time import monotonic, sleep
from typing import Any

import numpy as np

__all__: list[str] = []


class SceneViewer:
    """A synchronous desktop window for a live RGB camera and an optional orbit offset."""

    def __init__(self, width: int, height: int) -> None:
        import glfw
        from OpenGL import GL

        self.glfw = glfw
        self.gl = GL
        self.zoom = 1.0
        self.yaw = self.pitch = 0.0
        self.start: float | None = None
        if not glfw.init():
            raise RuntimeError(
                "Cannot initialize GLFW. Use --headless without a desktop."
            )
        self.previous = glfw.get_current_context()
        self.window = glfw.create_window(
            width, height, "EmbodiChain Playground", None, None
        )
        if not self.window:
            raise RuntimeError("Cannot open the Playground window. Use --headless.")
        try:
            glfw.make_context_current(self.window)
            glfw.swap_interval(1)
            glfw.set_scroll_callback(self.window, self._zoom)
            glfw.set_key_callback(self.window, self._key)
            self._cursor = glfw.get_cursor_pos(self.window)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        except BaseException:
            self.close()
            raise

    def _zoom(self, window: Any, x: float, y: float) -> None:
        self.zoom = max(0.2, min(5.0, self.zoom * 0.9**y))

    def _key(self, window: Any, key: int, scan: int, action: int, mods: int) -> None:
        if key == self.glfw.KEY_ESCAPE and action == self.glfw.PRESS:
            self.glfw.set_window_should_close(window, True)

    def is_running(self) -> bool:
        return not self.glfw.window_should_close(self.window)

    def poll(self) -> bool:
        """Handle input on the window's creator thread."""
        glfw = self.glfw
        glfw.poll_events()
        x, y = glfw.get_cursor_pos(self.window)
        if glfw.get_mouse_button(self.window, glfw.MOUSE_BUTTON_LEFT):
            self.yaw += (x - self._cursor[0]) * 0.005
            self.pitch += (y - self._cursor[1]) * 0.005
        self._cursor = x, y
        return self.is_running()

    def eye(self, eye: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Keep the authored camera rail until the user orbits or zooms."""
        if self.yaw == self.pitch == 0 and self.zoom == 1:
            return eye
        x, y, z = eye - target
        az = math.atan2(y, x) + self.yaw
        el = max(-1.55, min(1.55, math.atan2(z, math.hypot(x, y)) + self.pitch))
        radius = math.hypot(x, y, z) * self.zoom
        return target + radius * np.array(
            [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
        )

    def show(self, seconds: float, rgb: np.ndarray) -> None:
        """Blit the camera's top-down image, preserving aspect on resize."""
        gl, glfw = self.gl, self.glfw
        width, height = glfw.get_framebuffer_size(self.window)
        if not width or not height:
            return
        h, w, _ = rgb.shape
        scale = min(width / w, height / h)
        gl.glViewport(0, 0, width, height)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        gl.glWindowPos2i(
            round((width - w * scale) / 2), round((height + h * scale) / 2)
        )
        gl.glPixelZoom(scale, -scale)
        gl.glDrawPixels(w, h, gl.GL_RGB, gl.GL_UNSIGNED_BYTE, np.ascontiguousarray(rgb))
        glfw.swap_buffers(self.window)
        if self.start is None:
            self.start = monotonic() - seconds
        sleep(max(0.0, self.start + seconds - monotonic()))

    def close(self) -> None:
        self.glfw.make_context_current(self.previous)
        self.glfw.destroy_window(self.window)
