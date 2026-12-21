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

"""Video-selected, object-free atomic motion reconstruction command."""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "FitInputs": "_pipeline",
    "fit_recording": "_pipeline",
    "fit_episode": "_episode",
    "load_annotation_inputs": "_bundle",
    "export_run_task": "_export",
    "prepare_scene_collision": "_collision",
    "resolve_scene_path": "_collision",
}

__all__ = [
    "FitInputs",
    "fit_recording",
    "fit_episode",
    "load_annotation_inputs",
    "export_run_task",
    "prepare_scene_collision",
    "resolve_scene_path",
]


def __getattr__(name: str) -> object:
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
