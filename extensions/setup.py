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

"""Pair the official extensions with the SDK from the same release."""

from __future__ import annotations

from pathlib import Path

from setuptools import setup

_ROOT = Path(__file__).resolve().parent
_VERSION = (_ROOT / "VERSION").read_text(encoding="utf-8").strip()

setup(
    version=_VERSION,
    install_requires=[
        f"embodichain[learning]=={_VERSION}",
        *(_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines(),
    ],
)
