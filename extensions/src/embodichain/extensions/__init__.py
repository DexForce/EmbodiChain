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

"""Official extensions distributed in the optional EmbodiChain extension wheel."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from embodichain import __version__ as _core_version

__all__: list[str] = []

try:
    _version = version("embodichain-extensions")
except PackageNotFoundError:
    pass  # Source-only tools can inspect the checkout without installing it.
else:
    if _core_version not in ("unknown", _version):
        raise ImportError(
            f"embodichain-extensions {_version} requires embodichain {_version}, "
            f"found {_core_version}. Reinstall both with "
            "'python -m pip install -e . -e ./extensions' from the repository root."
        )
