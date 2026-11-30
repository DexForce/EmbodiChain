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

"""Compatibility notice for the relocated editing workbench."""

from __future__ import annotations

from collections.abc import Sequence

__all__: list[str] = []


def main(argv: Sequence[str] | None = None) -> int:
    print(
        "The interactive workbench now ships in DexEChain. "
        "Run dexechain-annotate-trajectory with the same arguments. "
        "Saved annotation JSON and portable bundles can be reused. "
        "For headless fitting, run embodichain fit-trajectory --help."
    )
    return 0 if argv is not None and "--help" in argv else 2
