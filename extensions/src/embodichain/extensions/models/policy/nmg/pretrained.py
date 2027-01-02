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

"""Alias to ``gs_world.motion.nmg.pretrained`` keeping zero-Torch discovery."""

from __future__ import annotations

import sys

from gs_world.motion.nmg import pretrained as _gs_pretrained

# Bind this module name directly to the canonical gs-world-core pretrained
# catalog module so monkeypatches and cache lookups share a single source of
# truth without importing Torch or any inference backend.
sys.modules[__name__] = _gs_pretrained
