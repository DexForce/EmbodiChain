# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Print the content pins for a worker configuration."""

from __future__ import annotations

import argparse
import json

from ._recipe import configuration, inputs

__all__: list[str] = []

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker_config")
    args = parser.parse_args()
    _, pins, _ = inputs(configuration({"worker_config": args.worker_config}))
    print(json.dumps(pins, indent=2))
