import os
import sys
from pathlib import Path

import embodichain

output = Path(sys.argv[1])
sys.path.insert(
    0,
    str(
        Path(embodichain.__file__).resolve().parents[1]
        / "examples/learning/policy_evaluation"
    ),
)
from prepare_resources import prepare_resources

prepare_resources(output / "cache")
os.environ["ANYMAL_C_EXAMPLE_CACHE"] = str(output / "cache")
from export_spec import main

main([str(output / "anymal_c_velocity.policy.yaml")])
