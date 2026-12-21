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

"""Configure the Sphinx documentation builder."""

from __future__ import annotations

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import gc
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sphinx.application import Sphinx
    from sphinx.builders import Builder

os.environ.setdefault(
    "AZURE_OPENAI_ENDPOINT", "https://mock-endpoint.openai.azure.com/"
)
os.environ.setdefault("AZURE_OPENAI_API_KEY", "mock-api-key-for-docs-build")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


project = "EmbodiChain"
copyright = "2021-2026, The EmbodiChain Project Developers"
author = "The EmbodiChain Project Developers"

# Read version from VERSION file if it exists
with open(os.path.join(os.path.dirname(__file__), "..", "..", "VERSION")) as f:
    full_version = f.read().strip()
    version = ".".join(full_version.split(".")[:3])


# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration


extensions = [
    "architecture_sphinx",
    "task_catalog_sphinx",
    "robot_catalog_sphinx",
    "autodocsumm",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "sphinx.ext.viewcode",
    "sphinx_autodoc_typehints",  # optional, shows type hints
    "sphinx_design",
    "sphinxcontrib.mermaid",
    "myst_parser",  # if you prefer Markdown pages
    "sphinx_copybutton",
]
# Napoleon settings if using Google/NumPy docstring style:
napoleon_google_docstring = True
napoleon_numpy_docstring = True

autodoc_typehints = "signature"
autodoc_class_signature = "separated"
# generate autosummary even if no references
autosummary_generate = True
autosummary_generate_overwrite = False
# default autodoc settings
autodoc_default_options = {
    "autosummary": True,
}

# If using MyST and writing .md API stubs:
myst_enable_extensions = ["colon_fence", "deflist", "html_admonition"]
myst_heading_anchors = 4
myst_fence_as_directive = ["mermaid"]


templates_path = ["_templates"]
# The homepage and robot categories already include these source files; _static holds assets, not pages.
exclude_patterns = ["introduction.rst", "resources/robot/*/*.md", "_static"]


# -- Version selector sidebar ---------------------------------------------------
html_sidebars = {
    "**": [
        "navbar-logo.html",
        "versioning.html",
        "search-field.html",
        "sbt-sidebar-nav.html",
    ]
}


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_book_theme"
html_logo = "../../assets/imgs/embodichain-mark.svg"
html_favicon = "_static/favicon.ico"
html_static_path = ["_static", "../../examples/learning/dagger/streaming/_static"]
html_css_files = ["sidebar.css", "tutorials/recordings.css"]
html_extra_path = ["labs"]
# Don't include version-redirect.js automatically - we add it manually to root
html_js_files = []

# Configure HTML base URL for better local previewing
# Use empty string to use relative paths from the build directory
html_baseurl = ""

# Keep published URLs working after documentation reorganizations.
doc_redirects = {
    "introduction": "index",
    "tutorial/simulation/panda_arm": "tutorial/robotics/robot",
    "tutorial/basics/control": "tutorial/robotics/control",
    "tutorial/basics/reach": "tutorial/robotics/reach",
    "features/neural_dynamics": "resources/models/neural_dynamics/index",
    "resources/models/policy_models": "resources/models/policy/index",
    "resources/models/nmg": "resources/models/policy/nmg",
    "features/neural_dynamics/nerd": "resources/models/neural_dynamics/nerd",
    "features/neural_dynamics/rwm": "resources/models/neural_dynamics/rwm",
    "features/neural_dynamics/lewm": "resources/models/neural_dynamics/lewm",
    "features/neural_dynamics/rigidformer": "resources/models/neural_dynamics/rigidformer",
    "features/neural_dynamics/worldparticle": "resources/models/neural_dynamics/worldparticle",
    "features/interaction/index": "overview/sim/visualization/index",
    "features/interaction/window": "overview/sim/visualization/window",
    "features/interaction/gizmo": "overview/sim/visualization/gizmo",
    "features/interaction/preview_asset": "guides/preview_asset",
    "overview/sim/viser_visualization": "overview/sim/visualization/viser",
    "overview/sim/sim_soft_object": "overview/sim/sim_volume_deformable_object",
    "overview/sim/sim_cloth": "overview/sim/sim_surface_deformable_object",
    "resources/robot/anymal_c": "resources/robot/anybotics/anymal_c",
    "resources/robot/microduck": "resources/robot/pollen_robotics/microduck",
    "resources/robot/unitree_g1": "resources/robot/unitree/g1",
    "resources/robot/unitree_go1": "resources/robot/unitree/go1",
    "resources/robot/unitree_go2": "resources/robot/unitree/go2",
    "resources/robot/unitree/h1": "resources/robot/unitree/h1_2",
    "resources/robot/unitree_h1_2": "resources/robot/unitree/h1_2",
    "resources/robot/cobotmagic": "resources/robot/agilex/cobotmagic",
    "resources/robot/arx5": "resources/robot/arx/arx5",
    "resources/robot/dexforce_w1": "resources/robot/dexforce/w1",
    "resources/robot/flexiv_rizon4s": "resources/robot/flexiv/rizon4s",
    "resources/robot/franka_panda": "resources/robot/franka/panda",
    "resources/robot/so101": "resources/robot/the_robot_studio/so101",
    "resources/robot/tianji_marvin": "resources/robot/tianji/marvin",
    "resources/robot/ur_robot": "resources/robot/universal_robots/ur_robot",
    "resources/robot/aloha_mini": "resources/robot/alohamini/aloha_mini",
    "overview/rl/algorithm": "overview/rl/model_free#rl-model-free-algorithms",
    "overview/rl/config": "tutorial/rl#rl-training-config",
    "overview/rl/train_script": "tutorial/rl#rl-training-launch",
    "overview/rl/multi_gpu": "tutorial/rl#rl-training-multi-gpu",
    "overview/rl/buffer": "api_reference/embodichain/embodichain.learning.rl.buffer#rollout-layout",
    "overview/rl/models": "api_reference/embodichain/embodichain.learning.rl.policies#policy-and-component-api",
    "overview/rl/trainer": "api_reference/embodichain/embodichain.learning.rl.utils#trainer-utilities",
    "overview/rl/locomotion": "resources/task/locomotion/velocity",
    "overview/rl/dexterous": "resources/task/manipulation/dexterous",
}
doc_redirect_anchors = {
    "overview/rl/algorithm": {
        "apg": "overview/rl/model_based#rl-apg-variants",
        "apg-actor-critic": "overview/rl/model_based#rl-apg-variants",
        "differentiable-rollout-modes": "overview/rl/model_based#rl-apg-variants",
        "basealgorithm": "api_reference/embodichain/embodichain.learning.rl.algo",
        "config-classes": "api_reference/embodichain/embodichain.learning.rl.algo",
        "code-example": "api_reference/embodichain/embodichain.learning.rl.algo",
        "extension-notes": "api_reference/embodichain/embodichain.learning.rl.algo",
    },
    "overview/rl/config": {
        "ppo-training-options": "api_reference/embodichain/embodichain.learning.rl.algo#ppo-training-options",
    },
    "overview/rl/train_script": {
        "argument-parsing": "guides/cli#train-rl",
    },
    "overview/rl/models": {
        "mlp": "api_reference/embodichain/embodichain.learning.models",
    },
    "overview/rl/trainer": {
        "differentiabletrainer": "api_reference/embodichain/embodichain.learning.rl#differentiable-trainer",
    },
    "overview/rl/locomotion": {
        "locomotion-rl-tasks": "resources/task/locomotion/velocity",
    },
}
# Resolve older short URLs in one hop, including model pages now inside a category.
from robot_catalog_sphinx import robot_redirects

_robot_targets = robot_redirects()
doc_redirects = {
    name: _robot_targets.get(target, target) for name, target in doc_redirects.items()
}
doc_redirects.update(_robot_targets)
doc_redirect_anchors["resources/robot/agilex/piper_x"] = {
    "agx-two-finger-gripper": "resources/robot/end-effectors#robot-agilex-agx-gripper",
}
doc_redirect_anchors["resources/robot/agilex/cobotmagic_gripper"] = {
    "v70": "resources/robot/end-effectors#robot-cobotmagic-v70",
}
html_additional_pages = {
    old_docname: "doc_redirect.html" for old_docname in doc_redirects
}

# HTML context for better path handling
html_context = {
    "github_user": "dexforce",
    "github_repo": "EmbodiChain",
    "github_version": "main",
    "doc_path": "docs/source",
    "doc_redirects": doc_redirects,
    "doc_redirect_anchors": doc_redirect_anchors,
}

html_theme_options = {
    "logo": {"text": f"{project} Docs"},
    "show_toc_level": 2,
    "show_navbar_depth": 1,
    "max_navbar_depth": 4,
    "collapse_navbar": False,
}


def _freeze_build_inputs(app: Sphinx, builder: Builder) -> None:
    # Autodoc imports and the parsed environment live until the build ends.
    # Keep them out of repeated full collections while rendering hundreds of
    # source pages. Newly allocated per-page cycles still get collected.
    if builder.format != "html":
        return
    gc.collect()
    gc.freeze()
    app.connect("build-finished", lambda app, error: gc.unfreeze())


def setup(app: Sphinx) -> None:
    """Limit garbage collection overhead during CI HTML builds.

    Args:
        app: Sphinx application for this build.
    """
    if "ci" in app.tags:
        app.connect("write-started", _freeze_build_inputs)
