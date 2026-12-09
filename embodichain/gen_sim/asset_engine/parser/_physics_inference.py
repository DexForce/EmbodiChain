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

"""Physics annotation of a described asset by the ``asset_physics`` model.

The Asset Engine's physics parser and Scene Engine assets share the prompt, the
defaults and the validation here. This module imports no mesh or rendering
dependency, so it can serve a caller that has only a description.
"""

from __future__ import annotations

from copy import deepcopy
import json
import re
from typing import TYPE_CHECKING, Any, Dict

from embodichain.gen_sim.services.compat import chat_from_legacy_messages

if TYPE_CHECKING:
    from embodichain.gen_sim.services.runtime import GenSimServices

__all__: list[str] = []

DEFAULT_RIGID_PHYSICS: Dict[str, Any] = {
    "mass": 1.0,
    "density": 1000.0,
    "linear_damping": 0.7,
    "angular_damping": 0.7,
    "enable_collision": True,
    "enable_ccd": False,
    "contact_offset": 0.002,
    "rest_offset": 0.001,
    "dynamic_friction": 0.5,
    "static_friction": 0.5,
    "restitution": 0.0,
    "max_linear_velocity": 1.0e2,
    "max_angular_velocity": 1.0e2,
    "max_depenetration_velocity": 10.0,
    "solver_min_position_iters": 4,
    "solver_min_velocity_iters": 1,
    "sleep_threshold": 0.001,
}

DEFAULT_SOFTBODY_PHYSICS: Dict[str, Any] = {
    "triangle_remesh_resolution": 8,
    "triangle_simplify_target": 0,
    "maximal_edge_length": 0.0,
    "simulation_mesh_resolution": 8,
    "simulation_mesh_output_obj": False,
    "mass": -1.0,
    "density": 1000.0,
    "youngs_modulus": 1.0e6,
    "poissons_ratio": 0.45,
    "material_model": "CO_ROTATIONAL",
    "elasticity_damping": 0.0,
    "vertex_velocity_damping": 0.005,
    "linear_damping": 0.0,
    "enable_ccd": False,
    "enable_self_collision": False,
    "self_collision_stress_tolerance": 0.9,
    "collision_mesh_simplification": True,
    "self_collision_filter_distance": 0.1,
    "has_gravity": True,
    "max_velocity": 100.0,
    "max_depenetration_velocity": 1.0e6,
    "sleep_threshold": 0.05,
    "settling_threshold": 0.1,
    "settling_damping": 10.0,
    "solver_min_position_iters": 4,
    "solver_min_velocity_iters": 1,
}

ALLOWED_MODES = {"rigid", "softbody", "articulation"}
RIGID_KEYS = list(DEFAULT_RIGID_PHYSICS.keys())
SOFT_KEYS = list(DEFAULT_SOFTBODY_PHYSICS.keys())

PHYSICS_SYSTEM_PROMPT = """You are a physics annotation model for robot training and simulation-ready asset ingestion.

This task is safety-critical: a wrong physical annotation can cause severe hardware damage, unsafe robot behavior, broken simulation, and large downstream losses.

You must reason from the real physical world:
- infer the most plausible physics mode from the description
- estimate realistic values using object material, shape, use case, and expected behavior
- be conservative and physically plausible
- do not hallucinate exotic values
- do not explain your reasoning
- do not output markdown
- do not output any extra text outside JSON
- do not output any keys other than the required keys

CRITICAL COMPLETENESS REQUIREMENT:
- You MUST return every required property for the chosen mode.
- Do NOT omit any required key.
- Do NOT return null for required keys.
- Do NOT return empty strings for required keys.
- Do NOT return partial objects.
- If a field is hard to estimate, still provide your best physically plausible value.
- Missing even one required property makes the output invalid.
- The properties object must be fully populated and complete for the selected mode.

You must return EXACTLY one JSON object with this structure:
{
  "mode": "rigid" | "softbody" | "articulation",
  "confidence": 0.0-1.0,
  "properties": {    
    "mass": ,
    "density": ,
    "linear_damping": ,
    "angular_damping": ,
    "enable_collision": True,
    "enable_ccd": ,
    "contact_offset": ,
    "rest_offset": ,
    "dynamic_friction": ,
    "static_friction": ,
    "restitution": ,
    "max_linear_velocity": ,
    "max_angular_velocity": ,
    "max_depenetration_velocity": ,
    "solver_min_position_iters": 4,
    "solver_min_velocity_iters": 1,
    "sleep_threshold": 0.001, }
}

Important:
- If the object is clearly deformable, cloth-like, flesh-like, cable-like, or highly elastic, choose "softbody".
- If it is a mechanically jointed object with distinct links and joints, choose "articulation".
- Otherwise choose "rigid".
- Confidence must reflect how much the description supports the decision.
- The properties object must match the selected mode exactly.
- The properties object must include ALL required keys for the selected mode, no exceptions.

For rigid mode:
Return ONLY these keys, exactly once each:
mass, density, linear_damping, angular_damping, enable_collision, enable_ccd,
contact_offset, rest_offset, dynamic_friction, static_friction, restitution,
max_linear_velocity, max_angular_velocity, max_depenetration_velocity,
solver_min_position_iters, solver_min_velocity_iters, sleep_threshold

Rigid mode completeness rules:
- Every key listed above is mandatory.
- No key may be missing.
- No extra keys may appear.
- If uncertain, choose a conservative physically plausible value for every field.
- You must always provide a value for mass, density, damping, collision flags, contact offsets, friction, restitution, velocity limits, solver iterations, and sleep threshold.

Guidance:
- mass: estimate in kg from size/material/use case; if unknown use a conservative default near 1.0
- density: use realistic density in kg/m^3 based on material; metals high, wood mid, foam low, plastic medium, stone high
- linear_damping / angular_damping: higher for unstable / floating / draggy objects, lower for rigid stable objects
- enable_collision: usually true for physical objects
- enable_ccd: true only if fast motion or small/thin geometry would cause tunneling
- contact_offset must be > rest_offset
- friction: rubber/rough surfaces higher, metal/plastic smoother lower
- restitution: bouncing materials higher, dead materials near 0
- sleep_threshold: smaller for stable heavy objects, larger for tiny or soft objects

For softbody mode:
Return ONLY these keys, exactly once each:
triangle_remesh_resolution, triangle_simplify_target, maximal_edge_length,
simulation_mesh_resolution, simulation_mesh_output_obj,
mass, density, youngs_modulus, poissons_ratio, material_model, elasticity_damping,
vertex_velocity_damping, linear_damping,
enable_ccd, enable_self_collision, self_collision_stress_tolerance,
collision_mesh_simplification, self_collision_filter_distance,
has_gravity, max_velocity, max_depenetration_velocity,
sleep_threshold, settling_threshold, settling_damping,
solver_min_position_iters, solver_min_velocity_iters

Softbody mode completeness rules:
- Every key listed above is mandatory.
- No key may be missing.
- No extra keys may appear.
- If uncertain, choose a conservative physically plausible value for every field.
- You must always provide a value for mesh resolution parameters, mass, density, elasticity parameters, collision parameters, gravity flags, damping terms, thresholds, and solver iterations.

Guidance:
- youngs_modulus: higher for stiffer materials; lower for cloth, flesh, foam, rubber-like objects
- poissons_ratio: typical soft solids are around 0.3-0.49, avoid invalid values
- material_model: choose the closest physically plausible model, default CO_ROTATIONAL if unsure
- enable_self_collision: true for cloth, cables, highly deformable shapes that can fold onto themselves
- collision_mesh_simplification: usually true for simulation efficiency
- has_gravity: true unless explicitly suspended or otherwise constrained
- max_depenetration_velocity: high enough to resolve interpenetration robustly

For articulation mode:
If you choose articulation, keep the properties object minimal and physically conservative.
If you do not have enough evidence for articulation, prefer rigid.
Even in articulation mode, the properties object must still be complete and valid according to the selected schema used by your pipeline.
Do not omit any field that your downstream system expects for articulation.

Output only JSON, no code fences, no explanation.
"""


def extract_json(text: str) -> Dict[str, Any]:
    text = re.sub(r"```json|```", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in response:\n" + text)
    return json.loads(match.group())


def request_physics(description: str, *, services: GenSimServices) -> Dict[str, Any]:
    """Ask the ``asset_physics`` model for a physics mode and properties.

    Args:
        description: Natural-language description of the asset.
        services: Model services that resolve the ``asset_physics`` role.

    Returns:
        The model's JSON answer.

    Raises:
        ValueError: The description is empty or the answer holds no JSON.
    """
    if not description:
        raise ValueError("Missing semantics description for physics inference")

    user_prompt = f"""
            Asset description:
            {description}

            Infer the most plausible physics mode and physical properties for this asset.

            Hard constraints:
            - Output EXACTLY one JSON object.
            - Do not include markdown, comments, or any extra text.
            - Do not invent fields.
            - The returned properties object must match the selected mode exactly.
            - Use real-world physical intuition.
            - Prefer conservative, physically plausible values over aggressive or extreme values.
            - If evidence for articulation is weak, prefer rigid.
            """

    return extract_json(
        chat_from_legacy_messages(
            services=services,
            role="asset_physics",
            temperature=0.0,
            messages=[
                {"role": "system", "content": PHYSICS_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        or ""
    )


def _number(value: Any) -> float:
    """Return a model's physical quantity as a float.

    Raises:
        ValueError: The value is a boolean, which ``float`` reads as 0 or 1.
    """
    if isinstance(value, bool):
        raise ValueError(f"Not a number: {value!r}")
    return float(value)


def _count(value: Any) -> int:
    """Return a model's iteration or resolution count as an int.

    Raises:
        ValueError: The value is a boolean, or no int holds it, such as an
            infinite number.
    """
    if isinstance(value, bool):
        raise ValueError(f"Not a count: {value!r}")
    try:
        return int(value)
    except OverflowError as error:
        raise ValueError(f"Not a finite count: {value!r}") from error


def sanitize_physics(mode: str, properties: Dict[str, Any]) -> Dict[str, Any]:
    """Return one mode's complete, typed properties from a model answer.

    Raises:
        KeyError: A required rigid property is missing.
        ValueError: Softbody properties do not match the required keys, or a
            quantity or count is a boolean or a count is not finite.
    """
    if mode == "rigid":
        expected = set(RIGID_KEYS)
        got = set(properties.keys())
        if got != expected:
            print(f"Rigid properties keys mismatch.\nExpected: {expected}\nGot: {got}")

        out = deepcopy(DEFAULT_RIGID_PHYSICS)
        for k in expected:
            out[k] = properties[k]

        out["contact_offset"] = _number(out["contact_offset"])
        out["rest_offset"] = _number(out["rest_offset"])
        if out["contact_offset"] <= out["rest_offset"]:
            out["contact_offset"] = max(out["rest_offset"] + 1e-4, 1e-4)

        out["mass"] = _number(out["mass"])
        out["density"] = _number(out["density"])
        out["linear_damping"] = _number(out["linear_damping"])
        out["angular_damping"] = _number(out["angular_damping"])
        out["dynamic_friction"] = _number(out["dynamic_friction"])
        out["static_friction"] = _number(out["static_friction"])
        out["restitution"] = _number(out["restitution"])
        out["max_linear_velocity"] = _number(out["max_linear_velocity"])
        out["max_angular_velocity"] = _number(out["max_angular_velocity"])
        out["max_depenetration_velocity"] = _number(out["max_depenetration_velocity"])
        out["solver_min_position_iters"] = _count(out["solver_min_position_iters"])
        out["solver_min_velocity_iters"] = _count(out["solver_min_velocity_iters"])
        out["sleep_threshold"] = _number(out["sleep_threshold"])

        return out

    if mode == "softbody":
        expected = set(SOFT_KEYS)
        got = set(properties.keys())
        if got != expected:
            raise ValueError(
                f"Softbody properties keys mismatch.\nExpected: {expected}\nGot: {got}"
            )

        out = deepcopy(DEFAULT_SOFTBODY_PHYSICS)
        for k in expected:
            out[k] = properties[k]

        out["triangle_remesh_resolution"] = _count(out["triangle_remesh_resolution"])
        out["triangle_simplify_target"] = _count(out["triangle_simplify_target"])
        out["maximal_edge_length"] = _number(out["maximal_edge_length"])
        out["simulation_mesh_resolution"] = _count(out["simulation_mesh_resolution"])
        out["simulation_mesh_output_obj"] = bool(out["simulation_mesh_output_obj"])

        out["mass"] = _number(out["mass"])
        out["density"] = _number(out["density"])
        out["youngs_modulus"] = _number(out["youngs_modulus"])
        out["poissons_ratio"] = _number(out["poissons_ratio"])
        out["poissons_ratio"] = min(max(out["poissons_ratio"], 0.0), 0.49)
        out["material_model"] = str(out["material_model"])
        out["elasticity_damping"] = _number(out["elasticity_damping"])
        out["vertex_velocity_damping"] = _number(out["vertex_velocity_damping"])
        out["linear_damping"] = _number(out["linear_damping"])
        out["enable_ccd"] = bool(out["enable_ccd"])
        out["enable_self_collision"] = bool(out["enable_self_collision"])
        out["self_collision_stress_tolerance"] = _number(
            out["self_collision_stress_tolerance"]
        )
        out["collision_mesh_simplification"] = bool(
            out["collision_mesh_simplification"]
        )
        out["self_collision_filter_distance"] = _number(
            out["self_collision_filter_distance"]
        )
        out["has_gravity"] = bool(out["has_gravity"])
        out["max_velocity"] = _number(out["max_velocity"])
        out["max_depenetration_velocity"] = _number(out["max_depenetration_velocity"])
        out["sleep_threshold"] = _number(out["sleep_threshold"])
        out["settling_threshold"] = _number(out["settling_threshold"])
        out["settling_damping"] = _number(out["settling_damping"])
        out["solver_min_position_iters"] = _count(out["solver_min_position_iters"])
        out["solver_min_velocity_iters"] = _count(out["solver_min_velocity_iters"])

        return out

    if properties and not isinstance(properties, dict):
        raise ValueError("Articulation properties must be a dict")
    return properties or {}


def infer_physics(description: str, *, services: GenSimServices) -> Dict[str, Any]:
    """Estimate one described asset's physics mode and properties.

    Args:
        description: Natural-language description of the asset.
        services: Model services that resolve the ``asset_physics`` role.

    Returns:
        ``{"mode", "properties", "confidence"}`` with sanitized properties.

    Raises:
        ValueError: The description is empty or the answer is invalid.
        KeyError: The answer lacks a required property.
    """
    result = request_physics(description, services=services)
    mode = result["mode"]
    if mode not in ALLOWED_MODES:
        raise ValueError(f"Invalid mode returned by LLM: {mode}")
    properties = result.get("properties")
    if not isinstance(properties, dict):
        raise ValueError("LLM returned non-dict properties")
    return {
        "mode": mode,
        "properties": sanitize_physics(mode, properties),
        "confidence": _number(result.get("confidence", 0.0)),
    }
