import numpy as np
from button_native_goal import _home


def validate_swap(states, spec):
    roles = spec["roles"]
    shapes = np.asarray([[r["objects"][uid][0] for uid in roles] for r in states])
    origin = shapes[0, ::-1]
    difference = np.linalg.norm(shapes[:, :, :2, 3] - origin[None, :, :2, 3], axis=-1)
    world = np.einsum(
        "nij,tnjk->tnik", origin[:, :3, :3].transpose(0, 2, 1), shapes[:, :, :3, :3]
    )
    angle = np.rad2deg(
        np.arccos(np.clip((np.trace(world, axis1=2, axis2=3) - 1) / 2, -1, 1))
    )
    reset, home = _home(states)
    height = shapes[:, :, 2, 3] - shapes[0:1, :, 2, 3]
    lifted = height > 0.045
    at_destination = (difference < 0.028) & (angle < 16) & (np.abs(height) < 0.013)
    simultaneous = np.flatnonzero(lifted.all(axis=1))
    red_first = (
        np.flatnonzero(
            at_destination[:, 0]
            & lifted[:, 1]
            & (np.arange(len(states)) > simultaneous[0])
        )
        if len(simultaneous)
        else np.empty(0, dtype=int)
    )
    valid = reset & at_destination.all(axis=1)
    steps = np.flatnonzero(valid)
    physical_success = bool(len(red_first) and valid[-1] and steps[0] > red_first[0])
    return {
        "original_benchmark_achieved_before_cap": bool(
            physical_success and steps[0] <= spec["control_step_limit"]
        ),
        "control_step_limit": spec["control_step_limit"],
        "source_first_success_step": int(steps[0]) if physical_success else None,
        "verification_contract": "concurrent_lift_then_red_setdown_then_blue_setdown_and_park",
        "terminal_physical_success": physical_success,
        "first_physical_success_step": int(steps[0]) if physical_success else None,
        "first_simultaneous_lift_step": (
            int(simultaneous[0]) if len(simultaneous) else None
        ),
        "first_red_setdown_with_blue_held_step": (
            int(red_first[0]) if len(red_first) else None
        ),
        "terminal_swap_position_error_m": difference[-1].tolist(),
        "terminal_swap_angle_error_degrees": angle[-1].tolist(),
        "terminal_arm_reset": home,
    }
