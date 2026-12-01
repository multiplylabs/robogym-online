# SPDX-License-Identifier: Apache-2.0
"""Build the browser app for the ``g1_force_v3`` force-control policy family (mjswan).

Packages a G1 MuJoCo model, a reference clip, and one of the family's exported
``unified_pipeline.onnx`` checkpoints into a static site that runs the policy client-side
(MuJoCo-WASM + onnxruntime-web). This is the browser counterpart of the desktop run

    pixi run -e sim2sim robojudo-force-track --onnx-path <compiled_models> --motion-file <clip.pt>

and it is driven off the same contract file: everything shape- or order-bearing (joint and body
order, the future-step window, PD gains, control rate) is read from ``unified_pipeline.yaml``
rather than restated, so pointing ``--onnx-dir`` at a different checkpoint in the family is the
whole configuration.

**Compensation mode.** The mode flag is pinned to COMP and the force dial to zero, which makes the
four ``hand_force.x_priv_*`` inputs exactly the reference pose (see ``terms.py``). The load the
policy rejects is the viewer's own: mjswan writes mouse drags into ``xfrc_applied``. Exertion needs
the deploy-side whole-body-IK brace to run in the browser, which is not this build.

Usage::

    python build_app.py --onnx-dir /home/seahorse/Checkpoints/g1_force_v3/student/student_v2/compiled_models
    python build_app.py --serve          # build and serve on localhost
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import hashlib
import os
import re
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np
import onnx
import yaml

import mjswan
from mjswan.envs.mdp.actions import JointPositionActionCfg
from mjswan.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjswan.trace_env import build_single_entity_trace_env

sys.path.insert(0, str(Path(__file__).resolve().parent))
import terms  # noqa: E402
from convert_motion import convert  # noqa: E402
from scene import (  # noqa: E402
    DEFAULT_MJCF,
    DEFAULT_MOTION,
    DEFAULT_ONNX_DIR,
    SLOPE_BODY_NAMES,
    STABILITY_BODY_NAMES,
    build_spec,
    load_contract,
)

HERE = Path(__file__).resolve().parent


def _proprio_history(contract: dict) -> int:
    """Proprioception history depth, read from the contract's ``historical_*`` input shapes.

    Not a constant: two students of the same robot can be trained with different history, and this
    one is the difference between tracking and falling over on the spot -- the graph takes whatever
    it is given, so a wrong depth is silently the wrong observation rather than an error. The
    terrain student wants 25 frames where the force policy wants 8.
    """
    depths = {
        int(entry["shape"][1])
        for entry in contract["policy_inputs"]
        if entry["name"].startswith("historical_")
    }
    if len(depths) != 1:
        raise ValueError(f"contract's historical inputs disagree on history depth: {sorted(depths)}")
    return depths.pop()


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------


def onnx_input_shapes(model: onnx.ModelProto) -> dict[str, list[int]]:
    """Each graph input's declared shape, batch pinned to 1.

    The browser's observation groups produce flat buffers; these are what the runtime
    reinterprets them as. Read off the model so a re-export cannot silently disagree.
    """
    shapes: dict[str, list[int]] = {}
    for value in model.graph.input:
        dims = [d.dim_value if d.dim_value > 0 else 1 for d in value.type.tensor_type.shape.dim]
        shapes[value.name] = dims
    return shapes


def check_contract(model: onnx.ModelProto, contract: dict, mj_model: mujoco.MjModel) -> None:
    """Fail the build on any disagreement between the ONNX, the contract and the model.

    Every mismatch this catches is one that would otherwise produce a robot that *almost*
    tracks -- a reordered body, a joint permutation -- rather than an error.
    """
    graph_inputs = [v.name for v in model.graph.input]
    declared = list(contract["_runtime"]["onnx_in_names"])
    if graph_inputs != declared:
        raise ValueError(
            f"ONNX inputs disagree with the contract.\n  graph: {graph_inputs}\n  yaml:  {declared}"
        )

    body_names = list(contract["body_names"])
    joint_names = list(contract["joint_names"])
    model_bodies = [mj_model.body(i).name for i in range(1, mj_model.nbody)]
    model_joints = [
        mj_model.joint(i).name
        for i in range(mj_model.njnt)
        if mj_model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE
    ]
    # The scene's own props compile after the robot, so the expectation is the contract's bodies
    # *then* those -- which is what keeps every robot body at the index its observations read.
    expected = body_names + list(SLOPE_BODY_NAMES)
    if model_bodies not in (expected, expected + list(STABILITY_BODY_NAMES)):
        raise ValueError(
            "MJCF body order does not match the contract's `body_names`.\n"
            f"  model: {model_bodies}\n  yaml:  {body_names}"
        )
    if model_joints != joint_names:
        raise ValueError(
            "MJCF joint order does not match the contract's `joint_names`.\n"
            f"  model: {model_joints}\n  yaml:  {joint_names}"
        )
    if mj_model.nu != len(joint_names):
        raise ValueError(f"model has {mj_model.nu} actuators for {len(joint_names)} joints")


# ---------------------------------------------------------------------------
# Scene
def observation_groups(contract: dict, exert: bool) -> dict[str, ObservationGroupCfg]:
    """One group per ONNX input, keyed by input name.

    A group is mjswan's unit of ONNX-input plumbing, so a 25-input graph is 25 groups -- most
    holding a single shape-preserving term. Terms that read nothing off the env are baked to
    constants at build time and cost no graph at all.
    """
    anchor = int(contract["robot"]["anchor_body_index"])
    n_dofs = int(contract["robot"]["num_dofs"])
    history = _proprio_history(contract)
    anchor_cfg = terms.SceneEntityCfg(
        name="robot",
        body_names=(contract["robot"]["anchor_body_name"],),
    )

    def group(key: str, func, params=None, history: int | None = None) -> ObservationGroupCfg:
        # The term is named after the group: a group with per-term history does not fuse, and
        # that path names its traced graph after the TERM -- so a shared name silently has one
        # group's graph overwrite another's, leaving them all reading the last field traced.
        cfg = ObservationGroupCfg(
            terms={key: ObservationTermCfg(func=func, params=params or {})},
        )
        if history is not None:
            cfg.history_length = history
        return cfg

    proprio = {
        "dof_pos": (terms.dof_pos, {}),
        "dof_vel": (terms.dof_vel, {}),
        "anchor_rot": (terms.anchor_rot, {"asset_cfg": anchor_cfg}),
        "root_local_ang_vel": (terms.root_local_ang_vel, {}),
    }

    groups: dict[str, ObservationGroupCfg] = {}
    for name, (func, params) in proprio.items():
        groups[f"current_{name}"] = group(f"current_{name}", func, params)
        # The same term stacked by the runtime: newest-first, primed from the current frame
        # on reset -- which is how the runner seeds its own buffers.
        groups[f"historical_{name}"] = group(f"historical_{name}", func, params, history=history)

    # The policy's own output history. `prev_action` is the runtime's stored action vector, which
    # for this policy is the absolute joint target (see `out_keys` in build()).
    from mjlab.envs.mdp import observations as mjlab_obs

    groups["historical_processed_actions"] = group(
        "historical_processed_actions", mjlab_obs.last_action, history=history
    )

    mimic = {
        "mimic_future_dof_pos": (terms.future_dof_pos, {}),
        "mimic_future_dof_vel": (terms.future_dof_vel, {}),
        "mimic_future_pos": (terms.future_pos, {}),
        "mimic_future_rot": (terms.future_rot, {}),
        "mimic_future_anchor_pos": (terms.future_anchor_pos, {"anchor_index": anchor}),
        "mimic_future_anchor_rot": (terms.future_anchor_rot, {"anchor_index": anchor}),
        "mimic_ref_state_rigid_body_pos": (terms.ref_state_body_pos, {}),
        "mimic_ref_state_rigid_body_rot": (terms.ref_state_body_rot, {}),
    }
    for name, (func, params) in mimic.items():
        groups[name] = group(name, func, params)

    if exert:
        groups["hand_force_x_priv_bodies"] = group("hand_force_x_priv_bodies", terms.x_priv_bodies)
        groups["hand_force_x_priv_rot"] = group("hand_force_x_priv_rot", terms.x_priv_rot)
    else:
        groups["hand_force_x_priv_bodies"] = group("hand_force_x_priv_bodies", terms.ref_state_body_pos)
        groups["hand_force_x_priv_rot"] = group("hand_force_x_priv_rot", terms.ref_state_body_rot)

    # The brace-fed block. With exert enabled these read the brace graph, which emits the
    # compensation values itself when the command is zero -- one path for both modes. With it
    # disabled they are the compensation constants, which is what the graph would have produced.
    if exert:
        for name, func in (
            ("hand_force_dof_priv_delta", terms.dof_priv_delta),
            ("hand_force_xpriv_anchor_pos_delta", terms.xpriv_anchor_pos_delta),
            ("hand_force_xpriv_anchor_rot_delta", terms.xpriv_anchor_rot_delta),
            ("task_mode_mode_onehot", terms.mode_onehot),
            ("task_mode_force_cmd_eff", terms.force_cmd_eff),
            ("task_mode_torque_cmd_eff", terms.torque_cmd_eff),
        ):
            groups[name] = group(name, func)
    else:
        groups["hand_force_dof_priv_delta"] = group(
            "hand_force_dof_priv_delta", terms.dof_priv_delta_const, {"num_dofs": n_dofs}
        )
        groups["hand_force_xpriv_anchor_pos_delta"] = group(
            "hand_force_xpriv_anchor_pos_delta", terms.xpriv_anchor_pos_delta_const
        )
        groups["hand_force_xpriv_anchor_rot_delta"] = group(
            "hand_force_xpriv_anchor_rot_delta", terms.xpriv_anchor_rot_delta_const
        )
        groups["task_mode_mode_onehot"] = group(
            "task_mode_mode_onehot", terms.mode_onehot_const, {"mode": terms.MODE_COMP}
        )
        groups["task_mode_force_cmd_eff"] = group("task_mode_force_cmd_eff", terms.force_cmd_eff_const)
        # The wrench checkpoints' second command channel. Zero without a brace to command it, which
        # is what compensation means; only the wrench contracts declare it at all.
        groups["task_mode_torque_cmd_eff"] = group(
            "task_mode_torque_cmd_eff", terms.torque_cmd_eff_const
        )

    groups["initial_noise"] = group("initial_noise", terms.initial_noise, {"num_dofs": n_dofs})
    # Only what this graph asks for. The blocks above are the force policy's full 25-input set; a
    # policy trained without force -- the terrain student, which takes 12 -- shares every term it
    # does use, so the difference between them is which inputs their contracts declare, not
    # different plumbing. `check_contract` has already established that the declaration matches
    # the graph.
    declared = set(contract["_runtime"]["onnx_in_names"])
    return {name: cfg for name, cfg in groups.items() if name in declared}


# Per-hand cap the compensation teacher was trained against (`tasks/force_comp/control.py`:
# `abs_max_force`). The summed two-hand backstop there is 40 N, so both hands at full deflection
# is deliberately outside the trained envelope -- which is a useful thing to be able to try.
_HAND_FORCE_MAX_N = 25.0
_HAND_FORCE_TOTAL_MAX_N = 40.0

# Metres of arrow per newton. 25 N -> 0.5 m, about a forearm.
_FORCE_ARROW_SCALE = 0.02


def hand_force_command(contract: dict) -> tuple[mjswan.CommandTermConfig, dict]:
    """The disturbance interface: a slider per hand per axis, plus the arrows that show it.

    Returns the command and the ``external_wrench`` block that applies it.

    **Frame.** World, matching training: `tasks/force_comp/control.py` samples a direction on the
    sphere and writes the force straight into `xfrc_applied` in world coordinates, so a
    world-frame dial is exactly what the policy saw. It also means the arrow can be drawn
    directly from the slider values, with no frame conversion between the dial and the picture.

    **What is not reproduced.** Training applied the equivalent wrench `(F, r x F)` for a randomly
    offset application point, adding the wrist moment a real contact produces; this applies pure
    force at the hand origin, i.e. the zero-lever-arm case. The magnitude there also swept a
    triangle wave under a pose-feasible ceiling rather than being held constant, so a slider parked
    at 25 N is a harsher, more sustained load than any single training step.
    """
    hands = [
        ("left", contract["robot"]["body_names"].index("left_rubber_hand"), (0.95, 0.45, 0.15, 0.9)),
        ("right", contract["robot"]["body_names"].index("right_rubber_hand"), (0.25, 0.70, 0.85, 0.9)),
    ]

    inputs: list = []
    targets: list[dict] = []
    viz: list[dict] = []
    for side, body_index, color in hands:
        axes = [f"{side}_f{axis}" for axis in "xyz"]
        for axis, name in zip("XYZ", axes, strict=True):
            inputs.append(
                mjswan.SliderConfig(
                    name=name,
                    label=f"Load on {side} hand {axis} (N)",
                    range=(-_HAND_FORCE_MAX_N, _HAND_FORCE_MAX_N),
                    default=0.0,
                    step=0.5,
                )
            )
        targets.append({"body": contract["robot"]["body_names"][body_index], "axes": axes})
        # The arrow starts at the hand and points along the applied force. `origin` picks that
        # body's three components out of the entity-wide position field; `vector` reads the same
        # slider values the wrench applier does, so the picture cannot disagree with the physics.
        # A zero force gives a zero-length arrow, which the renderer hides -- so no separate
        # on/off control is needed, and a visible arrow always means a real load.
        base = body_index * 3
        viz.append(
            {
                "shape": "arrow",
                "color": list(color),
                "width": 0.012,
                "origin": {
                    "entity": "robot",
                    "field": "body_link_pos_w",
                    "components": [base, base + 1, base + 2],
                },
                "vector": {
                    "state": "command",
                    "components": [len(viz) * 3, len(viz) * 3 + 1, len(viz) * 3 + 2],
                    "scale": _FORCE_ARROW_SCALE,
                },
            }
        )

    command = mjswan.CommandTermConfig(
        term_name="UiCommand",
        ui=mjswan.CommandUiConfig(inputs=inputs),
        viz=viz,
    )
    return command, {"command_name": "hand_force", "targets": targets}


# Exert ceiling from the checkpoint's own hand_force config (`max_force`), read at build time.
_EXERT_MAX_N = 9.0
# The force-only dial: ``[exert, fx_L, fy_L, fz_L, fx_R, fy_R, fz_R]``.
_FORCE_DIAL_WIDTH = 7

# Where the brace graph lands inside the scene's asset directory. `graphRefs` discovers any `onnx`
# string under `commands`, so referencing it here is all the runtime needs to fetch it.
_BRACE_REF = "command/brace.onnx"
# The wrench student's own brace, beside the force student's. One graph per checkpoint, because a
# brace IS the checkpoint's construction -- its endpoint stiffnesses, its caps, its lead constants.
_WRENCH_BRACE_REF = "command/brace_wrench.onnx"


def exert_dial_command(max_torque: float | None = None) -> mjswan.CommandTermConfig:
    """The operator's exertion controls: a mode switch and a force vector per hand.

    The vector is in the **torso-yaw frame**, which is how training defines the command
    (``constant_force_xyz``): yaw-invariant, so ``+x`` is the robot's own forward wherever it
    happens to be facing, and the dial keeps its meaning as the clip turns. The same three axes as
    the compensation sliders above, so the two halves of the panel read alike -- the difference is
    that these are a force the robot *produces*, not one applied to it.

    Declaration order IS the vector the brace graph reads (`UiCommand.getCommand` emits sliders and
    checkboxes in order), so this must stay in step with `brace_export.make_dial`:
    ``[exert, fx_L, fy_L, fz_L, fx_R, fy_R, fz_R]``, and on a wrench checkpoint the per-hand
    moments after them, ``[tx_L, ty_L, tz_L, tx_R, ty_R, tz_R]`` in N.m.

    ``max_torque`` is the checkpoint's own ceiling; passing none says this checkpoint has no moment
    channel and leaves the dial the width it was.
    """
    inputs: list = [
        mjswan.CheckboxConfig(
            name="exert",
            label="Exert force (off: compensate the load above)",
            default=False,
        )
    ]
    for side in ("left", "right"):
        for axis in ("x", "y", "z"):
            inputs.append(
                mjswan.SliderConfig(
                    name=f"{side}_f{axis}",
                    label=f"{side.capitalize()} hand push {axis.upper()} (N)",
                    range=(-_EXERT_MAX_N, _EXERT_MAX_N),
                    default=0.0,
                    step=0.25,
                    enabled_when="exert",
                )
            )
    if max_torque:
        # A moment, not a force: the hand twists about the axis rather than pushing along it. Same
        # torso-yaw frame and the same mode fade, so the two halves of the wrench read alike.
        for side in ("left", "right"):
            for axis in ("x", "y", "z"):
                inputs.append(
                    mjswan.SliderConfig(
                        name=f"{side}_t{axis}",
                        label=f"{side.capitalize()} hand twist {axis.upper()} (N\u00b7m)",
                        range=(-max_torque, max_torque),
                        default=0.0,
                        step=max_torque / 20.0,
                        enabled_when="exert",
                    )
                )
    return mjswan.ui_command(inputs)


def _find_hand_force_cfg(node):
    """The ``hand_force`` control block anywhere in a resolved training config.

    Located by the flag only that block carries rather than by path, because the path differs
    between recipes. Same rule the deploy-side estimator uses.
    """
    if isinstance(node, dict):
        if "publish_full_xpriv_goal" in node:
            return node
        for value in node.values():
            found = _find_hand_force_cfg(value)
            if found is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_hand_force_cfg(value)
            if found is not None:
                return found
    return None


def load_hand_force_cfg(onnx_dir: Path) -> dict:
    """The checkpoint's ``hand_force`` block -- the contact constants the browser must match."""
    with (onnx_dir.parent / "resolved_configs_inference.yaml").open() as f:
        cfg = _find_hand_force_cfg(yaml.safe_load(f))
    if cfg is None:
        raise ValueError(f"no hand_force config beside {onnx_dir}")
    return cfg


def hand_spring_config(contract: dict, hf: dict, control_dt: float) -> dict:
    """The virtual contact the exertion policy pushes against.

    Exertion is not a passive arm lead: training anchors a Kelvin-Voigt contact at the *reference*
    hand, and the reaction is what loads the body and makes a force exist at all. Its constants come
    from the checkpoint rather than being restated here, so the browser's contact is the one the
    policy was trained against (`constant_force_via_spring` in the sim inference path).
    """

    def _b(key: str, default: bool = False) -> bool:
        return str(hf.get(key, default)).strip().lower() == "true"

    body_names = list(contract["body_names"])
    hands = ["left_rubber_hand", "right_rubber_hand"]
    return {
        "command_name": "brace",
        "anchor_body": contract["robot"]["anchor_body_name"],
        "targets": [{"body": name, "hand": i} for i, name in enumerate(hands)],
        "max_lead": float(hf.get("max_lead", 0.15)),
        "smooth_beta": float(hf.get("smooth_contact_beta", 120.0)) if _b("smooth_contact") else 0.0,
        "two_sided": _b("two_sided_spring"),
        "damping": _b("contact_damping"),
        "dt": control_dt,
        "damper_vel_ema_alpha": float(hf.get("damper_vel_ema_alpha", 0.3)),
        "gauge": True,
    }


# Pitch range for the drop-in slope, in degrees, and how far ahead of the robot it starts. The
# browser term carries the same defaults; stating them here keeps the build the single place they
# are chosen.
_SLOPE_ANGLE_DEG = (6.0, 10.0)
_SLOPE_LEAD_M = 3.0

# What the operator may steer with on the ramp. See the note where it is declared.
_TERRAIN_STYLES = ("walk",)
# What the operator may steer with on flat ground: the gaits that stay upright and keep moving. The
# generator's boxing, dancing and shuffling styles are left out of the demo. Declared on the page
# rather than removed from the generator, so the same server can keep serving other clients.
_FLAT_STYLES = ("walk", "slow_walk", "stealth", "object_carrying")
# The wrench page uses explicitly selected gaits at their tested planner speeds.
# Normal walk's threshold-driven gait changes are unnecessary in this palette.
_WRENCH_STYLES = ("stealth", "slow_walk", "object_carrying", "careful")
# The dropdown label for the wrench student. The checkpoint under assets/compiled_models_wrench is
# g1_wrench_v6, and the contract carries no name of its own, so the version is stated here.
_WRENCH_POLICY_NAME = "Wrench student v6 (force + terrain)"


def slope_command(default_on: bool = True) -> mjswan.CommandTermConfig:
    """The operator's terrain control: one toggle that puts a ramp in the robot's path.

    Up, across a flat top, and down the far side. The pitch is redrawn on every placement rather
    than fixed, so the same toggle is a fresh test each time -- and it is placed relative to
    wherever the robot has walked to, not to the origin, which is the only placement that stays
    useful once a live stream has been steering for a while.

    ``default_on`` is how the policy carrying it means the control. On the slope-only student the
    ramp is the point, so it is there from the start; on a policy that does force on flat ground
    *and* terrain it is one of two things to try, so the operator drops it in.
    """
    return mjswan.CommandTermConfig(
        term_name="SlopeTerrain",
        params={"angle_range_deg": list(_SLOPE_ANGLE_DEG), "lead_m": _SLOPE_LEAD_M},
        ui=mjswan.CommandUiConfig(
            inputs=[
                mjswan.CheckboxConfig(
                    name="enabled",
                    label="Slope ahead",
                    # On with the policy that can climb it. The two are one feature: this control
                    # exists to park the ramp and get flat ground back, not to put a flat-ground
                    # policy on a hill.
                    default=default_on,
                )
            ]
        ),
    )


def brace_command(
    contract: dict, brace_path: Path, ref: str = _BRACE_REF, dial_width: int | None = None
) -> mjswan.CommandTermConfig:
    """The x_priv brace graph, run as a stateful command term.

    Every graph output is a *state field*: the runtime holds each under its own name, serves it to
    the observation terms as a ``{command, field}`` slot, and feeds the matching ``prev_<name>`` back
    next step. So the cross-step state (the lead filter, the balance EMA, the IK warm start, the mode
    fade) and the published goal ride one mechanism.

    The fields are read **from the graph** rather than listed here. A field the graph emits but the
    config omits is not an error anywhere: the runtime simply never stores it, every consumer reads
    the init value forever, and the feature silently does nothing -- which is exactly how the force
    gauge came to draw nothing at all. Deriving them makes that impossible.

    Rate limiting is the runtime's: ``OnnxCommand.update`` skips while a run is in flight rather than
    queueing, so the brace runs as fast as it can and the last goal is held in between. That is what
    the quasi-static construction licenses -- the brace is broadcast across the whole lookahead
    horizon with reference velocities held.
    """
    n_dofs = len(contract["joint_names"])
    steps = len(contract["motion"]["future_step_indices"])
    n_bodies = len(contract["body_names"])

    # Non-zero starts. Everything else begins at zero, which is what "no brace yet" means.
    inits = {
        # Identity, not zeros: the goal builder right-multiplies the reference anchor rotation by
        # this, so a null quaternion would annihilate the whole block.
        "xpriv_anchor_rot_delta": [0.0, 0.0, 0.0, 1.0],
        "mode_onehot": [0.0, 1.0],  # start in COMP, which is what a zero dial means
        "mode": [1.0],
        "bal_ema": [1.0],
        # No NaN here (not valid JSON); `seeded` is the flag that selects the solver's sentinel.
        "seeded": [0.0],
    }

    graph = onnx.load(str(brace_path)).graph
    # The dial's width is the graph's, not a constant: a wrench brace takes the moment sliders too,
    # and a slot declared narrower than the graph's input feeds it a truncated command. When the
    # installed graph is narrowed to the force dial (see `narrow_dial`), the caller says so.
    if dial_width is None:
        dial_width = next(
            (
                int(v.type.tensor_type.shape.dim[-1].dim_value)
                for v in graph.input
                if v.name == "dial"
            ),
            7,
        )
    state_fields = []
    for value in graph.output:
        name = value.name.removeprefix("next_")
        shape = [d.dim_value if d.dim_value > 0 else 1 for d in value.type.tensor_type.shape.dim]
        spec = {"name": name, "shape": shape, "dtype": "float32"}
        if name in inits:
            spec["init"] = inits[name]
        state_fields.append(spec)

    return mjswan.CommandTermConfig(
        term_name="OnnxCommand",
        params={
            "onnx": ref,
            # The runtime wants one field nominated as "the command"; the effective force is the
            # only one that reads as a command value.
            "command_field": "force_cmd_eff",
            "rand_dim": 0,
            # The brace has nothing to resample -- it is driven entirely by the clip and the dial --
            # so the timer is pushed out of the way rather than left to fire.
            "resampling_time_range": [1.0e9, 1.0e9],
            "state_fields": state_fields,
            "input_slots": [
                {
                    "command": "motion",
                    "field": "ref_body_pos_w",
                    "input": "ref_pos_window",
                    "shape": [1, steps, n_bodies, 3],
                },
                {
                    "command": "motion",
                    "field": "ref_body_quat_w",
                    "input": "ref_rot_window",
                    "shape": [1, steps, n_bodies, 4],
                },
                {"command": "exert", "field": "command", "input": "dial", "shape": [1, dial_width]},
            ],
            "debug_vis": False,
            # The force-adjusted goal as a red copy of the robot, posed from the brace's own
            # `x_priv_bodies`/`x_priv_rot` -- so what is drawn is the pose the policy is actually
            # being asked for, not a redrawing of the dial. Beside mjswan's green reference ghost
            # and the robot itself the three read as: where the clip says, where the force says,
            # where the robot got to. At zero command the red sits exactly on the green, which is
            # the degeneracy `x_priv == x_ref` made visible.
            "ghost": {
                "pos_field": "x_priv_bodies",
                "quat_field": "x_priv_rot",
                "color": [0.85, 0.16, 0.16],
                "opacity": 0.45,
            },
        },
    )


class _BraceStandIn:
    """Trace-time stand-in for the brace command: shapes only, values neutral."""

    def __init__(self, n_bodies: int, n_dofs: int, n_hands: int = 2):
        import torch

        self.dof_priv_delta = torch.zeros(1, n_dofs)
        self.xpriv_anchor_pos_delta = torch.zeros(1, 3)
        self.xpriv_anchor_rot_delta = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        self.x_priv_bodies = torch.zeros(1, n_bodies, 3)
        self.x_priv_rot = torch.zeros(1, n_bodies, 4)
        self.x_priv_rot[..., 3] = 1.0
        self.force_cmd_eff = torch.zeros(1, n_hands, 3)
        self.torque_cmd_eff = torch.zeros(1, n_hands, 3)
        self.mode_onehot = torch.tensor([[0.0, 1.0]])


def _write_io_keys(contract: dict, out_dir: Path, name: str = "policy_io_keys.json") -> Path:
    """Write the policy JSON carrying the graph's io keys, and return its path.

    The runtime maps io keys onto the graph's inputs and outputs **positionally**, and drives the
    robot with the output it knows as ``action``. This graph's action-bearing output is its
    *second* -- ``joint_pos_targets``, the absolute PD target the RoboJuDo runner uses
    (``ort_out[1]``), not the raw residual in slot 0 -- so ``action`` is placed in that slot and
    the others keep their own names and go unread. Naming the inputs likewise keys them to the
    observation groups.
    """
    out_names = list(contract["_runtime"]["onnx_out_names"])
    if out_names[:2] != ["actions", "joint_pos_targets"]:
        raise ValueError(
            "expected the graph's first two outputs to be (actions, joint_pos_targets); "
            f"got {out_names}. The action slot below would drive the wrong tensor."
        )
    out_keys = ["residual_action", "action", *out_names[2:]]

    payload = {
        "in_keys": list(contract["_runtime"]["onnx_in_names"]),
        "out_keys": out_keys,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_text(json.dumps(payload, indent=2))
    return path


def build(
    onnx_dir: Path,
    motion_pt: Path,
    mjcf: Path,
    motion_index: int,
    output: Path,
    exert: bool,
    brace: Path,
    base_path: str,
    stream: str | None = None,
    slope_onnx_dir: Path | None = None,
    wrench_onnx_dir: Path | None = None,
    wrench_brace: Path | None = None,
    wrench_only: bool = False,
    half_weights: bool = False,
    torque: bool = False,
) -> mjswan.Builder:
    """Assemble the scene and its policies.

    ``wrench_only`` ships the wrench student as the scene's one policy: the scene is sized off its
    contract (``onnx_dir`` is then that checkpoint), and neither the force student nor the slope
    student is added. One checkpoint that does force, moment and terrain is the page the demo
    wants, and a dropdown with one entry is clearer than three that overlap.
    """
    if wrench_only:
        if wrench_onnx_dir is None:
            raise ValueError("--wrench-only needs --wrench-onnx-dir")
        onnx_dir = wrench_onnx_dir
    contract = load_contract(onnx_dir)
    model = onnx.load(str(onnx_dir / "unified_pipeline.onnx"), load_external_data=True)

    joint_names = list(contract["joint_names"])
    body_names = list(contract["body_names"])
    control_dt = float(contract["timing"]["control_dt"])
    physics_dt = float(contract["timing"]["physics_dt"])
    future_steps = [int(s) for s in contract["motion"]["future_step_indices"]]

    spec = build_spec(mjcf, physics_dt, stability_objects=True)
    check_contract(model, contract, spec.compile())
    if half_weights:
        halve_weights(model)

    # The reference clip, resampled so one clip frame is one control step -- which is what makes
    # a `future_step_indices` offset mean the same thing it meant in training.
    #
    # An already-converted `.npz` is taken as-is. A ProtoMotions motion library is hundreds of
    # megabytes and holds hundreds of clips; converting the one we play is a thousandth of that, so
    # the repo carries the clip rather than the library.
    clip_path = output.parent / f"{motion_pt.stem}_{motion_index}.npz"
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    if motion_pt.suffix == ".npz":
        clip_path = motion_pt
    else:
        clip_path.write_bytes(
            convert(
                motion_pt,
                motion_index=motion_index,
                target_fps=1.0 / control_dt,
                body_names=body_names,
            )
        )

    # The pose the robot holds before the first inference: the clip's first frame, so the
    # action history is seeded with a real reference rather than a zero pose.
    first_frame_dof = np.load(clip_path)["joint_pos"][0].astype(float).tolist()

    # A project site is served from a subpath (`/<repo>/`), and the bundle's asset URLs are baked
    # at build time -- so a default of "/" deploys a page that loads nothing.
    builder = mjswan.Builder(base_path=base_path)
    project = builder.add_project(name="BRACE")
    scene = project.add_scene(name="Unitree G1", spec=spec, control_dt=control_dt)
    scene.set_trace_env(
        build_single_entity_trace_env(
            lambda: build_spec(mjcf, physics_dt),
            commands={
                "motion": _MotionWindowStandIn(len(future_steps), len(joint_names), len(body_names)),
                **(
                    {"brace": _BraceStandIn(len(body_names), len(joint_names))} if exert else {}
                ),
            },
        )
    )
    # The clip walks, so the camera tracks the torso rather than sitting at a world point.
    scene.set_viewer(
        mjswan.ViewerConfig(
            lookat=(0.0, 0.0, 0.15),
            distance=3.4,
            elevation=-14,
            azimuth=45,
            origin_type=mjswan.ViewerConfig.OriginType.ASSET_BODY,
            body_name=contract["robot"]["anchor_body_name"],
        )
    )

    if wrench_only:
        add_wrench_policy(
            scene,
            wrench_onnx_dir,
            spec,
            clip_path,
            control_dt,
            first_frame_dof,
            output,
            stream,
            exert=exert and wrench_brace is not None,
            brace=wrench_brace,
            default=True,
            half_weights=half_weights,
            torque=torque,
        )
        return builder

    force_command, external_wrench = hand_force_command(contract)
    hand_spring = hand_spring_config(contract, load_hand_force_cfg(onnx_dir), control_dt)

    policy = scene.add_policy(
        name="Dual force student (compensation)",
        policy=model,
        commands={
            "motion": mjswan.CommandTermConfig(
                term_name="TrackingCommand",
                # The contract's future window, in control steps. The runner reads the *nearest*
                # future frame as the current reference, so index 0 doubles as `ref_state`.
                params={"time_steps": future_steps},
            ),
            "hand_force": force_command,
            # Order matters at reset: the brace reads the motion window, so the clip has to be
            # positioned first. mjswan resets terms in config order for exactly this reason.
            **(
                {"exert": exert_dial_command(), "brace": brace_command(contract, brace)}
                if exert
                else {}
            ),
        },
        observations=observation_groups(contract, exert),
        actions={
            # The graph emits absolute PD targets, so the action IS the target: no default-pose
            # offset and no residual scale.
            "joint_pos": JointPositionActionCfg(
                actuator_names=(".*",),
                scale=1.0,
                use_default_offset=False,
                stiffness=dict(zip(joint_names, contract["control"]["stiffness"], strict=True)),
                damping=dict(zip(joint_names, contract["control"]["damping"], strict=True)),
            )
        },
        config_path=str(_write_io_keys(contract, output.parent)),
        policy_joint_names=joint_names,
        default_joint_pos=first_frame_dof,
        policy_input_shapes=onnx_input_shapes(model),
        external_wrench=external_wrench,
        hand_spring=hand_spring if exert else None,
        # Absolute targets, so the pre-inference stored action is a pose, not zeros.
        initial_action=first_frame_dof,
        default=True,
    )
    policy.add_motion(
        name=f"{motion_pt.stem} #{motion_index}",
        source=str(clip_path),
        fps=1.0 / control_dt,
        anchor_body_name=contract["robot"]["anchor_body_name"],
        body_names=tuple(body_names),
        dataset_joint_names=joint_names,
        default=True,
        # With a stream configured the bundled clip is only what plays until the generator's first
        # frames arrive, at which point the browser switches to them and resets onto frame 0. The
        # clip still has to be here: it carries the body/joint manifest and gives the robot a
        # reference to track for the second or so the opening generation takes.
        metadata={"stream": {"styles": list(_FLAT_STYLES), **({"url": stream} if stream else {})}},
        # The default source advances the clip off the value the runtime passes the command
        # manager, which is `timestep * decimation` -- the control step. So it steps exactly one
        # clip frame per control step (the clip is resampled to 1/control_dt for that), it holds
        # while the sim is paused, and at the clip end it requests an episode reset so the robot
        # is re-placed on the reference. `time_source="sim"` instead derives the frame index from
        # absolute `mjData.time` and wraps it silently: no reset, so the robot keeps walking from
        # wherever it got to while the reference teleports back to the clip's origin, and the two
        # never re-align.
    )

    if slope_onnx_dir is not None:
        add_terrain_policy(
            scene, slope_onnx_dir, spec, clip_path, control_dt, first_frame_dof, output, stream
        )
    if wrench_onnx_dir is not None:
        add_wrench_policy(
            scene,
            wrench_onnx_dir,
            spec,
            clip_path,
            control_dt,
            first_frame_dof,
            output,
            stream,
            exert=exert and wrench_brace is not None,
            brace=wrench_brace,
            half_weights=half_weights,
            torque=torque,
        )
    return builder


def add_terrain_policy(
    scene,
    onnx_dir: Path,
    spec: mujoco.MjSpec,
    clip_path: Path,
    control_dt: float,
    first_frame_dof: list[float],
    output: Path,
    stream: str | None = None,
) -> None:
    """The slope-trained student, as a second policy on the same scene.

    It is a plain mimic tracker -- twelve inputs against the force policy's twenty-five, with no
    hand-force block and, more tellingly, no future root *position*: it tracks the reference's
    joints and the anchor's orientation and lets the base find its own height. That is what a
    policy has to do on a hill, where the flat-ground root height the force policy tracks is simply
    wrong.

    It shares the scene, which is only sound because the two contracts agree on everything the
    scene fixes -- physics timestep, control rate, joint and body order, gains. `check_contract`
    re-asserts that here rather than trusting it.

    The ramp lives on this policy alone. A control that could put the flat-ground policy on a slope
    would mostly demonstrate it falling over.
    """
    contract = load_contract(onnx_dir)
    model = onnx.load(str(onnx_dir / "unified_pipeline.onnx"), load_external_data=True)
    check_contract(model, contract, spec.compile())

    joint_names = list(contract["joint_names"])
    body_names = list(contract["body_names"])
    future_steps = [int(s) for s in contract["motion"]["future_step_indices"]]
    if float(contract["timing"]["control_dt"]) != control_dt:
        raise ValueError(
            "the terrain policy runs at a different control rate than the scene's: "
            f"{contract['timing']['control_dt']} vs {control_dt}"
        )

    policy = scene.add_policy(
        name="Slope student (terrain)",
        policy=model,
        commands={
            "motion": mjswan.CommandTermConfig(
                term_name="TrackingCommand",
                params={"time_steps": future_steps},
            ),
            "terrain": slope_command(),
        },
        observations=observation_groups(contract, exert=False),
        actions={
            "joint_pos": JointPositionActionCfg(
                actuator_names=(".*",),
                scale=1.0,
                use_default_offset=False,
                stiffness=dict(zip(joint_names, contract["control"]["stiffness"], strict=True)),
                damping=dict(zip(joint_names, contract["control"]["damping"], strict=True)),
            )
        },
        config_path=str(_write_io_keys(contract, output.parent, name="io_keys_slope.json")),
        policy_joint_names=joint_names,
        default_joint_pos=first_frame_dof,
        policy_input_shapes=onnx_input_shapes(model),
        initial_action=first_frame_dof,
    )
    policy.add_motion(
        name="reference",
        source=str(clip_path),
        fps=1.0 / control_dt,
        anchor_body_name=contract["robot"]["anchor_body_name"],
        body_names=tuple(body_names),
        dataset_joint_names=joint_names,
        default=True,
        # Walking only. The generator's other styles are gaits for flat ground -- boxing on the
        # spot, a zombie shuffle, a crouch -- and a ramp is not the place to find out how they
        # cope. One entry also means the browser asserts it on connect rather than inheriting
        # whatever style the last session left the generator on.
        #
        # Declared whether or not this build knows a generator's address. The deployed page is
        # built without one and reads it from a file beside itself at load, so a declaration made
        # conditional on `--stream` would ship every style to exactly the site that matters.
        metadata={
            "stream": {"styles": list(_TERRAIN_STYLES), **({"url": stream} if stream else {})}
        },
    )


def _max_torque(onnx_dir: Path) -> float:
    """The checkpoint's moment ceiling (``max_torque``), for the dial's range.

    Read rather than restated, like ``max_force``: a slider that runs past what the checkpoint was
    trained to take is a demo that falls over at the end of its travel.
    """
    return float(load_hand_force_cfg(onnx_dir).get("max_torque", 0.0))


def _check_wrench_brace(brace: Path, contract: dict) -> None:
    """Fail the build when the brace graph cannot feed the contract's moment channel.

    Wiring a force-only graph to a wrench policy is silent everywhere else: the runtime never
    stores a field the graph does not emit, so ``task_mode.torque_cmd_eff`` would read its init
    value forever and the twist half of the dial would do exactly nothing.
    """
    if "task_mode_torque_cmd_eff" not in set(contract["_runtime"]["onnx_in_names"]):
        return
    emitted = {v.name for v in onnx.load(str(brace)).graph.output}
    if "next_torque_cmd_eff" not in emitted:
        raise ValueError(
            f"{brace} is a force-only brace, but this checkpoint takes a moment command.\n"
            "Export its own:  pixi run -e sim2sim python projects/force_web/brace_export.py "
            "--checkpoint <ckpt dir> --output brace_wrench.onnx"
        )


def add_wrench_policy(
    scene,
    onnx_dir: Path,
    spec: mujoco.MjSpec,
    clip_path: Path,
    control_dt: float,
    first_frame_dof: list[float],
    output: Path,
    stream: str | None = None,
    exert: bool = False,
    brace: Path | None = None,
    default: bool = False,
    half_weights: bool = False,
    torque: bool = False,
) -> None:
    """The wrench student, as one more policy on the same scene.

    It is the force student's successor: the same braced-reference contract with a per-hand
    *moment* channel beside the force (``task_mode.torque_cmd_eff``), trained on terrain as well
    as flat ground. So it carries both of the other two policies' controls -- the hand-force
    sliders and the drop-in ramp -- where each of those carries one.

    The ramp starts parked here rather than in the robot's path: with a policy that does both,
    flat ground is the case the operator is more often after, and the toggle drops the slope in.

    With ``exert`` it also gets the exertion panel, off its OWN brace graph: a brace is the
    checkpoint's construction, not a shared utility, and this one's carries the angular twins the
    force student's has no notion of -- the moment dial, the twist lead, the hand-orientation
    target the IK takes. Passing the force student's graph here is caught rather than run.
    """
    contract = load_contract(onnx_dir)
    model = onnx.load(str(onnx_dir / "unified_pipeline.onnx"), load_external_data=True)
    check_contract(model, contract, spec.compile())
    if half_weights:
        halve_weights(model)
    if exert:
        if brace is None:
            raise ValueError("exert mode needs --wrench-brace: the wrench student's own graph")
        _check_wrench_brace(brace, contract)

    joint_names = list(contract["joint_names"])
    body_names = list(contract["body_names"])
    future_steps = [int(s) for s in contract["motion"]["future_step_indices"]]
    if float(contract["timing"]["control_dt"]) != control_dt:
        raise ValueError(
            "the wrench policy runs at a different control rate than the scene's: "
            f"{contract['timing']['control_dt']} vs {control_dt}"
        )

    force_command, external_wrench = hand_force_command(contract)

    policy = scene.add_policy(
        name=_WRENCH_POLICY_NAME,
        policy=model,
        commands={
            "motion": mjswan.CommandTermConfig(
                term_name="TrackingCommand",
                params={"time_steps": future_steps},
            ),
            "hand_force": force_command,
            "terrain": slope_command(default_on=False),
            # After the motion, as everywhere: the brace reads the reference window, so the clip
            # has to be positioned before it runs. mjswan resets terms in config order.
            # Without `torque` the moment dials are left off the panel and the installed graph's
            # dial is narrowed to the force vector (`narrow_dial`), so the moment command the
            # checkpoint reads is a constant zero: the demo is about force.
            **(
                {
                    "exert": exert_dial_command(max_torque=_max_torque(onnx_dir) if torque else None),
                    "brace": brace_command(
                        contract, brace, ref=_WRENCH_BRACE_REF, dial_width=None if torque else _FORCE_DIAL_WIDTH
                    ),
                }
                if exert
                else {}
            ),
        },
        observations=observation_groups(contract, exert=exert),
        actions={
            "joint_pos": JointPositionActionCfg(
                actuator_names=(".*",),
                scale=1.0,
                use_default_offset=False,
                stiffness=dict(zip(joint_names, contract["control"]["stiffness"], strict=True)),
                damping=dict(zip(joint_names, contract["control"]["damping"], strict=True)),
            )
        },
        config_path=str(_write_io_keys(contract, output.parent, name="io_keys_wrench.json")),
        policy_joint_names=joint_names,
        default_joint_pos=first_frame_dof,
        policy_input_shapes=onnx_input_shapes(model),
        external_wrench=external_wrench,
        hand_spring=(
            hand_spring_config(contract, load_hand_force_cfg(onnx_dir), control_dt) if exert else None
        ),
        initial_action=first_frame_dof,
        default=default,
    )
    policy.add_motion(
        name="reference",
        source=str(clip_path),
        fps=1.0 / control_dt,
        anchor_body_name=contract["robot"]["anchor_body_name"],
        body_names=tuple(body_names),
        dataset_joint_names=joint_names,
        default=True,
        # Validated with complete ramp crossings; the ramp remains an operator toggle.
        metadata={"stream": {"styles": list(_WRENCH_STYLES), **({"url": stream} if stream else {})}},
    )


def halve_weights(model: onnx.ModelProto, min_bytes: int = 65536) -> onnx.ModelProto:
    """Store the graph's large float32 weights as float16, each restored by a Cast at load.

    The policy is the page's biggest download, and float32 weights compress to nothing, so the
    only way to shrink them is to store fewer bits. A Cast back to float32 sits in front of every
    converted tensor, so the arithmetic is unchanged: the runtime folds those casts at session
    creation and runs the same float32 kernels on weights rounded to float16. Checked headless
    against the original on the same rollouts, the tracking error agrees to the third decimal.

    Small tensors stay float32 (they are free), as does anything float16 cannot hold.
    """
    graph = model.graph
    casts = []
    for tensor in list(graph.initializer):
        if tensor.data_type != onnx.TensorProto.FLOAT:
            continue
        array = onnx.numpy_helper.to_array(tensor)
        if array.nbytes < min_bytes or not np.isfinite(array).all() or np.abs(array).max() > 60000:
            continue
        half = onnx.numpy_helper.from_array(array.astype(np.float16), tensor.name + "__fp16")
        graph.initializer.remove(tensor)
        graph.initializer.append(half)
        casts.append(
            onnx.helper.make_node(
                "Cast", [half.name], [tensor.name], to=onnx.TensorProto.FLOAT, name="cast_" + half.name
            )
        )
    for node in reversed(casts):
        graph.node.insert(0, node)
    return model


# The runtime uses WebAssembly threads only when the page is cross-origin isolated, which takes
# two response headers that GitHub Pages cannot send; without them onnxruntime runs on one thread
# and MuJoCo on its unthreaded build, which is the difference between the deployed page and a local
# one. This worker (assets/isolation-worker.js, ours) adds the headers from inside the page.
_ISOLATION_WORKER = HERE.parent.parent / "assets" / "isolation-worker.js"


def install_isolation_worker(dist: Path, worker: Path = _ISOLATION_WORKER) -> None:
    """Copy the isolation worker beside the page and load it first thing in <head>."""
    if not worker.is_file():
        raise FileNotFoundError(f"isolation worker not found: {worker}")
    shutil.copy2(worker, dist / worker.name)
    index = dist / "index.html"
    html = index.read_text()
    tag = f'<script src="{worker.name}"></script>'
    if tag in html:
        return
    if "<head>" not in html:
        raise ValueError(f"{index} has no <head> to put the isolation worker in")
    index.write_text(html.replace("<head>", f"<head>\n    {tag}", 1))
    print(f"  isolation worker -> {dist / worker.name}")


@contextmanager
def browser_contact_source():
    """Bundle our training-compatible contact and gauge, restoring the dependency source."""
    core = Path(mjswan.__file__).parent / "template/src/core"
    source = HERE.parent.parent / "assets"
    targets = [core / "engine" / name for name in ("handSpringContact.ts", "externalWrench.ts")]
    targets += [core / "command" / name for name in ("TrackingCommand.ts", "referenceFrame.ts", "liveMotion.ts", "respawn.ts")]
    targets += [core / "onnx/slotReader.ts"]
    originals = {target: target.read_bytes() if target.exists() else None for target in targets}
    runtime = core / "engine/runtime.ts"
    runtime_original = runtime.read_bytes()
    slope = core / "command/slopeTerrain.ts"
    slope_original = slope.read_bytes()
    try:
        slope_source = slope_original.decode()
        reset_hook = '  reset(): void {\n'
        if reset_hook not in slope_source:
            raise RuntimeError("Slope reset hook changed; cannot preserve terrain on respawn")
        slope.write_text("import { pendingRespawn } from './respawn';\n" + slope_source.replace(
            reset_hook, reset_hook +
            '    const spawn=pendingRespawn();\n'
            '    if(spawn && this.context.mjData) {\n'
            '      this.context.mjData.mocap_pos.set(spawn.mocapPos);\n'
            '      this.context.mjData.mocap_quat.set(spawn.mocapQuat);\n'
            '      this.placementPending=false; return;\n'
            '    }\n', 1))
        disabled_drag = runtime_original.decode().replace("draggableBodyIds: this.dynamicBodyIds", "draggableBodyIds: new Set<number>()").replace("setDraggableBodyIds(this.dynamicBodyIds)", "setDraggableBodyIds(new Set<number>())")
        if disabled_drag == runtime_original.decode():
            raise RuntimeError("Viewer drag hook changed; cannot disable robot pulling")
        loop_hook = '      if (this.mjModel && this.mjData) {\n'
        if disabled_drag.count(loop_hook) != 1:
            raise RuntimeError("Simulation loop hook changed; cannot gate the live reference horizon")
        disabled_drag = disabled_drag.replace(loop_hook, loop_hook +
            "        const motion = this.commandManager.getTerm('motion') as {prepareStep?: () => boolean} | undefined;\n"
            "        if (motion?.prepareStep && !motion.prepareStep()) {\n"
            "          await new Promise(resolve => setTimeout(resolve, 20));\n"
            "          continue;\n"
            "        }\n", 1)
        sleep_hook = (
            "      if (sleepTime > 0) {\n"
            "        await new Promise((resolve) => setTimeout(resolve, sleepTime * 1000));\n"
            "      }"
        )
        if disabled_drag.count(sleep_hook) != 1:
            raise RuntimeError("Simulation pacing hook changed; cannot preserve browser task delivery")
        disabled_drag = disabled_drag.replace(sleep_hook,
            "      // Yield a browser task even when inference exceeds the frame budget.\n"
            "      // Socket and keyboard callbacks need more than a resolved-promise microtask.\n"
            "      await new Promise((resolve) => setTimeout(resolve, sleepTime * 1000));", 1)
        runtime.write_text(disabled_drag)
        for target in originals:
            target.write_bytes((source / target.name).read_bytes())
        yield
    finally:
        slope.write_bytes(slope_original)
        runtime.write_bytes(runtime_original)
        for target, original in originals.items():
            target.write_bytes(original) if original is not None else target.unlink()


def install_stream_pointer(dist: Path, source: Path) -> None:
    """Copy ``stream.json`` next to the built page, if the repo carries one.

    The page reads it at load to find a generator. It lives beside the page rather than inside the
    bundle so that moving the generator -- a restarted tunnel, a replaced machine -- costs a hundred
    bytes rather than a rebuild and a redeploy of an eighty-megabyte site.
    """
    if not source.is_file():
        return
    for page in dist.rglob("index.html"):
        target = page.parent / source.name
        shutil.copy2(source, target)
        print(f"  stream pointer -> {target}: {source.read_text().strip()}")


def install_brace_ui(dist: Path, contract: dict | None = None, mjcf: Path = DEFAULT_MJCF) -> None:
    """Add the BRACE presentation without changing the simulator's native controls."""
    source = HERE.parent.parent / "assets"
    version = hashlib.sha256(b"".join((source / name).read_bytes() for name in (
        "brace-ui.css", "brace-ui.js", "brace-forces.js", "brace-gym.js",
        "brace-equipment-plugin.js", "TrackingCommand.ts", "respawn.ts", "liveMotion.ts", "slotReader.ts",
    )) + Path(__file__).read_bytes()).hexdigest()[:12]
    for page in (dist / "index.html", dist / "main" / "index.html"):
        if not page.is_file():
            continue
        for name in ("brace-ui.css", "brace-ui.js", "brace-forces.js", "brace-gym.js"):
            shutil.copy2(source / name, page.parent / name)
        html = page.read_text()
        # Apply the native preference before React loads, preserving explicit user choices.
        reference_default = ('<script data-brace-reference-default>\n'
                             '{const u=new URL(location.href);if(!u.searchParams.has("ref")){u.searchParams.set("ref","1");history.replaceState(history.state,"",u);}}\n'
                             '</script>')
        if "data-brace-reference-default" in html:
            html = re.sub(r"<script data-brace-reference-default>.*?</script>", reference_default,
                          html, flags=re.DOTALL)
        else:
            html = html.replace("<head>", "<head>\n" + reference_default, 1)
        html = re.sub(r"<title>.*?</title>", "<title>BRACE · Interactive Demo</title>", html)
        # A new model and its controls must arrive together even in a previously cached tab.
        html = re.sub(r'<link[^>]*href="brace-ui\.css(?:\?[^"]*)?"[^>]*>\s*|'
                      r'<script[^>]*src="brace-(?:ui|forces|gym)\.js(?:\?[^"]*)?"[^>]*></script>\s*|'
                      r'<script data-brace-asset-version>.*?</script>\s*', '', html, flags=re.DOTALL)
        release = ('<script data-brace-asset-version>\n'
                   f'{{const v="{version}",nativeFetch=window.fetch.bind(window);'
                   'window.fetch=(input,init)=>{const u=new URL(input instanceof Request?input.url:String(input),document.baseURI);'
                   'if(u.origin===location.origin && /\\/assets\\/.*\\.(json|mjz)$/.test(u.pathname)){'
                   'u.searchParams.set("brace",v);return nativeFetch(input instanceof Request?new Request(u,input):u,init);}'
                   'return nativeFetch(input,init);};}\n</script>\n')
        tags = f'<link rel="stylesheet" href="brace-ui.css?v={version}">\n'
        tags += ''.join(f'<script src="{name}?v={version}" defer></script>\n'
                        for name in ("brace-ui.js", "brace-forces.js", "brace-gym.js"))
        html = html.replace("</head>", release + tags + "</head>", 1)
        page.write_text(html)
    from robogym_online.equipment import EQUIPMENT, payload_properties, solve_carry_pose

    if contract is None:
        contract = load_contract(source / "compiled_models_wrench")
    equipment_model = build_spec(mjcf, float(contract["timing"]["physics_dt"])).compile()
    catalog = {name: {**item, "payloads": payload_properties(name)} for name, item in EQUIPMENT.items()}
    for name, item in catalog.items():
        if name == "none":
            continue
        indices, angles, _ = solve_carry_pose(equipment_model, contract["joint_names"], name)
        item["arms"] = [{"joint": contract["joint_names"][i], "target": float(q),
                        "kp": float(contract["control"]["stiffness"][i])*3,
                        "kd": float(contract["control"]["damping"][i])*2}
                        for i, q in zip(indices, angles, strict=True)]
    for config_path in dist.rglob("config.json"):
        config = json.loads(config_path.read_text())
        if "projects" not in config:
            continue
        config.update(uses_custom_js=True, plugins=f"assets/brace-equipment-plugin.js?v={version}")
        config_path.write_text(json.dumps(config, indent=2))
        shutil.copy2(source / "brace-equipment-plugin.js", config_path.parent / "brace-equipment-plugin.js")
    for policy_path in dist.rglob("*.json"):
        if policy_path.name == "config.json":
            continue
        policy = json.loads(policy_path.read_text())
        if "commands" in policy and "in_keys" in policy:
            if "brace" in policy["commands"] and "exert" in policy["commands"]:
                ordered = {}
                for name, command in policy["commands"].items():
                    if name == "brace":
                        ordered["exertion_envelope"] = {"name": "ExertionEnvelope"}
                        for slot in command.get("input_slots", []):
                            if slot.get("input") == "dial":
                                slot["command"] = "exertion_envelope"
                    ordered[name] = command
                policy["commands"] = ordered
            policy["commands"]["gym_equipment"] = {"name": "GymEquipment", "catalog": catalog}
            policy_path.write_text(json.dumps(policy, indent=2))


def narrow_dial(model: onnx.ModelProto, width: int) -> onnx.ModelProto:
    """Give the brace a ``dial`` input of ``width`` values, zero-padding the rest inside the graph.

    A wrench brace takes the per-hand moments after the force vector. With the moment dials left
    off the panel the UI emits only the force dial, so the graph is given that narrower input and
    the moments it reads are a constant zero -- the value the student was trained to see whenever
    no moment is asked for. The original input is renamed and fed by a Concat, which the optimizer
    then folds with everything else.
    """
    graph = model.graph
    dial = next((v for v in graph.input if v.name == "dial"), None)
    if dial is None:
        return model
    dims = [d.dim_value for d in dial.type.tensor_type.shape.dim]
    full = dims[-1]
    if full <= width:
        return model
    wide = "dial_wide"
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == wide:
                raise ValueError(f"{wide!r} already exists in the brace graph")
            if name == "dial":
                node.input[i] = wide
    dial.name = "dial"
    dial.type.tensor_type.shape.dim[-1].dim_value = width
    zeros = onnx.numpy_helper.from_array(np.zeros((*dims[:-1], full - width), np.float32), "dial_moment_zeros")
    graph.initializer.append(zeros)
    graph.node.insert(
        0, onnx.helper.make_node("Concat", ["dial", zeros.name], [wide], axis=len(dims) - 1, name="dial_pad")
    )
    return model


def optimize_graph(source: Path, target: Path, max_passes: int = 4, dial_width: int | None = None) -> None:
    """Fold a brace graph down to what the browser has to compile.

    The TorchScript exporter leaves the unrolled IK full of shape arithmetic -- Shape, Gather,
    Expand, Where, ConstantOfShape chains that recompute, at run time, sizes that are constant --
    and the wrench brace came out at 55k nodes. onnxruntime has to walk all of them to create the
    session, which in the browser's WebAssembly is minutes on the main thread before the robot
    appears. Here the same runtime does that folding once, natively, at build time: shape
    inference with data propagation pins the sizes, and its basic (plain-ONNX, no fused ops)
    optimization level removes what then became constant, repeated until nothing more folds.
    Measured on the wrench brace: 55k nodes to 13k, session creation 13.5 s to 1.7 s natively,
    the page ready in 14 s instead of never -- and the outputs are checked to be identical.
    """
    import onnxruntime as ort
    from onnx import shape_inference

    model = onnx.load(str(source))
    before = _count_nodes(model.graph)
    if dial_width is not None:
        narrow_dial(model, dial_width)
    del model.graph.value_info[:]  # stale symbolic shapes from export; inference below redoes them
    model = shape_inference.infer_shapes(model, data_prop=True)
    current = target.with_suffix(".pass.onnx")
    onnx.save(model, str(current))
    nodes = before
    for _ in range(max_passes):
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = str(target)
        ort.InferenceSession(str(current), options, providers=["CPUExecutionProvider"])
        shutil.copy2(target, current)
        after = _count_nodes(onnx.load(str(target)).graph)
        if after >= nodes:
            break
        nodes = after
    current.unlink(missing_ok=True)
    _check_same_outputs(source, target)
    print(f"  optimized {source.name}: {before} -> {nodes} nodes")


def _count_nodes(graph) -> int:
    n = len(graph.node)
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                n += _count_nodes(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                n += sum(_count_nodes(g) for g in attr.graphs)
    return n


def _check_same_outputs(original: Path, optimized: Path, seed: int = 0) -> None:
    """Refuse an optimized graph whose outputs differ from the original's on random inputs."""
    import onnxruntime as ort

    a = ort.InferenceSession(str(original), providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(str(optimized), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed)
    dtypes = {"tensor(float)": np.float32, "tensor(double)": np.float64, "tensor(int64)": np.int64, "tensor(bool)": np.bool_}
    feeds_a, feeds_b = {}, {}
    narrow = {inp.name: inp.shape for inp in b.get_inputs()}
    for inp in a.get_inputs():
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        dtype = dtypes[inp.type]
        value = np.zeros(shape, dtype) if dtype is np.bool_ else (rng.standard_normal(shape) * 0.1).astype(dtype)
        feeds_a[inp.name] = value
        # An input the optimized graph narrowed (`narrow_dial`) is fed its prefix; the original gets
        # the same prefix with zeros after it, which is what the narrowed graph pads internally.
        width = narrow.get(inp.name, shape)[-1]
        if width != shape[-1]:
            value[..., width:] = 0
            feeds_b[inp.name] = np.ascontiguousarray(value[..., :width])
        else:
            feeds_b[inp.name] = value
    for name, x, y in zip([o.name for o in a.get_outputs()], a.run(None, feeds_a), b.run(None, feeds_b), strict=True):
        if not np.array_equal(np.asarray(x), np.asarray(y)):
            diff = float(np.max(np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64))))
            raise ValueError(f"optimizing {original.name} changed output {name!r} (max |diff| {diff:.3e})")


def install_brace_graph(dist: Path, graphs: dict[str, Path], dial_width: int | None = None) -> None:
    """Place each brace graph, folded for the browser, in every built scene where its config's ``onnx`` ref points.

    The builder writes the graphs it traced itself; these are exported separately (they need
    protomotions and the checkpoint, which the app build does not), so they are placed afterwards
    beside them. The runtime discovers them structurally -- any ``onnx`` string under ``commands``
    -- so nothing else has to know about them.

    Keyed by ref because a brace belongs to a checkpoint: two policies exerting on one page are two
    graphs, and the ref in each policy's command config is what tells them apart.
    """
    for ref, brace in graphs.items():
        if not brace.is_file():
            raise FileNotFoundError(
                f"brace graph not found: {brace}\n"
                "Export it first:  pixi run -e sim2sim python projects/force_web/brace_export.py"
            )
        folder = Path(ref).parent.name
        targets = list(dist.glob(f"*/assets/*/{folder}")) or [
            d / folder for d in dist.glob("*/assets/*") if d.is_dir()
        ]
        if not targets:
            raise RuntimeError(f"no scene asset directory under {dist}")
        optimized = None
        for target in targets:
            target.mkdir(parents=True, exist_ok=True)
            destination = target / Path(ref).name
            if optimized is None:
                optimize_graph(brace, destination, dial_width=dial_width)
                optimized = destination
            else:
                shutil.copy2(optimized, destination)
            print(f"  brace graph -> {destination}")


class _MotionWindowStandIn:
    """Trace-time stand-in for the browser's ``TrackingCommand``.

    The clip lookup is data, not math, so the command stays native and these reads become graph
    inputs the runtime serves from ``getStateField``. Only the shapes matter -- the values are
    neutral (identity quaternions, ready).
    """

    def __init__(self, num_steps: int, num_joints: int, num_bodies: int):
        import torch

        self.ref_joint_pos = torch.zeros(1, num_steps, num_joints)
        self.ref_joint_vel = torch.zeros(1, num_steps, num_joints)
        self.ref_body_pos_w = torch.zeros(1, num_steps, num_bodies, 3)
        self.ref_body_quat_w = torch.zeros(1, num_steps, num_bodies, 4)
        self.ref_body_quat_w[..., 0] = 1.0
        self.is_ready = torch.ones(1, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR)
    parser.add_argument("--motion-file", type=Path, default=DEFAULT_MOTION)
    parser.add_argument("--motion-index", type=int, default=0)
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument("--output", type=Path, default=HERE / "dist")
    parser.add_argument(
        "--brace",
        type=Path,
        default=HERE / "brace.onnx",
        help="x_priv brace graph, from brace_export.py",
    )
    parser.add_argument(
        "--exert",
        action="store_true",
        help="wire exert mode (needs --brace; blocked on onnxruntime-web, see the README)",
    )
    parser.add_argument(
        "--base-path",
        default=os.environ.get("ROBOGYM_BASE_PATH", "/"),
        help="URL prefix the site is served under, e.g. /robogym-online/ for a project page",
    )
    parser.add_argument(
        "--stream",
        default=os.environ.get("ROBOGYM_STREAM"),
        help=(
            "websocket URL of a wasd_server, e.g. ws://localhost:8765 -- makes the reference live "
            "and steerable with WASD instead of a fixed clip"
        ),
    )
    parser.add_argument(
        "--slope-onnx-dir",
        type=Path,
        default=(
            Path(os.environ["ROBOGYM_SLOPE_ONNX_DIR"]) if os.environ.get("ROBOGYM_SLOPE_ONNX_DIR") else None
        ),
        help=(
            "compiled_models/ of a slope-trained student; adds it as a second policy, the one "
            "that carries the drop-in ramp. Omitted, the page is flat-ground only."
        ),
    )
    parser.add_argument(
        "--wrench-onnx-dir",
        type=Path,
        default=(
            Path(os.environ["ROBOGYM_WRENCH_ONNX_DIR"])
            if os.environ.get("ROBOGYM_WRENCH_ONNX_DIR")
            else None
        ),
        help=(
            "compiled_models/ of a wrench student -- force plus a per-hand moment, trained on "
            "terrain too. Adds it as a further policy, carrying both the hand-force sliders and "
            "the ramp."
        ),
    )
    parser.add_argument(
        "--wrench-brace",
        type=Path,
        default=(
            Path(os.environ["ROBOGYM_WRENCH_BRACE"]) if os.environ.get("ROBOGYM_WRENCH_BRACE") else None
        ),
        help=(
            "the wrench student's own brace graph, from brace_export.py against its checkpoint. "
            "With --exert this is what gives that policy the exertion panel; without it the "
            "wrench entry is compensation-only."
        ),
    )
    parser.add_argument(
        "--wrench-only",
        action="store_true",
        help=(
            "ship the wrench student as the page's only policy (needs --wrench-onnx-dir). The "
            "force and slope students are left out, and --onnx-dir / --brace are not read."
        ),
    )
    parser.add_argument(
        "--half-weights",
        action="store_true",
        help=(
            "store the policies' large weights as float16 in the built page (half the download), "
            "restored to float32 by Cast nodes the runtime folds at load"
        ),
    )
    parser.add_argument(
        "--torque",
        action="store_true",
        help=(
            "give the wrench student its per-hand moment (twist) dials too. Off, the panel carries "
            "force only and the moment command the checkpoint reads is a constant zero."
        ),
    )
    parser.add_argument("--serve", action="store_true", help="serve the build on localhost")
    args = parser.parse_args()
    if args.wrench_only and args.wrench_onnx_dir is None:
        parser.error("--wrench-only needs --wrench-onnx-dir")
    if args.wrench_only and args.exert and args.wrench_brace is None:
        parser.error("--wrench-only with --exert needs --wrench-brace")
    # Absolute: a relative output path is not resolved against the cwd downstream, so the build
    # lands beside the module instead of where it was asked for.
    args.output = args.output.resolve()

    builder = build(
        args.onnx_dir,
        args.motion_file,
        args.mjcf,
        args.motion_index,
        args.output,
        args.exert,
        args.brace,
        args.base_path,
        args.stream,
        args.slope_onnx_dir,
        args.wrench_onnx_dir,
        args.wrench_brace,
        args.wrench_only,
        args.half_weights,
        args.torque,
    )
    with browser_contact_source():
        app = builder.build(output_dir=str(args.output))
    install_isolation_worker(args.output)
    if args.exert:
        graphs = {} if args.wrench_only else {_BRACE_REF: args.brace}
        if args.wrench_onnx_dir is not None and args.wrench_brace is not None:
            graphs[_WRENCH_BRACE_REF] = args.wrench_brace
        # The force brace's dial is already the force dial; narrowing is a no-op for it.
        install_brace_graph(args.output, graphs, dial_width=None if args.torque else _FORCE_DIAL_WIDTH)
    install_stream_pointer(args.output, Path("stream.json"))
    install_brace_ui(args.output, load_contract(args.wrench_onnx_dir or args.onnx_dir), args.mjcf)
    print(f"built {args.output}")
    if args.serve or os.getenv("FORCE_WEB_SERVE") == "1":
        app.launch()


if __name__ == "__main__":
    main()
