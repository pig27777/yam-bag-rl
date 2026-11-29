"""V5.3 keeps the V5.2 candidate geometry and separates Sweep motor authority."""

import torch
import warp as wp

from ..envs import surrogate_control as control
from ..envs.surrogate_env import PHASE_TICKS
from ..envs.surrogate_v5 import PRESS_TUNING, drag_target, probe_impedance
from ..policy_v51.environment import ABSOLUTE_SWEEP_M
from ..policy_v52.environment import WideEnvironment
from .sweep import limit_sweep, sweep_target

PRESS_CHANNELS = (0, 1, 2, 8, 12, 6, 7, 5, 3, 4)


class SweepEnvironment(WideEnvironment):
    def __init__(self, worlds, device, config, *, camera=True, diagnostics=False):
        sweep = config["sweep_v53"]
        self.tangent_limit = sweep["tangent_limit_Nm"]
        self.sweep_tangent_damping = sweep.get("shear_damping_N_s_per_m", 17.)
        self.sweep_contact_reaction = sweep.get("shear_load_source") == "surface_reaction"
        self.preload_ticks = sweep["preload_ticks"]
        self.sweep_ramp_ticks = sweep["ramp_ticks"]
        self.sweep_graph_repeats = sweep.get("graphs_per_tick", 1)
        self.fixed_plan = config.get("fixed_plan_v53")
        self.sweep_effort = wp.zeros((worlds if diagnostics else 0, 3), dtype=float, device=device)
        if diagnostics:
            self.sweep_contact_stats = wp.zeros((worlds, 6), dtype=float, device=device)
        super().__init__(worlds, device, config, camera=camera)

    def _limit_probe_effort(self):
        if self.tangent_limit <= PRESS_TUNING[4]:
            super()._limit_probe_effort()
            return
        d = self.yam.data
        r, actuators = self.yam.robot, self.yam.motors
        self._launch(probe_impedance, (self.worlds, 6), self.scene, self.motion, r, actuators,
                     self.actual_cmd, d.qpos, d.qvel, self.press_tuning, 0.)
        self._launch(limit_sweep, self.worlds, self.scene, self.motion, r, actuators, self.actual_cmd,
                     d.qpos, d.qvel, d.site_xpos, d.xanchor, d.xaxis, PRESS_TUNING[4],
                     self.tangent_limit, self.sweep_effort)

    def reset_policy(self, *args, **kwargs):
        if self.sweep_effort.shape[0]:
            self.sweep_effort.zero_()
            self.sweep_contact_stats.zero_()
        return super().reset_policy(*args, **kwargs)

    def _phase(self, phase, frames=None, *, action=None):
        if phase != control.SWEEP or action is None:
            return super()._phase(phase, frames, action=action)

        if not hasattr(self, "_sweep_ramp"):
            self._sweep_ramp = tuple(wp.zeros(self.worlds, dtype=wp.vec3, device=self.device) for _ in range(2))
        action = action.clone()
        self.commanded_xy = action[:, 9:11] * self.sweep_scale
        action[:, 9:11] = self.commanded_xy / ABSOLUTE_SWEEP_M
        self._prepare(control.SWEEP)
        self.assign(self.raw_actions, action)
        self._launch(drag_target, self.worlds, self.scene, self.motion, self.telemetry, self.raw_actions)
        data, robot = self.yam.data, self.yam.robot
        for tick in range(PHASE_TICKS[control.SWEEP]):
            self._launch(sweep_target, self.worlds, self.motion, *self._sweep_ramp, data.site_xpos,
                         robot.site, tick, self.preload_ticks, self.sweep_ramp_ticks,
                         self.config["macro_one"]["max_down_m"])
            for _ in range(self.sweep_graph_repeats):
                wp.capture_launch(self.graph)
            self._launch(control.record_history, self.worlds, self.scene, self.motion, self.telemetry,
                         frames + tick, self.dt)
            self.phase_position += 1
            self.macro_steps += self.worlds * 20 * self.sweep_graph_repeats


    def fixed_action(self, step, template):
        if self.fixed_plan is None:
            return template
        action = torch.zeros_like(template)
        press = self.fixed_plan["press"]
        if step == 0:
            action[:, list(PRESS_CHANNELS[:len(press)])] = action.new_tensor(press)
            return action
        sweep = self.fixed_plan["sweep"]
        settings = self.config["macro_one"]
        reference = (settings["max_axis_m"], settings["max_cross_m"]) if self.scaled else (ABSOLUTE_SWEEP_M,) * 2
        action[:, 9:11] = action.new_tensor(sweep[:2]) / action.new_tensor(reference)
        action[:, 11:13] = action.new_tensor((sweep[2], press[4]))
        if len(sweep) > 3:
            action[:, 3:6] = action.new_tensor(sweep[3:])
        return action.clamp(-1., 1.)


class PlannedEnvironment(SweepEnvironment):
    """Replay a public command prior for discovery and fixed-motion evaluation."""

    press = (0., 0., 0., 0., 0.)
    sweep = (0., 0., 0.)

    def first(self, action):
        action = torch.zeros_like(action)
        action[:, list(PRESS_CHANNELS[:len(self.press)])] = action.new_tensor(self.press)
        return super().first(action)

    def finish_try(self, action):
        action = torch.zeros_like(action)
        xy = action.new_tensor(self.sweep[:2])
        action[:, 9:11] = xy / self.sweep_scale.clamp_min(.005)
        action[:, 11] = self.sweep[2]
        action[:, 12] = self.press[4]
        if len(self.sweep) > 3:
            action[:, 3:6] = action.new_tensor(self.sweep[3:])
        return super().finish_try(action)
