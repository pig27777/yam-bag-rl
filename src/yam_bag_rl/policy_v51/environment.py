"""V5.1 boundary extensions over fixed V5 collision, safety and dynamics kernels."""

from dataclasses import replace

import torch
import warp as wp

from ..envs.surrogate_control import GRASP_CLOSE, SWEEP
from ..envs.surrogate_env import PHASE_TICKS
from ..envs.surrogate_v5 import FIRST_FRAMES, V5Environment
from ..envs.surrogate_v5_physics import Film
from .effort import mask_observation, sample_masks, telemetry_mask
from .candidates import configured_proposals


ABSOLUTE_SWEEP_M = .060


def sweep_limits(visible, settings):
    scales = visible.new_tensor([settings["length_fraction"], settings["width_fraction"]])
    limits = visible.new_tensor([settings["max_axis_m"], settings["max_cross_m"]])
    return torch.minimum((2.*visible[:,9:11]*scales).clamp_min(0.), limits)


@wp.kernel
def measure_outer_motion(film: wp.array[Film], data: wp.array2d[float]):
    i = wp.tid()
    s = film[i]
    folds = s.rim + s.plastic
    data[i,0] = s.center[0]
    data[i,1] = s.center[1]
    data[i,2] = wp.max(wp.max(folds[0],folds[1]),wp.max(folds[2],folds[3]))


class AdaptationEnv(V5Environment):
    def __init__(self, worlds, device, config, *, camera=True, strengthened=False,
                 sweep_impedance_limit=0.):
        self.config = config
        self.strengthened = strengthened
        self.scaled = False
        self.ramped = False
        self.domain = "legacy"
        self.legacy_fraction = 1.
        self.sensor_mode = "legacy"
        self._sensor_mask = None
        self.camera_geometry = camera
        super().__init__(worlds, device, visual_dr=camera, sweep_impedance_limit=sweep_impedance_limit)
        self.proposals = configured_proposals(self, config)
        self.legacy_camera = self.top_geometry
        self.expanded_camera = None
        self._outer_start = wp.empty((worlds,3),dtype=float,device=self.device)
        self._outer_end = wp.empty_like(self._outer_start)

    def set_domain(self, domain, legacy_fraction):
        self.domain = domain
        self.legacy_fraction = legacy_fraction
        if self.camera_geometry and domain != "legacy" and self.expanded_camera is None:
            from .domain import WideTopSilhouette
            self.expanded_camera = WideTopSilhouette(self)
        self.top_geometry = self.legacy_camera if domain == "legacy" else self.expanded_camera

    def _reset_device(self, seed, base_id, training, fixed_regimes):
        super()._reset_device(seed, base_id, training, fixed_regimes)
        if self.strengthened:
            self.workcell.extra_pad_margin = self.config["domain"]["pad_contact_buffer_m"]
        if self.domain != "legacy":
            from .domain import sample_domain
            sample_domain(self, seed, base_id)
        if self.sensor_mode in ("legacy", "physical_failure"):
            self._sensor_mask = None
            if self.sensor_mode == "physical_failure":
                # Simulate failure of the telemetry feeding stop_on_touch.
                # The independent motor/force safety guard still executes.
                self.telemetry.dropout.fill_(1)
            return
        self.telemetry.dropout.zero_()
        mode = self.sensor_mode
        if mode in ("actor_off", "zero"):
            mode = "complete"
        self._sensor_mask = sample_masks(
            self.worlds, self.torch_device, (seed*100_003+base_id+17590) % (2**32),
            self.config["effort"], mode)

    def boundary(self, frames):
        obs = super().boundary(frames)
        if self._sensor_mask is None:
            mask = obs.effort_valid[:, None].expand(-1, frames, -1)
        else:
            bucket, _, missing, macro = self._sensor_mask
            mask = telemetry_mask(obs.phase, bucket, missing, macro, obs.effort_valid)
        recorded = mask_observation(obs, mask)
        if self.sensor_mode == "zero":
            return replace(mask_observation(obs, torch.zeros_like(mask)), effort_valid=mask)
        if self.sensor_mode == "actor_off":
            return mask_observation(obs, torch.zeros_like(mask))
        return recorded

    def first(self, action):
        result = super().first(action)
        self.sweep_scale = sweep_limits(result.geometry, self.config["macro_one"]) if self.scaled else (
            result.geometry.new_full((len(result.geometry),2), ABSOLUTE_SWEEP_M))
        self._launch(measure_outer_motion,self.worlds,self.film,self._outer_start)
        return result

    def finish_try(self, action):
        result = super().finish_try(action)
        self._launch(measure_outer_motion,self.worlds,self.film,self._outer_end)
        return result

    def physical_preparation(self):
        delta = wp.to_torch(self._outer_end)-wp.to_torch(self._outer_start)
        return delta[:,:2].norm(dim=1),delta[:,2]

    def _phase(self, phase, frames=None, *, action=None):
        if self.strengthened and phase == GRASP_CLOSE:
            from .sweep_control import close_phase
            close_phase(self)
            return
        if phase == SWEEP and action is not None:
            action = action.clone()
            self.commanded_xy = action[:,9:11]*self.sweep_scale
            action[:,9:11] = self.commanded_xy/ABSOLUTE_SWEEP_M
            if self.ramped:
                from .sweep_control import phase
                phase(self, frames, action)
                return
        super()._phase(phase, frames, action=action)


def sweep_stats(obs):
    sweep = obs.end.history[:, FIRST_FRAMES:FIRST_FRAMES+PHASE_TICKS[SWEEP], 40:43]
    initial = obs.h0.history[:, -1:, 40:43]
    line = torch.cat((initial, sweep), dim=1)
    return (line[:, 1:, :2]-line[:, :-1, :2]).norm(dim=-1).sum(1), (
        line[:, -1, :2]-line[:, 0, :2]).norm(dim=-1)
