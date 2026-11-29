"""Two ordered probe decisions over the existing batched Yam_B executor."""

from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from ..envs import surrogate_control as control
from ..envs.surrogate_env import AUDIT_FIELDS, PHASE_TICKS, VectorSurrogate, pack_end
from ..envs.surrogate_scene import Scene
from .vision import Camera

PHASE_MASK = ((1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1),
              (0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1))
PRE_FRAMES = PHASE_TICKS[0]
FIRST_FRAMES = PRE_FRAMES + PHASE_TICKS[1] + PHASE_TICKS[2]
TRY_TICKS = sum(PHASE_TICKS[1:5])
CRITIC_WIDTH = 26
wp.set_module_options({"enable_backward": False})


@wp.func
def delayed_frame(telemetry: control.Telemetry, i: int):
    return wp.max(0, telemetry.counter[i] - 1 - telemetry.sensor_delay[i]) % telemetry.ring.shape[1]


@wp.kernel
def capture_proprio(t: control.Telemetry, current: wp.array2d[float]):
    i, j = wp.tid()
    current[i, j] = t.ring[i, delayed_frame(t, i), j]


@wp.kernel
def capture_stop(scene: Scene, stopped: wp.array[bool]):
    i = wp.tid()
    stopped[i] = scene.audits[i].cutoff != 0 or scene.audits[i].invalid != 0


@wp.kernel
def pack_critic(scene: Scene, output: wp.array2d[float]):
    i = wp.tid()
    state = scene.state[i]
    audit = scene.audits[i]
    for j in range(14):
        output[i, j] = scene.hidden[i, j]
    for k in range(3):
        mean_position = float(0.)
        mean_velocity = float(0.)
        for j in range(4):
            mean_position += state.blocks.position[j, k] - state.initial_core_center[k]
            mean_velocity += state.blocks.velocity[j, k]
        output[i, 14+k] = 10. * .25 * mean_position
        output[i, 17+k] = .25 * mean_velocity
    output[i, 20] = audit.peak_residual
    output[i, 21] = audit.peak_tension / 100.
    output[i, 22] = audit.direct_now / 120.
    output[i, 23] = float(audit.probe_contact)
    output[i, 24] = float(audit.cutoff != 0)
    output[i, 25] = float(audit.invalid != 0)


@wp.kernel
def search_pressure(scene: Scene, motion: control.Motion, t: control.Telemetry,
                    reference: wp.array2d[float], anchor: wp.array[wp.vec3],
                    acquired: wp.array[int], ticks: wp.array[int], tick: int):
    i = wp.tid()
    pos = anchor[i]
    slot = delayed_frame(t, i)
    current = wp.vec3(t.ring[i, slot, 40], t.ring[i, slot, 41], t.ring[i, slot, 42])
    if scene.audits[i].invalid != 0 or scene.audits[i].cutoff != 0:
        return
    if tick > 1:
        efforts = float(0.)
        tracking = float(0.)
        for j in range(6):
            efforts = wp.max(efforts, wp.abs(t.ring[i, slot, 30+j] - reference[i, 30+j]))
            tracking = wp.max(tracking, wp.abs(t.ring[i, slot, 18+j]))
        # No solver/parcel measurement decides when to yield. The low-Z gate
        # avoids treating approach transients as acquisition.
        if current[2] <= .033 and efforts > .30 and tracking > .025:
            acquired[i] = 1
    if acquired[i] == 0:
        # Bounded 40 mm downward search. Even the highest approach point
        # reaches the low-Z workspace limit if it fails to acquire contact.
        pos[2] = wp.max(motion.lo[2], pos[2] - wp.min(.040, .006 * float(tick + 1)))
        motion.target_position[i] = pos
        ticks[i] += 1


@wp.kernel
def begin_sweep(scene: Scene, motion: control.Motion, t: control.Telemetry, second: wp.array2d[float]):
    i = wp.tid()
    slot = delayed_frame(t, i)
    current = wp.vec3(t.ring[i, slot, 40], t.ring[i, slot, 41], t.ring[i, slot, 42])
    x = control.public_axis(scene.v0, i, 3)
    y = control.public_axis(scene.v0, i, 6)
    displacement = control.in_frame(wp.vec3(.030 * second[i, 9], .030 * second[i, 10],
                                            .011 * second[i, 11]), x, y)
    p = current + displacement
    motion.target_position[i] = wp.vec3(wp.clamp(p[0], motion.lo[0], motion.hi[0]),
                                        wp.clamp(p[1], motion.lo[1], motion.hi[1]),
                                        wp.clamp(p[2], motion.lo[2], motion.hi[2]))
    rotation = control.in_frame(.12 * wp.vec3(second[i, 3], second[i, 4], second[i, 5]), x, y)
    angle = wp.length(rotation)
    if angle > 1e-7:
        motion.target_rotation[i] = wp.quat_from_axis_angle(rotation / angle, angle) * motion.target_rotation[i]
    motion.unload[i, 6] = .064 + .015 * second[i, 12]


@wp.kernel
def limit_approach(motion: control.Motion):
    i = wp.tid()
    p = motion.target_position[i]
    p[2] = wp.clamp(.036 + .006 * motion.actions[i, 2] - .005 * motion.actions[i, 8], .030, .044)
    motion.target_position[i] = p


@wp.kernel
def modify_candidates(candidates: wp.array3d[float], public: wp.array2d[float], best: int):
    i, k = wp.tid()
    if k != best and k >= 12:
        left = float(2 * (k % 2) - 1)
        tilt = .32 * left
        if k >= 18:
            tilt = .67 * left
        a = wp.vec3(candidates[i, k, 3], candidates[i, k, 4], candidates[i, k, 5])
        b = wp.vec3(candidates[i, k, 6], candidates[i, k, 7], candidates[i, k, 8])
        axis = wp.vec3(0., 1., 0.)
        if (k // 2) % 2 == 1:
            axis = wp.normalize(wp.vec3(1., 1., 0.))
        rotation = wp.quat_from_axis_angle(axis, tilt)
        a = wp.quat_rotate(rotation, a)
        b = wp.quat_rotate(rotation, b)
        for j in range(3):
            candidates[i, k, 3+j] = a[j]
            candidates[i, k, 6+j] = b[j]
        if k >= 18:
            candidates[i, k, 0] = left * .71 * public[i, 9]
            candidates[i, k, 2] = wp.max(candidates[i, k, 2] - .004, .003)


@dataclass
class Observation:
    image: torch.Tensor
    history: torch.Tensor
    valid: torch.Tensor
    phase: torch.Tensor
    timestamps: torch.Tensor
    current: torch.Tensor


class ClosedLoopSurrogate(VectorSurrogate):
    def __init__(self, worlds, *, device="cuda:0", learner="cuda:0", candidates=24, best_fixed=0,
                 timed=False):
        self.torch_device = torch.device(learner)
        self.timed = timed
        self.timing = {}
        self.demo_hook = None
        self.transferred_bytes = 0
        self.transfer_seconds = 0.
        super().__init__(worlds, device=device, candidates=candidates)
        with wp.ScopedDevice(self.device):
            self.camera = Camera(self)
            self.layout = wp.empty_like(self.scene.v0)
            self.reference = wp.empty((worlds, 62), dtype=float)
            self.current = wp.empty_like(self.reference)
            self.private = wp.empty((worlds, CRITIC_WIDTH), dtype=float)
            self.anchor = wp.empty(worlds, dtype=wp.vec3)
            self.acquired = wp.zeros(worlds, dtype=int)
            self.search_ticks = wp.zeros(worlds, dtype=int)
            self.stopped = wp.zeros(worlds, dtype=bool)
        self.best_fixed = best_fixed
        self.boundary = -1

    def _reset_device(self, seed, base_id, training, fixed_regimes):
        t = self.telemetry
        if t.history.shape[1] != PRE_FRAMES + TRY_TICKS:
            shape = (self.worlds, PRE_FRAMES + TRY_TICKS)
            t.history = wp.zeros((*shape, 62), dtype=float, device=self.device)
            t.valid = wp.zeros(shape, dtype=bool, device=self.device)
            t.windows = wp.zeros(shape, dtype=int, device=self.device)
            t.stamps = wp.zeros(shape, dtype=float, device=self.device)
        super()._reset_device(seed, base_id, training, fixed_regimes)

    def tensor(self, data):
        if self.torch_device.type == "cuda":
            return wp.to_torch(data)
        start = perf_counter()
        result = data.numpy()
        self.transfer_seconds += perf_counter() - start
        self.transferred_bytes += result.nbytes
        return torch.from_numpy(result)

    def assign(self, dest, tensor):
        tensor = tensor.contiguous()
        if tensor.device.type == "cuda":
            wp.copy(dest, wp.from_torch(tensor, dtype=dest.dtype))
        else:
            start = perf_counter()
            self.transferred_bytes += tensor.numel() * tensor.element_size()
            wp.copy(dest, wp.array(tensor.detach().numpy(), dtype=dest.dtype, device=self.device))
            self.transfer_seconds += perf_counter() - start

    @contextmanager
    def time(self, name):
        if not self.timed:
            yield
            return
        wp.synchronize_device(self.device)
        start = perf_counter()
        yield
        wp.synchronize_device(self.device)
        self.timing[name] = self.timing.get(name, 0.) + perf_counter() - start

    def _current(self):
        self._launch(capture_proprio, self.current.shape, self.telemetry, self.current)
        return self.tensor(self.current).clone()

    def _observe(self, image, frames):
        t = self.telemetry
        return Observation(image, self.tensor(t.history[:, :frames]).clone(),
                           self.tensor(t.valid[:, :frames]).clone(), self.tensor(t.windows[:, :frames]).clone(),
                           self.tensor(t.stamps[:, :frames]).clone(), self._current())

    def _video(self, tick, phase):
        if self.demo_hook is not None and (tick % 4 == 0 or tick == PHASE_TICKS[phase] - 1):
            self.demo_hook(phase, self.camera.capture(), self._current())

    def _phase(self, phase, frames=None, *, search=False, second=None, approach=False):
        with self.time("physics"):
            self._prepare(phase)
            if approach:
                self._launch(limit_approach, self.worlds, self.motion)
            if search:
                self._launch(limit_approach, self.worlds, self.motion)
                wp.copy(self.anchor, self.motion.target_position)
            if second is not None:
                self.assign(self.raw_actions, second.float())
                self._launch(begin_sweep, self.worlds, self.scene, self.motion, self.telemetry, self.raw_actions)
            for tick in range(PHASE_TICKS[phase]):
                if search:
                    self._launch(search_pressure, self.worlds, self.scene, self.motion, self.telemetry,
                                 self.reference, self.anchor, self.acquired, self.search_ticks, tick)
                if phase == control.LIFT and tick == 32:
                    self._prepare(phase, corridor=True)
                wp.capture_launch(self.graph)
                if frames is not None:
                    self._launch(control.record_history, self.worlds, self.scene, self.motion, self.telemetry,
                                 frames + tick, self.dt)
                self.phase_position += 1
                self._video(tick, phase)

    def _image(self):
        with self.time("vision"):
            return self.camera.capture()

    def reset_policy(self, seed, base_id, *, training=False, no_try=False):
        with self.time("reset"):
            self.seed, self.base_id = seed, base_id
            self._reset_device(seed, base_id, training, True)
            wp.copy(self.layout, self.scene.v0)
            self.camera.reset(seed, base_id, training)
            self.acquired.zero_()
            self.search_ticks.zero_()
            # No uninitialised command is read during phase 0.
            self.motion.actions.zero_()
        self._phase(0, 0)
        image = self._image()
        with self.time("vision"):
            self.geometry0, self.usable = self.camera.geometry(image)
            self.assign(self.scene.v0, self.geometry0)
            self.image0 = self.camera.augment_mask(image) if training else image
        if no_try:
            self.motion.skip_try.fill_(1)
        self.no_try, self.training = no_try, training
        self.boundary = 0
        return self._observe(self.image0, PRE_FRAMES)

    def first(self, action):
        if self.boundary != 0:
            raise RuntimeError("First action requires the fresh pre-Try observation")
        self.assign(self.motion.actions, action.clamp(-1, 1) * action.new_tensor(PHASE_MASK[0]))
        self._phase(1, PRE_FRAMES, approach=not self.no_try)
        self._launch(capture_proprio, self.reference.shape, self.telemetry, self.reference)
        self._phase(control.PRESS, PRE_FRAMES + PHASE_TICKS[1], search=not self.no_try)
        image = self._image()
        self._launch(capture_stop, self.worlds, self.scene, self.stopped)
        self.stage2_enabled = ~self.tensor(self.stopped).clone()
        self.boundary = 1
        self.image1 = self.camera.augment_mask(image) if self.training else image
        observation = self._observe(self.image1, FIRST_FRAMES)
        self.first_displacement = observation.current[:, 40:43] - self.tensor(self.reference)[:, 40:43]
        self.before_second = observation.current[:, 40:43]
        return observation

    def finish_try(self, action):
        if self.boundary != 1:
            raise RuntimeError("Second action requires the completed first probe")
        action = action.clamp(-1, 1) * action.new_tensor(PHASE_MASK[1])
        self._phase(control.SWEEP, FIRST_FRAMES, second=action if not self.no_try else None)
        self.image2 = self._image()
        self.second_displacement = self._current()[:, 40:43] - self.before_second
        self._phase(control.RETRACT, FIRST_FRAMES + PHASE_TICKS[control.SWEEP])
        image = self._image()
        with self.time("vision"):
            latest, self.usable_grasp = self.camera.geometry(image, self.geometry0)
            drift = (latest[:, :2] - self.geometry0[:, :2]).clamp(-.035, .035)
            center = self.geometry0[:, :2] + drift
            grasp_frame = torch.cat((center, self.geometry0[:, 2:]), dim=1)
            self.assign(self.scene.v0, grasp_frame)
            self.imageg = self.camera.augment_mask(image) if self.training else image
            if self.training:
                self.image2 = self.camera.augment_mask(self.image2)
        self._launch(control.sample_candidates, (self.worlds, self.count), self.scene.v0,
                     self.seed + 1271, self.telemetry.identity, self.motion.hover_quat, 0, self.motion.candidates)
        self._launch(modify_candidates, (self.worlds, self.count), self.motion.candidates,
                     self.scene.v0, self.best_fixed)
        self.boundary = 2
        return self._observe(self.imageg, PRE_FRAMES + TRY_TICKS), self.tensor(self.motion.candidates).clone()

    def privileged(self):
        self._launch(pack_critic, self.worlds, self.scene, self.private)
        return self.tensor(self.private).clone().nan_to_num(posinf=0., neginf=0.)

    def execute(self, picks):
        if self.boundary != 2:
            raise RuntimeError("Grasp requires the completed Try and candidate set")
        if picks.shape != (self.worlds,) or picks.dtype not in (torch.int32, torch.int64):
            raise ValueError("Grasp choices must be one integer index per world")
        if not bool(((picks >= 0) & (picks < self.count)).all()):
            raise ValueError("Grasp choices are outside the candidate set")
        return self._execute(picks)

    def _execute(self, picks):
        self.assign(self.motion.selected, picks.int())
        for stage in range(control.GRASP_PRE, control.SETTLE + 1):
            self._phase(stage)
        self._launch(pack_end, self.worlds, self.scene, self.packed_end)
        result = self.tensor(self.packed_end).clone()
        audit = {name: result[:, i] for i, name in enumerate(AUDIT_FIELDS)}
        audit["regime"] = result[:, -1].long()
        audit["contact_acquired"] = self.tensor(self.acquired).clone().bool()
        audit["search_seconds"] = .04 * self.tensor(self.search_ticks).clone()
        audit["mask_usable"] = self.usable
        audit["grasp_mask_usable"] = self.usable_grasp
        audit["stage2_enabled"] = self.stage2_enabled
        audit["first_displacement"] = self.first_displacement
        audit["second_displacement"] = self.second_displacement
        self.boundary = 3
        return audit

    def snapshot_try(self):
        if self.boundary != 2:
            raise RuntimeError("Only the post-retract state can branch")
        return self.phase_position, tuple(wp.clone(a) for a in self._integration_state())

    def restore_try(self, snapshot):
        super().restore_try(snapshot)
        self.boundary = 2
