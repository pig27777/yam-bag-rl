"""GPU-only V5 prefix execution and four-way terminal branching."""

from dataclasses import dataclass
from math import atan2

import mujoco_warp as mjw
from mujoco_warp._src.types import DeterminismType
import numpy as np
import torch
import warp as wp

from ..policy_v4.environment import (
    FIRST_FRAMES, PHASE_MASK, PRE_FRAMES, TRY_TICKS, capture_proprio, capture_stop, delayed_frame,
)
from ..policy_v5.candidates import COUNT, Proposals
from ..policy_v5.effort_zero import zero_effort
from ..robot import yam_warp_kernels as motors
from ..robot.yam_model import initial_state
from . import lift_motion
from . import surrogate_control as control
from . import surrogate_v5_physics as film
from .surrogate_env import AUDIT_FIELDS, PHASE_TICKS, VectorSurrogate, pack_end
from .surrogate_kernels import row4
from .surrogate_scene import Scene
from .surrogate_v5_contacts import Workcell
from .surrogate_v5_solver import ordered_dense_solver_capture

FRAMES = PRE_FRAMES + TRY_TICKS
PRIVATE_WIDTH = 48
PRESS_TUNING = (.0027, .35, .0014, .0015, 2.245)
wp.set_module_options({"enable_backward": False})


@wp.kernel
def probe_height(motion: control.Motion, scene: Scene):
    i = wp.tid()
    anchor = motion.target_position[i]
    anchor[2] = wp.clamp(.050 + .007*motion.actions[i,2] - .003*motion.actions[i,8], .042,.058)
    motion.target_position[i] = anchor


@wp.kernel
def gentle_press(scene: Scene, motion: control.Motion, initial: wp.array[wp.vec3],
                 reached: wp.array[int], tuning: wp.array[float], tick: int):
    i = wp.tid()
    audit = scene.audits[i]
    if audit.cutoff != 0 or audit.invalid != 0 or motion.skip_try[i] != 0:
        return
    if reached[i] == 0:
        p = initial[i]
        fraction = .80 + .20*motion.actions[i,2]
        p[2] = wp.max(.017 - .003*motion.actions[i,8], p[2]-tuning[0]*fraction*float(tick+1))
        motion.target_position[i] = p


@wp.kernel
def stop_on_touch(scene: Scene, motion: control.Motion, t: control.Telemetry,
                  reference: wp.array2d[float], reached: wp.array[int], tuning: wp.array[float]):
    i = wp.tid()
    if (scene.stage[i] != control.PRESS or reached[i] != 0 or motion.skip_try[i] != 0
            or scene.audits[i].cutoff != 0 or scene.audits[i].invalid != 0):
        return
    # The low-level motor loop has the most recent public telemetry. Transport
    # delay of the policy observation does not delay this local stop.
    slot = wp.max(0,t.counter[i]-1) % t.ring.shape[1]
    effort = float(0.)
    change = float(0.)
    for j in range(6):
        effort = wp.max(effort, wp.abs(t.ring[i,slot,30+j]-reference[i,30+j]))
        change = wp.max(change, wp.abs(t.ring[i,slot,18+j]-reference[i,18+j]))
    z = t.ring[i,slot,42]
    target = motion.target_position[i]
    vertical_lag = z - target[2]
    if z < .047 and effort > tuning[1] and (vertical_lag > tuning[2] or change > .023):
        reached[i] = 1
        target[2] = z + tuning[3]
        motion.target_position[i] = target


@wp.kernel
def probe_impedance(scene: Scene, motion: control.Motion, robot: motors.Geometry,
                    actuator: motors.Actuators, cmd: motors.Commands,
                    qpos: wp.array2d[float], qvel: wp.array2d[float], tuning: wp.array[float], sweep_limit: float):
    """Bound the requested incremental motor effort during the light probe."""
    i, j = wp.tid()
    phase = scene.stage[i]
    audit = scene.audits[i]
    compliant_sweep = phase == control.SWEEP and sweep_limit > 0.
    if ((phase != 1 and phase != control.PRESS and not compliant_sweep)
            or motion.skip_try[i] != 0 or audit.cutoff != 0):
        return
    motor = actuator.tuning[i,j]
    q, dq = qpos[i,robot.pos[j]], qvel[i,robot.dof[j]]
    damping = motor.kd*dq
    desired = motor.kp*(cmd.target[i,j]-q)-damping
    limit = sweep_limit if compliant_sweep else tuning[4]
    bounded = wp.clamp(desired, -limit, limit)
    cmd.target[i,j] = wp.clamp(q+(bounded+damping)/motor.kp,robot.lower[j],robot.upper[j])


@wp.kernel
def drag_target(scene: Scene, motion: control.Motion, t: control.Telemetry,
                act: wp.array2d[float]):
    i = wp.tid()
    slot = delayed_frame(t, i)
    position = wp.vec3(t.ring[i,slot,40], t.ring[i,slot,41], t.ring[i,slot,42])
    x = control.public_axis(scene.v0,i,3)
    y = control.public_axis(scene.v0,i,6)
    step = control.in_frame(wp.vec3(.060*act[i,9], .060*act[i,10], -.004+.013*act[i,11]), x,y)
    p = position + step
    motion.target_position[i] = wp.vec3(wp.clamp(p[0],motion.lo[0],motion.hi[0]),
                                        wp.clamp(p[1],motion.lo[1],motion.hi[1]),
                                        wp.clamp(p[2],motion.lo[2],.075))
    delta = control.in_frame(.12*wp.vec3(act[i,3],act[i,4],act[i,5]),x,y)
    angle = wp.length(delta)
    if angle > 1.e-7:
        motion.target_rotation[i] = wp.quat_from_axis_angle(delta/angle,angle)*motion.target_rotation[i]
    motion.unload[i,6] = .064 + .015*act[i,12]


@wp.kernel
def abort_grasps(selected: wp.array[int], scene: Scene):
    i = wp.tid()
    if selected[i] < 0:
        selected[i] = 0
        audit = scene.audits[i]
        audit.cutoff = 2
        scene.audits[i] = audit


@wp.kernel
def pack_privilege(scene: Scene, coat: wp.array[film.Film], output: wp.array2d[float]):
    i = wp.tid()
    body = scene.state[i]
    s = coat[i]
    a = scene.audits[i]
    for j in range(14):
        output[i,j] = scene.hidden[i,j]
    origin = body.initial_core_center
    for j in range(4):
        xyz = row4(body.blocks.position,j)-origin
        vel = row4(body.blocks.velocity,j)
        for k in range(3):
            output[i,14+3*j+k] = xyz[k]*10.
            output[i,26+3*j+k] = vel[k]
        output[i,38+j] = (s.rim[j]+s.plastic[j])*50.
    output[i,42] = body.grip.contacts[0,1]
    output[i,43] = body.grip.contacts[1,1]
    output[i,44] = a.rope_up_N*.1
    output[i,45] = a.direct_now*.025
    output[i,46] = float(a.cutoff != 0)
    output[i,47] = float(a.invalid != 0)


@dataclass
class Boundary:
    geometry: torch.Tensor
    history: torch.Tensor
    valid: torch.Tensor
    phase: torch.Tensor
    timestamps: torch.Tensor
    current: torch.Tensor
    effort_valid: torch.Tensor
    pixels: torch.Tensor | None


class V5Environment(VectorSurrogate):
    def __init__(self, worlds, device="cuda:0", *, rgb=False, effort_tare=True,
                 visual_dr=False, use_visual_cnn=None, sweep_impedance_limit=0.):
        if use_visual_cnn is not None:
            rgb = use_visual_cnn
        self.torch_device = torch.device(wp.get_device(device).alias)
        self.video = None
        self.macro_steps = 0
        self.rgb = None
        self.top_geometry = None
        self.appearance = None
        self.visual_dr = visual_dr
        self.effort_tare = effort_tare
        self.sweep_impedance_limit = sweep_impedance_limit
        super().__init__(worlds, device=device, candidates=COUNT)
        ready = initial_state(self.model, self.yam.config)
        rail = self.model.joint("right_finger").id
        line = ready.xaxis[rail]
        rotation = torch.tensor(ready.site_xmat[self.yam.robot.site].reshape(3,3),
                                dtype=torch.float32, device=self.torch_device)
        self.proposals = Proposals(rotation, atan2(line[1], line[0]), self.torch_device)
        with wp.ScopedDevice(self.device):
            self.current = wp.zeros_like(self.ref)
            self.anchor = wp.zeros(worlds, dtype=wp.vec3)
            self.reached.zero_()
            self.stopped = wp.zeros(worlds, dtype=bool)
            self.priv = wp.zeros((worlds, PRIVATE_WIDTH), dtype=float)
            self.film_metrics = wp.zeros((worlds, 6), dtype=float)
            self.visual_reference = wp.empty_like(self.scene.v0) if visual_dr else None
            if visual_dr:
                from ..policy_v5.top_geometry import TopSilhouette
                self.top_geometry = TopSilhouette(self)
            if rgb:
                from ..policy_v5.vision import AbcCameras
                self.rgb = AbcCameras(self,appearance=self.appearance)

    def _reset_device(self, seed, base_id, training, fixed_regimes):
        t = self.telemetry
        if t.history.shape[1] != FRAMES:
            shape = (self.worlds, FRAMES)
            t.history = wp.zeros((*shape,62),dtype=float,device=self.device)
            t.valid = wp.zeros(shape,dtype=bool,device=self.device)
            t.windows = wp.zeros(shape,dtype=int,device=self.device)
            t.stamps = wp.zeros(shape,dtype=float,device=self.device)
            self.film = wp.zeros(self.worlds,dtype=film.Film,device=self.device)
            self.ref = wp.zeros((self.worlds,62), dtype=float, device=self.device)
            self.reached = wp.zeros(self.worlds, dtype=int, device=self.device)
            self.press_tuning = wp.array(PRESS_TUNING, dtype=float, device=self.device)
            if not hasattr(self, 'sweep_tangent_damping'):
                self.sweep_tangent_damping = 17.
            if not hasattr(self, 'sweep_contact_reaction'):
                self.sweep_contact_reaction = False
            if not hasattr(self, 'sweep_contact_stats'):
                self.sweep_contact_stats = wp.zeros((0, 6), dtype=float, device=self.device)
            if self.visual_dr:
                from ..policy_v5.parcel_appearance import Appearance
                self.appearance = wp.zeros(self.worlds,dtype=Appearance,device=self.device)
        super()._reset_device(seed,base_id,training,fixed_regimes)
        if not hasattr(self, "workcell"):
            self.yam.gpu_model.opt.deterministic = DeterminismType.CONTACTS | DeterminismType.CONSTRAINT
            cell = Workcell()
            pads = [self.model.geom(name) for name in ("left_pad", "right_pad")]
            walls = [self.model.geom(f"bin_wall_{i}") for i in range(4)]
            floor = self.model.geom("bin_floor")
            cell.pad_ids = wp.array([g.id for g in pads], dtype=int, device=self.device)
            cell.pad_sizes = wp.array(np.stack([g.size for g in pads]), dtype=wp.vec3, device=self.device)
            cell.wall_position = wp.array(np.stack([g.pos for g in walls]), dtype=wp.vec3, device=self.device)
            cell.wall_size = wp.array(np.stack([g.size for g in walls]), dtype=wp.vec3, device=self.device)
            cell.floor_position = wp.vec3(*floor.pos)
            cell.floor_size = wp.vec3(*floor.size)
            self.workcell = cell
        if not hasattr(self, "lift_moves"):
            self.lift_moves = wp.zeros(self.worlds, dtype=lift_motion.Move, device=self.device)
        self._launch(film.initialize_film,self.worlds,self.scene,self.film,seed,base_id,training)
        if self.appearance is not None:
            from ..policy_v5.parcel_appearance import APPEARANCE_SEED, sample_domain
            self._launch(sample_domain,self.worlds,self.appearance,base_id,APPEARANCE_SEED)
            self.last_visible_geometry = None

    def _prepare(self, phase, corridor=False):
        super()._prepare(phase,corridor)
        if phase in (control.LIFT,control.TRANSPORT):
            d = self.yam.data
            duration = 1.04 if phase == control.LIFT else 2.05
            self._launch(lift_motion.start_move,self.worlds,self.motion,self.yam.robot,
                         d.site_xpos,d.site_xmat,d.time,duration,self.lift_moves)

    def _advance_microstep(self):
        r, cmd, actuators = self.yam.robot, self.yam.cmds, self.yam.motors
        m, d = self.yam.gpu_model, self.yam.data
        mjw.step1(m,d)
        self._audit_contacts()
        self._launch(stop_on_touch,self.worlds,self.scene,self.motion,self.telemetry,
                     self.ref,self.reached,self.press_tuning)
        self._launch(lift_motion.follow_move,self.worlds,self.scene,self.motion,d.time,self.lift_moves)
        self._launch(control.stage_command,self.worlds,self.scene,self.motion,actuators,r,cmd,d.qpos,
                     d.site_xpos,d.site_xmat,d.xanchor,d.xaxis)
        self._launch(motors.slew_targets,(self.worlds,7),r,cmd,self.dt)
        self._launch(control.command_delay,self.worlds,self.telemetry,cmd,self.actual_cmd.target)
        self._limit_probe_effort()
        self._launch(motors.motor_control,(self.worlds,7),r,self.actual_cmd,actuators,self.dt,d.qpos,d.qvel,
                     d.ctrl,m.body_mass,d.xipos,d.xanchor,d.xaxis)
        wp.launch(film.couple_parcel,self.worlds,
                  [self.scene,self.film,r,cmd,actuators,d.qpos,d.xpos,d.xmat,d.xanchor,d.xaxis,
                   d.site_xmat,self.workcell,d.geom_xpos,d.geom_xmat,d.qfrc_applied,self.sweep_contact_stats,
                   self.sweep_tangent_damping,self.sweep_contact_reaction],device=self.device,block_dim=64)
        if not hasattr(self, "_cone_workspace"):
            self._cone_workspace = (
                wp.empty((self.worlds, d.njmax), dtype=int, device=self.device),
                wp.empty(self.worlds, dtype=int, device=self.device),
            )
        with ordered_dense_solver_capture(self._cone_workspace):
            mjw.step2(m,d)
        self._launch(control.audit_collision_depth,d.naconmax,d.nacon,d.contact.worldid,d.contact.geom,
                     d.contact.dist,self.collision_groups,self.scene.collisions)
        self._launch(control.sense_and_guard,self.worlds,self.scene,self.motion,self.telemetry,actuators,r,
                     self.actual_cmd,d.qpos,d.qvel,d.xipos,d.xanchor,d.xaxis,d.site_xpos,d.site_xmat,
                     d.actuator_force,d.overflow,d.solver_niter,d.time,self.sensor_seed)
        self._audit_guard()

    def _limit_probe_effort(self):
        d = self.yam.data
        self._launch(probe_impedance,(self.worlds,6),self.scene,self.motion,self.yam.robot,self.yam.motors,
                     self.actual_cmd,d.qpos,d.qvel,self.press_tuning,self.sweep_impedance_limit)

    def _audit_contacts(self):
        """Optional development instrumentation, captured in the same CUDA graph."""

    def _audit_guard(self):
        """Optional diagnostic hook after the independent effort guard."""

    def own(self, value):
        return wp.to_torch(value).clone()

    def assign(self, dest, value):
        if not value.is_cuda:
            raise ValueError("V5 control tensors must already reside on CUDA")
        wp.copy(dest, wp.from_torch(value.contiguous(), dtype=dest.dtype))

    def _phase(self, phase, frames=None, *, action=None):
        self._prepare(phase)
        if phase == 1 or phase == control.PRESS:
            self._launch(probe_height,self.worlds,self.motion,self.scene)
        if phase == control.PRESS:
            wp.copy(self.anchor,self.motion.target_position)
        if action is not None:
            self.assign(self.raw_actions, action)
            self._launch(drag_target,self.worlds,self.scene,self.motion,self.telemetry,self.raw_actions)
        for tick in range(PHASE_TICKS[phase]):
            if phase == control.PRESS:
                self._launch(gentle_press,self.worlds,self.scene,self.motion,self.anchor,
                             self.reached,self.press_tuning,tick)
            if phase == control.LIFT and tick == 32:
                self._prepare(phase,corridor=True)
            wp.capture_launch(self.graph)
            if frames is not None:
                self._launch(control.record_history,self.worlds,self.scene,self.motion,self.telemetry,
                             frames+tick,self.dt)
            self.phase_position += 1
            self.macro_steps += self.worlds*20
            if self.video is not None and tick % 4 == 0:
                self.video(phase)

    def geometry(self):
        self._launch(film.public_geometry,self.worlds,self.film,self.scene.v0)
        return self.own(self.scene.v0)

    def boundary(self, frames):
        t = self.telemetry
        if self.top_geometry is None:
            geometry = envelope = self.geometry()
        else:
            self._launch(film.public_geometry,self.worlds,self.film,self.visual_reference)
            envelope = wp.to_torch(self.visual_reference)
            geometry = self.top_geometry.fit(envelope,self.last_visible_geometry,frames)
            self.last_visible_geometry = geometry
            self.assign(self.scene.v0,geometry)
        pixels = None if self.rgb is None else self.rgb.capture(envelope,frames)
        self._launch(capture_proprio,self.current.shape,t,self.current)
        history, valid, phase = (self.own(a[:,:frames]) for a in (t.history,t.valid,t.windows))
        effort_valid = self.own(t.dropout)==0
        if self.effort_tare:
            history = zero_effort(history,valid,phase,effort_valid)
        return Boundary(geometry,history,valid,phase,self.own(t.stamps[:,:frames]),self.own(self.current),
                        effort_valid,pixels)

    def reset_policy(self, seed, base_id, *, training=False, no_try=False):
        self._reset_device(seed,base_id,training,True)
        self.motion.actions.zero_()
        self.reached.zero_()
        self._phase(0,0)
        if no_try:
            self.motion.skip_try.fill_(1)
        self.no_try = no_try
        return self.boundary(PRE_FRAMES)

    def first(self, action):
        self.assign(self.motion.actions, action.clamp(-1.,1.)*action.new_tensor(PHASE_MASK[0]))
        self._phase(1,PRE_FRAMES)
        self._launch(capture_proprio,self.ref.shape,self.telemetry,self.ref)
        self._phase(control.PRESS,PRE_FRAMES+PHASE_TICKS[1])
        self._launch(capture_stop,self.worlds,self.scene,self.stopped)
        self.stage1_active = ~self.own(self.stopped) & ~self.own(self.motion.skip_try).bool()
        return self.boundary(FIRST_FRAMES)

    def finish_try(self, action):
        a = action.clamp(-1.,1.) * action.new_tensor(PHASE_MASK[1]) * self.stage1_active[:,None]
        # Cut-off worlds execute their existing protective unload during the
        # skipped action interval and retain that record as recovery history.
        if not self.no_try:
            self._phase(control.SWEEP,FIRST_FRAMES,action=a)
        else:
            self._phase(control.SWEEP,FIRST_FRAMES)
        self._phase(control.RETRACT, FIRST_FRAMES + PHASE_TICKS[control.SWEEP])
        obs = self.boundary(FRAMES)
        cands, mask = self.proposals(obs.geometry)
        self.assign(self.motion.candidates,cands)
        return obs,cands,mask

    def privilege(self):
        self._launch(pack_privilege,self.worlds,self.scene,self.film,self.priv)
        return self.own(self.priv).nan_to_num(posinf=0.,neginf=0.)

    def _integration_state(self):
        t = self.telemetry
        d = self.yam.data
        command = self.yam.cmds
        return (*super()._integration_state(), self.film, self.scene.v0, self.scene.hidden, self.scene.regime,
                self.motion.candidates, self.motion.actions, self.motion.fault, self.motion.selected,
                t.gain,t.bias,t.noise,t.alpha,t.deadband,t.dropout,t.sensor_delay,t.control_delay,t.identity,
                t.history,t.valid,t.windows,t.stamps, self.reached,d.qacc,d.mocap_pos,d.mocap_quat,
                command.velocity,command.desired_velocity,command.feedforward,command.action)

    def branch_from(self, snapshot, count):
        frame, arrays = snapshot
        for dest, src in zip(self._integration_state(),arrays,strict=True):
            if dest.shape[0] != count*src.shape[0] or dest.shape[1:] != src.shape[1:]:
                raise ValueError("Branch environment does not match prefix snapshot")
            for branch in range(count):
                wp.copy(dest,src,dest_offset=branch*src.size,count=src.size)
        self.phase_position = frame

    def execute(self, picks):
        self.assign(self.motion.selected,picks.int())
        self._launch(abort_grasps,self.worlds,self.motion.selected,self.scene)
        for phase in range(control.GRASP_PRE,control.SETTLE+1):
            self._phase(phase)
        self._launch(pack_end,self.worlds,self.scene,self.packed_end)
        self._launch(film.film_audit,self.worlds,self.film,self.film_metrics)
        a = self.own(self.packed_end)
        f = self.own(self.film_metrics)
        result = {name:a[:,i] for i,name in enumerate(AUDIT_FIELDS)}
        result.update(regime=a[:,-1].long(),drag_m=f[:,0],turn_rad=f[:,1],bunch_m=f[:,2],
                      max_allowance_m=f[:,3],ever_captured=f[:,4].int(),low_slack_closure=f[:,5].int(),
                      abstained=picks<0)
        return result
