"""Render-only coupling of the existing bag mesh to the dual-tether proxy."""

import mujoco_warp as mjw
import warp as wp

from ..envs.surrogate_kernels import row2, row4, weighted
from ..envs.surrogate_scene import Scene
from ..policy_v4.environment import ClosedLoopSurrogate
from ..policy_v4.vision import SIZE, pack_pixels

wp.set_module_options({"enable_backward": False})


@wp.func
def smooth_gate(value: float):
    t = wp.clamp(value, 0., 1.)
    return t*t*(3.-2.*t)


@wp.kernel
def deform_skin(scene: Scene, layout: wp.array2d[float], rest: wp.array[wp.vec3],
                verts: wp.array2d[wp.vec3]):
    i, v = wp.tid()
    body = scene.state[i]
    audit = scene.audits[i]
    p = rest[v]
    nominal = wp.vec3(layout[i, 3] * p[0] + layout[i, 6] * p[1],
                      layout[i, 4] * p[0] + layout[i, 7] * p[1], p[2])
    bulk = weighted(wp.vec4(.25), body.blocks.position)
    center = body.center + bulk - body.initial_core_center
    base = center + nominal
    mass = body.payload.mass
    total_mass = wp.dot(mass, wp.vec4(1.))
    com = weighted(mass, body.blocks.position) / wp.max(total_mass, 1.e-4)
    gravity = 9.81 * total_mass
    free = smooth_gate((audit.current_clearance - .004) / .105)
    tension = smooth_gate(audit.rope_up_N / wp.max(gravity, .1))
    loaded = free * (.30 + .70*tension)
    lower_sheet = v >= rest.shape[0] // 2

    # Smooth load footprints give a supported bag a soft outline and an
    # airborne bag a deeper belly. Depth is capped independently of mass.
    load = float(0.)
    for j in range(4):
        d = base - row4(body.blocks.position, j)
        load += mass[j] * wp.exp(-(d[0]*d[0] / .0030 + d[1]*d[1] / .0022))
    load /= wp.max(total_mass, 1.e-4)
    eccentric = wp.vec3(com[0]-bulk[0], com[1]-bulk[1], 0.)
    lower_weight = 1.
    if not lower_sheet:
        lower_weight = .48
    dx = wp.vec3(nominal[0], nominal[1], 0.)
    q = base + .085*load*dx + 1.10*loaded*lower_weight*eccentric
    if lower_sheet:
        q[2] -= (.006 + .047*loaded) * load * (1. + .45*smooth_gate(total_mass/.8))
    else:
        q[2] += .010 * load * (1. - .65*loaded)

    # Gates are driven by current pads and proxy engagement. Apply the two
    # weights to the original point together to preserve symmetric gathers.
    pull = wp.vec3()
    weight_sum = float(0.)
    dent = float(0.)
    for j in range(2):
        pad = row2(body.previous_tips, j)
        delta = pad - base
        radius = delta[0]*delta[0] + delta[1]*delta[1]
        held = body.grip.contacts[j, 1] > .5
        proximity = body.has_tip and wp.abs(delta[2]) < .037
        if body.has_tip and held:
            focus = wp.exp(-radius / .0038 - delta[2]*delta[2] / .027)
            weight = focus * (.48 + .30*loaded) * (1. - .60*float(lower_sheet))
            pull += weight * wp.vec3(wp.clamp(delta[0], -.07, .07), wp.clamp(delta[1], -.07, .07),
                                     wp.clamp(delta[2], -.018, .105))
            weight_sum += weight
        elif proximity:
            # Compression comes from the proxy's current pad loading, with
            # a smooth distance gate so release immediately ends the imprint.
            force = smooth_gate(audit.direct_now / 7.)
            depth = wp.clamp(-delta[2], 0., .020)
            dent = wp.max(dent, depth * force * wp.exp(-radius / .0009))
    q += pull / wp.max(1., weight_sum)
    q[2] -= dent * (.45 + .55*float(not lower_sheet))
    floor = .0005
    if wp.abs(q[0] + .03) < .20 and wp.abs(q[1] - .03) < .145:
        floor = .0045
    q[2] = wp.max(floor, q[2])
    verts[i, v] = wp.where(audit.invalid == 0, q, body.center + nominal)


class SkinDiagnostics:
    """Owns privileged geometry. Policy capture always resets to its original mesh."""

    def __init__(self, env):
        self.env = env
        self.vertices = wp.empty_like(env.camera.d.flexvert_xpos)

    def update(self):
        e = self.env
        e._launch(deform_skin, self.vertices.shape, e.scene, e.layout, e.camera.rest, self.vertices)

    def capture(self):
        """Consume privileged geometry in an audit image, without changing public pixels or RNG."""
        self.update()
        e, camera = self.env, self.env.camera
        data = camera.d
        public_vertices = data.flexvert_xpos
        try:
            data.flexvert_xpos = self.vertices
            mjw.refit_bvh(camera.m, data, camera.context)
            mjw.render(camera.m, data, camera.context)
            # Dedicated temporary packed pixels prevent accidental reuse as policy input.
            output = wp.empty_like(camera.pixels)
            e._launch(pack_pixels, (e.worlds, SIZE*SIZE), camera.context.rgb_data, camera.context.seg_data,
                      camera.style, camera.table, camera.seed, camera.frame, output)
            return e.tensor(output).clone().reshape(e.worlds, 4, SIZE, SIZE)
        finally:
            data.flexvert_xpos = public_vertices


class IterEnvironment(ClosedLoopSurrogate):
    def __init__(self, *args, diagnostic_rgb=False, **kwargs):
        super().__init__(*args, **kwargs)
        with wp.ScopedDevice(self.device):
            self.skin = SkinDiagnostics(self)
        self.diagnostic_rgb = diagnostic_rgb

    def _image(self):
        # New geometry runs on the simulation device at every camera boundary.
        # It is evaluated separately from the public RGB/mask buffer.
        if self.diagnostic_rgb:
            with self.time("skin_diagnostic_rgb"):
                self.skin.capture()
        else:
            with self.time("skin_deformation"):
                self.skin.update()
        return super()._image()
