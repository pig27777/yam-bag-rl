"""Ordered, per-world dense elliptic cone reduction for the V5 CUDA graph."""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
from types import FunctionType

import warp as wp
from mujoco_warp._src import solver, types


CONE = wp.constant(int(types.ConstraintState.CONE))
ELLIPTIC = wp.constant(int(types.ConstraintType.CONTACT_ELLIPTIC))
_NATIVE_GRADIENT = solver._update_gradient
_CAPTURE_LOCK = RLock()
_WORKSPACE = ContextVar("v5_ordered_solver_workspace", default=None)
_SOLVE_DATA = ContextVar("v5_ordered_gradient_data")


@wp.func
def contact_before(left: int, right: int, geoms: wp.array[wp.vec2i],
                   positions: wp.array[wp.vec3], distances: wp.array[float]):
    a, b = geoms[left], geoms[right]
    for i in range(2):
        if a[i] != b[i]:
            return a[i] < b[i]
    p, q = positions[left], positions[right]
    for i in range(3):
        if p[i] != q[i]:
            return p[i] < q[i]
    return distances[left] < distances[right]


@wp.kernel(enable_backward=False)
def order_active_cones(count: wp.array[int], constraint_type: wp.array2d[int],
                       state: wp.array2d[int], contact_id: wp.array2d[int],
                       address: wp.array2d[int], geoms: wp.array[wp.vec2i],
                       positions: wp.array[wp.vec3], distances: wp.array[float],
                       done: wp.array[bool], order: wp.array2d[int], lengths: wp.array[int]):
    world = wp.tid()
    n = int(0)
    if not done[world]:
        for row in range(wp.min(count[world], constraint_type.shape[1])):
            if constraint_type[world, row] != ELLIPTIC or state[world, row] != CONE:
                continue
            con = contact_id[world, row]
            if address[con, 0] != row:
                continue
            slot = n
            while slot > 0:
                prior = order[world, slot - 1]
                if not contact_before(con, prior, geoms, positions, distances):
                    break
                order[world, slot] = prior
                slot -= 1
            order[world, slot] = con
            n += 1
    lengths[world] = n


@wp.kernel(enable_backward=False)
def add_cone_hessian(invsqrt: wp.array[float], tri_rows: wp.array[int],
                     tri_cols: wp.array[int], friction: wp.array[types.vec5],
                     dimensions: wp.array[int], address: wp.array2d[int],
                     jacobian: wp.array3d[float], diagonal: wp.array2d[float],
                     jaref: wp.array2d[float], order: wp.array2d[int],
                     lengths: wp.array[int], hessian: wp.array3d[float]):
    world, element = wp.tid()
    if lengths[world] == 0:
        return
    dof1, dof2 = tri_rows[element], tri_cols[element]
    value = hessian[world, dof1, dof2]
    for k in range(lengths[world]):
        con = order[world, k]
        row = address[con, 0]
        fri = friction[con]
        mu = fri[0] * invsqrt[world % invsqrt.shape[0]]
        mu2 = mu * mu
        dm = solver.math.safe_div(diagonal[world, row], mu2 * (1.0 + mu2))
        if dm == 0.0:
            continue
        normal = jaref[world, row] * mu
        z01 = mu * jacobian[world, row, dof1]
        z02 = mu * jacobian[world, row, dof2]
        tt, projection1, projection2, tangent_dot = float(0.), float(0.), float(0.), float(0.)
        for axis in range(1, dimensions[con]):
            tangent = address[con, axis]
            if tangent >= 0:
                scale = fri[axis - 1]
                u = jaref[world, tangent] * scale
                z1 = scale * jacobian[world, tangent, dof1]
                z2 = scale * jacobian[world, tangent, dof2]
                tt += u * u
                projection1 += u * z1
                projection2 += u * z2
                tangent_dot += z1 * z2
        inv_t = solver.math.safe_div(1.0, wp.max(wp.sqrt(tt), types.MJ_MINVAL))
        mu_n_over_t = mu * normal * inv_t
        value += solver._elliptic_hessian_entry_from_projections(
            dm, mu, mu_n_over_t, mu2 - mu_n_over_t, z01, z02,
            projection1 * inv_t, projection2 * inv_t, tangent_dot)
    hessian[world, dof1, dof2] = value


class _DenseEllipticLaunch:
    """Replace the elliptic cone scatter in the native solver."""

    def __getattr__(self, name):
        return getattr(wp, name)

    def launch(self, kernel, *, dim, inputs, outputs, **kwargs):
        model, data = _SOLVE_DATA.get()
        if kernel is solver._update_gradient_JTCJ_dense(0, False):
            self.launch_cones(model, data, inputs[14], inputs[15], outputs[0])
        else:
            wp.launch(kernel, dim=dim, inputs=inputs, outputs=outputs, **kwargs)

    def launch_cones(self, model, data, jaref, done, hessian):
        order, lengths = _WORKSPACE.get()
        c, efc = data.contact, data.efc
        wp.launch(order_active_cones, dim=data.nworld,
                  inputs=[data.nefc, efc.type, efc.state, efc.id, c.efc_address,
                          c.geom, c.pos, c.dist, done], outputs=[order, lengths])
        wp.launch(add_cone_hessian, dim=(data.nworld, model.dof_tri_row.size),
                  inputs=[model.opt.impratio_invsqrt, model.dof_tri_row, model.dof_tri_col,
                          c.friction, c.dim, c.efc_address, efc.J, efc.D, jaref, order, lengths],
                  outputs=[hessian])


# Keep the native factorization, iterations, and line search. Limit the launch
# adapter to this function's namespace so other Warp kernels are unaffected.
_ORDERED_GRADIENT = FunctionType(
    _NATIVE_GRADIENT.__code__, {**_NATIVE_GRADIENT.__globals__, "wp": _DenseEllipticLaunch()},
    _NATIVE_GRADIENT.__name__, _NATIVE_GRADIENT.__defaults__, _NATIVE_GRADIENT.__closure__,
)


def _update_gradient(model, data, context, compact=False):
    if (_WORKSPACE.get() is None or model.is_sparse or compact
            or model.opt.cone != types.ConeType.ELLIPTIC or model.opt.solver != types.SolverType.NEWTON
            or model.opt.deterministic & types.DeterminismType.ATOMICS):
        return _NATIVE_GRADIENT(model, data, context, compact=compact)
    token = _SOLVE_DATA.set((model, data))
    try:
        return _ORDERED_GRADIENT(model, data, context, compact=compact)
    finally:
        _SOLVE_DATA.reset(token)


@contextmanager
def ordered_dense_solver_capture(workspace):
    with _CAPTURE_LOCK:
        previous = solver._update_gradient
        token = _WORKSPACE.set(workspace)
        solver._update_gradient = _update_gradient
        try:
            yield
        finally:
            solver._update_gradient = previous
            _WORKSPACE.reset(token)
