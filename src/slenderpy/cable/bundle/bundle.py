"""
Bundle solver: nc sub-conductors coupled by 1D or 2D spacers.

The bundle is integrated in time with a Newmark beta = 1/4 scheme,
assembled monolithically across all sub-conductors. Linear spacer
reactions (translational and rotational/torsional in the normal and
binormal directions) enter the implicit block matrix, keeping the scheme
unconditionally stable even for stiff spacers.

External forces supplied by the user are treated explicitly in state
(evaluated at ``t`` and ``t + dt`` using the current state, then
averaged). Finite-difference operators are provided by
:mod:`slenderpy.fd_utils`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

from slenderpy import _progress_bar as _spb
from slenderpy import fd_utils as _fdm
from slenderpy import simulation
from slenderpy._constant import _GRAVITY
from slenderpy.cable._model import (
    Conductor,
    Span,
    _Geometry,
    _geometry,
    _project,
    _to_global,
    _to_local,
)
from slenderpy.cable.static import catenary, shape
from slenderpy.components import Bundle
from slenderpy.force.core import ForceSum

_VARS = ("ut", "un", "ub", "ef")


@dataclass
class InitialConditions:
    """Per-sub-conductor initial state for :`Bundle.solve`.

    Each field is a list of arrays, one per sub-conductor in the same
    order as the ``cables`` argument of :class:`Bundle`. A field set to
    ``None`` defaults the entire component to zero, an individual entry
    set to ``None`` inside a list defaults that sub-conductor to zero.
    Arrays are dimensional (m for displacements, m/s for velocities) and
    must have length ``ns`` (the spatial grid size passed to`Bundle.solve`)
    """

    un: Optional[List[Optional[np.ndarray]]] = None
    ub: Optional[List[Optional[np.ndarray]]] = None
    vn: Optional[List[Optional[np.ndarray]]] = None
    vb: Optional[List[Optional[np.ndarray]]] = None


def solve(
    bundle: Bundle,
    ns: int,
    parameters: simulation.Parameters,
    is_uniform: bool,
    force: Optional[Callable] = None,
    zt: float = 0.0,
    initial_conditions: Optional[InitialConditions] = None,
) -> List[simulation.Results]:
    """Run the dynamic simulation.

    Parameters
    ----------
    bundle: Bundle
    ns : int
        Number of spatial grid nodes.
    parameters : slenderpy.simulation.Parameters
        Simulation parameters.
    is_uniform: bool
        True for an uniform mesh.
    force : Force, callable, or sequence of callables, optional
        External force(s) following the ``slenderpy.force`` signature
        ``force(x, t, y, z, vy, vz) -> (fy, fz)``, where ``x`` has shape
        ``(ns,)`` (m), ``t`` is time (s), and ``y, z, vy, vz`` are 2D
        global state arrays of shape ``(n_cables, ns)`` (m and m/s).
        Returns force per unit length ``(fy, fz)`` (N/m), broadcastable
        to ``(n_cables, ns)``. Accepts a single force (including sums
        built with ``+``) or a tuple/list of forces. Default: zero force.
    zt : float, optional
        Modal viscous damping ratio, applied uniformly to all
        sub-conductors. Default 0.
    initial_conditions : InitialConditions, optional
        Per-sub-conductor initial state. Default: zero everywhere.

    Returns
    -------
    list of slenderpy.simulation.Results
        One ``Results`` object per sub-conductor, containing global 3D
        coordinates ``x``, ``y``, ``z`` (m) and dynamic axial tension
        ``dtension`` (N). Each object also records its final global state
        (``position`` and ``velocity`` of shape ``(3, ns)``) and stores
        additional metadata in ``res.data.attrs``:

        - ``ds`` : normalized curvilinear grid spacings,
        shape ``(ns - 1,)``.
        - ``FN`` : external normal force scaled by cable length ``L_cb``
        (N) at output steps, shape ``(n_out, ns)``.
        - ``FB`` : external binormal force scaled by cable length ``L_cb``
        (N) at output steps, shape ``(n_out, ns)``.
    """

    nc = bundle.nc
    m_cb = np.array([c.mass for c in bundle.cables], dtype=float)
    g = _GRAVITY

    L_cb = np.zeros(nc)
    for i in range(nc):
        L_cb[i] = catenary.length(
            bundle.spans[i].length,
            bundle.spans[i].tension,
            bundle.spans[i].sld,
            m_cb[i],
            g,
        )

    L_bd = float(np.mean(L_cb))
    tAd = np.sqrt(L_bd / g)
    uAd = L_bd / tAd
    vt2 = np.array(
        [bundle.spans[i].tension / (m_cb[i] * g * L_cb[i]) for i in range(nc)]
    )
    vl2 = np.array(
        [bundle.cables[i].axial_stiffness / (m_cb[i] * g * L_cb[i]) for i in range(nc)]
    )

    spacer_data, ns, ds = _prepare_spacers(bundle, ns, L_bd, m_cb, g, tAd, is_uniform)
    s = np.concatenate((np.array([0.0]), np.cumsum(ds)))

    geoms = []

    for i in range(bundle.nc):
        geom = _geometry(bundle.cables[i], bundle.spans[i], ns, s)
        geoms.append(geom)

    # Vector with linear masses
    m_tot = np.repeat(m_cb[:, None], ns, axis=1)
    for sp_d in spacer_data:
        idx_L = sp_d["interior_idx_left"]
        idx_R = sp_d.get("interior_idx_right")
        if idx_R is None:
            idx_R = idx_L

        full_idx_left = idx_L + 1
        full_idx_right = idx_R + 1

        for e in sp_d["edges"]:
            i = e["i"]
            j = e["j"]
            m_tot[i, full_idx_left] += e["m_lin_L"]
            m_tot[j, full_idx_left] += e["m_lin_L"]
            m_tot[i, full_idx_right] += e["m_lin_R"]
            m_tot[j, full_idx_right] += e["m_lin_R"]

    mass_ratio = m_tot / m_cb[:, None]

    dpos_stat = np.zeros((nc, 3, ns), dtype=float)
    for i in range(nc):
        rhs_z = -(m_tot[i, :] - m_cb[i]) * g
        pos_eq = shape.solve(
            bundle.cables[i],
            bundle.spans[i],
            0.0,
            rhs_z,
            ns,
            s=s,
        )
        dpos_stat[i, 0, :] = pos_eq[0, :] - geoms[i].x
        dpos_stat[i, 1, :] = pos_eq[1, :]
        dpos_stat[i, 2, :] = pos_eq[2, :] - geoms[i].z

    n = ns - 2
    # Finite-difference operators shared across all cables:
    # C : (ns, ns) first derivative; A : (n, n) second derivative
    # with homogeneous Dirichlet boundary conditions

    C = _fdm.d1M(ds)
    A = _fdm.d2M(ds)
    A_csr = A.tocsr()
    Adiag0 = A.diagonal(k=0)
    Adiag1 = A.diagonal(k=1)
    Adiagm1 = A.diagonal(k=-1)

    # Non-dimensional time stepping: ht = dt / 2 and
    # tau = -ht**2 (implicit operator coefficient)

    t = parameters.t0 / tAd
    tf = parameters.tf / tAd
    dt = (tf - t) / parameters.nt
    ht = 0.5 * dt
    tau = -(ht**2)

    # Per-cable damping coefficient (z_i depends on vt2_i, which varies
    # across cables when tensions differ)
    z = -2.0 * np.pi * np.sqrt(vt2) * zt * ht

    un = np.zeros((nc, ns))
    ub = np.zeros((nc, ns))
    vn = np.zeros((nc, ns))
    vb = np.zeros((nc, ns))
    if initial_conditions is not None:
        _fill_initial(un, initial_conditions.un, scale=1.0 / L_bd, s=s)
        _fill_initial(ub, initial_conditions.ub, scale=1.0 / L_bd, s=s)
        _fill_initial(vn, initial_conditions.vn, scale=1.0 / uAd, s=s)
        _fill_initial(vb, initial_conditions.vb, scale=1.0 / uAd, s=s)

    names = ["x", "y", "z", "dtension"]
    results = [
        simulation.Results(
            lot=parameters.time_vector_output().tolist(),
            lov=names,
            los=s.tolist(),
        )
        for c in range(nc)
    ]

    for res in results:
        res.start_timer()

    _record(
        results, 0, s, ds, C, vt2, un, ub, L_bd, bundle, geoms, dpos_stat, mass_ratio
    )

    pb = _spb.generate(parameters.pp, parameters.nt, desc=__name__)

    n_out = len(parameters.time_vector_output())
    FN = np.zeros((n_out, nc, ns))
    FB = np.zeros((n_out, nc, ns))

    un_dim = np.zeros((n_out, nc, ns))
    ub_dim = np.zeros((n_out, nc, ns))
    un_dim[0, :, :] = un * L_bd
    ub_dim[0, :, :] = ub * L_bd

    VN = np.zeros((n_out, nc, ns))
    VB = np.zeros((n_out, nc, ns))
    VN[0, :, :] = vn * uAd
    VB[0, :, :] = vb * uAd

    if m_cb.shape != L_cb.shape:
        raise ValueError(
            f"Masses and lengths arrays must have the same shape, got {m_cb.shape} and {L_cb.shape}."
        )

    to_newtons = m_cb * L_cb * g

    if force is None:
        total_forces: Optional[Callable] = None
    elif callable(force):
        total_forces = force
    elif isinstance(force, (tuple, list)):
        if not all(callable(f) for f in force):
            raise TypeError("Every element in 'force' must be callable.")
        if not force:
            total_forces = None
        elif len(force) == 1:
            total_forces = force[0]
        else:
            total_forces = ForceSum(tuple(force))
    else:
        raise TypeError(
            f"'force' must be None, a callable, or a sequence of callables, got {type(force).__name__}."
        )

    for k in range(parameters.nt):
        # Per-cable strain integral and effective wave-speed b_i
        e_vals = np.empty(nc)
        b = np.empty(nc)
        for i in range(nc):
            h_i = -mass_ratio[i, :] * un[i, :] / vt2[i] + 0.5 * (
                (C @ un[i, :]) ** 2 + (C @ ub[i, :]) ** 2
            )
            e_vals[i] = 0.5 * np.sum((h_i[:-1] + h_i[1:]) * ds)
            b[i] = vt2[i] + vl2[i] * e_vals[i]

        wave = vt2 + vl2 * e_vals

        cfl = np.sqrt(wave) * dt / max(ds)
        cfl_max = np.max(cfl)
        if cfl_max > 1:
            raise ValueError(
                f"CFL number is {cfl_max:.3e} > 1 at step {k + 1}: increase the number "
                "of time steps or decrease parameters.ns"
            )

        # External force evaluated at the current state at t and t + dt
        fn1, fn2, fb1, fb2 = _eval_force(
            total_forces,
            s,
            t,
            dt,
            un,
            ub,
            vn,
            vb,
            tAd,
            L_bd,
            uAd,
            m_cb,
            g,
            bundle.geometry,
            geoms,
            dpos_stat,
        )

        Rvn = np.empty((nc, n))
        Rvb = np.empty((nc, n))
        for i in range(nc):
            alpha_i = 1.0 / mass_ratio[i, 1:-1]
            Rvn[i, :] = (
                (dt * b[i]) * alpha_i * (A_csr @ (un[i, 1:-1] + 0.5 * ht * vn[i, 1:-1]))
                + (1.0 + alpha_i * z[i]) * vn[i, 1:-1]
                + ht * alpha_i * (fn1[i, 1:-1] + fn2[i, 1:-1])
                + dt * vl2[i] / vt2[i] * e_vals[i]
            )
            Rvb[i, :] = (
                (dt * b[i]) * alpha_i * (A_csr @ (ub[i, 1:-1] + 0.5 * ht * vb[i, 1:-1]))
                + (1.0 + alpha_i * z[i]) * vb[i, 1:-1]
                + ht * alpha_i * (fb1[i, 1:-1] + fb2[i, 1:-1])
            )

        # Inject explicit half of spacer reactions into the RHS and
        # assemble the implicit block matrix on the LHS
        M_block, Rvn, Rvb = _assemble_with_spacers(
            nc,
            n,
            z,
            b,
            tau,
            dt,
            ht,
            Adiag0,
            Adiag1,
            Adiagm1,
            A_csr,
            spacer_data,
            un,
            ub,
            vn,
            vb,
            Rvn,
            Rvb,
            1.0 / mass_ratio,
        )

        # Solve jointly for v^{n+1} across all cables.
        # State layout: [vn_0, vb_0, vn_1, vb_1, ...] of length 2*nc*n
        rhs = np.empty(2 * nc * n)
        for i in range(nc):
            rhs[(2 * i) * n : (2 * i + 1) * n] = Rvn[i, :]
            rhs[(2 * i + 1) * n : (2 * i + 2) * n] = Rvb[i, :]
        sol = scipy.sparse.linalg.spsolve(M_block, rhs)

        # Newmark position update and state replacement
        for i in range(nc):
            vnb_i = sol[(2 * i) * n : (2 * i + 1) * n]
            vbb_i = sol[(2 * i + 1) * n : (2 * i + 2) * n]
            un[i, 1:-1] += ht * (vn[i, 1:-1] + vnb_i)
            ub[i, 1:-1] += ht * (vb[i, 1:-1] + vbb_i)
            vn[i, 1:-1] = vnb_i
            vb[i, 1:-1] = vbb_i

        t += dt
        if k == 0:
            FN[0, :, :] = fn1 * to_newtons[:, None]
            FB[0, :, :] = fb1 * to_newtons[:, None]

        if (k + 1) % parameters.rr == 0:
            k_out = (k // parameters.rr) + 1
            _record(
                results,
                k_out,
                s,
                ds,
                C,
                vt2,
                un,
                ub,
                L_bd,
                bundle,
                geoms,
                dpos_stat,
                mass_ratio,
            )
            FN[k_out, :, :] = fn2 * to_newtons[:, None]
            FB[k_out, :, :] = fb2 * to_newtons[:, None]
            un_dim[k_out, :, :] = un * L_bd
            ub_dim[k_out, :, :] = ub * L_bd
            VN[k_out, :, :] = vn * uAd
            VB[k_out, :, :] = vb * uAd
            pb.update(parameters.rr)

    pb.close()

    for i, res in enumerate(results):
        res.stop_timer()

        mr_i = mass_ratio[i, :]
        ut_i, _ = _utef(un[i, :], ub[i, :], C, s, ds, vt2[i], mass_ratio=mr_i)
        geom = geoms[i]
        offset_y, offset_z = bundle.geometry[i]

        pos_f = (
            _to_global(ut_i * L_bd, un[i, :] * L_bd, ub[i, :] * L_bd, geom)
            + dpos_stat[i]
        )
        pos_f[1] += offset_y
        pos_f[2] += offset_z
        vel_f = vn[i, :] * uAd * geom.en + vb[i, :] * uAd * geom.eb
        res.set_state({"position": pos_f, "velocity": vel_f})

        res.data.attrs["ds"] = np.asarray(ds, dtype=float)
        res.data.attrs["FN"] = FN[:, i, :]
        res.data.attrs["FB"] = FB[:, i, :]
        res.data.attrs["un"] = un_dim[:, i, :]
        res.data.attrs["ub"] = ub_dim[:, i, :]
        res.data.attrs["vn"] = VN[:, i, :]
        res.data.attrs["vb"] = VB[:, i, :]

    return results


def _prepare_spacers(
    bundle: Bundle,
    ns: int,
    L: float,
    m_cb: np.ndarray,
    g: float,
    tAd: float,
    is_uniform: bool,
) -> Tuple[List[dict], int]:
    """
    Map spacer locations to grid indices and compute non-dimensional
    coefficients per edge.

    For 2D spacers on non-uniform meshes, the curvilinear grid spacing
    array ``ds`` is adjusted locally so that spacer attachment points
    coincide with grid nodes.

    Parameters
    ----------
    bundle: Bundle
    ns : int
        Number of points in the mesh.
    L : float
        Mean of the cables' length.
    m_cb : np.ndarray
        Linear masses of sub-conductors (kg/m).
    g : float
        Gravitational acceleration (m/s^2).
    tAd : float
        Characteristic time scale ``sqrt(L / g)`` (s).
    is_uniform : bool
        Whether the input spatial mesh is uniform.

    Returns
    -------
    data : list of dict
        Pre-processed spacer descriptors mirroring ``self.spacers``,
        each holding interior node indices and non-dimensional edge
        coefficients.
    ns : int
        Updated number of spatial grid nodes.
    new_ds : numpy.ndarray
        Updated normalized curvilinear grid spacings.

    New mesh can be plotted with plot_mesh_adaptation (from slenderpy.smulation):
    plot_mesh_adaptation(ds_old: np.ndarray, ds_new: np.ndarray, x_center: float, w_nd: float, case_name: str)

    """
    s = np.linspace(0.0, 1.0, ns)
    ds = np.diff(s)

    data = []
    new_ds = ds
    for spacer in bundle.spacers:
        if not spacer.is_2d:
            # 1D spacer: nearest interior node
            full_idx_left = int(round(spacer.s * (ns - 1)))
            full_idx_right = full_idx_left
            ds_local = 0.5 * (ds[full_idx_left - 1] + ds[full_idx_left])
            w_dim = spacer.width
            w_nd = w_dim / L
            new_ds = ds

        elif is_uniform:
            # 2D spacer on uniform mesh
            w_nd = ds[0]
            w_dim = w_nd * L
            ds_local = w_nd
            full_idx_left = int(spacer.s * (ns - 1))
            full_idx_right = full_idx_left + 1
            new_ds = ds

        else:
            # 2D spacer on irregular mesh
            w_dim = spacer.width
            w_nd = w_dim / L
            ds_local = w_nd

            x_left = spacer.s - w_nd / 2.0
            x_right = spacer.s + w_nd / 2.0
            coord_nodes = np.cumsum(ds)
            idx_left = int(np.abs(coord_nodes - x_left).argmin())
            idx_right = int(np.abs(coord_nodes - x_right).argmin())

            if idx_left != idx_right:
                ds[idx_left] += x_left - coord_nodes[idx_left]
                ds[idx_left + 1] = w_nd
                ds[idx_left + 2] = coord_nodes[idx_right + 1] - x_right
                new_ds = ds

                if (idx_left + 1) != idx_right:
                    n_spacer = idx_right - (idx_left + 1)
                    ns -= n_spacer
                    new_ds = ds[: ns - 1]
                    ds = new_ds
            else:
                new_ds = np.zeros(ns)
                ns += 1
                new_ds[:idx_left] = ds[:idx_left]
                new_ds[idx_left] = ds[idx_left] + x_left - coord_nodes[idx_left]
                new_ds[idx_left + 1] = w_nd
                new_ds[idx_left + 2] = coord_nodes[idx_right + 1] - x_right
                new_ds[idx_left + 3 :] = ds[idx_left + 2 :]
                ds = new_ds

            full_idx_left = idx_left + 1
            full_idx_right = idx_left + 2

        interior_idx_left = full_idx_left - 1
        interior_idx_right = full_idx_right - 1
        if interior_idx_left < 0 or interior_idx_right >= ns - 2:
            raise ValueError(
                f"Spacer at s={spacer.s} maps to or overlaps a boundary node"
                f"choose s strictly inside ]0, 1[."
            )
        ds_L = 0.5 * (ds[full_idx_left - 1] + ds[full_idx_left])
        ds_R = 0.5 * (ds[full_idx_right - 1] + ds[full_idx_right])
        ds_local = 0.5 * (ds_L + ds_R)
        edges_nd = []

        for e in spacer.edges:
            m = 0.5 * float(m_cb[e.i] + m_cb[e.j])
            k_scale = 4.0 * m * g * ds_local
            c_scale = k_scale * tAd
            j_scale = m * g * ds_local * (w_dim**2)
            edges_nd.append(
                {
                    "i": e.i,
                    "j": e.j,
                    "K_nd_n": e.k_n / k_scale,
                    "C_nd_n": e.c_n / c_scale,
                    "K_nd_b": e.k_b / k_scale,
                    "C_nd_b": e.c_b / c_scale,
                    "delta_n": e.delta_n / L,
                    "delta_b": e.delta_b / L,
                    "J_b_nd": 0.0
                    if (not spacer.is_2d or e.j_b == 0.0)
                    else e.j_b / j_scale,
                    "J_t_nd": 0.0
                    if (not spacer.is_2d or e.j_t == 0.0)
                    else e.j_t / j_scale,
                    "width_nd": w_nd,
                    "m_lin_L": (e.m / 4.0) / (L * ds_L),
                    "m_lin_R": (e.m / 4.0) / (L * ds_R),
                }
            )

        data.append(
            {
                "interior_idx_left": interior_idx_left,
                "interior_idx_right": interior_idx_right,
                "edges": edges_nd,
            }
        )

    return data, ns, new_ds


def _record(
    results: List[simulation.Results],
    k: int,
    s: np.ndarray,
    ds: np.ndarray,
    C: scipy.sparse.dia_matrix,
    vt2: np.ndarray,
    un: np.ndarray,
    ub: np.ndarray,
    L_bd: float,
    bundle: Bundle,
    geoms: List,
    dpos_stat: np.ndarray,
    mass_ratio: Optional[np.ndarray] = None,
) -> None:

    names = ["x", "y", "z", "dtension"]

    for i, res in enumerate(results):
        mr_i = None if mass_ratio is None else mass_ratio[i, :]
        ut_i, ef_i = _utef(un[i, :], ub[i, :], C, s, ds, vt2[i], mass_ratio=mr_i)

        geom = geoms[i]
        offset_y, offset_z = bundle.geometry[i]

        pos = (
            _to_global(ut_i * L_bd, un[i, :] * L_bd, ub[i, :] * L_bd, geom)
            + dpos_stat[i]
        )
        x_i = pos[0]
        y_i = pos[1] + offset_y
        z_i = pos[2] + offset_z
        dtension_i = bundle.cables[i].axial_stiffness * ef_i

        res.update(k, s, names, [x_i, y_i, z_i, dtension_i])


def _fill_initial(
    target: np.ndarray,
    component: Optional[List[Optional[np.ndarray]]],
    scale: float,
    s: np.ndarray,
) -> None:
    """Copy non-None per-sub-conductor initial values into ``target``,
    multiplied by ``scale`` (the non-dimensionalisation factor). A None
    component, or a None entry within the component list, leaves the
    corresponding sub-conductor at its pre-filled value (zero).
    """
    if component is None:
        return
    for i, arr in enumerate(component):
        if arr is not None:
            if callable(arr):
                tab = arr(s)
            else:
                tab = arr
            target[i, :] = np.asarray(tab, dtype=float) * scale
        else:
            continue


def _eval_force(
    force: Optional[Callable],
    s: np.ndarray,
    t: float,
    dt: float,
    un: np.ndarray,
    ub: np.ndarray,
    vn: np.ndarray,
    vb: np.ndarray,
    tAd: float,
    L: float,
    uAd: float,
    m: np.ndarray,
    g: float,
    geometry: List[Tuple[float, float]],
    geoms: List[_Geometry],
    dpos_stat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate external forces at ``t`` and ``t + dt``.

    Both evaluations use the current state ``(un, ub, vn, vb)``, especially for the wind effect.

    Returns
    -------
    tuple of numpy.ndarray
        Non-dimensional force arrays ``(fn1, fn2, fb1, fb2)`` of shape
        ``(n_cables, ns)`` in the normal and binormal directions at
        ``t`` and ``t + dt``.
    """
    shape = un.shape
    if force is None:
        return (
            np.zeros(shape, dtype=float),
            np.zeros(shape, dtype=float),
            np.zeros(shape, dtype=float),
            np.zeros(shape, dtype=float),
        )

    nc = un.shape[0]
    ns = un.shape[1]

    y = np.empty((nc, ns), dtype=float)
    z = np.empty((nc, ns), dtype=float)
    vy = np.empty((nc, ns), dtype=float)
    vz = np.empty((nc, ns), dtype=float)
    zeros_t = np.zeros(ns, dtype=float)

    for c in range(nc):
        geom = geoms[c]
        offset_y, offset_z = geometry[c]

        pos_c = _to_global(zeros_t, un[c] * L, ub[c] * L, geom) + dpos_stat[c]
        y[c] = pos_c[1] + offset_y
        z[c] = pos_c[2] + offset_z

        vel_c = vn[c] * uAd * geom.en + vb[c] * uAd * geom.eb
        vy[c] = vel_c[1]
        vz[c] = vel_c[2]

    x = s * L
    t_dim = t * tAd
    tp_dim = (t + dt) * tAd

    fy1, fz1 = force(x, t_dim, y, z, vy, vz)
    fy2, fz2 = force(x, tp_dim, y, z, vy, vz)

    fy1 = np.broadcast_to(np.asarray(fy1, dtype=float), (nc, ns))
    fz1 = np.broadcast_to(np.asarray(fz1, dtype=float), (nc, ns))
    fy2 = np.broadcast_to(np.asarray(fy2, dtype=float), (nc, ns))
    fz2 = np.broadcast_to(np.asarray(fz2, dtype=float), (nc, ns))

    fn1 = np.empty((nc, ns), dtype=float)
    fn2 = np.empty((nc, ns), dtype=float)
    fb1 = np.empty((nc, ns), dtype=float)
    fb2 = np.empty((nc, ns), dtype=float)

    for c in range(nc):
        scale_c = 1.0 / (m[c] * g)
        fn1_c, fb1_c = _project(fy1[c], fz1[c], geoms[c])
        fn2_c, fb2_c = _project(fy2[c], fz2[c], geoms[c])

        fn1[c] = fn1_c * scale_c
        fb1[c] = fb1_c * scale_c
        fn2[c] = fn2_c * scale_c
        fb2[c] = fb2_c * scale_c

    return fn1, fn2, fb1, fb2


def _utef(
    un: np.ndarray,
    ub: np.ndarray,
    C: scipy.sparse.dia_matrix,
    s: np.ndarray,
    ds: np.ndarray,
    vt2: float,
    mass_ratio: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tangential offset and axial force in Lee's formulation.

    Faithful reimplementation of _cable_utils.utef.
    """
    if mass_ratio is None:
        mr = 1.0
    else:
        mr = mass_ratio
    h = -mr / vt2 * un + 0.5 * ((C @ un) ** 2 + (C @ ub) ** 2)
    H = 0.5 * (h[:-1] + h[1:]) * ds
    ut = np.sum(H) * s - np.cumsum(np.concatenate(([0.0], H)))
    e = (C @ ut) + 0.5 * ((C @ ut) ** 2 + (C @ un) ** 2 + (C @ ub) ** 2)
    ef = np.log(np.sqrt(1.0 + 2.0 * e))
    return ut, ef


def _assemble_with_spacers(
    nc: int,
    n: int,
    z: np.ndarray,
    b: np.ndarray,
    tau: float,
    dt: float,
    ht: float,
    Adiag0: np.ndarray,
    Adiag1: np.ndarray,
    Adiagm1: np.ndarray,
    A_csr: scipy.sparse.csr_matrix,
    spacer_data: List[dict],
    un: np.ndarray,
    ub: np.ndarray,
    vn: np.ndarray,
    vb: np.ndarray,
    Rvn: np.ndarray,
    Rvb: np.ndarray,
    alpha: np.ndarray,
) -> Tuple[scipy.sparse.csr_matrix, np.ndarray, np.ndarray]:
    """
    Assemble the global implicit operator with spacer coupling and
    inject the explicit part of spacer reactions into the RHS.

    For sub-conductor ``i``, the ``vn_i`` block occupies indices
    ``[2 * i * n, (2 * i + 1) * n)`` and the ``vb_i`` block occupies
    indices ``[(2 * i + 1) * n, (2 * i + 2) * n)``
    """
    # Per-cable diagonal blocks: banded (3 diagonals) for vn and for vb.
    blocks = []
    for i in range(nc):
        alpha_i = alpha[i, 1:-1]
        d0 = (1.0 - alpha_i * z[i]) + tau * b[i] * alpha_i * Adiag0
        d1 = tau * b[i] * alpha_i[:-1] * Adiag1
        dm1 = tau * b[i] * alpha_i[1:] * Adiagm1
        M_i = scipy.sparse.diags(
            [dm1, d0, d1], offsets=[-1, 0, 1], shape=(n, n), format="lil"
        )
        blocks.append(M_i)  # for vn_i
        blocks.append(M_i.copy())  # for vb_i

    # Spacer contributions: for each edge, add implicit velocity coupling
    # to the diagonal blocks at interior nodes idx_L and idx_R (which
    # coincide for 1D spacers), using distinct normal (K_n, Cd_n, Jb) and
    # binormal (K_b, Cd_b, Jt) translational and rotational/torsional
    # parameters, and inject the explicit part of the reactions into Rvn/Rvb.

    for sp_d in spacer_data:
        idx_L = sp_d["interior_idx_left"]
        idx_R = sp_d.get("interior_idx_right")
        if idx_R is None:
            idx_R = idx_L

        full_L = idx_L + 1
        full_R = idx_R + 1

        for e in sp_d["edges"]:
            i = e["i"]
            j = e["j"]
            K_n = e["K_nd_n"]
            Cd_n = e["C_nd_n"]
            K_b = e["K_nd_b"]
            Cd_b = e["C_nd_b"]
            Jb = e["J_b_nd"]
            Jt = e["J_t_nd"]
            dn = e["delta_n"]
            db = e["delta_b"]

            a_i_L = alpha[i, full_L]
            a_i_R = alpha[i, full_R]
            a_j_L = alpha[j, full_L]
            a_j_R = alpha[j, full_R]

            coup_K_n = dt * 0.5 * (K_n * ht + Cd_n)
            coup_K_b = dt * 0.5 * (K_b * ht + Cd_b)
            coup_J_n = dt * 0.5 * (Jb * ht)
            coup_J_b = dt * 0.5 * (Jt * ht)

            M_i_vn = blocks[2 * i]
            M_j_vn = blocks[2 * j]
            M_i_vb = blocks[2 * i + 1]
            M_j_vb = blocks[2 * j + 1]

            # Normal component (vn)
            M_i_vn[idx_L, idx_L] += a_i_L * (coup_K_n + coup_J_n)
            M_i_vn[idx_L, idx_R] += a_i_L * (coup_K_n - coup_J_n)
            M_i_vn[idx_R, idx_L] += a_i_R * (coup_K_n - coup_J_n)
            M_i_vn[idx_R, idx_R] += a_i_R * (coup_K_n + coup_J_n)

            M_j_vn[idx_L, idx_L] += a_j_L * (coup_K_n + coup_J_n)
            M_j_vn[idx_L, idx_R] += a_j_L * (coup_K_n - coup_J_n)
            M_j_vn[idx_R, idx_L] += a_j_R * (coup_K_n - coup_J_n)
            M_j_vn[idx_R, idx_R] += a_j_R * (coup_K_n + coup_J_n)

            # Binormal component (vb)
            M_i_vb[idx_L, idx_L] += a_i_L * (coup_K_b + coup_J_b)
            M_i_vb[idx_L, idx_R] += a_i_L * (coup_K_b - coup_J_b)
            M_i_vb[idx_R, idx_L] += a_i_R * (coup_K_b - coup_J_b)
            M_i_vb[idx_R, idx_R] += a_i_R * (coup_K_b + coup_J_b)

            M_j_vb[idx_L, idx_L] += a_j_L * (coup_K_b + coup_J_b)
            M_j_vb[idx_L, idx_R] += a_j_L * (coup_K_b - coup_J_b)
            M_j_vb[idx_R, idx_L] += a_j_R * (coup_K_b - coup_J_b)
            M_j_vb[idx_R, idx_R] += a_j_R * (coup_K_b + coup_J_b)

            dun_2d = (
                (un[i, full_L] + un[i, full_R])
                - (un[j, full_L] + un[j, full_R])
                - 2.0 * dn
            )
            dvn_2d = (vn[i, full_L] + vn[i, full_R]) - (vn[j, full_L] + vn[j, full_R])
            dub_2d = (
                (ub[i, full_L] + ub[i, full_R])
                - (ub[j, full_L] + ub[j, full_R])
                - 2.0 * db
            )
            dvb_2d = (vb[i, full_L] + vb[i, full_R]) - (vb[j, full_L] + vb[j, full_R])

            f_i_n_trans = -K_n * dun_2d - 0.5 * (Cd_n + K_n * ht) * dvn_2d
            f_i_b_trans = -K_b * dub_2d - 0.5 * (Cd_b + K_b * ht) * dvb_2d

            dun_tors = (un[i, full_L] - un[i, full_R]) - (un[j, full_L] - un[j, full_R])
            dvn_tors = (vn[i, full_L] - vn[i, full_R]) - (vn[j, full_L] - vn[j, full_R])
            dub_tors = (ub[i, full_L] - ub[i, full_R]) - (ub[j, full_L] - ub[j, full_R])
            dvb_tors = (vb[i, full_L] - vb[i, full_R]) - (vb[j, full_L] - vb[j, full_R])

            f_i_n_tors_L = -Jb * dun_tors - 0.5 * Jb * ht * dvn_tors
            f_i_b_tors_L = -Jt * dub_tors - 0.5 * Jt * ht * dvb_tors

            Rvn[i, idx_L] += a_i_L * dt * (f_i_n_trans + f_i_n_tors_L)
            Rvn[j, idx_L] -= a_j_L * dt * (f_i_n_trans + f_i_n_tors_L)
            Rvb[i, idx_L] += a_i_L * dt * (f_i_b_trans + f_i_b_tors_L)
            Rvb[j, idx_L] -= a_j_L * dt * (f_i_b_trans + f_i_b_tors_L)

            Rvn[i, idx_R] += a_i_R * dt * (f_i_n_trans - f_i_n_tors_L)
            Rvn[j, idx_R] -= a_j_R * dt * (f_i_n_trans - f_i_n_tors_L)
            Rvb[i, idx_R] += a_i_R * dt * (f_i_b_trans - f_i_b_tors_L)
            Rvb[j, idx_R] -= a_j_R * dt * (f_i_b_trans - f_i_b_tors_L)

    # Assemble block-diagonal matrix, then inject off-diagonal spacer
    # couplings. Block ordering: [vn_0, vb_0, vn_1, vb_1, ...]
    M_block = scipy.sparse.block_diag(blocks, format="lil")

    for sp_d in spacer_data:
        idx_L = sp_d["interior_idx_left"]
        idx_R = sp_d.get("interior_idx_right")
        if idx_R is None:
            idx_R = idx_L

        full_L = idx_L + 1
        full_R = idx_R + 1

        for e in sp_d["edges"]:
            i = e["i"]
            j = e["j"]
            K_n = e["K_nd_n"]
            Cd_n = e["C_nd_n"]
            K_b = e["K_nd_b"]
            Cd_b = e["C_nd_b"]
            Jb = e["J_b_nd"]
            Jt = e["J_t_nd"]
            dn = e["delta_n"]
            db = e["delta_b"]

            a_i_L = alpha[i, full_L]
            a_i_R = alpha[i, full_R]
            a_j_L = alpha[j, full_L]
            a_j_R = alpha[j, full_R]

            coup_K_n = dt * 0.5 * (K_n * ht + Cd_n)
            coup_K_b = dt * 0.5 * (K_b * ht + Cd_b)
            coup_J_n = dt * 0.5 * (Jb * ht)
            coup_J_b = dt * 0.5 * (Jt * ht)

            base_i_vn = (2 * i) * n
            base_j_vn = (2 * j) * n
            base_i_vb = (2 * i + 1) * n
            base_j_vb = (2 * j + 1) * n

            # Normal component (vn)
            M_block[base_i_vn + idx_L, base_j_vn + idx_L] -= a_i_L * (
                coup_K_n + coup_J_n
            )
            M_block[base_i_vn + idx_L, base_j_vn + idx_R] -= a_i_L * (
                coup_K_n - coup_J_n
            )
            M_block[base_i_vn + idx_R, base_j_vn + idx_L] -= a_i_R * (
                coup_K_n - coup_J_n
            )
            M_block[base_i_vn + idx_R, base_j_vn + idx_R] -= a_i_R * (
                coup_K_n + coup_J_n
            )

            M_block[base_j_vn + idx_L, base_i_vn + idx_L] -= a_j_L * (
                coup_K_n + coup_J_n
            )
            M_block[base_j_vn + idx_L, base_i_vn + idx_R] -= a_j_L * (
                coup_K_n - coup_J_n
            )
            M_block[base_j_vn + idx_R, base_i_vn + idx_L] -= a_j_R * (
                coup_K_n - coup_J_n
            )
            M_block[base_j_vn + idx_R, base_i_vn + idx_R] -= a_j_R * (
                coup_K_n + coup_J_n
            )

            # Binormal component (vb)
            M_block[base_i_vb + idx_L, base_j_vb + idx_L] -= a_i_L * (
                coup_K_b + coup_J_b
            )
            M_block[base_i_vb + idx_L, base_j_vb + idx_R] -= a_i_L * (
                coup_K_b - coup_J_b
            )
            M_block[base_i_vb + idx_R, base_j_vb + idx_L] -= a_i_R * (
                coup_K_b - coup_J_b
            )
            M_block[base_i_vb + idx_R, base_j_vb + idx_R] -= a_i_R * (
                coup_K_b + coup_J_b
            )

            M_block[base_j_vb + idx_L, base_i_vb + idx_L] -= a_j_L * (
                coup_K_b + coup_J_b
            )
            M_block[base_j_vb + idx_L, base_i_vb + idx_R] -= a_j_L * (
                coup_K_b - coup_J_b
            )
            M_block[base_j_vb + idx_R, base_i_vb + idx_L] -= a_j_R * (
                coup_K_b - coup_J_b
            )
            M_block[base_j_vb + idx_R, base_i_vb + idx_R] -= a_j_R * (
                coup_K_b + coup_J_b
            )

    return M_block.tocsr(), Rvn, Rvb


def calc_delta(
    cable_i: Conductor,
    span_i: Span,
    cable_j: Conductor,
    span_j: Span,
    s: float,
    offset_i: tuple[float, float] = (0.0, 0.0),
    offset_j: tuple[float, float] = (0.0, 0.0),
    rest: tuple[float, float] | None = None,
) -> tuple[float, float]:
    
    if not (0.0 < s < 1.0):
        raise ValueError(f"s must be strictly inside (0, 1), got {s}")

    # 3-point grid so _geometry's x[0], x[-1] pinning lands on 0 and 1,
    # leaving index 1 as the exact catenary state at s.
    s_pts = np.array([0.0, float(s), 1.0])
    geom_i = _geometry(cable_i, span_i, 3, s=s_pts)
    geom_j = _geometry(cable_j, span_j, 3, s=s_pts)

    if rest is None:
        rest_y = offset_j[0] - offset_i[0]
        rest_z = offset_j[1] - offset_i[1]
    else:
        rest_y, rest_z = rest

    pos_i = geom_i.equilibrium() + np.array([[0.0], [offset_i[0]], [offset_i[1]]])
    pos_j = geom_j.equilibrium() + np.array([[0.0], [offset_j[0]], [offset_j[1]]])
    gap = (pos_j - pos_i) - np.array([[0.0], [rest_y], [rest_z]])

    un_i, ub_i, _, _ = _to_local(geom_i.equilibrium() + gap, None, geom_i)
    un_j, ub_j, _, _ = _to_local(geom_j.equilibrium() - gap, None, geom_j)

    delta_n = float(0.5 * (un_i[1] - un_j[1]))
    delta_b = float(0.5 * (ub_i[1] - ub_j[1]))
    return delta_n, delta_b