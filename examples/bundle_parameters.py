"""
Comparison of 1D and 2D spacer models on a twin-conductor bundle.

Simulates wave energy transfer from an excited sub-conductor (Gaussian binormal
perturbation at s = 0.3) to an initially passive sub-conductor coupled by a
mid-span spacer (s = 0.5). Tracks mechanical energy transfer to the passive
cable across three coupling models:

- ``"None"`` : uncoupled sub-conductors (zero spacer stiffness/damping).
- ``"1D"``   : point-like spacer with translational stiffness and damping.
- ``"2D"``   : finite-width spacer with bending/torsional stiffnesses
  (``j_b``, ``j_t``) on a locally adapted non-uniform mesh.

Choose the kind of study: STUDY = "width", "torsion", or "balance".
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate as spi

from slenderpy import simulation
from slenderpy.cable.bundle.bundle import InitialConditions, solve
from slenderpy.components import Bundle, Conductor, Spacer, SpacerEdge, Span


def _aster570():
    return Conductor(
        mass=1.57,
        diameter=0.031,
        axial_stiffness=3.76e07,
    )


def _span():
    return Span(
        length=40.0,
        tension=3.7e04,
        sld=0.0,
    )


def compute_bundle_energy(results, bundle):

    t = np.asarray(results[0].lot())
    dt = t[1] - t[0]
    ds = results[0].data.attrs["ds"]
    s = np.concatenate(([0.0], np.cumsum(ds)))
    nt = len(t)
    nc = bundle.nc

    L_cb = np.array([sp.length for sp in bundle.spans], dtype=float)
    L_bd = float(np.mean(L_cb))

    E_kin_c = np.zeros((nc, nt))
    E_pot_c = np.zeros((nc, nt))
    P_ext = np.zeros(nt)

    for i, res in enumerate(results):
        m = bundle.cables[i].mass
        EA = bundle.cables[i].axial_stiffness
        H = bundle.spans[i].tension
        L = L_bd

        un = res.data.attrs["un"]
        ub = res.data.attrs["ub"]
        vn = res.data.attrs["vn"]
        vb = res.data.attrs["vb"]
        dT = res.data["dtension"].values
        FN = res.data.attrs["FN"]
        FB = res.data.attrs["FB"]

        v2 = vn**2 + vb**2
        E_kin_c[i] = (
            0.5 * m * L * np.sum(0.5 * (v2[:, :-1] + v2[:, 1:]) * ds[None, :], axis=1)
        )

        du_ds_sq = ((un[:, 1:] - un[:, :-1]) ** 2 + (ub[:, 1:] - ub[:, :-1]) ** 2) / ds[
            None, :
        ]
        E_pot_cord = 0.5 * (H / L) * np.sum(du_ds_sq, axis=1)
        E_pot_ax = (
            0.5
            * (L / EA)
            * np.sum(0.5 * (dT[:, :-1] ** 2 + dT[:, 1:] ** 2) * ds[None, :], axis=1)
        )
        E_pot_c[i] = E_pot_cord + E_pot_ax

        pv = FN * vn + FB * vb
        P_ext += np.sum(0.5 * (pv[:, :-1] + pv[:, 1:]) * ds[None, :], axis=1)

    E_pot_sp = np.zeros(nt)
    P_diss = np.zeros(nt)

    for sp in bundle.spacers:
        if sp.is_2d:
            w_nd = sp.width / L_bd
            idx_L = int(np.argmin(np.abs(s - (sp.s - 0.5 * w_nd))))
            idx_R = int(np.argmin(np.abs(s - (sp.s + 0.5 * w_nd))))
            w_eff = (s[idx_R] - s[idx_L]) * L_bd
        else:
            idx_L = idx_R = int(np.argmin(np.abs(s - sp.s)))
            w_eff = 0.0

        for e in sp.edges:
            un_i, ub_i = results[e.i].data.attrs["un"], results[e.i].data.attrs["ub"]
            un_j, ub_j = results[e.j].data.attrs["un"], results[e.j].data.attrs["ub"]
            vn_i, vb_i = results[e.i].data.attrs["vn"], results[e.i].data.attrs["vb"]
            vn_j, vb_j = results[e.j].data.attrs["vn"], results[e.j].data.attrs["vb"]

            dun = (
                0.5
                * (
                    (un_i[:, idx_L] - un_j[:, idx_L])
                    + (un_i[:, idx_R] - un_j[:, idx_R])
                )
                - e.delta_n
            )
            dub = (
                0.5
                * (
                    (ub_i[:, idx_L] - ub_j[:, idx_L])
                    + (ub_i[:, idx_R] - ub_j[:, idx_R])
                )
                - e.delta_b
            )
            dvn = 0.5 * (
                (vn_i[:, idx_L] - vn_j[:, idx_L]) + (vn_i[:, idx_R] - vn_j[:, idx_R])
            )
            dvb = 0.5 * (
                (vb_i[:, idx_L] - vb_j[:, idx_L]) + (vb_i[:, idx_R] - vb_j[:, idx_R])
            )

            E_pot_sp += 0.5 * e.k_n * dun**2 + 0.5 * e.k_b * dub**2
            P_diss += e.c_n * dvn**2 + e.c_b * dvb**2

            if sp.is_2d and w_eff > 0.0:
                dtheta_n = (
                    (un_i[:, idx_R] - un_i[:, idx_L])
                    - (un_j[:, idx_R] - un_j[:, idx_L])
                ) / w_eff
                dtheta_b = (
                    (ub_i[:, idx_R] - ub_i[:, idx_L])
                    - (ub_j[:, idx_R] - ub_j[:, idx_L])
                ) / w_eff
                E_pot_sp += 0.5 * e.j_b * dtheta_n**2 + 0.5 * e.j_t * dtheta_b**2

    E_cables = E_kin_c + E_pot_c
    E_kin = np.sum(E_kin_c, axis=0)
    E_pot = np.sum(E_pot_c, axis=0) + E_pot_sp
    E_diss = spi.cumulative_simpson(P_diss, dx=dt, initial=0.0)
    E_ext = spi.cumulative_simpson(P_ext, dx=dt, initial=0.0)

    E_init = float(E_kin[0] + E_pot[0])
    E_balance = E_kin + E_pot + E_diss - E_ext - E_init

    P_kin = np.gradient(E_kin, dt)
    P_pot = np.gradient(E_pot, dt)
    P_balance = P_kin + P_pot + P_diss - P_ext

    transfer_pct = 100.0 * E_cables[1] / E_init if E_init > 0.0 else np.zeros(nt)

    return {
        "t": t,
        "E_kin_c": E_kin_c,
        "E_pot_c": E_pot_c,
        "E_cables": E_cables,
        "E_pot_sp": E_pot_sp,
        "E_kin": E_kin,
        "E_pot": E_pot,
        "E_diss": E_diss,
        "E_ext": E_ext,
        "E_init": E_init,
        "E_balance": E_balance,
        "P_kin": P_kin,
        "P_pot": P_pot,
        "P_diss": P_diss,
        "P_ext": P_ext,
        "P_balance": P_balance,
        "transfer_pct": transfer_pct,
    }


def run_simulation(j, mode="1D", width=0.035, dr=2.0e-3):
    """
    Simulation for a spacer model ('None', '1D', or '2D').
    Returns the energy/power dictionary computed by ``compute_bundle_energy``.

    """

    cable = _aster570()
    if mode == "None":
        spacers = [
            Spacer(
                s=0.5,
                edges=(
                    SpacerEdge(
                        i=0,
                        j=1,
                        k_n=0.0,
                        c_n=0.0,
                        k_b=0.0,
                        c_b=0.0,
                    ),
                ),
                is_2d=False,
            ),
        ]
    elif mode == "1D":
        spacers = [
            Spacer(
                s=0.5,
                edges=(
                    SpacerEdge(
                        i=0,
                        j=1,
                        k_n=0.0,
                        c_n=0.0,
                        k_b=5.0e4,
                        c_b=200.0,
                        m=0.0,
                        delta_n=0.0,
                        delta_b=0.0,
                    ),
                ),
                is_2d=False,
            ),
        ]
    elif mode == "2D":
        spacers = [
            Spacer(
                s=0.5,
                edges=(
                    SpacerEdge(
                        i=0,
                        j=1,
                        k_n=0.0,
                        c_n=0.0,
                        k_b=5.0e4,
                        c_b=200.0,
                        m=0.0,
                        delta_n=0.0,
                        delta_b=0.0,
                        j_b=j,
                        j_t=j,
                        l0=0.4,
                    ),
                ),
                is_2d=True,
                width=width,
            ),
        ]
    else:
        raise ValueError(f"Unknown mode {mode!r}. Choose 'None', '1D', or '2D'.")

    geometry = [(0.0, 0.0), (0.4, 0.0)]
    span = _span()

    bundle = Bundle(
        cables=[cable, cable],
        spans=[span, span],
        spacers=spacers,
        geometry=geometry,
    )

    ns = 81
    is_uniform = mode != "2D"

    params = simulation.Parameters(
        ns=ns,
        t0=0.0,
        tf=6.0,
        dt=2.0e-4,
        dr=dr,
        pp=True,
    )

    s_centre = 0.30
    sigma = 0.005

    def bump(s):
        u = 0.01 * np.exp(-((s - s_centre) ** 2) / (2.0 * sigma**2))
        u[0] = 0.0
        u[-1] = 0.0
        return u

    ic = InitialConditions(ub=[bump, None])
    results = solve(
        bundle,
        ns,
        params,
        is_uniform,
        force=None,
        zt=0.0,
        initial_conditions=ic,
    )

    return compute_bundle_energy(results, bundle)


def plot_energy_balance(energy, title_suffix=""):
    """Plot power balance and energy balance diagnostics."""
    t = energy["t"]

    plt.figure(figsize=(10, 5))
    plt.title(f"Power balance {title_suffix}".strip())
    plt.plot(t, energy["P_kin"], label="kin")
    plt.plot(t, energy["P_pot"], label="pot")
    plt.plot(t, energy["P_diss"], label="dissip")
    plt.plot(t, energy["P_ext"], label="ext")
    plt.plot(t, energy["P_balance"], "k--", label="total (residual)")
    plt.xlabel("Time [s]")
    plt.ylabel("Power [W]")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.figure(figsize=(10, 5))
    plt.title(f"Energy balance {title_suffix}".strip())
    plt.plot(t, energy["E_kin"], label="kin")
    plt.plot(t, energy["E_pot"], label="pot")
    plt.plot(t, energy["E_diss"], label="dissip")
    plt.plot(t, energy["E_ext"], label="ext")
    plt.plot(
        t,
        energy["E_kin"] + energy["E_pot"] + energy["E_diss"] - energy["E_ext"],
        "k--",
        label="total (conserved)",
    )
    plt.xlabel("Time [s]")
    plt.ylabel("Energy [J]")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


###########
# COMPARISON OF WIDTH CHANGE
###########


def comparative_study():
    plt.figure(figsize=(12, 6))

    print("Simulation: no spacer...")
    e_none = run_simulation(200, mode="None")
    plt.plot(
        e_none["t"],
        e_none["transfer_pct"],
        color="black",
        linestyle="--",
        linewidth=2,
        label="Cable 1 (No spacer)",
    )

    print("Simulation: 1D...")
    e_1d = run_simulation(200, mode="1D")
    plt.plot(
        e_1d["t"],
        e_1d["transfer_pct"],
        color="blue",
        linestyle="-",
        alpha=0.7,
        label="Cable 1 (1D)",
    )

    widths_to_test = [0.01, 0.05, 0.20]  # 1cm, 5cm, 20cm
    colors = ["r", "g", "m"]

    for w, col in zip(widths_to_test, colors):
        print(f"Simulation: 2D width = {w}m ...")
        e_2d = run_simulation(200, mode="2D", width=w)
        plt.plot(
            e_2d["t"],
            e_2d["transfer_pct"],
            color=col,
            linestyle="-",
            label=f"Cable 1 (2D, width={w}m)",
        )

    plt.xlabel("Time [s]")
    plt.ylabel("Mechanical energy in cable 1 (% of initial mechanical energy)")
    plt.title("Energy transfer: cable 1 (passive) from cable 0 (excited)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


###########
# COMPARISON OF TORSION STIFFNESS CHANGE
###########


def comparative_study_j_coef():
    plt.figure(figsize=(12, 6))

    print("Simulation: no spacer...")
    e_none = run_simulation(0, mode="None")
    plt.plot(
        e_none["t"],
        e_none["transfer_pct"],
        color="black",
        linestyle="--",
        linewidth=2,
        label="Cable 1 (No spacer)",
    )

    print("Simulation: 1D...")
    e_1d = run_simulation(0, mode="1D")
    plt.plot(
        e_1d["t"],
        e_1d["transfer_pct"],
        color="blue",
        linestyle="-",
        alpha=0.7,
        label="Cable 1 (1D)",
    )

    j_to_test = [0, 20000, 2000000]
    colors = ["r", "g", "m"]

    for j_val, col in zip(j_to_test, colors):
        print(f"Simulation: torsion stiffness = {j_val}Nm/rad ...")
        e_2d = run_simulation(j_val, mode="2D")
        plt.plot(
            e_2d["t"],
            e_2d["transfer_pct"],
            color=col,
            linestyle="-",
            label=f"Cable 1 (2D, J={j_val}Nm/rad)",
        )

    plt.xlabel("Time [s]")
    plt.ylabel("Mechanical energy in cable 1 [% of $E_0$]")
    plt.title("Energy transfer: cable 1 (passive) from cable 0 (excited)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


###########
# ENERGY & POWER BALANCE DIAGNOSTIC
###########


def balance_study():
    print("Simulation: 2D energy/power balance...")
    energy = run_simulation(200, mode="2D", width=0.05)
    max_rel_err = np.max(np.abs(energy["E_balance"])) / energy["E_init"]
    print(f"Initial energy E_init = {energy['E_init']:.4e} J")
    print(f"Max relative energy balance error = {100.0 * max_rel_err:.3f} %")
    plot_energy_balance(energy, title_suffix="(2D, width=0.05m, J=200)")


if __name__ == "__main__":
    STUDY = "torsion"  # "width", "torsion", or "balance"

    if STUDY == "width":
        comparative_study()
    elif STUDY == "torsion":
        comparative_study_j_coef()
    elif STUDY == "balance":
        balance_study()
    else:
        raise ValueError(
            f"Unknown study {STUDY!r}. Choose 'width', 'torsion', or 'balance'."
        )
