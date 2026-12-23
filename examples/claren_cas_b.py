"""
Twin-conductor bundle with a twin spacer.

Two bundled sub-conductors divided into two sub-spans by a single vertical twin spacer.
This is a reproduction of a study case from Caren's paper "THE VIBRATIONS OF TRANSMISSION
LINE CONDUCTOR BUNDLES".
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from slenderpy import simulation
from slenderpy.cable.bundle.bundle import solve
from slenderpy.components import Bundle, Conductor, Spacer, SpacerEdge, Span
from slenderpy.force.core import PointExcitation


def _claren():
    return Conductor(
        mass=1.981,
        diameter=0.0315,
        axial_stiffness=4.69278e07,
    )


def _span():
    return Span(
        length=46.52,
        tension=4.6582e04,
        sld=0.0,
    )


def run() -> None:
    cable = _claren()
    span = _span()
    geometry = [(0.0, 0.0), (0.0, 0.4)]
    bundle = Bundle(
        cables=[cable, cable],
        spans=[span, span],
        spacers=[
            Spacer(
                s=15.0 / 46.52,
                edges=(
                    SpacerEdge(
                        i=0,
                        j=1,
                        k_n=5 * 9.81 * 1000,
                        c_n=106.0,
                        k_b=0.0,
                        c_b=0.0,
                        m=0.0,
                        delta_n=0.0,
                        delta_b=0.0,
                        j_b=362.8,
                        j_t=0.0,
                        l0=0.4,
                    ),
                ),
                is_2d=True,
                width=0.035,
            ),
            Spacer(
                s=31.0 / 46.52,
                edges=(
                    SpacerEdge(
                        i=0,
                        j=1,
                        k_n=5 * 9.81 * 1000,
                        c_n=106.0,
                        k_b=0.0,
                        c_b=0.0,
                        m=0.0,
                        delta_n=0.0,
                        delta_b=0.0,
                        j_b=362.8,
                        j_t=0.0,
                        l0=0.4,
                    ),
                ),
                is_2d=True,
                width=0.035,
            ),
        ],
        geometry=geometry,
    )

    ns = 81
    is_uniform = False

    params = simulation.Parameters(
        ns=ns,
        t0=0.0,
        tf=20.0,
        dt=2.0e-4,
        dr=5.0e-3,
        pp=True,
    )

    ic = None

    freq_exc = 8.93

    force_motor = PointExcitation(
        frequency=freq_exc,
        amplitude=9.81,
        position=4.5,
        t_start=0.0,
        t_end=50.0,
        axe=1,
        nc=2,
        c=0,
    )

    res1, res2 = solve(
        bundle,
        ns,
        params,
        is_uniform,
        force=(force_motor,),
        zt=0.02,
        initial_conditions=ic,
    )

    ds = res1.data.attrs["ds"]
    s = np.cumsum(ds)

    # Extraction des données
    L = span.length
    t_axis = np.asarray(res1.lot(), dtype=float)

    x_int = s * L
    x_full = np.concatenate(([0.0], x_int))

    z_cables = [res1.data["z"].values, res2.data["z"].values]

    fn1 = res1.data.attrs["FN"]
    FN = np.stack([fn1, res2.data.attrs["FN"]], axis=1) if fn1.ndim == 2 else fn1

    x_sim = res1.state["position"][0]
    x_fn = x_sim if FN.shape[-1] == len(x_sim) else x_sim[1:-1]

    peak_f_per_cable = np.max(np.abs(FN), axis=(0, 2))
    idx_b = int(np.argmax(peak_f_per_cable))
    idx_a = 1 - idx_b
    z_a, z_b = z_cables[idx_a], z_cables[idx_b]

    i_motor = int(np.argmax(np.max(np.abs(FN[:, idx_b, :]), axis=0)))
    x_motor = float(x_fn[i_motor])
    f_motor_t = FN[:, idx_b, i_motor]

    # =========================================================
    # 2. Extraction des amplitudes et phases
    # =========================================================
    omega = 2.0 * np.pi * freq_exc
    T_exc = 1.0 / freq_exc
    dt_out = float(t_axis[1] - t_axis[0])
    n_periods = min(20, max(1, int((t_axis[-1] - t_axis[0]) / T_exc / 3)))
    n_win = max(10, int(round(n_periods * T_exc / dt_out)))

    def _extract_phasor(sig: np.ndarray, t_sub: np.ndarray, w: float) -> np.ndarray:
        M = np.column_stack([np.cos(w * t_sub), np.sin(w * t_sub), np.ones_like(t_sub)])
        coef, *_ = np.linalg.lstsq(M, sig, rcond=None)
        return coef[0] - 1j * coef[1]

    sl = slice(-n_win, None)
    t_win = t_axis[sl]
    F_cplx = _extract_phasor(f_motor_t[sl], t_win, omega)
    Ua = _extract_phasor(z_a[sl, :], t_win, omega)
    Ub = _extract_phasor(z_b[sl, :], t_win, omega)

    if len(t_axis) >= 2 * n_win:
        sl_prev = slice(-2 * n_win, -n_win)
        Ub_prev = _extract_phasor(z_b[sl_prev, :], t_axis[sl_prev], omega)
        amp_max = float(np.max(np.abs(Ub)))
        rel_diff = abs(amp_max - float(np.max(np.abs(Ub_prev)))) / max(amp_max, 1e-12)
        print(
            f"Convergence régime permanent (écart sur {n_periods} périodes) : "
            f"{100.0 * rel_diff:.2f} %"
        )

    amp_a_full = np.abs(Ua) * 1e3
    amp_b_full = np.abs(Ub) * 1e3

    phi_a_deg = np.degrees(np.angle(Ua / F_cplx))
    phi_b_deg = np.degrees(np.angle(Ub / F_cplx))

    # =========================================================
    # 3. Comparaison au tableau de référence (Claren et al.)
    # =========================================================
    ref_a = [
        ("2'a", 9.0, 0.06, -24.0),
        ("2''a", 10.0, 0.20, -33.0),
        ("2'''a", 11.0, 0.30, -33.0),
        ("3a", 15.0, 0.40, -28.0),
        ("6a", 18.8, 1.00, -90.0),
        ("6a(2)", 27.2, 1.00, None),
        ("7a", 31.0, 0.20, +41.0),
        ("8a", 34.0, 0.33, None),
    ]
    ref_b = [
        ("F", x_motor, None, -60.0),
        ("2'b", 9.0, 0.50, +171.0),
        ("2''b", 10.0, 0.60, +168.0),
        ("2'''b", 11.0, 0.50, +168.0),
        ("3b", 15.0, 0.22, +44.0),
        ("6b", 18.8, 1.00, +85.0),
        ("6b(2)", 27.2, 1.00, None),
        ("7b", 31.0, 0.18, -50.0),
        ("8b", 34.0, 0.33, None),
    ]

    print("\n=== Comparaison tableau Claren ===")
    print(
        f"{'Point':<7} {'x [m]':>6} | "
        f"{'Amp sim [mm]':>12} {'Amp Claren C':>12} | "
        f"{'Phi sim [°]':>11} {'Phi Claren C':>12}"
    )
    print("-" * 72)

    i_mot_int = int(np.argmin(np.abs(x_full - x_motor)))
    print(
        f"{'F':<7} {x_motor:6.2f} | {'—':>12} {'—':>12} | "
        f"{-phi_b_deg[i_mot_int]:+11.1f} {50.0:+12.1f}  (phi_F)"
    )

    for ref_list, amp_arr, phi_arr in (
        (ref_a, amp_a_full, phi_a_deg),
        (ref_b, amp_b_full, phi_b_deg),
    ):
        for name, x_pt, amp_c, phi_c in ref_list:
            if name == "F":
                continue
            idx_x = int(np.argmin(np.abs(x_full - x_pt)))
            amp_c_str = f"{amp_c:12.3f}" if amp_c is not None else f"{'—':>12}"
            phi_c_str = f"{phi_c:+12.1f}" if phi_c is not None else f"{'—':>12}"
            print(
                f"{name:<7} {x_full[idx_x]:6.2f} | "
                f"{amp_arr[idx_x]:12.3f} {amp_c_str} | "
                f"{phi_arr[idx_x]:+11.1f} {phi_c_str}"
            )

    # =========================================================
    # 4. Tracés : amplitudes et phases
    # =========================================================
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    spacer_xs = (15.0, 31.0)

    def _decorate_ax(
        ax,
        title: str,
        y_label: str,
        y_lim: tuple[float, float],
        y_text: float,
        show_F: bool,
    ) -> None:
        for xs in spacer_xs:
            ax.axvline(xs, color="tab:gray", ls="--", lw=1.0)
            ax.text(xs, y_text, " S", color="tab:gray", fontsize=9)
        if show_F:
            ax.axvline(x_motor, color="tab:blue", ls=":", lw=1.2)
            ax.text(x_motor, y_text, " F", color="tab:blue", fontsize=9)
        ax.set_ylabel(y_label)
        ax.set_ylim(*y_lim)
        ax.set_xlim(0.0, L)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    # Amplitudes
    fig5, (ax5a, ax5b) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, sharey=True)
    for ax, amp_full, ref, title, show_F in (
        (ax5a, amp_a_full, ref_a, "a) Upper cable (passive)", False),
        (ax5b, amp_b_full, ref_b, "b) Bottom cable (excited)", True),
    ):
        ax.plot(x_full, amp_full, "k-", lw=1.8, label="Simulation")
        ref_amp = [r for r in ref if r[2] is not None]
        ax.plot(
            [r[1] for r in ref_amp],
            [r[2] for r in ref_amp],
            "r+",
            ms=9,
            mew=1.8,
            label="Claren",
        )
        _decorate_ax(ax, title, "Max displacement [mm]", (0.0, 1.25), 0.03, show_F)

    ax5b.set_xlabel("Distance along span [m]")
    fig5.suptitle("Max cable displacement vs distance")
    fig5.tight_layout()
    fig5.savefig(os.path.join(results_dir, "claren_fig5_amplitudes_clean.png"), dpi=300)

    # Phases
    fig6, (ax6a, ax6b) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, sharey=True)
    for ax, phi_deg, ref, title, show_F in (
        (ax6a, phi_a_deg, ref_a, "a) Upper cable (passive)", False),
        (ax6b, phi_b_deg, ref_b, "b) Bottom cable (excited)", True),
    ):
        ax.plot(x_full, phi_deg, "k-", lw=1.6, label="Simulation")
        ref_phi = [r for r in ref if r[3] is not None]
        ax.plot(
            [r[1] for r in ref_phi],
            [r[3] for r in ref_phi],
            "r+",
            ms=9,
            mew=1.8,
            label="Claren",
        )
        _decorate_ax(
            ax, title, r"Phase $\varphi$ [deg]", (-180.0, 180.0), -172.0, show_F
        )
        ax.set_yticks(np.arange(-180, 181, 60))

    ax6b.set_xlabel("Distance along span [m]")
    fig6.suptitle("Phase vs distance along span")
    fig6.tight_layout()
    fig6.savefig(os.path.join(results_dir, "claren_fig6_phases_clean.png"), dpi=300)

    plt.show()


if __name__ == "__main__":
    run()
