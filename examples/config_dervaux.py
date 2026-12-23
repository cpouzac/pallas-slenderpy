"""
Twin-conductor bundle with a twin spacer.

Two bundled sub-conductors divided into two sub-spans by a single twin spacer.
This case study reproduces a Dervaux vibration test.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from slenderpy import simulation
from slenderpy.cable.bundle.bundle import solve
from slenderpy.cable.frequency import _ip_frequencies, _op_frequencies
from slenderpy.components import Bundle, Conductor, Spacer, SpacerEdge, Span
from slenderpy.force.core import PointExcitation


def _aster570():
    return Conductor(
        mass=1.57,
        diameter=0.03105,
        axial_stiffness=3.76e07,
    )


def _span():
    return Span(
        length=40.0,
        tension=2.7795e04,
        sld=2.09,
    )


#########
# EXEMPLE DERVAUX
#########


def run() -> None:
    cable = _aster570()
    geometry = [(0.0, 0.0), (0.4, 0.0)]
    span = _span()
    bundle = Bundle(
        cables=[cable, cable],
        spans=[span, span],
        spacers=[
            Spacer(
                s=0.5,
                edges=(
                    SpacerEdge(
                        i=0,
                        j=1,
                        k_n=0.0,
                        c_n=0.0,
                        k_b=5.0e4,
                        c_b=106.0,
                        m=4.0,
                        delta_n=0.0,
                        delta_b=0.0,
                        j_b=362.8,
                        j_t=362.8,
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

    L = span.length

    params = simulation.Parameters(
        ns=ns,
        t0=0.0,
        tf=50.0,
        dt=2.0e-4,
        dr=2.0e-2,
        pp=True,
    )

    ic = None

    force_motor = PointExcitation(
        frequency=5.0,
        amplitude=80.0,
        position=1.0 / L,
        t_start=0.0,
        t_end=50.0,
        axe=0,
        nc=2,
        c=0,
        L=L,
    )

    res1, res2 = solve(
        bundle,
        ns,
        params,
        is_uniform,
        force=(force_motor,),
        zt=0.0,
        initial_conditions=ic,
    )

    ds = res1.data.attrs["ds"]
    s = np.concatenate((np.array([0.0]), np.cumsum(ds)))

    t_axis = np.asarray(res1.lot(), dtype=float)

    y1_full = res1.data["y"].values
    y2_full = res2.data["y"].values

    fb1 = res1.data.attrs["FB"]
    fb2 = res2.data.attrs["FB"]

    x_sim = res1.state["position"][0]
    x_force = x_sim if fb1.shape[-1] == len(x_sim) else x_sim[1:-1]

    s_motor = 1.0 / L
    s_sensor = 0.5

    target_s = [s_motor, s_sensor]
    positions = ["motor position", "midspan"]

    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    f_ip = _ip_frequencies(
        lspan=L,
        tension=span.tension,
        sld=span.sld,
        linm=cable.mass,
        axs=cable.axial_stiffness,
        n=6,
    )
    f_op = _op_frequencies(
        lspan=L,
        tension=span.tension,
        sld=span.sld,
        linm=cable.mass,
        n=6,
    )
    print("Modes dans le plan (normal) :", f_ip)
    print("Modes hors plan (binormal)  :", f_op)

    n_pos = len(positions)
    fig_disp, axes_disp = plt.subplots(n_pos, 1, figsize=(10, 4 * n_pos), sharex=True)
    fig_force, axes_force = plt.subplots(n_pos, 1, figsize=(10, 4 * n_pos), sharex=True)
    axes_disp = np.atleast_1d(axes_disp)
    axes_force = np.atleast_1d(axes_force)

    dt_out = float(t_axis[1] - t_axis[0])
    freq_pos = np.fft.rfftfreq(t_axis.size, d=dt_out)

    for idx, (s_pos, pos) in enumerate(zip(target_s, positions)):
        i_los = int(np.argmin(np.abs(s - s_pos)))
        y1 = y1_full[:, i_los] - y1_full[0, i_los]
        y2 = y2_full[:, i_los] - y2_full[0, i_los]

        i_grid = int(np.argmin(np.abs(x_force - s_pos * L)))
        force1 = fb1[:, i_grid]
        force2 = fb2[:, i_grid]

        ax_d = axes_disp[idx]
        ax_d.plot(t_axis, y1, label=f"Binormal displacement at {pos} (cable 1)")
        ax_d.plot(t_axis, y2, label=f"Binormal displacement at {pos} (cable 2)")
        ax_d.set_ylabel("Displacement [m]")
        ax_d.grid(True, alpha=0.3)
        ax_d.legend()

        ax_f = axes_force[idx]
        ax_f.plot(t_axis, force1, label=f"Binormal force at {pos} (cable 1)")
        ax_f.plot(t_axis, force2, label=f"Binormal force at {pos} (cable 2)")
        ax_f.set_ylabel("Force [N]")
        ax_f.grid(True, alpha=0.3)
        ax_f.legend()

        fig_fft, ax = plt.subplots(figsize=(10, 8))
        scale = 2.0 / t_axis.size
        norm_y1 = np.abs(np.fft.rfft(y1 - np.mean(y1))) * scale
        norm_y2 = np.abs(np.fft.rfft(y2 - np.mean(y2))) * scale

        ax.plot(freq_pos, norm_y1, "tab:blue", label=f"FFT(y) at {pos} (cable 1)")
        ax.plot(freq_pos, norm_y2, "tab:orange", label=f"FFT(y) at {pos} (cable 2)")
        ax.set_xlabel("Frequency [Hz]")
        ax.set_ylabel("|FFT(y)| [m]")
        ax.grid(True)
        ax.legend()

        print(f"\nPics de fréquences à {pos} (x ≈ {s_pos * L:.2f} m) :")
        for norm_y, color, cable_label in (
            (norm_y1, "tab:blue", "cable 1"),
            (norm_y2, "tab:orange", "cable 2"),
        ):
            peaks, _ = signal.find_peaks(norm_y)
            if peaks.size > 0:
                values = norm_y[peaks]
                top_idx = np.flip(np.argsort(values))[:5]
                f_peaks = freq_pos[peaks]
                peaks_str = ", ".join(
                    f"{f_peaks[idx_p]:.2f} Hz (amp={values[idx_p]:.3g} m)"
                    for idx_p in top_idx
                )
                print(f"  {cable_label} : {peaks_str}")
                for idx_p in top_idx:
                    ax.text(
                        f_peaks[idx_p],
                        values[idx_p],
                        f"f={f_peaks[idx_p]:.2f}Hz",
                        color=color,
                    )
            else:
                print(f"  {cable_label} : aucun pic détecté")

        fig_fft.tight_layout()
        safe_pos = pos.replace(" ", "_").replace("/", "_")
        fig_fft.savefig(os.path.join(results_dir, f"fft_{safe_pos}_f2.png"), dpi=300)

    axes_disp[-1].set_xlabel("Time [s]")
    axes_force[-1].set_xlabel("Time [s]")

    fig_disp.tight_layout()
    fig_disp.savefig(
        os.path.join(results_dir, "displacements_all_positions_f2.png"), dpi=300
    )

    fig_force.tight_layout()
    fig_force.savefig(os.path.join(results_dir, "forces_all_positions_f2.png"), dpi=300)

    plt.show()


if __name__ == "__main__":
    run()
