
"""
Twin-conductor bundle with a twin spacer.

Two bundled sub-conductors divided into two sub-spans by a single twin spacer.
This case study reproduces a Dervaux vibration test.
"""


import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
import os
from slenderpy import simulation
from slenderpy.force.wind import ConstantWind
from slenderpy.wake import aero_force_bundle
from slenderpy.cable.bundle.bundle import Bundle, InitialConditions
from slenderpy.cable.bundle.cable import Cable
from slenderpy.cable.bundle.spacer import twin_spacer, Spacer, SpacerEdge
from slenderpy.cable.frequency import _ip_frequencies, _op_frequencies
from slenderpy.force.core import AeroForceBundle, PointExcitation, Gravity


def _aster570():
    return Cable(
        mass=1.57,
        diameter=0.03105,
        EA=3.76e07,
        spanlength=40.0,
        tension=2.7795e04,
        h=2.09,
    )



#########
# EXEMPLE DERVAUX
#########

def run() -> None:
    cable = _aster570()
    geometry = [(0.0, 0.0), (0.4, 0.0)]
    bundle = Bundle(
        cables=[cable, cable],
        spacers=[twin_spacer(s=1./2, k_n = 0.0, c_n=0.0, k_b=5.0e4, c_b=106.0, m = 0.0,
                             is_2d = True, delta_n=0.0, delta_b=0.0, j_b=362.8, j_t=362.8, width=0.0325, l0 = 0.4)],
        geometry=geometry,
    )

    ns = 81
    is_uniform = False
    s = np.linspace(0.0, 1.0, ns)
    ds = np.diff(s)

    L = bundle.cables[0].length
    m = bundle.cables[0].mass
    g = bundle.cables[0].g
    tAd = float(np.sqrt(L / g))
    uAd = L / tAd

    spacer_data, ns, ds = bundle._prepare_spacers(ds, L, m, g, tAd, is_uniform)
    
    los = np.cumsum(ds)[:-1].tolist()

    params = simulation.Parameters(
        ns=ns,
        t0=0.0,
        tf=200.0,
        dt=2.0e-3,
        dr=2.0e-2,
        los=los,
        pp=True,)

    ic = InitialConditions(un=[np.zeros(ns), np.zeros(ns)])

    force_motor = PointExcitation(frequency = 3.24,
        amplitude = 80.0,
        position = 1./L,
        t_start = 0.0,
        t_end = 200.0,
        axe = 0,
        nc = 2,
        c = 0,
        L = L,)
    

    my_wind = ConstantWind(speed=0.0)


    res = bundle.solve(spacer_data, ds, ns, params, force=(force_motor,), zt=0.0, initial_conditions=ic)

    t_axis = np.asarray(res.lot())
    los_arr = np.asarray(res.los())
    s_grid = np.concatenate(([0.0], np.cumsum(ds)))

    t_full = np.arange(params.nt)*params.dt

    un0 = res.data["ub_0"].values 
    un1 = res.data["ub_1"].values

    s_motor = 1./L 
    s_sensor = 0.5   
    s_fatigue = 0.50263                   
    target_s = [s_motor, s_sensor]
    positions = ["motor position", "midspan"]

    zeros_state = [np.zeros_like(s_grid), np.zeros_like(s_grid)]
  
    
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    n_pos = len(positions)

    fig_disp, axes_disp = plt.subplots(n_pos, 1, figsize=(10, 4 * n_pos), sharex=True)
    fig_force, axes_force = plt.subplots(n_pos, 1, figsize=(10, 4 * n_pos), sharex=True)

    axes_disp = np.atleast_1d(axes_disp)
    axes_force = np.atleast_1d(axes_force)

    FN = res.data.attrs["FN"]


    for idx, (s_pos, pos) in enumerate(zip(target_s, positions)):
        i_los = int(np.argmin(np.abs(los_arr - s_pos)))
        z1 = un0[:, i_los]
        z2 = un1[:, i_los]

        i_grid = int(np.argmin(np.abs(s_grid[1:-1] - s_pos)))
        force1 = FN[:, 0, i_grid]
        force2 = FN[:, 1, i_grid]

        ax_d = axes_disp[idx]
        ax_d.plot(t_axis, z1, label=f"Binormal displacement at {pos} (cable 1)")
        ax_d.plot(t_axis, z2, label=f"Binormal displacement at {pos} (cable 2)")
        ax_d.set_ylabel("Displacement [m]")
        ax_d.grid(True, alpha=0.3)
        ax_d.legend()


        ax_f = axes_force[idx]
        ax_f.plot(t_axis, force1, label=f"Binormal force at {pos} (cable 1)")
        ax_f.plot(t_axis, force2, label=f"Binormal force at {pos} (cable 2)")
        ax_f.set_ylabel("Force [N]")
        ax_f.grid(True, alpha=0.3)
        ax_f.legend()

        fig_fft = plt.figure(figsize=(10, 8))
        ax = fig_fft.add_subplot(111)

        dt_out = t_axis[1] - t_axis[0]
        freq = np.fft.fftfreq(t_axis.shape[-1], dt_out)
        keep = freq >= 0
        freq_pos = freq[keep]

        fourier_z1 = np.fft.fft(z1 - np.mean(z1))
        norm_z1 = np.abs(fourier_z1)[keep]

        fourier_z2 = np.fft.fft(z2 - np.mean(z2))
        norm_z2 = np.abs(fourier_z2)[keep]

        ax.plot(freq_pos, norm_z1, "tab:blue", label=f"FFT(z) at {pos} (cable 1)")
        ax.plot(freq_pos, norm_z2, "tab:orange", label=f"FFT(z) at {pos} (cable 2)")
        ax.set_xlabel("Frequency [Hz]")
        ax.set_ylabel("|FFT(z)|")
        ax.grid(True)
        ax.legend()

        print(f"Pics de fréquences à {pos} ")
        f_ip = _ip_frequencies(
            lspan=L,
            tension=cable.tension,
            sld=cable.h,
            linm=cable.mass,
            axs=cable.EA,
            n=6,
        )
        f_op = _op_frequencies(
            lspan=L,
            tension=cable.tension,
            sld=cable.h,
            linm=cable.mass,
            n=6,
                )
        print("Modes dans le plan (normal) :", f_ip)
        print("Modes hors plan (binormal)  :", f_op)
        for norm_z, color, cable_label in (
            (norm_z1, "tab:blue", "cable 1"),
            (norm_z2, "tab:orange", "cable 2"),
        ):
            peaks, _ = signal.find_peaks(norm_z)
            if peaks.size > 0:
                values = norm_z[peaks]
                top_idx = np.flip(np.argsort(values))[:5]
                f_peaks = freq_pos[peaks]

                peaks_str = ", ".join(
                    f"{f_peaks[idx_p]:.2f} Hz (amp={values[idx_p]:.3g})"
                    for idx_p in top_idx
                )
                print(f"  {cable_label} : {peaks_str}")

                for idx_p in top_idx:
                    ax.text(f_peaks[idx_p], values[idx_p], f"f={f_peaks[idx_p]:.2f}Hz", color=color)
            else:
                print(f"  {cable_label} : aucun pic détecté")
        fig_fft.tight_layout()
        safe_pos = str(pos).replace(" ", "_").replace("/", "_")
        fig_fft.savefig(os.path.join(results_dir, f"fft_{safe_pos}_f2.png"), dpi=300)

    axes_disp[-1].set_xlabel("Time [s]")
    axes_force[-1].set_xlabel("Time [s]")

    fig_disp.tight_layout()
    fig_disp.savefig(os.path.join(results_dir, "displacements_all_positions_f2_masse_0_f_3.34.png"), dpi=300)

    fig_force.tight_layout()
    fig_force.savefig(os.path.join(results_dir, "forces_all_positions_f2_sans_masse_0_f_3.24.png"), dpi=300)

    plt.show()

if __name__ == "__main__":
    run()

