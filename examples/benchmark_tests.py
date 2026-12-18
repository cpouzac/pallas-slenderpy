"""
Twin-conductor bundle with a twin spacer.
Benchmarks illustrant les principes de Georgi (1C, 1E, 1F) et Gómez et al. (2A, 2C, 2D).
"""

import os
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal


from slenderpy import simulation
from slenderpy.cable.bundle.bundle import Bundle, InitialConditions
from slenderpy.cable.bundle.cable import Cable
from slenderpy.cable.bundle.spacer import twin_spacer
from slenderpy.force.core import PointExcitation



K_N, C_N = 0.0, 0.0
K_B, C_B = 5.0e4, 106.0

RESULTS_ROOT = "results"


def _aster570() -> Cable:
    return Cable(
        mass=1.57,
        diameter=0.03105,
        EA=3.76e07,
        spanlength=40.0,
        tension=2.7795e04,
        h=0.0,
    )


def run_case(
    folder: str,
    case_name: str,
    freq_exc: float,
    amp1: float,
    amp2: float,
    zt: float,
    m_spacer: float = 0.0,
    tf: float = 60.0,
    pos_exc: float | None = None,
    t_end_exc: float | None = None,
    target_s: list[float] | None = None,
    pos_labels: list[str] | None = None,
    f_max_fft: float = 10.0,
    k_n: float = K_N,
    c_n: float = C_N,
    k_b: float = K_B,
    c_b: float = C_B,
) -> None:

    """Runs a simulation and save plots of displacement and frequency spectrum."""
    cable = _aster570()
    geometry = [(0.0, 0.0), (0.4, 0.0)]
    bundle = Bundle(
        cables=[cable, cable],
        spacers=[
            twin_spacer(
                s=0.5,
                k_n=k_n,
                c_n=c_n,
                k_b=k_b,
                c_b=c_b,
                m=m_spacer,
                is_2d=True,
                delta_n=0.0,
                delta_b=0.0,
                j_b=362.8,
                j_t=362.8,
                width=0.0325,
                l0=0.4,)],
        geometry=geometry,)

    ns = 81
    s = np.linspace(0.0, 1.0, ns)
    ds = np.diff(s)

    L = bundle.cables[0].length
    m = bundle.cables[0].mass
    g = bundle.cables[0].g
    tAd = float(np.sqrt(L / g))

    spacer_data, ns, ds = bundle._prepare_spacers(ds, L, m, g, tAd, False)
    los = np.cumsum(ds)[:-1].tolist()

    params = simulation.Parameters(
        ns=ns,
        t0=0.0,
        tf=tf,
        dt=2.0e-4,
        dr=2.0e-2,
        los=los,
        pp=True,)

    if folder == "2D_vibrations_libres":

        s_grid = np.concatenate((np.array([0.0]), np.cumsum(ds)))
        h_init = 0.01  
        tri = np.where(s_grid <= 0.5, h_init * 2.0 * s_grid, h_init * 2.0 * (1.0 - s_grid))
        tri[0] = 0.0
        tri[-1] = 0.0
        ic = InitialConditions(ub=[tri, tri])

    else:
        ic = InitialConditions(un=[np.zeros(ns), np.zeros(ns)])
    
    pos = (1.0 / L) if pos_exc is None else pos_exc
    t_stop = tf if t_end_exc is None else t_end_exc
  

    force_1 = PointExcitation(
        frequency=freq_exc,
        amplitude=amp1,
        position=pos,
        t_start=0.0,
        t_end=t_stop,
        axe=0,
        nc=2,
        c=0,
        L=L,)
    force_2 = PointExcitation(
        frequency=freq_exc,
        amplitude=amp2,
        position=pos,
        t_start=0.0,
        t_end=t_stop,
        axe=0,
        nc=2,
        c=1,
        L=L,)

    print(f"\n=== [{folder}] {case_name} (f={freq_exc} Hz, A=({amp1}, {amp2}), zt={zt}, m={m_spacer} kg) ===")
    res = bundle.solve(
        spacer_data,
        ds,
        ns,
        params,
        force=(force_1, force_2),
        zt=zt,
        initial_conditions=ic,)

    t_axis = np.asarray(res.lot())
    los_arr = np.asarray(res.los())
    ub0 = res.data["ub_0"].values
    ub1 = res.data["ub_1"].values

    if target_s is None:
        target_s = [0.25, 0.75]
        pos_labels = ["Mid subspan 1 (s=0.25)", "Mid subspan 2 (s=0.75)"]
    elif pos_labels is None:
        pos_labels = [f"s={val:.2f}" for val in target_s]

    out_dir = os.path.join(RESULTS_ROOT, folder)
    os.makedirs(out_dir, exist_ok=True)

    n_pos = len(target_s)
    n_pos = 11
    fig_disp, axes_disp = plt.subplots(n_pos, 1, figsize=(10, 3.6 * n_pos), sharex=True)
    fig_fft, axes_fft = plt.subplots(n_pos, 1, figsize=(10, 3.6 * n_pos), sharex=True)
    axes_disp = np.atleast_1d(axes_disp)
    axes_fft = np.atleast_1d(axes_fft)

    dt_out = t_axis[1] - t_axis[0]
    freq = np.fft.rfftfreq(t_axis.size, dt_out)
    mask = freq <= f_max_fft

    if folder == "2D_vibrations_libres":
        i_max = np.argmax(np.max(np.abs(ub0), axis=0))
        z = ub0[:, i_max] - np.mean(ub0[:, i_max])
       
        T=0.6004

        n_steps = 8
        times = np.linspace(0.0, T, n_steps + 1)
        colors = plt.cm.viridis(np.linspace(0, 1, len(times)))

        fig_disp, ax = plt.subplots(figsize=(10, 6))

        for k, (s_pos, color) in enumerate(zip(times, colors)):
            i_los = int(np.argmin(np.abs(t_axis - s_pos)))
            z1 = ub0[i_los, :]
            z2 = ub1[i_los, :]

            if k == 0:
                lbl = "t = 0"
            elif k == n_steps:
                lbl = f"t = T ({s_pos:.2f} s)"
            else:
                lbl = f"t = {k}T/{n_steps} ({s_pos:.2f} s)"

            ax.plot(los_arr, z1, "-", color=color, lw=1.1, label=lbl)
            ax.plot(los_arr, z2, "--", color=color, lw=1.1)

        ax.set_title("Déplacement (trait plein : Cable 1, pointillés : Cable 2)")
        ax.set_xlabel("Position le long du câble [m]")
        ax.set_ylabel("Déplacement ub [m]")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", ncol=2, fontsize="small")


        multiples = [0, 1, 2, 3, 10]
        colors_per = plt.cm.plasma(np.linspace(0.0, 0.85, len(multiples)))
        styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]

        fig_per, ax_per = plt.subplots(figsize=(10, 6))

        for mult, color, ls in zip(multiples, colors_per, styles):
            t_target = mult * T
            if t_target > t_axis[-1]:
                print(f"Attention : t = {mult}T ({t_target:.2f} s) dépasse tf ({t_axis[-1]:.2f} s)")
                continue

            i_t = int(np.argmin(np.abs(t_axis - t_target)))
            t_actual = t_axis[i_t]
            lbl = "t = 0" if mult == 0 else f"t = {mult}T ({t_actual:.2f} s)"

            ax_per.plot(los_arr, ub0[i_t, :], ls=ls, color=color, lw=1.6, label=f"{lbl} (Cable 1)")
            ax_per.plot(los_arr, ub1[i_t, :], ls=ls, color=color, lw=1.0, alpha=0.5)

        ax_per.set_title("Évolution sur plusieurs périodes : t = 0, T, 2T, 3T, 10T")
        ax_per.set_xlabel("Position le long du câble [m]")
        ax_per.set_ylabel("Déplacement ub [m]")
        ax_per.grid(True, alpha=0.3)
        ax_per.legend(loc="upper right", fontsize="small")
        fig_per.tight_layout()
        fig_per.savefig(os.path.join(out_dir, f"periodes_{case_name}.png"), dpi=300)
        plt.close(fig_per)

    else:
   

        for idx, (s_pos, label) in enumerate(zip(target_s, pos_labels)):
            i_los = int(np.argmin(np.abs(los_arr - s_pos)))
            z1 = ub0[:, i_los]
            z2 = ub1[:, i_los]

            # Displacement
            ax_d = axes_disp[idx]
            ax_d.plot(t_axis, z1, label="Cable 1", lw=1.1)
            ax_d.plot(t_axis, z2, "--", label="Cable 2", lw=1.1)
            ax_d.set_title(label)
            ax_d.set_ylabel("Déplacement ub [m]")
            ax_d.grid(True, alpha=0.3)
            ax_d.legend(loc="upper right")

            # FFT
            norm_z1 = np.abs(np.fft.rfft(z1 - np.mean(z1))) * (2.0 / t_axis.size)
            norm_z2 = np.abs(np.fft.rfft(z2 - np.mean(z2))) * (2.0 / t_axis.size)

            ax_f = axes_fft[idx]
            ax_f.plot(freq[mask], norm_z1[mask], "tab:blue", label="Cable 1", lw=1.2)
            ax_f.plot(freq[mask], norm_z2[mask], "tab:orange", ls="--", label="Cable 2", lw=1.2)
            ax_f.set_title(label)
            ax_f.set_ylabel("Amplitude FFT [m]")
            ax_f.set_xlim(0.0, f_max_fft)
            ax_f.grid(True, alpha=0.3)
            ax_f.legend(loc="upper right")

            # Print
            for norm_z, color, c_lbl in ((norm_z1, "tab:blue", "cable 1"), (norm_z2, "tab:orange", "cable 2")):
                peaks, _ = signal.find_peaks(norm_z[mask])
                if peaks.size > 0:
                    vals = norm_z[mask][peaks]
                    top = np.argsort(vals)[::-1][:3]
                    f_top = freq[mask][peaks][top]
                    v_top = vals[top]
                    print(
                        f"  {label} | {c_lbl} : "
                        + ", ".join(f"{fp:.2f} Hz ({vp:.3g} m)" for fp, vp in zip(f_top, v_top))
                    )
                    if c_lbl == "cable 1":
                        for fp, vp in zip(f_top, v_top):
                            ax_f.annotate(
                                f"{fp:.2f} Hz",
                                xy=(fp, vp),
                                xytext=(4, 4),
                                textcoords="offset points",
                                fontsize=8,
                                color=color,
                            )

        axes_disp[-1].set_xlabel("Temps [s]")
        axes_fft[-1].set_xlabel("Fréquence [Hz]")
        fig_fft.suptitle(f"{case_name} — Spectre de fréquences", fontsize=12)
        fig_fft.tight_layout()
        fig_fft.savefig(os.path.join(out_dir, f"fft_{case_name}.png"), dpi=300)
        plt.close(fig_fft)

    fig_disp.suptitle(f"{case_name} — Déplacement", fontsize=12)
    fig_disp.tight_layout()
    fig_disp.savefig(os.path.join(out_dir, f"disp_{case_name}.png"), dpi=300)
    plt.close(fig_disp)


# =============================================================================
# PART 1 : NO MASS (GEORGI)
# =============================================================================

def run_1A_selectivite_force() -> None:
    """
    Modes en phase (1.66 Hz) et en opposition (1.66 Hz)
    """
    folder = "1A_selectivite_force"
    target_s = [0.25, 0.75]
    labels = ["Mid-subspan 1 (s=0.25)", "Mid-subspan 2 (s=0.75)"]

    configs = [
        ("1cable", 1.0, 0.0),
        ("en_phase", 1.0, 1.0),
        ("opposition", 1.0, -1.0),
    ]
    for freq_exc, mode_tag in ((1.66, "f1_phase"), (3.24, "f1_opp")):
        for cfg_name, a1, a2 in configs:
            run_case(
                folder=folder,
                case_name=f"{mode_tag}_{cfg_name}",
                freq_exc=freq_exc,
                amp1=a1,
                amp2=a2,
                zt=0.005,
                m_spacer=0.0,
                tf=50.0,
                target_s=target_s,
                pos_labels=labels,
                f_max_fft=8.0,)


def run_1B_amortissement() -> None:
    """
    Comparaison sans amortissement (zt=0) et avec amortissement (zt=0.02)
    près du mode 3 en phase (f3 = 4.987 Hz, excitation à 5.01 Hz)
    """
    folder = "1B_amortissement"
    for zt_val, tag in ((0.0, "non_amorti_zt0"), (0.02, "amorti_zt002")):
        run_case(
            folder=folder,
            case_name=tag,
            freq_exc=5.01,
            amp1=1.0,
            amp2=1.0,
            zt=zt_val,
            m_spacer=0.0,
            tf=60.0,
            target_s=[0.5],
            pos_labels=["Mi-portée (s=0.50)"],
            f_max_fft=8.0,
        )


def run_1C_battements() -> None:
    """
    Battements sans amortissement (zt=0) autour de f3 = 4.985 Hz
    df = 0.02 Hz (f_d = 5.005 Hz, T_beat = 50 s) et df = 0.04 Hz (f_d = 5.025 Hz, T_beat = 25 s).
    """
    folder = "1C_battements"
    for freq_exc, tag in ((5.005, "df_002Hz"), (5.025, "df_004Hz")):
        run_case(
            folder=folder,
            case_name=tag,
            freq_exc=freq_exc,
            amp1=1.0,
            amp2=1.0,
            zt=0.0,
            m_spacer=0.0,
            tf=60.0,
            target_s=[0.5],
            pos_labels=["Mi-portée (s=0.50)"],
            f_max_fft=8.0,
        )


# =============================================================================
# PARTIE 2 : AVEC MASSE PONCTUELLE (GÓMEZ ET AL.)
# =============================================================================

def run_2A_modes_masse() -> None:
    """
    Pente continue (f2 = 3.33 Hz, inchangé, noeud à la masse)
    et pente discontinue (f1 = 1.66 Hz : sans masse et avec masse. f1 abaissée, la masse oscille.)
    """
    folder = "2A_modes_masse"
    target_s = [0.25, 0.5]
    labels = ["Quart de portée (s=0.25)", "Position de la masse (s=0.50)"]

    cases = [
        ("m0_f1_ref", 0.0, 1.66),
        ("m63_f1_discontinue", 62.8, 1.66),
        ("m63_f2_continue_noeud", 62.8, 3.33),]

    for tag, m_sp, f_d in cases:
        run_case(
            folder=folder,
            case_name=tag,
            freq_exc=f_d,
            amp1=1.0,
            amp2=1.0,
            zt=0.005,
            m_spacer=m_sp,
            tf=50.0,
            target_s=target_s,
            pos_labels=labels,
            f_max_fft=8.0,)


def run_2B_entre_deux_modes() -> None:
    """
    Excitation non centrée (x=1 m) à f_d = 3.60 Hz, entre f2 = 3.33 Hz et f3 = 3.86 Hz
    pour M = m (m_spacer = 62.8 kg). Dissymétrie gauche (faible) / droite (forte).
    """
    folder = "2B_entre_deux_modes"
    run_case(
        folder=folder,
        case_name="m63_f360_asymetrie",
        freq_exc=4.15,
        amp1=1.0,
        amp2=1.0,
        zt=0.005,
        m_spacer=0.0,
        tf=60.0,
        target_s=[0.25, 0.75],
        pos_labels=["Moitié gauche - côté moteur (s=0.25)", "Moitié droite (s=0.75)"],
        f_max_fft=8.0,
    )


def run_2C_vibrations_libres() -> None:
    """
    Vibrations libres après lâché initialement le câble au centre (s=0.5).
    Comparaison m = 0 et M = m (62.8 kg) 
    """
    folder = "2C_vibrations_libres"
    for m_sp, tag in ((0.0, "libre_m0"), (62.8, "libre_M_egal_m")):
        run_case(
            folder=folder,
            case_name=tag,
            freq_exc=10.0,      
            amp1=0.0,
            amp2=0.0,
            zt=0.0,
            m_spacer=m_sp,
            tf=10.0,
            pos_exc=0.5,
            t_end_exc=0.05,
            target_s=[0.5],
            pos_labels=["Centre / masse (s=0.50)"],
            f_max_fft=10.0,
        )


def main() -> None:

    run_1A_selectivite_force()
    run_1B_amortissement()
    run_1C_battements()
    run_2A_modes_masse()
    run_2B_entre_deux_modes()
    run_2C_vibrations_libres()
    print(f"\nTerminé : toutes les figures sont enregistrées dans '{RESULTS_ROOT}/'.")


if __name__ == "__main__":
    main()