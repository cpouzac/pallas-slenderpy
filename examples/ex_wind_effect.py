"""
Wind wake effect in a twin-conductor bundle without spacers.

Single-span configuration consisting of two bundled sub-conductors with no
spacers. Under wind loading, the displacement of the windward cable modifies
the trajectory of the leeward cable located in its wake.

This case study is adapted from Dmitry Snegovskiy's thesis (2010), reproducing
a wind-tunnel experiment. The wake aerodynamic interaction is modeled using
Price's coefficients.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from slenderpy import simulation
from slenderpy.cable.bundle.bundle import solve
from slenderpy.cable.frequency import _ip_frequencies, _op_frequencies
from slenderpy.components import Bundle, Conductor, Span
from slenderpy.force.core import AeroForceBundle
from slenderpy.force.wind import ConstantWind


def _cable():
    return Conductor(
        mass=1.25,
        diameter=3.0e-2,
        axial_stiffness=2.9e07,
    )


def _span():
    return Span(
        length=45.0,
        tension=1.58e04,
        sld=0.0,
    )


#########
# EXEMPLE P58 SNEGOVSKIY : WIND EFFECT
#########


def run() -> None:
    cable = _cable()
    span = _span()

    geometry = [(0.0, -0.2), (10 * 3.0e-2, -0.2 - 2.5 * 3.0e-2)]

    bundle = Bundle(
        cables=[cable, cable],
        spans=[span, span],
        spacers=[],
        geometry=geometry,
    )

    ns = 45
    is_uniform = False

    # Per-cable non-dimensionalisation. All cables share L, m, g

    params = simulation.Parameters(
        ns=ns,
        t0=0.0,
        tf=100.0,
        dt=2.0e-3,
        dr=0.004,
        pp=True,
    )

    # Wind setting
    my_wind = ConstantWind(speed=15.0)

    force_callback = AeroForceBundle(
        diameter=0.03, wind=my_wind, aero_model="price", air_density=1.204
    )

    ic = None

    res1, res2 = solve(
        bundle,
        ns,
        params,
        is_uniform,
        force=(force_callback,),
        zt=0.0,
        initial_conditions=ic,
    )

    filename = "Exemple_Snegovskiy_p58"
    save_dir = "./results"

    ds = res1.data.attrs["ds"]
    s = np.concatenate((np.array([0.0]), np.cumsum(ds)))
    # Data recuperation
    t_axis = np.asarray(res1.lot())

    y1_full = res1.data["y"].values
    z1_full = res1.data["z"].values
    y2_full = res2.data["y"].values
    z2_full = res2.data["z"].values

    iMidspan = np.abs(s - 0.5).argmin()

    y1 = y1_full[:, iMidspan]
    z1 = z1_full[:, iMidspan]
    y2 = y2_full[:, iMidspan]
    z2 = z2_full[:, iMidspan]

    # =========================================================
    # FIGURE 1 : Orbites
    # =========================================================
    fig1 = plt.figure(figsize=[10, 6])
    fig1.suptitle(filename, fontsize=16)
    ax = fig1.add_subplot(111)

    y1_norm, z1_norm = y1, z1
    y2_norm, z2_norm = y2, z2

    ax.plot(y1_norm, z1_norm, "r-", linewidth=1.0, label="cable 1 (windward)")
    ax.plot(y2_norm, z2_norm, "k-", linewidth=1.0, label="cable 2 (leeward)")

    ax.set_xlabel("y (Out-of-plane)")
    ax.set_ylabel("z (In-plane)")
    ax.set_title("Subspan middle point Orbits")

    ax.grid(True, linestyle=":", alpha=0.7)
    ax.axis("equal")
    ax.legend(loc="best")

    info_str = (
        f"wind speed: {my_wind.speed:.2f} m/s\n"
        f"tension: {span.tension} N\n"
        f"EA: {cable.axial_stiffness} N\n"
    )

    props = dict(boxstyle="round", facecolor="white", alpha=0.8)
    ax.text(
        0.02,
        0.02,
        info_str,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="bottom",
        bbox=props,
    )

    fig1.tight_layout()
    fig1.savefig(
        os.path.join(save_dir, f"{filename}_orbits.svg"),
        format="svg",
        bbox_inches="tight",
        dpi=300,
    )

    # =========================================================
    # FIGURE 2 : Displacements and wind profile
    # =========================================================

    fig2 = plt.figure(figsize=[14, 10])

    # Y displacement
    ax1 = fig2.add_subplot(311)
    ax1.plot(t_axis, y1, "r-", label="cable 1")
    ax1.plot(t_axis, y2, "b-", label="cable 2")
    ax1.set_xlabel("t [s]")
    ax1.set_ylabel("y [m] (Out-of-plane)")
    ax1.grid(True)
    ax1.legend()

    # Z displacement
    ax2 = fig2.add_subplot(312)
    ax2.plot(t_axis, z1, "r-", label="cable 1")
    ax2.plot(t_axis, z2, "b-", label="cable 2")
    ax2.set_xlabel("t [s]")
    ax2.set_ylabel("z [m] (In-plane)")
    ax2.grid(True)
    ax2.legend()

    # Wind profile
    ax3 = fig2.add_subplot(313)
    wind_profile = np.full_like(t_axis, my_wind.speed)
    ax3.plot(t_axis, wind_profile, "m.-")
    ax3.set_xlabel("t [s]")
    ax3.set_ylabel("wind speed [m/s]")
    ax3.grid(True)

    fig2.tight_layout()
    fig2.savefig(
        os.path.join(save_dir, f"{filename}_time_series.svg"),
        format="svg",
        bbox_inches="tight",
        dpi=300,
    )

    # =========================================================
    # FIGURE 3 : Spectral analysis (FFT)
    # =========================================================
    f_theorique_y = _op_frequencies(
        span.length, span.tension, span.sld, cable.mass, n=1
    )[0]
    f_theorique_z = _ip_frequencies(
        span.length, span.tension, span.sld, cable.mass, cable.axial_stiffness, n=1
    )[0]
    print(f"Théorie Y (Out-of-plane) : {f_theorique_y:.3f} Hz")
    print(f"Théorie Z (In-plane)     : {f_theorique_z:.3f} Hz")

    dt_out = float(np.median(np.diff(t_axis)))
    n_pts = len(t_axis)
    freq = np.fft.rfftfreq(n_pts, d=dt_out)

    scale_fft = 2.0 / n_pts

    spectres = [
        (
            "Y (Out-of-plane)",
            "Displacement Y [m]",
            f_theorique_y,
            np.abs(np.fft.rfft(y1 - np.mean(y1))) * scale_fft,
            np.abs(np.fft.rfft(y2 - np.mean(y2))) * scale_fft,
        ),
        (
            "Z (In-plane)",
            "Displacement Z [m]",
            f_theorique_z,
            np.abs(np.fft.rfft(z1 - np.mean(z1))) * scale_fft,
            np.abs(np.fft.rfft(z2 - np.mean(z2))) * scale_fft,
        ),
    ]

    fig3, axes_fft = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    fig3.suptitle(f"{filename} - FFT", fontsize=16)

    for ax_fft, (comp_label, y_label, f_theo, spec1, spec2) in zip(axes_fft, spectres):
        ax_fft.plot(freq, spec1, "r-", linewidth=1.0, label="cable 1 (windward)")
        ax_fft.plot(freq, spec2, "b-", linewidth=1.0, label="cable 2 (leeward)")
        ax_fft.axvline(
            f_theo,
            color="g",
            linestyle="--",
            linewidth=1.2,
            label=f"Théorie mode 1 ({f_theo:.3f} Hz)",
        )
        ax_fft.set_ylabel(f"|FFT({comp_label})| [m]")
        ax_fft.set_title(f"Spectre {y_label}")
        ax_fft.grid(True, linestyle=":", alpha=0.7)
        ax_fft.legend(loc="best")

        print(f"\nPics dominants {comp_label} (théorie mode 1 = {f_theo:.3f} Hz) :")
        for spec, color, cable_label in (
            (spec1, "r", "cable 1"),
            (spec2, "b", "cable 2"),
        ):
            peaks, _ = signal.find_peaks(spec)
            if peaks.size > 0:
                order = np.flip(np.argsort(spec[peaks]))[:5]
                top_peaks = peaks[order]
                peaks_str = ", ".join(
                    f"{freq[p]:.3f} Hz (amp≈{spec[p]:.3e} m)" for p in top_peaks
                )
                print(f"  {cable_label} : {peaks_str}")

                for p in top_peaks:
                    ax_fft.annotate(
                        f"{freq[p]:.2f} Hz",
                        xy=(freq[p], spec[p]),
                        xytext=(0, 4),
                        textcoords="offset points",
                        ha="center",
                        fontsize=8,
                        color=color,
                    )
            else:
                print(f"  {cable_label} : aucun pic détecté")

    axes_fft[-1].set_xlabel("Frequency [Hz]")
    fig3.tight_layout()
    fig3.savefig(
        os.path.join(save_dir, f"{filename}_fft.svg"),
        format="svg",
        bbox_inches="tight",
        dpi=300,
    )

    plt.show()


if __name__ == "__main__":
    run()
