"""
Snacking mode visualisation : twin-conductor bundle with 2 spacers and 3 subspans.

This case study is adapted from Dmitry Snegovskiy's thesis (2010).


"""

import matplotlib.pyplot as plt
import numpy as np

from slenderpy import simulation
from slenderpy.cable.bundle.bundle import InitialConditions, calc_delta, solve
from slenderpy.components import Bundle, Conductor, Spacer, SpacerEdge, Span
from slenderpy.force.core import AeroForceBundle
from slenderpy.force.wind import ConstantWind


def _cable():
    return Conductor(
        mass=1.25,
        diameter=2.54e-2,
        axial_stiffness=2.9e07,
    )


def _span0():
    return Span(
        length=240.0,
        tension=1.9e04,
        sld=0.0,
    )


def _span1():
    return Span(
        length=240.0,
        tension=1.91e04,
        sld=0.0,
    )


#########
# EXEMPLE P62 SNEGOVSKIY 3 SUB-SPANS
#########


def run() -> None:
    cable = _cable()
    span0 = _span0()
    span1 = _span1()

    d = 2.54e-2

    k_n = 0.0
    c_n = 0.0
    k_b = 5.0e4
    c_b = 106.0
    is_2d = True
    j_b = 362.8
    j_t = 362.8
    width = 0.035
    l0 = 15 * d

    ns = 91
    is_uniform = False

    cables = [cable, cable]
    geometry = [(0.0, 0.0), (l0, -2.5 * d)]

    s0, s1 = 1.0 / 3.0, 2.0 / 3.0

    delta_n0, delta_b0 = calc_delta(
        cable,
        span0,
        cable,
        span1,
        s=s0,
        offset_i=geometry[0],
        offset_j=geometry[1],
    )
    delta_n1, delta_b1 = calc_delta(
        cable,
        span0,
        cable,
        span1,
        s=s1,
        offset_i=geometry[0],
        offset_j=geometry[1],
    )

    spacer_edge_0 = SpacerEdge(
        i=0,
        j=1,
        k_n=k_n,
        c_n=c_n,
        k_b=k_b,
        c_b=c_b,
        delta_n=delta_n0,
        delta_b=delta_b0,
        j_b=j_b,
        j_t=j_t,
        l0=l0,
    )
    spacer_edge_1 = SpacerEdge(
        i=0,
        j=1,
        k_n=k_n,
        c_n=c_n,
        k_b=k_b,
        c_b=c_b,
        delta_n=delta_n1,
        delta_b=delta_b1,
        j_b=j_b,
        j_t=j_t,
        l0=l0,
    )

    spacer0 = Spacer(
        s=s0,
        edges=(spacer_edge_0,),
        is_2d=is_2d,
        width=width,
    )
    spacer1 = Spacer(
        s=s1,
        edges=(spacer_edge_1,),
        is_2d=is_2d,
        width=width,
    )

    bundle = Bundle(
        cables=cables,
        spans=[span0, span1],
        spacers=[spacer0, spacer1],
        geometry=geometry,
    )

    my_wind = ConstantWind(speed=10.0)

    force_callback = AeroForceBundle(
        diameter=d, wind=my_wind, aero_model="price", air_density=1.204
    )

    params_wio = simulation.Parameters(
        ns=ns, t0=20.0, tf=200.0, dt=0.002, dr=0.02, pp=True
    )

    params_relax = simulation.Parameters(
        ns=ns,
        t0=0.0,
        tf=20.0,
        dt=0.01,
        dr=1.0,
        pp=True,
    )

    params_wio = simulation.Parameters(
        ns=ns,
        t0=20.0,
        tf=200.0,
        dt=0.002,
        dr=0.02,
        pp=True,
    )

    res_relax = solve(
        bundle,
        ns,
        params_relax,
        is_uniform,
        force=(force_callback,),
        zt=2.0,
        initial_conditions=None,
    )

    ds = res_relax[0].data.attrs["ds"]
    s_adapted = np.concatenate(([0.0], np.cumsum(ds)))

    un_eq = [r.data.attrs["un"][-1, :] for r in res_relax]
    ub_eq = [r.data.attrs["ub"][-1, :] for r in res_relax]

    mode2 = np.sin(2.0 * np.pi * s_adapted)
    mode2[0] = mode2[-1] = 0.0
    ic_eq = InitialConditions(
        un=un_eq,
        ub=ub_eq,
        vb=[0.05 * mode2, 0.05 * mode2],
        vn=[-0.02 * mode2, 0.02 * mode2],
    )

    res_wio = solve(
        bundle,
        ns,
        params_wio,
        is_uniform,
        force=(force_callback,),
        zt=0.0,
        initial_conditions=ic_eq,
    )

    t_axis = np.asarray(res_wio[1].lot())
    y_leeward = res_wio[1].data["y"].values - geometry[1][0]

    subspan_targets = [1 / 6.0, 3 / 6.0, 5 / 6.0]
    subspans = [int(np.abs(s_adapted - target).argmin()) for target in subspan_targets]

    fig1 = plt.figure(figsize=[14, 8])
    ax = fig1.add_subplot(111)
    fig1.suptitle(
        "Y-component motions in the leeward subconductors, middle of subspans 1, 2 and 3",
        fontsize=12,
    )

    colors = ["r", "b", "k"]
    for i, node_idx in enumerate(subspans):
        ax.plot(
            t_axis,
            y_leeward[:, node_idx],
            "-",
            linewidth=1.5,
            color=colors[i],
            label=f"subspan {i + 1}",
        )

    ax.set_xlabel("t [s]")
    ax.set_ylabel("Y displacement [m]")
    ax.grid(True)
    ax.legend()
    fig1.tight_layout()

    fig1.savefig("mouvements_sous_portees_asym.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    run()
