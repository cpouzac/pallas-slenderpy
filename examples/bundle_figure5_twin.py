# import time
# import matplotlib.pyplot as plt
# import numpy as np

# from slenderpy import simulation
# from slenderpy.cable.bundle.bundle import Bundle, InitialConditions
# from slenderpy.cable.bundle.cable import Cable
# from slenderpy.cable.bundle.spacer import twin_spacer


# def _conductor_ref():
#     return Cable(
#         mass=1.571,
#         diameter=0.0313,
#         EA=3.76e07,
#         spanlength=400.0,  # utiliser length=400.0 si ta classe Cable attend length
#         tension=3.7e04,
#         h=0.0,
#     )


# def run() -> None:
#     cable = _conductor_ref()
#     bundle = Bundle(
#         cables=[cable, cable],
#         spacers=[
#             twin_spacer(
#                 s=0.5,
#                 k_n=5.0e4,
#                 c_n=200.0,
#                 k_b=5.0e4,
#                 c_b=200.0,
#                 is_2d=True,
#                 delta_n=0.0,
#                 delta_b=0.0,
#                 j_b=2000.0,
#                 j_t=2000.0,
#                 width=0.050,
#                 l0=0.4,
#             )
#         ],
#     )

#     ns = 101
#     is_uniform = False  # passe à True (ou is_2d=False) si tu veux garder exactement ns=101
#     s = np.linspace(0.0, 1.0, ns)
#     ds = np.diff(s)

#     L = bundle.length_bundle
#     m = bundle.cables[0].mass
#     g = bundle.cables[0].g
#     tAd = float(np.sqrt(L / g))

#     spacer_data, ns, ds = bundle._prepare_spacers(ds, L, m, g, tAd, is_uniform)
#     s_grid = np.concatenate(([0.0], np.cumsum(ds)))

#     params = simulation.Parameters(
#         ns=ns,
#         t0=0.0,
#         tf=120.0,
#         dt=2.0e-3,
#         dr=2.0e-2,
#         los=[0.5],
#         pp=False,
#     )

#     # Même CI que cable_dynamic.py : demi-sinusoïde de 0.5 m en normal et binormal
#     bump = 0.5 * np.sin(np.pi * s_grid)
#     bump[0] = 0.0
#     bump[-1] = 0.0
#     ic = InitialConditions(un=[bump, bump], ub=[bump, bump])

#     t0 = time.perf_counter()
#     res = bundle.solve(
#         spacer_data,
#         ds,
#         ns,
#         params,
#         force=None,
#         zt=0.0,
#         initial_conditions=ic,
#     )
#     elapsed = time.perf_counter() - t0
#     print(
#         f"Faisceau (2 câbles, 1 entretoise, ns={ns}) : "
#         f"{elapsed:.3f} s ({elapsed / params.nt * 1e6:.1f} µs/pas)"
#     )

#     # Vérification visuelle (identique au graphe haut de cable_dynamic.py)
#     t_axis = np.asarray(res.lot())
#     fig, ax = plt.subplots(figsize=(10, 4))
#     ax.plot(t_axis, res.data["ub_0"].values[:, 0], label="ub_0 (out of plane)")
#     ax.plot(t_axis, res.data["un_0"].values[:, 0], label="un_0 (in plane)")
#     ax.set(title="mid-span displacement (bundle)", xlabel="time (s)", ylabel="m")
#     ax.grid(True)
#     ax.legend(loc="upper right")
#     fig.tight_layout()
#     plt.show()


# if __name__ == "__main__":
#     run()


import time
import matplotlib.pyplot as plt
import numpy as np

from slenderpy import simulation
from slenderpy.cable.bundle.bundle import Bundle, InitialConditions
from slenderpy.cable.bundle.cable import Cable


def _conductor_ref():
    return Cable(
        mass=1.571,
        diameter=0.0313,
        EA=3.76e07,
        spanlength=400.0,  # utiliser length=400.0 si ta classe Cable attend length
        tension=3.7e04,
        h=0.0,
    )


def run() -> None:
    cable = _conductor_ref()
    bundle = Bundle(
        cables=[cable],
        spacers=[],
    )

    ns = 101
    is_uniform = True
    s = np.linspace(0.0, 1.0, ns)
    ds = np.diff(s)

    L = bundle.length_bundle
    m = bundle.cables[0].mass
    g = bundle.cables[0].g
    tAd = float(np.sqrt(L / g))

    spacer_data, ns, ds = bundle._prepare_spacers(ds, L, m, g, tAd, is_uniform)
    s_grid = np.concatenate(([0.0], np.cumsum(ds)))

    params = simulation.Parameters(
        ns=ns,
        t0=0.0,
        tf=120.0,
        dt=2.0e-3,
        dr=2.0e-2,
        los=[0.5],
        pp=False,
    )

    # Même CI que cable_dynamic.py : demi-sinusoïde de 0.5 m en normal et binormal
    bump = 0.5 * np.sin(np.pi * s_grid)
    bump[0] = 0.0
    bump[-1] = 0.0
    ic = InitialConditions(un=[bump], ub=[bump])

    t0 = time.perf_counter()
    res = bundle.solve(
        spacer_data,
        ds,
        ns,
        params,
        force=None,
        zt=0.0,
        initial_conditions=ic,
    )
    elapsed = time.perf_counter() - t0
    print(
        f"Bundle (1 câble, sans entretoise, ns={ns}) : "
        f"{elapsed:.3f} s ({elapsed / params.nt * 1e6:.1f} µs/pas)"
    )

    # Vérification visuelle (superposable au graphe haut de cable_dynamic.py)
    t_axis = np.asarray(res.lot())
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_axis, res.data["ub_0"].values[:, 0], label="ub_0 (out of plane)")
    ax.plot(t_axis, res.data["un_0"].values[:, 0], label="un_0 (in plane)")
    ax.set(title="mid-span displacement (1-cable bundle)", xlabel="time (s)", ylabel="m")
    ax.grid(True)
    ax.legend(loc="upper right")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    run()