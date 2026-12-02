"""
Comparison of 1D and 2D spacer models on a twin-conductor bundle.

Simulates wave energy transfer from an excited sub-conductor (Gaussian normal
perturbation at s = 0.3) to an initially passive sub-conductor coupled by a
mid-span spacer (s = 0.5). Tracks the RMS normal displacement of the passive
cable across three coupling models:

- ``"None"`` : uncoupled sub-conductors (zero spacer stiffness/damping).
- ``"1D"``   : point-like spacer with translational stiffness and damping.
- ``"2D"``   : finite-width spacer with bending/torsional stiffnesses
  (``j_b``, ``j_t``) on a locally adapted non-uniform mesh.

  Choose the kind of study : STUDY = "width" or STUDY = "torsion" available.
"""

import matplotlib.pyplot as plt
import numpy as np
import sys
from slenderpy import simulation
from slenderpy.cable.bundle.bundle import Bundle, InitialConditions
from slenderpy.cable.bundle.cable import Cable
from slenderpy.cable.bundle.spacer import twin_spacer, Spacer, SpacerEdge


if __name__ == "__main__":
    STUDY = "torsion"  

    if STUDY == "width":
        comparative_study()
    elif STUDY == "torsion":
        comparative_study_j_coef()
    else:
        raise ValueError(f"Unknown study {STUDY!r}. Choose 'width' or 'torsion'.")


def _aster570():
    return Cable(
        mass=1.57,
        diameter=0.031,
        EA=3.76e07,
        spanlength=10.0,
        tension=3.7e04,
        h=0.0,
    )


def run_simulation(j, mode="1D", width=0.035):
    """
    Simulation for a spacer model ('None', '1D', ou '2D')

    """
    cable = _aster570()
    if mode == "None":
        spacers = [twin_spacer(s=0.5, k_n=0.0, c_n=0.0, k_b=0.0, c_b=0.0,
                               is_2d=False, delta_n=0.0, delta_b=0.0)]
    elif mode == "1D":
        spacers = [twin_spacer(s=0.5, k_n=5.0e4, c_n=200.0, k_b=5.0e4, c_b=200.0,
                               is_2d=False, delta_n=0.0, delta_b=0.0)]
    elif mode == "2D":
        spacers = [twin_spacer(s=0.5, k_n=5.0e4, c_n=200.0, k_b=5.0e4, c_b=200.0,
                               is_2d=True, delta_n=0.0, delta_b=0.0, 
                               j_b=j, j_t=j, width=width, l0=0.4)]
    
    bundle = Bundle(cables=[cable, cable], spacers=spacers)

    ns = 351
    s = np.linspace(0.0, 1.0, ns)
    ds = np.diff(s)

    # Per-cable non-dimensionalisation. All cables share L, m, g 
    L = bundle.cables[0].length
    m = bundle.cables[0].mass
    g = bundle.cables[0].g
    tAd = float(np.sqrt(L / g))
    uAd = L / tAd

    is_uniform = False if mode == "2D" else True 

    # Spacer pre-processing: precompute interior-node index and non-dim
    # coefficients per edge.
    spacer_data, ns, ds = bundle._prepare_spacers(ds, L, m, g, tAd, is_uniform)
    
    los = np.linspace(0.0, 1.0, ns)[1:-1].tolist()

    params = simulation.Parameters(
        ns=ns, t0=0.0, tf=6.0, dt=2.0e-3, dr=2.0e-2, los=los, pp=False,
    )

    s_centre = 0.30
    sigma = 0.005
    bump = 0.001 * np.exp(-((np.concatenate((np.array([0.0]), np.cumsum(ds))) - s_centre) ** 2) / (2.0 * sigma**2))
    bump[0] = 0.0
    bump[-1] = 0.0
    
    ic = InitialConditions(un=[bump, np.zeros(ns)])
    res = bundle.solve(spacer_data, ds, ns, params, force=None, zt=0.0, initial_conditions=ic)

    t_axis = np.asarray(res.lot())
    un0 = res.data["un_0"].values
    un1 = res.data["un_1"].values

    rms0 = np.sqrt(np.mean(un0**2, axis=1)) * 1e3 
    rms1 = np.sqrt(np.mean(un1**2, axis=1)) * 1e3 

    return t_axis, rms0, rms1




###########
# COMPARISON OF WIDTH CHANGE 
###########

def comparative_study():
  
    plt.figure(figsize=(12, 6))
    
    # No spacer
    print("Simulation: no spacer...")
    t, r0_none, r1_none = run_simulation(200, mode="None")
    #plt.plot(t, r0_none, color='grey', linestyle=':', linewidth=2, label="Cable 0 (No spacer)")
    plt.plot(t, r1_none, color='black', linestyle='--', linewidth=2, label="Cable 1 (No spacer)")
    
    # 1D spacer
    print("Simulation: 1D...")
    t, r0_1d, r1_1d = run_simulation(200, mode="1D")
    #plt.plot(t, r0_1d, color='blue', linestyle='--', alpha=0.7, label="Cable 0 (1D)")
    plt.plot(t, r1_1d, color='blue', linestyle='-', alpha=0.7, label="Cable 1 (1D)")
    
    # 2D spacer
    widths_to_test = [0.01, 0.05, 0.20] # 1cm, 5cm, 20cm
    colors = ['r', 'g', 'm']
    
    for w, col in zip(widths_to_test, colors):
        print(f"Simulation: 2D width = {w}m ...")
        t, r0_2d, r1_2d = run_simulation(200, mode="2D", width=w)
        # Cable 0
        #lt.plot(t, r0_2d, color=col, linestyle='--', alpha=0.7, label=f"Cable 0 (2D, width={w}m)")
        # Cable 1 
        plt.plot(t, r1_2d, color=col, linestyle='-', label=f"Cable 1 (2D, width={w}m)")

    plt.xlabel("Time [s]")
    plt.ylabel("RMS normal displacement [mm]")
    plt.title("Energy transfer: cable 1 (passive) through cable 0 (excited)")

    plt.grid(True, alpha=0.3)
 
    plt.legend()
    plt.tight_layout()
    plt.show()

# if __name__ == "__main__":
#     comparative_study()






###########
# COMPARISON OF TORSION STIFFNESS CHANGE 
###########

def comparative_study_j_coef():
  
    plt.figure(figsize=(12, 6))
    
    # No spacer
    print("Simulation: no spacer...")
    t, r0_none, r1_none = run_simulation(0, mode="None")
    #plt.plot(t, r0_none, color='grey', linestyle=':', linewidth=2, label="Cable 0 (No spacer)")
    plt.plot(t, r1_none, color='black', linestyle='--', linewidth=2, label="Cable 1 (No spacer)")
    
    # 1D spacer
    print("Simulation: 1D...")
    t, r0_1d, r1_1d = run_simulation(0, mode="1D")
    #plt.plot(t, r0_1d, color='blue', linestyle='--', alpha=0.7, label="Cable 0 (1D)")
    plt.plot(t, r1_1d, color='blue', linestyle='-', alpha=0.7, label="Cable 1 (1D)")
    
    # 2D spacer
    widths_to_test = [0, 20000, 2000000] 
    colors = ['r', 'g', 'm']
    
    for w, col in zip(widths_to_test, colors):
        print(f"Simulation: torsion stiffness = {w}Nm/rad ...")
        t, r0_2d, r1_2d = run_simulation(w, mode="2D")
        # Cable 0
        #lt.plot(t, r0_2d, color=col, linestyle='--', alpha=0.7, label=f"Cable 0 (2D, width={w}m)")
        # Cable 1 
        plt.plot(t, r1_2d, color=col, linestyle='-', label=f"Cable 1 (2D, J={w}Nm/rad)")

    plt.xlabel("Time [s]")
    plt.ylabel("RMS normal displacement [mm]")
    plt.title("Energy transfer: cable 1 (passive) through cable 0 (excited)")

    plt.grid(True, alpha=0.3)
 
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    comparative_study_j_coef()



