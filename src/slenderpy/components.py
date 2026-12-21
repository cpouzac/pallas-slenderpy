"""Frozen dataclasses describing a conductor and a span.

These value objects group the physical parameters shared by the cable and beam
models of ``slenderpy``. Most parameters are common to both models; a
few are model-specific and default to ``None``:

    - ``axial_stiffness`` is used by the cable model only.
    - ``ei_min``, ``ei_max`` and ``beta_flexion`` describe the beam bending behavior;
      the choice between a constant-``EI`` and a Bouc-Wen sub-model is made by
      the solvers, not by the data.
    - ``boundary_conditions`` is used by the beam model only.


Spacer descriptors for bundled conductors.

A bundle of N sub-conductors is coupled by spacers installed at discrete
normalized curvilinear locations ``s`` in ``]0, 1[`` along the span. Each
:class:`Spacer` holds a tuple of :class:`SpacerEdge` descriptors, where each
edge links a pair of sub-conductors ``(i, j)`` in the local normal-binormal
plane:

- 1D mode(``is_2d=False``, default): point-like linear spring-dashpot
  coupling with translational stiffness and damping ``(k_n, c_n, k_b, c_b)``;
  all 2D parameters are forced to their neutral defaults.
- 2D mode (``is_2d=True``): extends the coupling with finite spacer
  ``width``, angular restoring stiffnesses ``(j_b, j_t)``, rest offsets
  ``(delta_n, delta_b)``, and reference length ``l0``.

All edges belonging to a given :class:`Spacer` must share the same ``is_2d``
flag and ``width``. The :func:`twin_spacer` helper builds the common
two-sub-conductor case (single edge between cables ``0`` and ``1``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np

from typing import Tuple

from slenderpy.boundary_condition import BoundaryCondition


def _check_positive(name: str, value: float) -> None:
    """Raise ValueError if value is not a finite value strictly greater than 0."""
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite value > 0, got {value}")


def _check_optional_positive(name: str, value: float | None) -> None:
    """Raise ValueError if value is provided and not strictly positive."""
    if value is not None:
        _check_positive(name, value)


@dataclass(frozen=True)
class Conductor:
    """Physical properties of a conductor, expressed per unit length.

    Attributes
    ----------
    mass
        Linear mass, i.e. mass per unit length (kg/m).
    diameter
        Conductor diameter (m). Used by dynamic-force computations.
    axial_stiffness
        Axial stiffness EA (N). Cable model only.
    ei_min
        Minimum bending stiffness (N.m^2). Beam model.
    ei_max
        Maximum bending stiffness (N.m^2). Beam model.
    beta_flexion
        Flexion compliance (J^-1). Beam model (Bouc-Wen); the
        critical curvature is derived as chi0 = beta_flexion * tension.
    thermal_expansion
        Linear thermal-expansion coefficient alpha (1/K).
        Cable thermal computations only.
    """

    mass: float
    diameter: float | None = None
    axial_stiffness: float | None = None
    ei_min: float | None = None
    ei_max: float | None = None
    beta_flexion: float | None = None
    thermal_expansion: float | None = None

    def __post_init__(self) -> None:
        _check_positive("mass", self.mass)
        _check_optional_positive("diameter", self.diameter)
        _check_optional_positive("axial_stiffness", self.axial_stiffness)
        _check_optional_positive("ei_min", self.ei_min)
        _check_optional_positive("ei_max", self.ei_max)
        _check_optional_positive("beta_flexion", self.beta_flexion)
        if (
            self.ei_min is not None
            and self.ei_max is not None
            and self.ei_max < self.ei_min
        ):
            raise ValueError(
                f"ei_max ({self.ei_max}) must be >= ei_min ({self.ei_min})"
            )


@dataclass(frozen=True)
class Span:
    """Geometry and loading of a span.

    Attributes
    ----------
    length
        Span length (m).
    tension
        Mechanical tension (N).
    sld
        Support level difference between the two supports (m). May be
        negative; the sign encodes which support is higher.
    boundary_conditions
        Boundary conditions for the beam model. ``None``
        for the cable model.
    """

    length: float
    tension: float
    sld: float = 0.0
    boundary_conditions: BoundaryCondition | None = None

    def __post_init__(self) -> None:
        _check_positive("length", self.length)
        _check_positive("tension", self.tension)
        if not math.isfinite(self.sld):
            raise ValueError(f"sld must be finite, got {self.sld}")



@dataclass(frozen=True)
class SpacerEdge:
    """One sub-conductor pair linked by a spacer.

                        iPos-1    iPos  iPos+1
    -----x---------x---------x----x---------x----- cable i
                                ||||||
                                ||||||
                                ||||||
    -----x---------x---------x----x---------x----- cable j
                                spacer

                            >------<
                                width

    By default, the spacer is 1D with the parameters related to 2D set to 0.

    Parameters
    ----------
    i, j : int
        Sub-conductor indices (0-based) of the two endpoints. Must differ.
    width : float
        Spacer width (m) MUST BE THE VALUE OF THE X STEP.
    k_n : float
        Translational stiffness (N/m), in the normal direction.
    c_n : float
        Translational damping (N.s/m), in the normal direction.
    k_b : float
        Translational stiffness (N/m), in the normal direction.
    c_b : float
        Translational damping (N.s/m), in the normal direction.
    m: float
        Mass of the spacer (kg).
    is_2d: bool, optional
        Inicates if the SpacerEdge is 2D or not.
        Default is False.
    delta_n, delta_b : float, optional
        Rest offset (m) between sub-conductor i and sub-conductor j in the
        normal and binormal directions. For most bundles the static
        equilibrium catenaries already encode the geometric offset, so the
        common case is delta_n = delta_b = 0 (the spacer exerts no force at
        rest because the state is the offset from static equilibrium).
        Default is 0.
    j_t : float, optional
        Angular stiffness of the restoring moment about vertical direction, in N/rad.
        Default is 0.
    j_b : float, optional
        Angular stiffness of the restoring moment about binormal direction, in N/rad.
        Default is 0.
    width: float, optional
        Spacer width (direction of the cable).
        Default is 0.
    l0: float, optional
        Spacer length.
        Default is 1.0.
    
    """

    i: int
    j: int
    k_n: float
    c_n: float
    k_b: float
    c_b: float
    m: float
    is_2d: bool = False
    delta_n: float = 0.0
    delta_b: float = 0.0
    j_b: float = 0.0
    j_t: float = 0.0
    width: float = 0.0
    l0: float = 1.0
    

    def __post_init__(self) -> None:
        if not self.is_2d:
            object.__setattr__(self, 'delta_n', 0.0)
            object.__setattr__(self, 'delta_b', 0.0)
            object.__setattr__(self, 'j_b', 0.0)
            object.__setattr__(self, 'j_t', 0.0)
            object.__setattr__(self, 'width', 0.0)
            object.__setattr__(self, 'l0', 1.0)

        if self.i == self.j:
            raise ValueError("SpacerEdge endpoints i and j must differ")
        if self.i < 0 or self.j < 0:
            raise ValueError("SpacerEdge indices must be non-negative")
        if self.k_n < 0.0:
            raise ValueError("SpacerEdge k_n must be non-negative")
        if self.c_n < 0.0:
            raise ValueError("SpacerEdge c_n must be non-negative")
        if self.k_b < 0.0:
            raise ValueError("SpacerEdge k_b must be non-negative")
        if self.c_b < 0.0:
            raise ValueError("SpacerEdge c_b must be non-negative")
        if self.j_t < 0.0:
            raise ValueError("SpacerEdge j_t must be non-negative")
        if self.j_b < 0.0:
            raise ValueError("SpacerEdge j_b must be non-negative")
        if self.width < 0.0:
            raise ValueError("SpacerEdge width must be non-negative")

 

@dataclass(frozen=True)
class Spacer:
    """A spacer at a single curvilinear location coupling sub-conductors.

    Parameters
    ----------
    s : float
        Curvilinear abscissa in ]0, 1[ along the normalized span.
    edges : tuple of SpacerEdge
        Pairs of sub-conductors linked by this spacer. A star spacer with a
        central hub is encoded as a set of edges from the hub-conductor to
        each leaf; a ring spacer is a cycle. All SpacerEdges must have the same dimension (1D or 2D).
    width : float
        Width of the spacers.
    is_2d : bool
        Inicates if the Spacer is 2D or not.
    """

    s: float
    edges: Tuple[SpacerEdge, ...]
    is_2d: bool = False
    width: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.s < 1.0:
            raise ValueError("Spacer s must be in ]0, 1[")
        if len(self.edges) == 0:
            raise ValueError("Spacer must have at least one edge")

        edges_2d_flags = [edge.is_2d for edge in self.edges]

        if len(set(edges_2d_flags)) > 1:
            raise ValueError("All SpacerEdges within a Spacer must have the same dimension (= same is_2d value)")

        width_flags = [edge.width for edge in self.edges]
        if len(set(width_flags)) > 1:
            raise ValueError("All SpacerEdges within a Spacer must have the same width")


        common_is_2d = edges_2d_flags[0]
        object.__setattr__(self, 'is_2d', common_is_2d)
        common_width = width_flags[0]
        object.__setattr__(self, 'width', common_width)
   


class Bundle:
    """
    Nc sub-conductors integrated jointly under spacer coupling.

    Parameters
    ----------
    cables : list of Conductors
        Sub-conductors (at least one). For the first
        iteration all sub-conductors are also required to share the same
        linear mass, so that Newton's third law on spacer reactions yields
        symmetric non-dimensional coefficients. Lifting this restriction
        is straightforward; see the assembly code.
    spans : list of Spans
        The span index in the list must correspond to the index of the Conductor 
        associated in the Conductors list.
        All spans must have the same length.
    spacers : list of Spacer
        Spacer descriptors. May be empty (degenerate bundle = independent
        cables).
    geometry : list of (float, float), optional
        Rest position offsets (y, z) in meters for every sub-conductor
        Defaults is (0.0, 0.0) for every cable.

    Attributes
    ----------
    is_2d: boolean
        Inicates if the bundle spacers are 2D or not.
    nc: int
        Number of cables in the bundle.
    """

    def __init__(self, cables: List[Conductor], spans: List[Span], spacers: List[Spacer], 
                geometry: List[Tuple[float, float]] | None = None,) -> None:
        if len(cables) < 1:
            raise ValueError("Bundle needs at least one cable")
        m0 = cables[0].mass
        for c in cables:
            if not np.isclose(c.mass, m0):
                raise ValueError(
                    "all cables in a bundle must share the same linear mass "
                    "(first iteration restriction; lift later if needed)"
                )
        for sp_ in spacers:
            for e in sp_.edges:
                if e.i >= len(cables) or e.j >= len(cables):
                    raise ValueError(
                        f"SpacerEdge references cable index out of range "
                        f"(have {len(cables)} cables, edge has i={e.i}, j={e.j})"
                    )
       
        self.cables = list(cables)
        self.spacers = list(spacers)
        self.spans = list(spans)

        if geometry is None:
            self.geometry = [(0.0, 0.0) for _ in cables]
        else:
            if len(geometry) != len(cables) or any(len(pt) != 2 for pt in geometry):
                raise ValueError(f"geometry must be a list of {len(cables)} (y, z) pairs")
            self.geometry = [(float(y), float(z)) for y, z in geometry]
        self.is_2d = False

        if spacers:  
            spacer_2d_flags = [sp.is_2d for sp in spacers]
            if len(set(spacer_2d_flags)) > 1:
                raise ValueError("All Spacers within a Bundle must have the same dimension (= same is_2d value)")
            self.is_2d = spacer_2d_flags[0]
        
        self.nc = len(self.cables)

 