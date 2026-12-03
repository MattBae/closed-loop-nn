"""Physical units and validation for a truncated Duffing oscillator."""

from dataclasses import dataclass
from math import isfinite, tau
from numbers import Integral


@dataclass(frozen=True)
class TransmonParameters:
    """T1 and T2 describe the reference GE transition with both processes enabled."""

    f01_ghz: float = 5.0
    anharmonicity_ghz: float = -0.303
    t1_ns: float = 30_000.0
    t2_ns: float = 20_000.0
    temperature_mk: float = 15.0
    dimension: int = 3
    relaxation: bool = False
    dephasing: bool = False

    def __post_init__(self):
        values = (self.f01_ghz, self.anharmonicity_ghz, self.t1_ns,
                  self.t2_ns, self.temperature_mk)
        if not all(map(isfinite, values)):
            raise ValueError("Physical parameters must be finite.")
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, Integral) or self.dimension < 2:
            raise ValueError("dimension must be an integer ≥ 2.")
        if not all(isinstance(flag, bool) for flag in (self.relaxation, self.dephasing)):
            raise ValueError("Relaxation and dephasing flags must be boolean.")
        if min(self.f01_ghz, self.t1_ns, self.t2_ns) <= 0 or self.temperature_mk < 0:
            raise ValueError("Frequency and lifetimes must be positive and temperature nonnegative.")
        if self.anharmonicity_ghz > 0 or self.f01_ghz + (self.dimension - 2) * self.anharmonicity_ghz <= 0:
            raise ValueError("Use nonpositive anharmonicity and positive adjacent transition frequencies.")
        if self.t2_ns > 2 * self.t1_ns:
            raise ValueError("Reference T2 cannot exceed 2 T1.")

    @property
    def alpha_rad_per_ns(self):
        return tau * self.anharmonicity_ghz

    @property
    def pure_dephasing_per_ns(self):
        return 1 / self.t2_ns - 1 / (2 * self.t1_ns) if self.dephasing else 0.0
