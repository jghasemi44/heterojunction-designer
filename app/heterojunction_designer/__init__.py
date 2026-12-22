"""Heterojunction Designer - screening and band-alignment modelling of
photocatalyst heterojunctions (Type-II, S-scheme, Z-scheme, multi-junction chains)."""
from .materials import Material, MaterialDatabase
from .targets import TARGETS, ApplicationTarget, custom_target
from .physics import Interface, equilibrate_chain, interface_equilibrium
from .screening import generate_pairs, generate_chains, robustness
from .advisor import Conditions, find_best

__version__ = "1.15.0"
__all__ = ["Material", "MaterialDatabase", "TARGETS", "ApplicationTarget", "custom_target",
           "Interface", "equilibrate_chain", "interface_equilibrium",
           "generate_pairs", "generate_chains", "robustness", "Conditions", "find_best", "__version__"]
