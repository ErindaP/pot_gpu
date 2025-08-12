# -*- coding: utf-8 -*-
"""
POT GPU - PyTorch GPU-accelerated Optimal Transport algorithms
Exact implementation matching POT library behavior.
"""

from .fused_gromov_exact import (
    fused_gromov_wasserstein,
    fused_gromov_wasserstein2,
    gromov_wasserstein,
    gromov_wasserstein2,
)

__version__ = "0.1.0"
__all__ = [
    "fused_gromov_wasserstein",
    "fused_gromov_wasserstein2", 
    "gromov_wasserstein",
    "gromov_wasserstein2",
]
