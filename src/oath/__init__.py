"""Oath 1.o by Octanon Labs.

Spatial-to-Temporal Full-Depth Trajectory Extraction + Contractive Manifold-Constrained
Latent Loops (mHC) on hybrid Gated DeltaNet / Gated Attention backbones.
"""

__version__ = "1.0.0"
__author__ = "Octanon Labs"
__license__ = "Apache-2.0"

from oath.model.config import MemoryBudget512K, OathConfig, ThinkingMode, ThinkingModePolicy
from oath.model.contractive_loop import ContractiveMHCLoop, HaltingHead
from oath.model.oath_for_causal_lm import OathForCausalLM, OathHybridCache, OathModelOutput
from oath.model.sinkhorn_mhc import BirkhoffStreamRouter, sinkhorn_birkhoff_logspace

__all__ = [
    "__version__",
    "OathConfig",
    "ThinkingMode",
    "ThinkingModePolicy",
    "MemoryBudget512K",
    "sinkhorn_birkhoff_logspace",
    "BirkhoffStreamRouter",
    "ContractiveMHCLoop",
    "HaltingHead",
    "OathHybridCache",
    "OathModelOutput",
    "OathForCausalLM",
]
