"""
Registers the official Multinex class (their Multinex_arch.py, copied unchanged into
basicsr/archs/) with this repo's ARCH_REGISTRY, so a yml can use  type: Multinex.
Multinex (c) 2026 Alexandru Brateanu - non-commercial research/educational use only.
"""
from basicsr.utils.registry import ARCH_REGISTRY
from basicsr.archs.Multinex_arch import Multinex

if 'Multinex' not in ARCH_REGISTRY:
    ARCH_REGISTRY.register()(Multinex)
