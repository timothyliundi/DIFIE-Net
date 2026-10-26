"""
Registers the OFFICIAL Multinex class (class name: Multinex) with this repo's ARCH_REGISTRY,
so a yml can use   type: Multinex

Their file must be copied unchanged to:   basicsr/archs/multinex_arch.py
(this replaces our earlier paper reimplementation, class MultinexNet, which is no longer used).
If the file is missing, this wrapper does nothing, so other models still train.
Multinex (c) 2026 Alexandru Brateanu - non-commercial research/educational use only.
"""
from basicsr.utils.registry import ARCH_REGISTRY

try:
    from basicsr.archs.multinex_arch import Multinex
except ImportError as e:
    Multinex = None
    print(f'[multinex_official_arch] official Multinex not registered ({e}). '
          f'Copy their Multinex_arch.py to basicsr/archs/multinex_arch.py to use type: Multinex.')

if Multinex is not None and 'Multinex' not in ARCH_REGISTRY:
    ARCH_REGISTRY.register()(Multinex)
