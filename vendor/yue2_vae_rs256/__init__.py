"""The YuE2-VAE-RS 256 chain (U1, then D256) by Ruach Studio and Viktor Zhuromskyy (Apache-2.0); see NOTICE and UPSTREAM.json."""
from .yue2_vae_rs256 import HALO_FRAMES, Chain256, __version__, load_chain

__all__ = ["HALO_FRAMES", "Chain256", "__version__", "load_chain"]
