"""Encrypted SSH portal between Google Colab GPUs and local CPU execution."""

from colab_portal.client import LocalCPUClient
from colab_portal.local_bridge import BridgeConfig, LocalCPUBridge
from colab_portal.tunnel import PortalTunnel, TunnelSpec

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BridgeConfig",
    "LocalCPUBridge",
    "LocalCPUClient",
    "PortalTunnel",
    "TunnelSpec",
]
