"""ParamPlane: shared frozen model parameters, independent execution.

Owners hold a checkpoint's weights once per GPU (or as shards across GPUs); independent worker processes build their own models and
states and map or stream those weights. See DESIGN.md for the contracts and README.md for what is implemented and tested.
"""
from .client import Client, private_reference
from .errors import (BackendUnavailable, CapacityExceeded, IdentityMismatch, OwnerLost, ParamPlaneError, ProtocolError, StaleGeneration,
                     UnsupportedModel, UnsupportedPrecision)
from .layout import Layout, build_layout
from .manifest import Manifest, build_manifest
from .placement import Placement
from .service import Service, status, stop

__version__ = "0.2.0"
__all__ = ["Client", "Service", "Placement", "Manifest", "build_manifest", "Layout", "build_layout", "private_reference", "status", "stop", "ParamPlaneError", "CapacityExceeded",
           "UnsupportedModel", "UnsupportedPrecision", "BackendUnavailable", "IdentityMismatch", "StaleGeneration", "OwnerLost", "ProtocolError"]
