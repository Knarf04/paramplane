"""Errors raised by ParamPlane. Each names a condition the caller can act on (DESIGN.md §11)."""


class ParamPlaneError(RuntimeError):
    """Base class."""


class CapacityExceeded(ParamPlaneError):
    """A plan, a unit or a request does not fit the declared memory or queue budget."""


class UnsupportedModel(ParamPlaneError):
    """The model, a tensor layout or a requested operation is outside what the adapter covers."""


class UnsupportedPrecision(ParamPlaneError):
    """The adapter cannot run the requested execution policy."""


class BackendUnavailable(ParamPlaneError):
    """A backend's requirements (CUDA, a peer mapping, an optional library) are not met."""


class IdentityMismatch(ParamPlaneError):
    """Checkpoint, cohort, device or protocol identity differs from what was expected."""


class StaleGeneration(ParamPlaneError):
    """A lease, ticket or binding refers to a materialization that no longer exists."""


class OwnerLost(ParamPlaneError):
    """The owner process is gone or stopped answering; sessions that depend on it are invalid."""


class ProtocolError(ParamPlaneError):
    """A malformed or out-of-order control message."""


BY_NAME = {c.__name__: c for c in (ParamPlaneError, CapacityExceeded, UnsupportedModel, UnsupportedPrecision, BackendUnavailable,
                                   IdentityMismatch, StaleGeneration, OwnerLost, ProtocolError)}
