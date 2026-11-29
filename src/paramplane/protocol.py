"""Control protocol between a client (or a peer owner) and an owner: versioned request / response dictionaries over an authenticated
local socket (DESIGN.md §11). Trusted local processes only: the transport pickles Python objects and must never face a network.
Every request carries the protocol version, the cohort incarnation, a session id and a request id; a repeated request id returns the
first response (idempotent retries). Tensor handles are capability data and travel only in `hello` and `peer_source` responses."""
from __future__ import annotations

import os
import socket
import struct
from multiprocessing.connection import Client as _Connect, Connection

from .errors import BY_NAME, OwnerLost, ParamPlaneError, ProtocolError

VERSION = 1
MAX_SOCKET_PATH = 100


def check_path(path: str) -> str:
    if len(os.fsencode(path)) > MAX_SOCKET_PATH:
        raise ProtocolError(f"socket path longer than {MAX_SOCKET_PATH} bytes: {path!r} (use a shorter endpoint, for example under /run/user/<uid>/)")
    return path


def owner_socket(endpoint: str, rank: int, n_owners: int) -> str:
    return check_path(endpoint if n_owners == 1 else f"{endpoint}.{rank}")


def cohort_file(endpoint: str) -> str:
    return endpoint + ".json"


def key_file(endpoint: str) -> str:
    return endpoint + ".key"


def peer_pid(conn: Connection) -> int | None:
    """Process id of the other end of a unix-socket connection (kernel credentials), or None."""
    try:
        s = socket.socket(fileno=os.dup(conn.fileno()))
        try:
            pid, _, _ = struct.unpack("3i", s.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
        finally:
            s.close()
        return pid
    except OSError:
        return None


def pid_alive(pid: int | None) -> bool:
    if pid is None:
        return True                                                  # unknown: assume alive (never reclaim on a guess)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def error_response(e: BaseException) -> dict:
    name = type(e).__name__ if isinstance(e, ParamPlaneError) else "ParamPlaneError"
    return {"ok": False, "error": name, "message": str(e) if isinstance(e, ParamPlaneError) else f"{type(e).__name__}: {e}"}


class Channel:
    """One client connection: requests with bounded waits. A missing or late response is OwnerLost, never a silent retry."""

    def __init__(self, path: str, key: bytes, cohort: str | None, timeout: float = 60.0):
        self.timeout = timeout
        self.cohort = cohort
        self.session: str | None = None
        self._req = 0
        try:
            self.conn = _Connect(check_path(path), family="AF_UNIX", authkey=key)
        except (OSError, EOFError) as e:
            raise OwnerLost(f"cannot reach the owner at {path}: {e}") from e

    def ask(self, op: str, timeout: float | None = None, **fields) -> dict:
        self._req += 1
        msg = {"v": VERSION, "cohort": self.cohort, "session": self.session, "req": self._req, "op": op, **fields}
        try:
            self.conn.send(msg)
            if not self.conn.poll(self.timeout if timeout is None else timeout):
                raise OwnerLost(f"the owner did not answer '{op}' in time")
            r = self.conn.recv()
        except (OSError, EOFError, BrokenPipeError) as e:
            raise OwnerLost(f"the connection to the owner failed during '{op}': {e}") from e
        if not r.get("ok"):
            raise BY_NAME.get(r.get("error"), ParamPlaneError)(r.get("message", "request failed"))
        return r

    def close(self) -> None:
        try:
            self.conn.close()
        except OSError:
            pass
