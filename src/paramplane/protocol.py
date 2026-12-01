"""Control protocol between a client (or a peer owner) and an owner: versioned request / response dictionaries over an authenticated
local socket (DESIGN.md §11). Trusted local processes only: the transport pickles Python objects and must never face a network.
Every request carries the protocol version, the cohort incarnation, a session id and a request id; a repeated request id returns the
first response (idempotent retries). Tensor handles are capability data and travel only in `hello` and `peer_source` responses."""
from __future__ import annotations

import io
import os
import select
import socket
import struct
import time
from multiprocessing.connection import Connection, answer_challenge, deliver_challenge

from .errors import BY_NAME, OwnerLost, ParamPlaneError, ProtocolError

VERSION = 2                      # 2: source layouts, event delivery (ready / completion events, acknowledgements)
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


class _Deadlined(Connection):
    """A connection whose reads share one absolute deadline (monotonic clock): a peer that trickles bytes cannot stretch an exchange
    beyond it, because every read waits only for the time that is left."""

    deadline: float | None = None

    def _recv(self, size, read=os.read):
        buf = io.BytesIO()
        handle = self._handle
        remaining = size
        while remaining > 0:
            if self.deadline is not None:
                left = self.deadline - time.monotonic()
                if left <= 0 or not select.select([handle], [], [], left)[0]:
                    raise TimeoutError("deadline passed while reading")
            chunk = read(handle, remaining)
            n = len(chunk)
            if n == 0:
                raise EOFError("got end of file during message" if remaining != size else "")
            buf.write(chunk)
            remaining -= n
        return buf


    def _send(self, buf, write=os.write):
        """Writes under the same absolute deadline: non-blocking writes, waiting for room only as long as time is left."""
        if self.deadline is None:
            return super()._send(buf, write)
        handle = self._handle
        view = memoryview(buf)
        os.set_blocking(handle, False)
        try:
            while len(view):
                left = self.deadline - time.monotonic()
                if left <= 0 or not select.select([], [handle], [], left)[1]:
                    raise TimeoutError("deadline passed while writing")
                try:
                    n = write(handle, view)
                except BlockingIOError:
                    continue
                view = view[n:]
        finally:
            os.set_blocking(handle, True)


def _deadline(sock_or_fd, seconds: float) -> None:
    """Bound every blocking read and write on a socket (kernel timeouts: no thread, no cost per request)."""
    tv = struct.pack("ll", int(seconds), int((seconds - int(seconds)) * 1e6))
    s = sock_or_fd if isinstance(sock_or_fd, socket.socket) else socket.socket(fileno=os.dup(sock_or_fd))
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, tv)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, tv)
    finally:
        if s is not sock_or_fd:
            s.close()


class Channel:
    """One client connection. Connecting, the authentication exchange and each request with its complete answer are bounded by an
    absolute deadline (not an idle timeout); when one passes, the
    channel is closed and the request fails with OwnerLost. A late answer can therefore never be read as the answer to a later request,
    and nothing is retried silently."""

    def __init__(self, path: str, key: bytes, cohort: str | None, timeout: float = 60.0, connect_timeout: float | None = None):
        self.timeout = timeout
        self.cohort = cohort
        self.session: str | None = None
        self._req = 0
        self.conn = None
        ct = min(timeout, 30.0) if connect_timeout is None else connect_timeout
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            _deadline(s, ct)                                         # a blocking connect bounded by the kernel; the authentication exchange too
            end = time.time() + ct
            while True:
                try:
                    s.connect(check_path(path))
                    break
                except BlockingIOError:                              # the owner's accept queue is full: wait for room until the deadline
                    if time.time() > end:
                        raise
                    time.sleep(0.01)
            conn = _Deadlined(s.detach())
            conn.deadline = time.monotonic() + ct                    # the whole authentication exchange, not each read of it
            try:
                answer_challenge(conn, key)
                deliver_challenge(conn, key)
            except BaseException:
                conn.close()
                raise
        except (OSError, EOFError) as e:                             # includes timeouts and AuthenticationError
            s.close()
            raise OwnerLost(f"cannot reach the owner at {path}: {type(e).__name__}: {e}") from e
        self.conn = conn
        self._set = None

    def ask(self, op: str, timeout: float | None = None, **fields) -> dict:
        if self.conn is None:
            raise OwnerLost(f"the channel is closed ('{op}' not sent)")
        self._req += 1
        wait = self.timeout if timeout is None else timeout
        msg = {"v": VERSION, "cohort": self.cohort, "session": self.session, "req": self._req, "op": op, **fields}
        try:
            if self._set != wait:
                _deadline(self.conn.fileno(), wait)                  # bounds each write
                self._set = wait
            self.conn.deadline = time.monotonic() + wait             # bounds the complete answer
            self.conn.send(msg)
            r = self.conn.recv()
        except (OSError, EOFError) as e:                             # a timeout arrives here as TimeoutError or BlockingIOError
            self.close()                                             # the stream may hold half a message or a late answer: never reuse it
            late = isinstance(e, (BlockingIOError, TimeoutError)) or "timed out" in str(e).lower()
            raise OwnerLost(f"the owner did not answer '{op}' within {wait:.1f}s" if late else f"the connection to the owner failed during '{op}': {e}") from e
        if not r.get("ok"):
            raise BY_NAME.get(r.get("error"), ParamPlaneError)(r.get("message", "request failed"))
        return r

    def close(self) -> None:
        conn, self.conn = self.conn, None
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
