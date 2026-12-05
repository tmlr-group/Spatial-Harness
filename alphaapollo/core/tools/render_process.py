"""Private, bounded MuJoCo renderer process (no network listener).

Only the parent/child socketpair transports trusted Python objects. The child
owns the GL context on one thread; native driver hangs can be killed without
abandoning a GL-owning thread inside the experiment process.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import math
import os
from pathlib import Path
import pickle
import socket
import struct
import subprocess
import sys
import threading
import time


def default_lock_path():
    # EGL indices are device enumeration indices, not CUDA-visible ordinals.
    # The launcher must resolve MUJOCO_EGL_DEVICE_ID before creating a renderer.
    device = os.environ.get("MUJOCO_GL", "egl") + ":" + os.environ.get("MUJOCO_EGL_DEVICE_ID", "0")
    root = Path("/tmp") / f"spatial-harness-render-{os.getuid()}"
    root.mkdir(mode=0o700, exist_ok=True)
    return str(root / (hashlib.sha256(device.encode()).hexdigest()[:16] + ".lock"))


def _send(sock, value, deadline):
    payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    sock.settimeout(None if math.isinf(deadline) else max(0.001, deadline - time.monotonic()))
    sock.sendall(struct.pack("!Q", len(payload)) + payload)


def _recv(sock, deadline):
    def exact(size):
        chunks = bytearray()
        while len(chunks) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("renderer response deadline exceeded")
            sock.settimeout(None if math.isinf(remaining) else remaining)
            part = sock.recv(min(size - len(chunks), 1024 * 1024))
            if not part:
                raise EOFError("renderer process disconnected")
            chunks.extend(part)
        return chunks

    (size,) = struct.unpack("!Q", exact(8))
    return pickle.loads(exact(size))


class RenderProcess:
    """Subset of Renderer used by the spatial executor, with bounded RPCs.

    No automatic retry: an interrupted render is reported as a technical error.
    ``lock_path`` optionally serializes actual GPU work across local workers;
    the child releases it before replying, never across a later LLM request.
    """

    def __init__(self, model, *, height, width, timeout=20.0, lock_path=None):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("render_timeout must be finite and positive")
        self._model = model
        self._timeout = timeout
        self._rpc_lock = threading.Lock()
        self._closed = False
        self._process = None
        self._socket, child = socket.socketpair()
        try:
            self._process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--worker", str(child.fileno())],
                pass_fds=(child.fileno(),),
                stdin=subprocess.DEVNULL,
                # Inherit stderr for driver diagnostics; never a PIPE that can fill.
                stdout=subprocess.DEVNULL,
            )
            child.close()
            self._call("initialize", (model, height, width, default_lock_path() if lock_path is None else lock_path))
        except BaseException:
            child.close()
            self.abort()
            raise

    def _call(self, operation, arguments=None):
        deadline = time.monotonic() + self._timeout
        if not self._rpc_lock.acquire(timeout=self._timeout):
            from alphaapollo.core.tools.failures import ToolInfrastructureError

            raise ToolInfrastructureError("renderer RPC serialization timed out")
        try:
            if self._closed:
                from alphaapollo.core.tools.failures import ToolInfrastructureError

                raise ToolInfrastructureError("renderer process is closed")
            _send(self._socket, (operation, arguments), deadline)
            ok, value = _recv(self._socket, deadline)
            if not ok:
                self.abort()
                from alphaapollo.core.tools.failures import ToolInfrastructureError

                raise ToolInfrastructureError(value)
            return value
        except (TimeoutError, OSError, EOFError) as exc:
            self.abort()
            from alphaapollo.core.tools.failures import ToolInfrastructureError

            raise ToolInfrastructureError(f"Renderer {operation} failed: {type(exc).__name__}: {exc}") from exc
        finally:
            self._rpc_lock.release()

    @property
    def alive(self):
        return not self._closed and self._process.poll() is None

    def update_scene(self, data, camera="agent_cam"):
        # Camera arrays are the only model fields changed by the executor after
        # reconstruction. MjData pickling preserves computed kinematics exactly;
        # do not re-forward or recompile the scene in this transport.
        self._call(
            "update_scene",
            (data, camera, self._model.cam_pos.copy(), self._model.cam_quat.copy(), self._model.cam_fovy.copy()),
        )

    def render(self):
        return self._call("render")

    def enable_depth_rendering(self):
        self._call("enable_depth_rendering")

    def disable_depth_rendering(self):
        self._call("disable_depth_rendering")

    def enable_segmentation_rendering(self):
        self._call("enable_segmentation_rendering")

    def disable_segmentation_rendering(self):
        self._call("disable_segmentation_rendering")

    def abort(self):
        """Interrupt even an in-flight RPC; never wait for its API/GL lock."""
        self._closed = True
        try:
            self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._socket.close()
        process = self._process
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except ProcessLookupError:
                return
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except ProcessLookupError:
                    return
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    # Kernel uninterruptible I/O cannot be fixed by Python.
                    # Do not turn cleanup into another unbounded wait.
                    pass

    def close(self):
        # Process teardown also frees GL resources if a driver close() hangs.
        self.abort()


@contextmanager
def _gpu_operation(lock_path):
    if not lock_path:
        yield
        return
    import fcntl

    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _worker(fd):
    sock = socket.socket(fileno=fd)
    renderer = None
    model = None
    lock_path = None
    try:
        while True:
            operation, args = _recv(sock, float("inf"))
            try:
                if operation == "initialize":
                    import mujoco

                    model, height, width, lock_path = args
                    with _gpu_operation(lock_path):
                        renderer = mujoco.Renderer(model, height=height, width=width)
                    value = None
                else:
                    if renderer is None:
                        raise RuntimeError("renderer not initialized")
                    with _gpu_operation(lock_path):
                        if operation == "update_scene":
                            data, camera, pos, quat, fovy = args
                            model.cam_pos[:] = pos
                            model.cam_quat[:] = quat
                            model.cam_fovy[:] = fovy
                            value = renderer.update_scene(data, camera=camera)
                        elif operation in {
                            "render",
                            "enable_depth_rendering",
                            "disable_depth_rendering",
                            "enable_segmentation_rendering",
                            "disable_segmentation_rendering",
                        }:
                            value = getattr(renderer, operation)()
                        else:
                            raise ValueError(f"unsupported renderer operation: {operation}")
                _send(sock, (True, value), float("inf"))
            except Exception as exc:
                _send(sock, (False, f"{type(exc).__name__}: {exc}"), float("inf"))
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    finally:
        if renderer is not None:
            renderer.close()
        sock.close()


if __name__ == "__main__":
    _worker(int(sys.argv[2]))
