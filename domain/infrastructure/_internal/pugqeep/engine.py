"""
PGQ Engine — vCPU for graph-structured infrastructure.

Spawn a single process that seeds child processes across network,
application, and protocol layers. Trees branch stems of tasks into
parallel instances. Points carry function-calling capacity.

Usage:
    from pugqeep.engine import Engine

    engine = Engine("main")

    # Spawn processes (queued for dispatch)
    proc = engine.spawn(my_function, arg1, arg2)

    # Route processes to specific trees
    engine.route("load_model", "data")
    engine.route("train", "training")

    # Run dispatch loop (auto-dispatches to trees)
    engine.run()

    # Or dispatch manually
    engine.dispatch()  # one-shot dispatch
    engine.run(poll_interval=0.5)  # continuous loop
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import subprocess
import threading
import time
import uuid
import weakref
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from multiprocessing.reduction import ForkingPickler
from pickle import PicklingError
from typing import Any

from ..cancel_manager import OpType, get_cancel_manager
from .config import DEFAULT_RETENTION_LIMIT, RestartPolicy

logger = logging.getLogger("slo.pugqeep.engine")

# Teardown registries: every Engine/ProcessMonitor (incl. directly-built test
# instances) is tracked so per-test cleanup can stop leaked background threads
# and fork children (gate run7: leaked engine -> 60 fork-deadlocked children
# respawned in a 180s storm; pytest then hung 9h in waitpid at exit).
_engines = weakref.WeakSet()
_monitors = weakref.WeakSet()

# TaskFuture is an alias for concurrent.futures.Future, re-exported for
# backwards compatibility with code that imports it from pugqeep.engine.
TaskFuture = Future

_MSG_READY = "__READY__"
_MSG_HEARTBEAT = "__HEARTBEAT__"
_MSG_ERROR = "__ERROR__"
_MSG_RESULT = "__RESULT__"

# External-command supervision (spawn_command): SIGTERM -> SIGKILL grace.
_CMD_KILL_GRACE = 2.0


class ProcessStatus(Enum):
    CREATED = "created"
    READY = "ready"
    RUNNING = "running"
    WAITING = "waiting"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StemStatus(Enum):
    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class TreeStatus(Enum):
    IDLE = "idle"
    BRANCHING = "branching"
    STOPPED = "stopped"


class SchedulingPolicy(Enum):
    """How the engine assigns ungrouped processes to trees."""

    ROUND_ROBIN = "round_robin"
    FIRST = "first"


@dataclass
class Process:
    """A unit of execution with lifecycle.

    A Process wraps a callable with args/kwargs and tracks its state
    through CREATED -> READY -> RUNNING -> COMPLETED/FAILED.
    """

    fn: Callable[..., Any]
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    name: str = ""
    status: ProcessStatus = ProcessStatus.CREATED
    result: Any = None
    error: str | None = None
    parent_id: str | None = None
    children_ids: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None
    timeout: float | None = None  # seconds, None = no timeout
    depends_on: list[str] = field(default_factory=list)
    _future: Future | None = field(default=None, repr=False)
    _tree_name: str | None = field(default=None, repr=False)
    _cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _done_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _priority: int = field(default=2, repr=False)
    _restart_count: int = field(default=0, repr=False)
    _pid: int | None = field(default=None, repr=False)
    _last_heartbeat: float | None = field(default=None, repr=False)
    _restart_policy: RestartPolicy | None = field(default=None, repr=False)
    _stream_results: list[Any] = field(default_factory=list, repr=False)
    _progress: float = field(default=0.0, repr=False)
    _progress_message: str = field(default="", repr=False)
    # Reported to engine-level on_complete/metrics exactly once — survives
    # get_completed() draining _completed so a drain cannot re-fire them.
    _reported: bool = field(default=False, repr=False)
    _on_complete: list[Callable] = field(default_factory=list, repr=False)
    _on_fail: list[Callable] = field(default_factory=list, repr=False)
    _on_cancel: list[Callable] = field(default_factory=list, repr=False)
    _on_stream: list[Callable] = field(default_factory=list, repr=False)
    _on_progress: list[Callable] = field(default_factory=list, repr=False)

    def ready(self) -> None:
        self.status = ProcessStatus.READY

    def running(self) -> None:
        self.status = ProcessStatus.RUNNING
        self.started_at = time.time()

    def complete(self, result: Any = None) -> None:
        self.status = ProcessStatus.COMPLETED
        self.result = result
        self.completed_at = time.time()
        self._done_event.set()
        for cb in self._on_complete:
            try:
                cb(self)
            except Exception:
                pass

    def fail(self, error: str) -> None:
        self.status = ProcessStatus.FAILED
        self.error = error
        self.completed_at = time.time()
        self._done_event.set()
        for cb in self._on_fail:
            try:
                cb(self)
            except Exception:
                pass

    def cancel(self) -> None:
        self.status = ProcessStatus.CANCELLED
        self.completed_at = time.time()
        self._cancel_event.set()
        self._done_event.set()
        for cb in self._on_cancel:
            try:
                cb(self)
            except Exception:
                pass

    def wait_cancel(self, timeout: float = None) -> None:
        self._cancel_event.wait(timeout=timeout)

    def emit(self, value: Any) -> None:
        self._stream_results.append(value)
        for cb in self._on_stream:
            try:
                cb(self, value)
            except Exception:
                pass

    @property
    def stream_results(self) -> list[Any]:
        # Snapshot copy — an earlier r1 must not alias the live buffer.
        return list(self._stream_results)

    @property
    def progress(self) -> float:
        return self._progress

    @property
    def progress_message(self) -> str:
        return self._progress_message

    def on_complete(self, callback: Callable) -> None:
        self._on_complete.append(callback)

    def on_fail(self, callback: Callable) -> None:
        self._on_fail.append(callback)

    def on_cancel(self, callback: Callable) -> None:
        self._on_cancel.append(callback)

    def on_stream(self, callback: Callable) -> None:
        self._on_stream.append(callback)

    def on_progress(self, callback: Callable) -> None:
        self._on_progress.append(callback)

    def report_progress(self, value: float, message: str = "") -> None:
        self._progress = max(0.0, min(1.0, value))
        self._progress_message = message
        for cb in self._on_progress:
            try:
                cb(self, self._progress, message)
            except Exception:
                pass

    @property
    def is_cancelled(self) -> bool:
        return self.status == ProcessStatus.CANCELLED

    @property
    def elapsed(self) -> float | None:
        if self.started_at is None:
            return None
        end = self.completed_at or time.time()
        return end - self.started_at

    @property
    def is_done(self) -> bool:
        return self.status in (
            ProcessStatus.COMPLETED,
            ProcessStatus.FAILED,
            ProcessStatus.CANCELLED,
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status.value,
            "parent_id": self.parent_id,
            "children_ids": self.children_ids,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "elapsed": self.elapsed,
            "error": self.error,
            "restart_count": self._restart_count,
            "pid": self._pid,
            "timeout": self.timeout,
            "depends_on": self.depends_on,
            "is_done": self.is_done,
            "is_cancelled": self.is_cancelled,
            "progress": self._progress,
            "stream_count": len(self._stream_results),
        }


@dataclass
class Stem:
    """A branch of parallel execution from a Tree."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    tree_id: str = ""
    processes: list[Process] = field(default_factory=list)
    status: StemStatus = StemStatus.CREATED
    created_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    _done_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def running(self) -> None:
        self.status = StemStatus.RUNNING

    def complete(self) -> None:
        self.status = StemStatus.COMPLETED
        self.completed_at = time.time()
        self._done_event.set()

    def fail(self) -> None:
        self.status = StemStatus.FAILED
        self.completed_at = time.time()
        self._done_event.set()

    @property
    def is_done(self) -> bool:
        return self.status in (StemStatus.COMPLETED, StemStatus.FAILED)

    @property
    def all_done(self) -> bool:
        return all(p.is_done for p in self.processes)

    def results(self) -> list[Any]:
        return [p.result for p in self.processes if p.status == ProcessStatus.COMPLETED]

    def errors(self) -> list[str]:
        return [p.error for p in self.processes if p.status == ProcessStatus.FAILED and p.error]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "tree_id": self.tree_id,
            "status": self.status.value,
            "num_processes": len(self.processes),
            "created_at": self.created_at,
            "completed_at": self.completed_at,
        }


class Tree:
    """Model instance that branches Stems of parallel tasks."""

    def __init__(self, name: str, max_stems: int = 8, pool_workers: int = 4):
        self.name = name
        self.status = TreeStatus.IDLE
        self.max_stems = max_stems
        self._stems: dict[str, Stem] = {}
        self._pool = ThreadPoolExecutor(
            max_workers=pool_workers,
            thread_name_prefix=f"tree-{name}",
        )
        self._lock = threading.Lock()
        self._graph: dict[str, Any] = {}

    def branch(self, processes: list[Process]) -> Stem:
        with self._lock:
            if len(self._stems) >= self.max_stems:
                raise RuntimeError(f"Tree '{self.name}' at max stems ({self.max_stems})")

        stem = Stem(tree_id=self.name, processes=processes)
        self._stems[stem.id] = stem
        self.status = TreeStatus.BRANCHING

        for proc in processes:
            # ready() must not clobber a terminal state: a proc cancelled
            # while queued (cancel_process / stop / timeout) stays
            # CANCELLED. It is still submitted so _execute runs the stem
            # bookkeeping in its finally.
            if not proc.is_done:
                proc.ready()
            future = self._pool.submit(self._execute, proc, stem)
            proc._future = future

        logger.debug(
            "Tree[%s]: branched stem %s with %d processes", self.name, stem.id, len(processes)
        )
        return stem

    def _execute(self, proc: Process, stem: Stem) -> Any:
        try:
            if proc.is_done:
                # Cancelled between spawn and execution: honor the terminal
                # state — never run the fn, never overwrite CANCELLED with
                # running(). The finally below still does stem bookkeeping,
                # so a stem of cancelled procs still completes.
                return proc.result
            proc.running()
            if proc.timeout is not None and proc.timeout > 0:
                result_container: list[Any] = []
                error_container: list[Exception | None] = [None]

                def _target():
                    try:
                        result_container.append(proc.fn(*proc.args, **proc.kwargs))
                    except Exception as e:
                        error_container[0] = e

                worker = threading.Thread(target=_target, daemon=True)
                worker.start()
                worker.join(timeout=proc.timeout)

                if worker.is_alive():
                    proc.fail(f"timed out after {proc.timeout}s")
                elif error_container[0] is not None:
                    proc.fail(str(error_container[0]))
                else:
                    proc.complete(result_container[0])
            else:
                result = proc.fn(*proc.args, **proc.kwargs)
                proc.complete(result)
        except Exception as e:
            proc.fail(str(e))
        finally:
            if stem.all_done:
                if any(p.status == ProcessStatus.FAILED for p in stem.processes):
                    stem.fail()
                else:
                    stem.complete()
                with self._lock:
                    self._stems.pop(stem.id, None)
                if not self._stems:
                    self.status = TreeStatus.IDLE
        return proc.result

    def wait_stem(self, stem: Stem, timeout: float | None = None) -> Stem:
        stem._done_event.wait(timeout=timeout)
        return stem

    def store(self, key: str, value: Any) -> None:
        self._graph[key] = value

    def recall(self, key: str) -> Any | None:
        return self._graph.get(key)

    @property
    def active_stems(self) -> int:
        return len(self._stems)

    def shutdown(self) -> None:
        self.status = TreeStatus.STOPPED
        self._pool.shutdown(wait=False)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status.value,
            "active_stems": self.active_stems,
            "max_stems": self.max_stems,
            "graph_keys": list(self._graph.keys()),
        }


class GuardTree(Tree):
    """Tree that wraps processes in SubprocessProcess for subprocess isolation."""

    def __init__(
        self,
        name: str,
        config=None,
        max_stems: int = 8,
        pool_workers: int = 4,
        default_timeout: float = None,
    ):
        super().__init__(name, max_stems=max_stems, pool_workers=pool_workers)
        self.subprocess_config = config
        self.default_timeout = default_timeout
        self._subprocesses: dict[str, SubprocessProcess] = {}

    def branch(self, processes: list[Process]) -> Stem:
        for proc in processes:
            if self.subprocess_config and self.subprocess_config.enabled:
                sub = SubprocessProcess(proc, self.subprocess_config)
                self._subprocesses[proc.id] = sub
        return super().branch(processes)

    def _execute(self, proc: Process, stem: Stem) -> Any:
        sub = self._subprocesses.get(proc.id)
        if sub is None:
            return super()._execute(proc, stem)
        try:
            sub.start()
            sub.monitor()
            return proc.result
        finally:
            # The wrapper is finished once monitor() returns (or start()
            # raised): pop it so the registry holds live subprocesses only.
            self._subprocesses.pop(proc.id, None)

    @property
    def subprocess_count(self) -> int:
        return len(self._subprocesses)

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["subprocess_enabled"] = (
            self.subprocess_config is not None and self.subprocess_config.enabled
        )
        d["subprocess_count"] = self.subprocess_count
        return d

    def health(self) -> dict:
        return {
            "name": self.name,
            "status": self.status.value,
            "active_stems": self.active_stems,
            "subprocess_enabled": self.subprocess_config is not None
            and self.subprocess_config.enabled,
            "subprocess_count": self.subprocess_count,
            "active_subprocesses": sum(1 for s in self._subprocesses.values() if s.is_alive()),
        }


class EngineMetrics:
    """Track engine-wide metrics: spawned, completed, failed, etc."""

    def __init__(self):
        self._lock = threading.Lock()
        self._spawned = 0
        self._completed = 0
        self._failed = 0
        self._cancelled = 0
        self._timed_out = 0
        self._restarted = 0
        self._dispatched = 0
        self._total_latency = 0.0
        self._start_time = time.monotonic()
        self._total_memory_bytes = 0
        self._peak_memory_bytes = 0

    def record_spawn(self) -> None:
        with self._lock:
            self._spawned += 1

    def record_complete(self, proc: Process = None) -> None:
        with self._lock:
            self._completed += 1
            if proc and proc.elapsed is not None:
                self._total_latency += proc.elapsed

    def record_fail(self, proc: Process = None) -> None:
        with self._lock:
            self._failed += 1

    def record_cancel(self) -> None:
        with self._lock:
            self._cancelled += 1

    def record_timeout(self) -> None:
        with self._lock:
            self._timed_out += 1

    def record_restart(self) -> None:
        with self._lock:
            self._restarted += 1

    def record_dispatch(self, count: int = 1) -> None:
        with self._lock:
            self._dispatched += count

    def record_memory(self, bytes_used: int) -> None:
        with self._lock:
            self._total_memory_bytes += bytes_used
            if bytes_used > self._peak_memory_bytes:
                self._peak_memory_bytes = bytes_used

    def snapshot(self) -> dict:
        with self._lock:
            elapsed = time.monotonic() - self._start_time
            total = self._completed + self._failed
            return {
                "spawned": self._spawned,
                "completed": self._completed,
                "failed": self._failed,
                "cancelled": self._cancelled,
                "timed_out": self._timed_out,
                "restarted": self._restarted,
                "dispatched": self._dispatched,
                "avg_latency_s": self._total_latency / max(1, self._completed),
                "throughput_per_s": self._completed / max(0.001, elapsed),
                "error_rate": self._failed / max(1, total),
                "total_memory_bytes": self._total_memory_bytes,
                "peak_memory_bytes": self._peak_memory_bytes,
            }

    def reset(self) -> None:
        with self._lock:
            self._spawned = 0
            self._completed = 0
            self._failed = 0
            self._cancelled = 0
            self._timed_out = 0
            self._restarted = 0
            self._dispatched = 0
            self._total_latency = 0.0
            self._start_time = time.monotonic()
            self._total_memory_bytes = 0
            self._peak_memory_bytes = 0


_FORKSERVER_PRELOAD: list[str] = ["__main__", __name__]


def _preflight_picklable(fn, args, kwargs, config) -> None:
    """Hard-fail before allocating anything if the payload can't cross.

    forkserver/spawn rebuild the child from pickled state, so a closure or
    lambda would die mid-start with an opaque pickle error after the pipe
    and process objects already exist. fork pickles nothing (explicit
    legacy escape hatch) and skips this check.

    The user payload is pickled with ForkingPickler, matching what
    p.start() will send.
    """
    if (config.start_method or "forkserver") == "fork":
        return
    try:
        ForkingPickler.dumps((fn, args, kwargs, config))
    except Exception as exc:
        raise PicklingError(
            f"start_method={config.start_method!r} requires a picklable target; "
            f"{fn!r} cannot be pickled ({exc.__class__.__name__}: {exc}). "
            f"Define the function at module level or use start_method='fork'."
        ) from exc


def _ensure_forkserver_preload(fn) -> None:
    """Fold the engine and target module into the forkserver preload list.

    The forkserver captures its preload list only when it launches, so this
    is effective before the first forkserver child and a cheap no-op after.
    Measured: without preload every child re-imports the pugqeep chain
    (~1s each); with it steady spawn cost matches fork. '__main__' stays so
    the server-side path fixup gives children their init_main early return.
    """
    from multiprocessing import forkserver as _forkserver_mod

    name = getattr(fn, "__module__", None)
    if isinstance(name, str) and name not in _FORKSERVER_PRELOAD:
        _FORKSERVER_PRELOAD.append(name)
    _forkserver_mod.set_forkserver_preload(list(_FORKSERVER_PRELOAD))


def _subprocess_worker(child_w, fn, args, kwargs, config, capture) -> None:
    """Run one Process target inside the child; stream status over child_w.

    Module-level and picklable so forkserver/spawn can rebuild it in a
    fresh interpreter; previously a closure inside start() died at pickle
    time with 'Can't get local object'.
    """
    import io
    import os
    import sys

    stdout_capture = None
    stderr_capture = None

    if capture:
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        sys.stdout = stdout_capture
        sys.stderr = stderr_capture

    try:
        if config.memory_limit_mb is not None:
            try:
                import resource

                limit_bytes = config.memory_limit_mb * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
            except (ImportError, ValueError, OSError):
                pass

        if config.cpu_affinity is not None:
            try:
                os.sched_setaffinity(0, config.cpu_affinity)
            except (AttributeError, OSError):
                pass

        if config.cwd is not None:
            try:
                os.chdir(config.cwd)
            except (OSError, FileNotFoundError):
                pass

        if config.env is not None:
            try:
                os.environ.update(config.env)
            except (TypeError, OSError):
                pass

        try:
            child_w.send(_MSG_READY)
        except Exception:
            logger.warning("Failed to send READY message to parent pipe")

        result = fn(*args, **kwargs)

        try:
            child_w.send(("ok", result))
        except Exception:
            logger.debug("Failed to send result to parent", exc_info=True)
    except Exception as e:
        try:
            child_w.send(("error", str(e)))
        except Exception:
            logger.debug("Failed to send error to parent", exc_info=True)
    finally:
        if capture:
            try:
                child_w.send(("stdout", stdout_capture.getvalue() if stdout_capture else ""))
                child_w.send(("stderr", stderr_capture.getvalue() if stderr_capture else ""))
            except Exception:
                logger.warning("Failed to send captured output to parent pipe")
        try:
            child_w.close()
        except Exception:
            logger.warning("Failed to close child pipe")


class SubprocessProcess:
    """Wraps a Process in an isolated OS subprocess.

    Runs a Process.fn in a subprocess with:
    - Start via forkserver by default: the child is a fresh interpreter
      with no inherited threads, which kills the fork-into-multithreaded-
      parent deadlock class (fork stays as the explicit escape hatch)
    - Memory limits via resource.setrlimit
    - CPU affinity
    - Working directory (cwd)
    - Environment variables
    - Stdout/stderr capture
    - Graceful SIGTERM->SIGKILL termination
    - Timeout watchdog thread
    """

    def __init__(self, proc: Process, config):
        self.proc = proc
        self.config = config
        self._process: multiprocessing.Process | None = None
        self._parent_conn = None
        self._start_time: float | None = None
        self._end_time: float | None = None
        self._lock = threading.Lock()
        self._watchdog: threading.Thread | None = None
        self._reader_thread: threading.Thread | None = None
        self._cancel_event = threading.Event()
        self._last_heartbeat: float | None = None
        self._stdout: str | None = None
        self._stderr: str | None = None

    def start(self) -> None:
        start_method = self.config.start_method or "forkserver"
        _preflight_picklable(self.proc.fn, self.proc.args, self.proc.kwargs, self.config)
        if start_method == "forkserver":
            _ensure_forkserver_preload(self.proc.fn)

        parent_r, child_w = multiprocessing.Pipe(duplex=False)
        self._start_time = time.monotonic()
        capture = self.config.capture_output

        ctx = multiprocessing.get_context(start_method)
        self._process = ctx.Process(
            target=_subprocess_worker,
            args=(
                child_w,
                self.proc.fn,
                self.proc.args,
                self.proc.kwargs,
                self.config,
                capture,
            ),
            daemon=True,
        )
        self._process.start()
        self.proc._pid = self._process.pid
        self.proc.running()

        self._reader_thread = threading.Thread(
            target=self._read_result,
            args=(parent_r,),
            daemon=True,
            name=f"reader-{self.proc.name}",
        )
        self._reader_thread.start()

        if self.proc.timeout is not None and self.proc.timeout > 0:
            self._watchdog = threading.Thread(
                target=self._watchdog_loop,
                daemon=True,
                name=f"watchdog-{self.proc.name}",
            )
            self._watchdog.start()

    def _read_result(self, conn) -> None:
        try:
            while True:
                if conn.poll(0.5):
                    msg = conn.recv()
                    if isinstance(msg, tuple) and len(msg) == 2:
                        status, payload = msg
                        if status == "ok":
                            self.proc.complete(payload)
                        elif status == "stdout":
                            self._stdout = payload
                        elif status == "stderr":
                            self._stderr = payload
                        elif self._cancel_event.is_set():
                            self.proc.cancel()
                        elif status == "error":
                            self.proc.fail(payload)
                        if status in ("ok", "error"):
                            return
                    elif msg == _MSG_READY:
                        self._last_heartbeat = time.monotonic()
                    elif msg == _MSG_HEARTBEAT:
                        self._last_heartbeat = time.monotonic()
                if self._process and not self._process.is_alive():
                    break
        except (EOFError, OSError):
            pass
        finally:
            if self._cancel_event.is_set() and not self.proc.is_done:
                self.proc.cancel()
            elif not self.proc.is_done:
                self.proc.fail("pipe closed unexpectedly")
            try:
                conn.close()
            except Exception:
                logger.warning("Failed to close parent pipe in reader thread")

    def monitor(self) -> None:
        if self._process is not None:
            self._process.join()
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=2.0)
        self._end_time = time.monotonic()
        if not self.proc.is_done:
            if self._process and self._process.exitcode == 0:
                self.proc.complete()
            else:
                self.proc.fail(
                    f"exit code {self._process.exitcode}" if self._process else "no process"
                )

    def _watchdog_loop(self) -> None:
        while not self._cancel_event.is_set():
            if self._process is None or not self._process.is_alive():
                break
            elapsed = time.monotonic() - (self._start_time or 0)
            if self.proc.timeout and elapsed > self.proc.timeout:
                self.terminate()
                return
            self._cancel_event.wait(0.5)

    def terminate(self) -> None:
        if self._process is None or not self._process.is_alive():
            return
        self._cancel_event.set()
        try:
            self._process.terminate()
            self._process.join(timeout=self.config.terminate_grace)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(timeout=1.0)
        except Exception:
            pass
        self._end_time = time.monotonic()
        if not self.proc.is_done:
            self.proc.cancel()
        elif self.proc.status == ProcessStatus.FAILED:
            self.proc.status = ProcessStatus.CANCELLED
            self.proc.error = None

    @property
    def is_alive(self) -> bool:
        return self._process is not None and self._process.is_alive()

    @property
    def elapsed(self) -> float | None:
        end = self._end_time or time.monotonic()
        return end - (self._start_time or end) if self._start_time else None

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process else None

    def cancel(self) -> None:
        self._cancel_event.set()

    def health(self) -> dict:
        return {
            "pid": self.proc._pid,
            "alive": self.is_alive,
            "elapsed": self.elapsed,
        }

    def resource_usage(self) -> dict | None:
        if self._process is None or self._process.pid is None:
            return None
        try:
            import resource

            if self._process.is_alive():
                self._process.join(timeout=0.1)
            usage = resource.getrusage(resource.RUSAGE_CHILDREN)
            return {
                "ru_maxrss": usage.ru_maxrss,
                "ru_utime": usage.ru_utime,
                "ru_stime": usage.ru_stime,
                "ru_nvcsw": usage.ru_nvcsw,
                "ru_nivcsw": usage.ru_nivcsw,
            }
        except (ImportError, OSError, TypeError):
            return None

    @property
    def stdout(self) -> str | None:
        return self._stdout

    @property
    def stderr(self) -> str | None:
        return self._stderr


def _command_target() -> None:
    """Placeholder ``fn`` for external commands.

    The work runs in the child OS process, not as a callable — ``fn``
    exists only because ``Process`` is fn-shaped; invoking it is a bug.
    """
    raise RuntimeError("external commands run in their own process")


@dataclass
class CommandProcess(Process):
    """An external OS command supervised by the Engine — the process kind.

    ``spawn(subprocess=True)`` runs a *Python fn* in a fresh interpreter
    and hands its output back post-hoc; a supervised server (``uvicorn``,
    ``npm run dev``) needs the opposite contract: the command itself is
    the unit of work, its output must be readable *while it runs*, and
    the caller drives it through ``poll()``/``terminate()`` exactly as
    with a raw ``subprocess.Popen``.

    Contract:
      - **Eager start**: the child spawns inside ``Engine.spawn_command``
        — never queued for dispatch, so no run-loop poll latency and no
        pool worker is held for the child's lifetime.
      - **The caller owns the live streams** (an I/O pump thread reading
        ``stdout``/``stderr``), same as raw Popen — a PIPE nobody drains
        blocks the child.
      - **The engine's run loop reaps** (``_reap``): status transitions,
        completion metrics, and ``timeout`` enforcement never depend on
        the caller polling. ``poll()``/``wait()`` finalize too — both
        paths idempotent under ``_finalize_lock`` (first caller wins).
      - **``cancel()``** (``Engine.stop()``, atexit) terminates the child
        with a bounded SIGTERM→SIGKILL so no orphan outlives the engine.
    """

    argv: list[str] = field(default_factory=list)
    _popen: Any = field(default=None, repr=False)
    _deadline: float | None = field(default=None, repr=False)
    _timed_out: bool = field(default=False, repr=False)
    # Any, not threading.RLock: RLock is a factory function at runtime and
    # does not annotate cleanly as a type.
    _finalize_lock: Any = field(default_factory=threading.RLock, repr=False)

    # ── Popen surface (duck-typed superset of the raw handle) ──

    @property
    def pid(self) -> int | None:
        return self._popen.pid if self._popen is not None else None

    @property
    def returncode(self) -> int | None:
        return self._popen.returncode if self._popen is not None else None

    @property
    def stdout(self) -> Any:
        return self._popen.stdout if self._popen is not None else None

    @property
    def stderr(self) -> Any:
        return self._popen.stderr if self._popen is not None else None

    @property
    def is_alive(self) -> bool:
        return self._popen is not None and self._popen.poll() is None

    def poll(self) -> int | None:
        """Reap once: return the exit code, finalizing status if exited."""
        if self._popen is None:
            return self.returncode
        rc: int | None = self._popen.poll()
        if rc is not None:
            self._finalize(rc)
        return rc

    def wait(self, timeout: float | None = None) -> int:
        if self._popen is None:
            raise ProcessLookupError("command was never started")
        rc: int = self._popen.wait(timeout=timeout)
        self._finalize(rc)
        return rc

    def terminate(self) -> None:
        """SIGTERM the child (raw, like ``Popen.terminate``).

        Status follows via the next reap — this is the signal, not the
        lifecycle transition.
        """
        if self.is_alive:
            try:
                self._popen.terminate()
            except OSError:
                pass

    def kill(self) -> None:
        if self.is_alive:
            try:
                self._popen.kill()
            except OSError:
                pass

    # ── Engine supervision ──

    def _reap(self) -> None:
        """Poll the child once and enforce ``timeout``. Idempotent, non-blocking.

        Called every run-loop tick so supervision does not depend on the
        caller polling; ``poll()``/``wait()`` call it too. The timeout
        path is signal-only (SIGTERM, then SIGKILL a grace period later)
        so the dispatch loop never blocks on a hung child.
        """
        if self._popen is None or self.is_done:
            return
        rc = self._popen.poll()
        if rc is not None:
            self._finalize(rc)
            return
        if self._deadline is not None:
            now = time.monotonic()
            if now > self._deadline:
                if not self._timed_out:
                    self._timed_out = True
                    logger.warning(
                        "Command '%s' exceeded timeout %.1fs — SIGTERM",
                        self.name,
                        self.timeout or 0.0,
                    )
                    self.terminate()
                elif now > self._deadline + _CMD_KILL_GRACE:
                    self.kill()

    def _finalize(self, rc: int) -> None:
        """First caller wins: exit code -> status + callbacks (idempotent)."""
        with self._finalize_lock:
            if self.is_done:
                return
            if self._timed_out:
                self.fail(f"command timed out after {self.timeout}s")
            elif rc == 0:
                self.complete(rc)
            else:
                self.fail(f"command exited with code {rc}")

    def cancel(self) -> None:
        """Terminate the child (bounded SIGTERM→SIGKILL), then cancel.

        ``Engine.stop()``/atexit take this path — no orphan may outlive
        the engine. If the child already exited, the reap finalizes it
        and the cancel is a no-op: its real exit status wins.
        """
        with self._finalize_lock:
            self._reap()
            if self.is_done:
                return
            self._terminate_child()
            super().cancel()

    def _terminate_child(self, grace: float = _CMD_KILL_GRACE) -> None:
        if self._popen is None:
            return
        try:
            if self._popen.poll() is None:
                self._popen.terminate()
                try:
                    self._popen.wait(timeout=grace)
                except subprocess.TimeoutExpired:
                    self._popen.kill()
                    self._popen.wait(timeout=1.0)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["argv"] = list(self.argv)
        d["returncode"] = self.returncode
        return d


class ProcessGroup:
    """Batch operations on a set of processes."""

    def __init__(self, name: str, engine: Engine = None):
        self.name = name
        self.engine = engine
        self._processes: list[Process] = []
        self._done_event = threading.Event()
        self._created_at = time.time()

    def add(self, proc: Process) -> None:
        self._processes.append(proc)

    def spawn(self, fn, *args, **kwargs) -> Process:
        if self.engine is None:
            raise RuntimeError("ProcessGroup not attached to an Engine")
        proc = self.engine.spawn(fn, *args, **kwargs)
        self._processes.append(proc)
        return proc

    @property
    def num_processes(self) -> int:
        return len(self._processes)

    @property
    def all_done(self) -> bool:
        return all(p.is_done for p in self._processes)

    @property
    def elapsed(self) -> float | None:
        starts = [p.started_at for p in self._processes if p.started_at]
        if not starts:
            # Nothing has run yet — the group's own lifetime is the metric.
            return time.time() - self._created_at
        ends = [p.completed_at or time.time() for p in self._processes]
        return max(ends) - min(starts)

    def results(self) -> list[Any]:
        return [p.result for p in self._processes if p.status == ProcessStatus.COMPLETED]

    def errors(self) -> list[str]:
        return [p.error for p in self._processes if p.status == ProcessStatus.FAILED and p.error]

    def cancel(self) -> int:
        count = 0
        for p in self._processes:
            if not p.is_done:
                p.cancel()
                count += 1
        return count

    def gather(self, timeout: float = None) -> list[Any]:
        self.wait(timeout=timeout)
        return self.results()

    def wait(self, timeout: float = None) -> None:
        deadline = time.time() + timeout if timeout else None
        for p in self._processes:
            if p.is_done:
                continue
            wait_timeout = (deadline - time.time()) if deadline else None
            if wait_timeout is not None and wait_timeout <= 0:
                break
            p._done_event.wait(timeout=wait_timeout)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "num_processes": self.num_processes,
            "elapsed": self.elapsed,
            "all_done": self.all_done,
            "status_counts": {
                s.value: sum(1 for p in self._processes if p.status == s) for s in ProcessStatus
            },
        }


class ProcessMonitor:
    """Background thread for stall detection and restart callbacks."""

    def __init__(
        self,
        config=None,
        restart_policy=None,
        poll_interval: float = 1.0,
        stall_timeout: float = 30.0,
    ):
        self.config = config
        self.restart_policy = restart_policy
        self.poll_interval = config.poll_interval if config else poll_interval
        self.stall_timeout = config.stall_timeout if config else stall_timeout
        self._processes: dict[str, Process] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._on_stall: list[Callable] = []
        self._on_restart: list[Callable] = []
        self._restart_count: dict[str, int] = {}
        _monitors.add(self)

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._processes)

    def track(self, proc: Process) -> None:
        with self._lock:
            self._processes[proc.id] = proc

    def untrack(self, proc_id: str) -> None:
        with self._lock:
            self._processes.pop(proc_id, None)

    def on_stall(self, callback: Callable) -> None:
        self._on_stall.append(callback)

    def on_restart(self, callback: Callable) -> None:
        self._on_restart.append(callback)

    def _restart_delay(self, attempt: int) -> float:
        if self.restart_policy is None:
            return 1.0
        base = self.restart_policy.restart_delay
        if self.restart_policy.backoff == "exponential":
            delay = base * (2**attempt)
        elif self.restart_policy.backoff == "linear":
            delay = base * (attempt + 1)
        else:
            delay = base
        return min(delay, self.restart_policy.max_backoff)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="process-monitor")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while self._running:
            time.sleep(self.poll_interval)
            with self._lock:
                for proc in list(self._processes.values()):
                    if proc.status == ProcessStatus.RUNNING:
                        stalled = False
                        if proc._last_heartbeat is not None:
                            since_heartbeat = time.monotonic() - proc._last_heartbeat
                            if since_heartbeat > self.stall_timeout:
                                stalled = True
                        else:
                            elapsed = proc.elapsed
                            if elapsed is not None and elapsed > self.stall_timeout:
                                stalled = True
                        if stalled:
                            for cb in self._on_stall:
                                try:
                                    cb(proc)
                                except Exception:
                                    logger.debug(
                                        "Non-critical pugqeep stall callback error", exc_info=True
                                    )
                    if proc.status == ProcessStatus.FAILED:
                        policy = proc._restart_policy or self.restart_policy
                        if policy and policy.max_restarts > 0:
                            count = proc._restart_count
                            if count < policy.max_restarts:
                                proc._restart_count = count + 1
                                self._restart_count[proc.id] = proc._restart_count
                                for cb in self._on_restart:
                                    try:
                                        cb(proc)
                                    except Exception:
                                        logger.debug(
                                            "Non-critical pugqeep restart callback error",
                                            exc_info=True,
                                        )
                    # Done procs are dropped from monitoring: COMPLETED and
                    # CANCELLED immediately, FAILED once the restart budget
                    # is spent (or with no policy) — otherwise the monitor
                    # grows with every spawn for the life of the process.
                    if proc.is_done:
                        pol = proc._restart_policy or self.restart_policy
                        keep_for_restart = (
                            proc.status == ProcessStatus.FAILED
                            and pol is not None
                            and pol.max_restarts > 0
                            and proc._restart_count < pol.max_restarts
                        )
                        if not keep_for_restart:
                            self._processes.pop(proc.id, None)

    def stats(self) -> dict:
        with self._lock:
            running = sum(1 for p in self._processes.values() if p.status == ProcessStatus.RUNNING)
            failed = sum(1 for p in self._processes.values() if p.status == ProcessStatus.FAILED)
            return {
                "monitored": len(self._processes),
                "running": running,
                "failed": failed,
                "restarts": sum(self._restart_count.values()),
            }

    def stalled_processes(self) -> list:
        stalled = []
        with self._lock:
            for proc in self._processes.values():
                if proc.status != ProcessStatus.RUNNING:
                    continue
                if proc._last_heartbeat is not None:
                    since_heartbeat = time.monotonic() - proc._last_heartbeat
                    if since_heartbeat > self.stall_timeout:
                        stalled.append(proc)
                else:
                    elapsed = proc.elapsed
                    if elapsed is not None and elapsed > self.stall_timeout:
                        stalled.append(proc)
        return stalled

    def get_restart_count(self, proc_id: str) -> int:
        with self._lock:
            return self._restart_count.get(proc_id, 0)

    def reset_restart_count(self, proc_id: str) -> None:
        with self._lock:
            self._restart_count.pop(proc_id, None)


class ResultCache:
    """LRU + TTL cache for deduplicating identical function calls."""

    def __init__(self, maxsize: int = 128, ttl: float = None):
        self.maxsize = maxsize
        self.ttl = ttl
        self._cache: dict[str, Any] = {}
        self._timestamps: dict[str, float] = {}
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def _key(self, fn: Callable, args: tuple, kwargs: dict) -> str:
        return f"{fn.__name__}:{args}:{sorted(kwargs.items())}"

    def get(self, fn: Callable, args: tuple, kwargs: dict):
        key = self._key(fn, args, kwargs)
        with self._lock:
            if key in self._cache:
                if self.ttl and time.monotonic() - self._timestamps[key] > self.ttl:
                    del self._cache[key]
                    del self._timestamps[key]
                    self._misses += 1
                    return False, None
                self._hits += 1
                return True, self._cache[key]
            self._misses += 1
        return False, None

    def put(self, fn: Callable, args: tuple, kwargs: dict, result: Any) -> None:
        key = self._key(fn, args, kwargs)
        with self._lock:
            if len(self._cache) >= self.maxsize:
                oldest = min(self._timestamps, key=self._timestamps.get)
                del self._cache[oldest]
                del self._timestamps[oldest]
            self._cache[key] = result
            self._timestamps[key] = time.monotonic()

    def invalidate(self, fn: Callable = None, args: tuple = None, kwargs: dict = None) -> bool:
        with self._lock:
            if fn is None and args is None and kwargs is None:
                had_items = len(self._cache) > 0
                self._cache.clear()
                self._timestamps.clear()
                return had_items
            if args is not None and kwargs is not None:
                key = self._key(fn, args, kwargs)
                if key in self._cache:
                    del self._cache[key]
                    del self._timestamps[key]
                    return True
                return False
            count = 0
            to_remove = [k for k in self._cache if fn.__name__ in k]
            for k in to_remove:
                del self._cache[k]
                del self._timestamps[k]
                count += 1
            return count > 0

    def clear(self) -> int:
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
            self._timestamps.clear()
            return count

    def stats(self) -> dict:
        with self._lock:
            total = self._hits + self._misses
            return {
                "size": len(self._cache),
                "maxsize": self.maxsize,
                "ttl": self.ttl,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": self._hits / max(1, total),
            }

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._cache)


class Engine:
    """Core infra engine — the vCPU.

    Spawns the main process that seeds child processes across
    network, application, and protocol layers. Trees branch stems
    of parallel tasks. Points carry function-calling capacity.
    """

    def __init__(
        self, name: str = "main", max_trees: int = 16, config=None, install_signals: bool = False
    ):
        if config is not None:
            self.name = config.name
            self.max_trees = config.max_trees
            self._config = config
        else:
            self.name = name
            self.max_trees = max_trees
            self._config = None
        self._retention_limit = (
            config.retention_limit if config is not None else DEFAULT_RETENTION_LIMIT
        )
        self._trees: dict[str, Tree] = {}
        self._processes: dict[str, Process] = {}
        self._pending: list[Process] = []
        self._running = False
        self._lock = threading.Lock()
        self._routing: dict[str, str] = {}
        self._default_tree: str | None = None
        self._on_complete: list[Callable[[Process], None]] = []
        self._completed: list[Process] = []
        self._dispatch_batch_size: int = 8
        self._round_robin_idx: int = 0
        self._scheduling_policy: SchedulingPolicy = SchedulingPolicy.ROUND_ROBIN
        self._dependents: dict[str, list[str]] = {}
        self._spawn_queue = None
        self._metrics = EngineMetrics()
        self._cache: ResultCache | None = None
        self._monitor: ProcessMonitor | None = None
        self._signal_handlers_installed = False
        self._old_signal_handlers: dict = {}
        self._all_done_event = threading.Event()

        if self._config and self._config.monitor.enabled:
            self._monitor = ProcessMonitor(
                poll_interval=self._config.monitor.poll_interval,
                stall_timeout=self._config.monitor.stall_timeout,
            )
            self._monitor.start()

        # A library must not own process-wide signals from a constructor —
        # hosts (uvicorn's capture_signals, an IPython kernel, a runner's
        # supervisor) install theirs first, and an unchained replacement is
        # what made the API ignore SIGTERM (card 20261104_070434).
        # Standalone runners opt in explicitly via install_signal_handlers().
        if install_signals:
            self.install_signal_handlers()
        _engines.add(self)

    @property
    def metrics(self) -> EngineMetrics:
        return self._metrics

    def set_scheduling(self, policy: SchedulingPolicy) -> None:
        """Set how ungrouped processes are routed to trees."""
        if not isinstance(policy, SchedulingPolicy):
            raise TypeError("policy must be a SchedulingPolicy")
        self._scheduling_policy = policy

    def spawn(
        self,
        fn: Callable[..., Any],
        *args: Any,
        name: str = "",
        tree: str | None = None,
        priority: int = 2,
        timeout: float | None = None,
        depends_on: list[str] | None = None,
        subprocess: bool = False,
        register_cancel: bool = False,
        pass_dep_results: bool = False,
        **kwargs: Any,
    ) -> Process:
        proc = Process(fn=fn, args=args, kwargs=kwargs, name=name, timeout=timeout)
        proc._priority = priority
        if tree:
            proc._tree_name = tree
        if depends_on:
            proc.depends_on = list(depends_on)
            for dep_id in depends_on:
                self._dependents.setdefault(dep_id, []).append(proc.id)
        if pass_dep_results and depends_on:
            # Edge-carried values (the spawn_chain idiom, generalized to
            # fan-in): at execution, resolve each dependency's result and
            # pass it as dep_results={dep_id: result}. In-process/threaded
            # execution only — the wrapper closes over this engine.
            dep_ids = list(depends_on)
            base_fn, base_args, base_kwargs = proc.fn, proc.args, proc.kwargs

            def _wrapped(*_a: Any, **_k: Any) -> Any:
                results: dict[str, Any] = {}
                for dep_id in dep_ids:
                    dep = self._processes.get(dep_id)
                    results[dep_id] = dep.result if dep is not None else None
                return base_fn(*base_args, dep_results=results, **base_kwargs)

            _wrapped.__name__ = getattr(base_fn, "__name__", "wrapped")
            proc.fn, proc.args, proc.kwargs = _wrapped, (), {}

        # Check cache for hit
        if self._cache is not None:
            hit, cached = self._cache.get(fn, args, kwargs)
            if hit:
                proc.complete(cached)
                proc._reported = True
                self._processes[proc.id] = proc
                self._completed.append(proc)
                self._metrics.record_complete(proc)
                return proc

        # Commit under the same lock dispatch() filters with: an unlocked
        # append racing dispatch()'s read-modify-write is what loses procs.
        with self._lock:
            self._processes[proc.id] = proc
            self._pending.append(proc)
            self._all_done_event.clear()
        self._metrics.record_spawn()

        if register_cancel:
            mgr = get_cancel_manager()
            mgr.register(
                OpType.OTHER,
                f"engine[{self.name}] {name or fn.__name__}",
                cancel_fn=proc.cancel,
                meta={"engine": self.name},
                op_id=proc.id,
            )

            def _finish_cancel_op(p: Process, _mgr=mgr) -> None:
                _mgr.finish(p.id, error=p.error if p.status == ProcessStatus.FAILED else None)

            proc.on_complete(_finish_cancel_op)
            proc.on_fail(_finish_cancel_op)
            if self._monitor:
                self._monitor.track(proc)

        if self._spawn_queue is not None:
            self._spawn_queue.put(proc, priority=priority)

        logger.debug(
            "Engine[%s]: spawned process %s (%s) -> pending",
            self.name,
            proc.id,
            proc.name or fn.__name__,
        )
        return proc

    def tree(
        self,
        name: str,
        max_stems: int = 8,
        pool_workers: int = 4,
        guarded: bool = False,
        default_timeout: float = None,
    ) -> Tree:
        with self._lock:
            if len(self._trees) >= self.max_trees:
                raise RuntimeError(f"Engine '{self.name}' at max trees ({self.max_trees})")
            if guarded:
                config = self._config.subprocess if self._config else None
                tree = GuardTree(
                    name,
                    config=config,
                    max_stems=max_stems,
                    pool_workers=pool_workers,
                    default_timeout=default_timeout,
                )
            else:
                tree = Tree(name, max_stems=max_stems, pool_workers=pool_workers)
            self._trees[name] = tree
            if self._default_tree is None:
                self._default_tree = name
        logger.debug("Engine[%s]: created tree '%s'", self.name, name)
        return tree

    def route(self, process_name: str, tree_name: str) -> None:
        if tree_name not in self._trees:
            raise ValueError(f"Tree '{tree_name}' not found")
        self._routing[process_name] = tree_name
        logger.debug("Engine[%s]: route '%s' -> tree '%s'", self.name, process_name, tree_name)

    def on_complete(self, callback: Callable[[Process], None]) -> None:
        self._on_complete.append(callback)

    def branch(self, tree_name: str, processes: list[Process]) -> Stem:
        tree = self._trees.get(tree_name)
        if tree is None:
            raise ValueError(f"Tree '{tree_name}' not found")
        stem = tree.branch(processes)
        for proc in processes:
            proc._tree_name = tree_name
        return stem

    def dispatch(self) -> int:
        if not self._pending:
            return 0

        # Failure cascade: a pending proc whose dependency failed or was
        # cancelled can never run — fail it now with the dependency named,
        # instead of holding it in _pending forever (_deps_met only ever
        # releases on COMPLETED).
        doomed: list[Process] = []
        for proc in list(self._pending):
            for dep_id in proc.depends_on:
                dep = self._processes.get(dep_id)
                if dep is not None and dep.status in (
                    ProcessStatus.FAILED,
                    ProcessStatus.CANCELLED,
                ):
                    proc.fail(f"dependency {dep_id} {dep.status.value}: {dep.error or ''}".strip())
                    doomed.append(proc)
                    break
        if doomed:
            with self._lock:
                doomed_ids = {id(p) for p in doomed}
                self._pending = [p for p in self._pending if id(p) not in doomed_ids]

        dispatchable: list[Process] = []
        for proc in self._pending:
            # Unmet deps simply stay out of `dispatchable`, so the commit
            # below leaves them pending exactly as before.
            if proc.depends_on and not self._deps_met(proc):
                continue
            dispatchable.append(proc)

        if not dispatchable:
            return 0

        dispatchable.sort(key=lambda p: p._priority)

        groups: dict[str, list[Process]] = {}
        ungrouped: list[Process] = []

        for proc in dispatchable:
            tree_name = proc._tree_name or self._routing.get(proc.name)
            if tree_name:
                proc._tree_name = tree_name
                groups.setdefault(tree_name, []).append(proc)
            else:
                ungrouped.append(proc)

        if ungrouped:
            tree_names = list(self._trees.keys())
            if tree_names:
                for proc in ungrouped:
                    tree_name = tree_names[self._round_robin_idx % len(tree_names)]
                    proc._tree_name = tree_name
                    groups.setdefault(tree_name, []).append(proc)
                    self._round_robin_idx += 1

        dispatched = 0
        for tree_name, procs in groups.items():
            tree = self._trees.get(tree_name)
            if tree is None:
                logger.warning(
                    "Engine[%s]: tree '%s' not found, skipping %d processes",
                    self.name,
                    tree_name,
                    len(procs),
                )
                for p in procs:
                    p.fail(f"tree '{tree_name}' not found")
                continue

            for i in range(0, len(procs), self._dispatch_batch_size):
                batch = procs[i : i + self._dispatch_batch_size]
                try:
                    tree.branch(batch)
                    dispatched += len(batch)
                except RuntimeError as e:
                    logger.error(
                        "Engine[%s]: failed to dispatch to '%s': %s", self.name, tree_name, e
                    )
                    for p in batch:
                        p.fail(str(e))

        # Drop exactly the procs we consumed — by identity, from the list as
        # it stands *now*, under the lock spawn() appends with. Rebinding to
        # `held` here was the bug: a spawn() landing after our snapshot but
        # before this line was discarded outright, leaving the proc registered
        # in _processes yet never branched (CREATED forever), which
        # ThreadHandle.is_alive() (= not is_done) then reported as alive.
        with self._lock:
            consumed = {id(p) for p in dispatchable}
            self._pending = [p for p in self._pending if id(p) not in consumed]

        self._metrics.record_dispatch(dispatched)
        return dispatched

    def run(
        self, poll_interval: float = 0.1, on_progress: Callable[[dict], None] | None = None
    ) -> None:
        self.validate_graph()
        self._running = True
        logger.info("Engine[%s]: starting main loop", self.name)

        while self._running:
            if self._pending and self._spawn_queue is None:
                dispatched = self.dispatch()
                if dispatched > 0:
                    logger.info("Engine[%s]: dispatched %d processes", self.name, dispatched)

            with self._lock:
                active = sum(t.active_stems for t in self._trees.values())

            for proc in list(self._processes.values()):
                if isinstance(proc, CommandProcess):
                    proc._reap()
                if proc.is_done and not proc._reported:
                    proc._reported = True
                    self._completed.append(proc)
                    if proc.status == ProcessStatus.COMPLETED:
                        self._metrics.record_complete(proc)
                    elif proc.status == ProcessStatus.FAILED:
                        self._metrics.record_fail(proc)
                    for cb in self._on_complete:
                        try:
                            cb(proc)
                        except Exception as e:
                            logger.error("Engine[%s]: on_complete callback error: %s", self.name, e)

            self._evict_completed()

            if on_progress is not None:
                try:
                    on_progress(
                        {
                            "pending": len(self._pending),
                            "active_stems": active,
                            "completed": len(self._completed),
                            "running": sum(
                                1
                                for p in list(self._processes.values())
                                if p.status == ProcessStatus.RUNNING
                            ),
                            "failed": sum(
                                1
                                for p in list(self._processes.values())
                                if p.status == ProcessStatus.FAILED
                            ),
                        }
                    )
                except Exception as e:
                    logger.error("Engine[%s]: on_progress callback error: %s", self.name, e)

            if not self._pending and all(p.is_done for p in list(self._processes.values())):
                self._all_done_event.set()

            time.sleep(poll_interval)

        logger.info("Engine[%s]: main loop stopped", self.name)

    def run_background(
        self, poll_interval: float = 0.1, as_future: bool = False
    ) -> threading.Thread | Future:
        if as_future:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"engine-{self.name}")
            future = executor.submit(self.run, poll_interval)
            future.add_done_callback(lambda _: executor.shutdown(wait=False))
            return future

        thread = threading.Thread(
            target=self.run,
            args=(poll_interval,),
            name=f"engine-{self.name}",
            daemon=True,
        )
        thread.start()
        return thread

    def wait(self, timeout: float | None = None) -> None:
        if not self._pending and all(p.is_done for p in list(self._processes.values())):
            return
        self._all_done_event.wait(timeout=timeout)

    def wait_all(self, timeout: float | None = None) -> list[Process]:
        self.wait(timeout=timeout)
        return [p for p in list(self._processes.values()) if p.is_done]

    def get_completed(self) -> list[Process]:
        done = list(self._completed)
        self._completed.clear()
        return done

    def stop(self) -> None:
        self._running = False
        self.stop_workers()
        for proc in list(self._processes.values()):
            if not proc.is_done:
                proc.cancel()
                self._metrics.record_cancel()
        if self._monitor:
            self._monitor.stop()
        for tree in self._trees.values():
            tree.shutdown()

    def get_process(self, proc_id: str) -> Process | None:
        return self._processes.get(proc_id)

    def get_tree(self, name: str) -> Tree | None:
        return self._trees.get(name)

    def list_trees(self) -> list[str]:
        return list(self._trees.keys())

    def list_processes(self, status: ProcessStatus | None = None) -> list[Process]:
        procs = list(self._processes.values())
        if status:
            procs = [p for p in procs if p.status == status]
        return procs

    def wait_for(self, proc_id: str, timeout: float = None) -> Process | None:
        proc = self._processes.get(proc_id)
        if proc is None:
            raise KeyError(f"Process '{proc_id}' not found")
        if proc.is_done:
            return proc
        proc._done_event.wait(timeout=timeout)
        # Timeout returns the live process too — caller inspects status.
        return proc

    def wait_for_any(self, proc_ids: list[str], timeout: float = None) -> Process | None:
        # Check if any already done
        for pid in proc_ids:
            proc = self._processes.get(pid)
            if proc and proc.is_done:
                return proc
        # Wait on all events with timeout
        events = []
        for pid in proc_ids:
            proc = self._processes.get(pid)
            if proc and not proc.is_done:
                events.append(proc._done_event)
        if not events:
            return None
        # Poll with event waits for the first one to complete
        deadline = time.time() + timeout if timeout else None
        while True:
            for pid in proc_ids:
                proc = self._processes.get(pid)
                if proc and proc.is_done:
                    return proc
            if deadline and time.time() > deadline:
                return None
            # Wait on any event with a short timeout, then re-check
            remaining = (deadline - time.time()) if deadline else 1.0
            wait_time = min(0.05, remaining) if remaining > 0 else 0.01
            events[0].wait(timeout=wait_time)

    def cancel_process(self, proc_id: str, propagate: bool = True) -> int:
        proc = self._processes.get(proc_id)
        if proc is None:
            return 0
        count = 0
        if not proc.is_done:
            proc.cancel()
            self._metrics.record_cancel()
            count += 1
        if propagate:
            for child_id in proc.children_ids:
                child = self._processes.get(child_id)
                if child and not child.is_done:
                    child.cancel()
                    self._metrics.record_cancel()
                    count += 1
            for dep_id in self._dependents.get(proc_id, []):
                dep = self._processes.get(dep_id)
                if dep and not dep.is_done:
                    dep.cancel()
                    self._metrics.record_cancel()
                    count += 1
        return count

    def cancel_tree(self, tree_name: str) -> int:
        count = 0
        for proc in list(self._processes.values()):
            if proc._tree_name == tree_name and not proc.is_done:
                proc.cancel()
                self._metrics.record_cancel()
                count += 1
        return count

    def spawn_chain(self, *steps: tuple, name: str = "", tree: str = None) -> list[Process]:
        procs = []
        prev_id = None
        for i, step in enumerate(steps):
            if not step:
                continue
            fn = step[0]
            args = ()
            kwargs = {}
            if len(step) > 1:
                if isinstance(step[-1], dict):
                    args = tuple(step[1:-1])
                    kwargs = step[-1]
                else:
                    args = tuple(step[1:])
            step_name = f"{name or 'chain'}-{i}"
            if i == 0:
                p = self.spawn(fn, *args, name=step_name, tree=tree, **kwargs)
            else:

                def _make_wrapped(base_fn, base_args, base_kwargs, _prev_id=prev_id):
                    def _wrapped():
                        prev_proc = self._processes.get(_prev_id)
                        prev_result = prev_proc.result if prev_proc else None
                        return base_fn(prev_result, *base_args, **base_kwargs)

                    _wrapped.__name__ = f"chain_{base_fn.__name__}"
                    return _wrapped

                p = self.spawn(_make_wrapped(fn, args, kwargs), name=step_name, tree=tree)
                p.depends_on = [prev_id]
                self._dependents.setdefault(prev_id, []).append(p.id)
            procs.append(p)
            prev_id = p.id
        return procs

    def run_subprocess(
        self,
        fn: Callable,
        *args,
        name: str = "",
        cwd: str = None,
        env: dict = None,
        memory_limit_mb: int = None,
        timeout: float = None,
        capture_output: bool = False,
        **kwargs,
    ) -> Process:
        from .config import SubprocessConfig

        sub_config = SubprocessConfig(
            enabled=True,
            cwd=cwd,
            env=env,
            memory_limit_mb=memory_limit_mb,
            capture_output=capture_output,
        )
        old_config = None
        if hasattr(self, "_subprocess_config"):
            old_config = self._subprocess_config
        self._subprocess_config = sub_config

        proc = self.spawn(fn, *args, name=name, subprocess=True, timeout=timeout, **kwargs)

        if old_config is not None:
            self._subprocess_config = old_config
        elif hasattr(self, "_subprocess_config"):
            del self._subprocess_config

        return proc

    def spawn_command(
        self,
        argv: list[str],
        *,
        name: str = "",
        cwd: str | None = None,
        env: dict | None = None,
        stdout: Any = subprocess.PIPE,
        stderr: Any = subprocess.STDOUT,
        text: bool = True,
        start_new_session: bool = False,
        timeout: float | None = None,
    ) -> CommandProcess:
        """Start an external command under engine supervision (eager).

        The external-command flavor of the ``process`` routing kind
        (routing table: ``docs/plans/2026-09-20-execution-consolidation.md``).
        Unlike ``spawn(subprocess=True)`` — a Python fn whose output
        arrives post-hoc — the child starts *here* (no dispatch latency,
        no pool worker held), streams live through ``proc.stdout`` /
        ``proc.stderr``, and is driven with raw-Popen semantics
        (``poll`` / ``returncode`` / ``terminate``) while the run loop
        reaps it into the process registry (status, metrics,
        ``list_processes``, ``timeout``).

        ``stdout``/``stderr`` are passed straight to ``subprocess.Popen``
        (defaults: merged stdout→PIPE, the supervised-server shape).
        ``start_new_session`` gives the child its own session/group
        (POSIX ``setsid``) — the killpg-safe shape for services whose
        ``stop()`` signals the whole process group.
        """
        if isinstance(argv, (str, bytes)):
            raise TypeError("spawn_command takes an argv list, not a string")
        if not argv:
            raise ValueError("spawn_command requires a non-empty argv")

        proc = CommandProcess(
            fn=_command_target,
            argv=[str(a) for a in argv],
            name=name or str(argv[0]),
            timeout=timeout,
        )
        # Popen first: a missing executable must raise to the caller
        # (raw-Popen behaviour) without leaving a registered dead entry.
        proc._popen = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdout=stdout,
            stderr=stderr,
            text=text,
            start_new_session=start_new_session,
        )
        proc._pid = proc._popen.pid
        if timeout is not None:
            proc._deadline = time.monotonic() + timeout
        proc.running()

        self._processes[proc.id] = proc
        self._metrics.record_spawn()
        logger.debug(
            "Engine[%s]: spawned command %s (%s) -> pid %s",
            self.name,
            proc.id,
            proc.name,
            proc._pid,
        )
        return proc

    def group(self, name: str) -> ProcessGroup:
        return ProcessGroup(name, engine=self)

    def enable_cache(self, maxsize: int = 128, ttl: float = None) -> None:
        self._cache = ResultCache(maxsize=maxsize, ttl=ttl)

    def disable_cache(self) -> None:
        self._cache = None

    def health(self) -> dict:
        return {
            "name": self.name,
            "running": self._running,
            "trees": {n: t.to_dict() for n, t in self._trees.items()},
            "tree_count": len(self._trees),
            "process_count": len(self._processes),
            "pending": len(self._pending),
            "completed": len(self._completed),
            "status_counts": {
                s.value: sum(1 for p in list(self._processes.values()) if p.status == s)
                for s in ProcessStatus
            },
            "monitor": self._monitor.stats() if self._monitor else None,
            "metrics": self._metrics.snapshot(),
            "cache": self._cache.stats() if self._cache else None,
        }

    def to_dict(self) -> dict:
        subprocess_config = None
        if self._config and hasattr(self._config, "subprocess"):
            sc = self._config.subprocess
            subprocess_config = {
                "enabled": sc.enabled,
                "max_workers": sc.max_workers,
                "memory_limit_mb": sc.memory_limit_mb,
                "cpu_affinity": sc.cpu_affinity,
                "start_method": sc.start_method,
                "cwd": sc.cwd,
                "capture_output": sc.capture_output,
                "terminate_grace": sc.terminate_grace,
            }
        return {
            "name": self.name,
            "running": self._running,
            "trees": {n: t.to_dict() for n, t in self._trees.items()},
            "processes": len(self._processes),
            "pending": len(self._pending),
            "active_stems": sum(t.active_stems for t in self._trees.values()),
            "routing": dict(self._routing),
            "monitor": self._monitor.stats() if self._monitor else None,
            "metrics": self._metrics.snapshot(),
            "cache": self._cache.stats() if self._cache else None,
            "subprocess_config": subprocess_config,
        }

    def reset(self) -> None:
        with self._lock:
            self._processes.clear()
            self._pending.clear()
            self._completed.clear()
            self._dependents.clear()
            self._all_done_event.set()

    def summary(self) -> str:
        counts = {}
        for p in list(self._processes.values()):
            counts[p.status.value] = counts.get(p.status.value, 0) + 1
        parts = [f"{k}={v}" for k, v in sorted(counts.items())]
        return f"Engine '{self.name}': processes={len(self._processes)} ({', '.join(parts) if parts else 'none'})"

    def dispatch_batch(self, max_count: int = None) -> int:
        if max_count is None:
            max_count = self._dispatch_batch_size
        if not self._pending:
            return 0
        batch = self._pending[:max_count]
        self._pending = self._pending[max_count:]
        dispatched = 0
        for proc in batch:
            self._dispatch_process(proc)
            dispatched += 1
        self._metrics.record_dispatch(dispatched)
        return dispatched

    def cancel_all(self, status: ProcessStatus = None) -> int:
        count = 0
        for proc in list(self._processes.values()):
            if proc.is_done:
                continue
            if status is not None and proc.status != status:
                continue
            proc.cancel()
            count += 1
        return count

    def dependency_graph(self) -> dict:
        nodes = []
        edges = []
        for proc in list(self._processes.values()):
            nodes.append(proc.id)
            for dep_id in proc.depends_on:
                edges.append({"from": dep_id, "to": proc.id})
        return {"nodes": nodes, "edges": edges}

    def validate_graph(self) -> None:
        """Raise ValueError if the depends_on graph contains a cycle.

        Kahn topological check over registered processes. A cycle would
        otherwise sit in _pending forever: _deps_met can never become
        true for its members, and failure cascade never fires because
        nothing fails. Enforced at run() start; callable directly to
        fail fast at graph-build time.
        """
        procs = list(self._processes.values())
        ids = {p.id for p in procs}
        indegree: dict[str, int] = {p.id: 0 for p in procs}
        dependents: dict[str, list[str]] = {}
        for proc in procs:
            for dep_id in proc.depends_on:
                if dep_id in ids:
                    dependents.setdefault(dep_id, []).append(proc.id)
                    indegree[proc.id] += 1
        ready = [pid for pid, deg in indegree.items() if deg == 0]
        seen = 0
        while ready:
            pid = ready.pop()
            seen += 1
            for child_id in dependents.get(pid, []):
                indegree[child_id] -= 1
                if indegree[child_id] == 0:
                    ready.append(child_id)
        if seen < len(procs):
            cycle = sorted(pid for pid, deg in indegree.items() if deg > 0)
            raise ValueError(f"dependency cycle involving processes: {cycle}")

    def critical_path(self) -> list[str]:
        if not self._processes:
            return []
        # Build adjacency and find longest path via DFS
        dep_of: dict[str, list[str]] = {}
        for proc in list(self._processes.values()):
            for dep_id in proc.depends_on:
                dep_of.setdefault(dep_id, []).append(proc.id)

        memo: dict[str, list[str]] = {}

        def _longest_path(pid: str) -> list[str]:
            if pid in memo:
                return memo[pid]
            children = dep_of.get(pid, [])
            if not children:
                memo[pid] = [pid]
                return [pid]
            best = []
            for child in children:
                path = _longest_path(child)
                if len(path) > len(best):
                    best = path
            result = [pid] + best
            memo[pid] = result
            return result

        # Find roots (processes with no dependents)
        all_children = set()
        for children in dep_of.values():
            all_children.update(children)
        roots = [p.id for p in list(self._processes.values()) if p.id not in all_children]
        if not roots:
            roots = list(self._processes.keys())

        best_path = []
        for root in roots:
            path = _longest_path(root)
            if len(path) > len(best_path):
                best_path = path
        return best_path

    def orphan_processes(self) -> list[Process]:
        return [p for p in list(self._processes.values()) if p.depends_on and not self._deps_met(p)]

    def spawn_batch(self, items: list) -> list[Process]:
        procs = []
        for item in items:
            if not item:
                continue
            fn = item[0]
            args = tuple(item[1:]) if len(item) > 1 else ()
            procs.append(self.spawn(fn, *args))
        return procs

    def save_state(self, path: str) -> None:
        import json

        state = {
            "name": self.name,
            "processes": {pid: p.to_dict() for pid, p in list(self._processes.items())},
            "metrics": self._metrics.snapshot(),
        }
        with open(path, "w") as f:
            json.dump(state, f, indent=2, default=str)

    def install_signal_handlers(self) -> None:
        """Claim SIGTERM/SIGINT for this engine (explicit, owner-driven).

        Never called from the constructor: installing is the *host runner's*
        decision. Idempotent — re-installing would save our own handler as
        "previous" and make _handle_signal chain into itself.
        """
        import signal

        if self._signal_handlers_installed:
            return

        # signal.signal() only works on the main thread — engines created
        # lazily from worker threads (e.g. get_engine()) must not crash.
        if threading.current_thread() is not threading.main_thread():
            logger.debug("Engine[%s]: non-main thread; skipping signal handlers", self.name)
            return

        self._old_signal_handlers = {
            signal.SIGTERM: signal.getsignal(signal.SIGTERM),
            signal.SIGINT: signal.getsignal(signal.SIGINT),
        }
        signal.signal(signal.SIGTERM, self._handle_signal)
        signal.signal(signal.SIGINT, self._handle_signal)
        self._signal_handlers_installed = True

    def restore_signal_handlers(self) -> None:
        import signal

        for sig, handler in self._old_signal_handlers.items():
            signal.signal(sig, handler)
        self._old_signal_handlers.clear()
        self._signal_handlers_installed = False

    def _handle_signal(self, signum, frame) -> None:
        """Stop the engine, then hand the signal back to whoever owned it.

        The handler must not be a dead end: a host installed before us
        (uvicorn's capture_signals -> handle_exit, a runner's supervisor) is
        chained so its graceful shutdown still runs. With no host handler
        (SIG_DFL) the default disposition is restored and the signal re-raised,
        so a process running only this engine behaves as if we never
        installed. SIG_IGN stays ignored.
        """
        self._running = False
        try:
            self.stop()
        finally:
            import signal

            prev = self._old_signal_handlers.get(signum)
            if callable(prev):
                prev(signum, frame)
            elif prev is signal.SIG_IGN:
                pass  # the signal was ignored before us — keep ignoring it
            elif prev is signal.SIG_DFL:
                signal.signal(signum, signal.SIG_DFL)
                os.kill(os.getpid(), signum)
            # prev is None: handlers not installed or already restored — a
            # stale direct call; stopping the engine is all we can honestly do.

    def _evict_completed(self) -> None:
        """Bound the registry: evict the oldest done processes beyond ``retention_limit``.

        Live (pending/running) processes are never evicted, and a done process
        still referenced by a pending dependent's ``depends_on`` is an anchor —
        evicting it would strand the dependent forever (``_deps_met`` needs the
        dep present + COMPLETED). ``_completed`` is bounded by the same limit
        so an engine whose results are never drained cannot grow it either.

        A dependent spawned *after* its dep was evicted holds exactly like the
        pre-existing unknown-dep case (``_deps_met`` → False): the anchor covers
        dependents already pending, and production spawns no dependency chains
        today (``depends_on=[]`` everywhere).
        """
        cap = max(0, self._retention_limit)
        done_ids = [pid for pid, p in list(self._processes.items()) if p.is_done]
        excess = len(done_ids) - cap
        if excess > 0:
            anchored: set[str] = set()
            for p in self._pending:
                anchored.update(p.depends_on)
            evictable = [pid for pid in done_ids if pid not in anchored]
            for pid in evictable[:excess]:
                self._processes.pop(pid, None)
                self._dependents.pop(pid, None)
        if len(self._completed) > cap:
            del self._completed[: len(self._completed) - cap]

    def _deps_met(self, proc: Process) -> bool:
        if not proc.depends_on:
            return True
        for dep_id in proc.depends_on:
            dep = self._processes.get(dep_id)
            if dep is None or dep.status != ProcessStatus.COMPLETED:
                return False
        return True

    def start_workers(self, num_workers: int = 2, max_queue: int = 128) -> None:
        if self._spawn_queue is not None:
            return

        from domain.infrastructure._internal.producer_consumer import ProducerConsumerQueue

        self._spawn_queue = ProducerConsumerQueue[Process](
            maxsize=max_queue,
            num_consumers=num_workers,
            handler=self._dispatch_process,
            name=f"engine-{self.name}",
        )
        self._spawn_queue.start()
        logger.info(
            "Engine[%s]: started %d workers (max_queue=%d)",
            self.name,
            num_workers,
            max_queue,
            extra={"tag": "INFRA"},
        )

    def stop_workers(self, timeout: float = 5.0) -> None:
        if self._spawn_queue is not None:
            self._spawn_queue.stop(timeout=timeout)
            self._spawn_queue = None

    def _dispatch_process(self, proc: Process) -> None:
        tree_name = proc._tree_name or self._routing.get(proc.name) or self._default_tree
        if not tree_name:
            logger.warning("Engine[%s]: no tree for process '%s'", self.name, proc.name)
            return

        tree = self._trees.get(tree_name)
        if tree is None:
            logger.warning(
                "Engine[%s]: tree '%s' not found for process '%s'", self.name, tree_name, proc.name
            )
            proc.fail(f"tree '{tree_name}' not found")
            return

        try:
            tree.branch([proc])
        except RuntimeError as e:
            logger.error("Engine[%s]: branch failed for '%s': %s", self.name, tree_name, e)
            proc.fail(str(e))


def stop_all_pugqeep() -> int:
    """Stop every tracked engine and orphan monitor (test/session teardown).

    Engines' own monitors and fork children are cleaned by Engine.stop();
    directly-built ProcessMonitor instances are stopped separately.
    """
    stopped = 0
    for eng in list(_engines):
        try:
            eng.stop()
        except Exception:
            logger.debug("pugqeep engine stop failed during teardown", exc_info=True)
        stopped += 1
    for mon in list(_monitors):
        try:
            mon.stop()
        except Exception:
            logger.debug("pugqeep monitor stop failed during teardown", exc_info=True)
    return stopped
