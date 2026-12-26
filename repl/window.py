"""The render window as the REPL drives it (review 2026-10-14, msa#33/#39/#34: split out of
cli.py): launch, live reload, crash reports and frame failures. The adapter calls the turn's
outcome depends on -- launch, wait for an event, read the crash -- come in through
`WindowPorts`, which cli.py builds (its composition root), so they can be replaced."""

from __future__ import annotations

import subprocess
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional

from adapters.render_window import (
    LAUNCH_EVENTS,
    RELOAD_EVENTS,
    RenderWindowOutcome,
    RenderWindowResult,
    WindowEvent,
    frame_build_failures,
    log_size,
    render_window_scene_path,
    scene_sha256,
    slow_frames,
    sync_render_window_scene,
)
from adapters.scene_store import SceneStore
from repl.formatting import _format_render_outcome


class PendingReload:
    """The one reload the window has not yet answered but said it is busy with its first frame
    (msa#64): the version of the scene it was asked to show (its hash) and where in its events
    file to look. A later turn replaces it, so an answer about an older write is never taken for
    the latest's. Shared by the turn that syncs the scene and the idle watcher that reports the
    answer."""

    def __init__(self) -> None:
        self._awaited: Optional[tuple[int, str]] = None
        self._lock = threading.Lock()

    def expect(self, offset: int, scene_sha256: str) -> None:
        with self._lock:
            self._awaited = (offset, scene_sha256)

    def clear(self) -> None:
        with self._lock:
            self._awaited = None

    def clear_if(self, awaited: tuple[int, str]) -> bool:
        """Clears only if what is pending is still `awaited`, as the caller read it: a turn that
        expected a newer write meanwhile keeps its own. True when it was cleared."""
        with self._lock:
            if self._awaited != awaited:
                return False
            self._awaited = None
            return True

    @property
    def awaited(self) -> Optional[tuple[int, str]]:
        """`(offset, scene hash)`, or None when nothing is pending."""
        with self._lock:
            return self._awaited


@dataclass(frozen=True)
class WindowPorts:
    """`refresh` launches (or relaunches) a window, `wait_for_event` waits for what it says
    about a launch or reload, `crash_report` explains a window that ended, `pending_reload`
    carries a reload still being answered from a turn to the idle watcher."""

    refresh: Callable[..., RenderWindowOutcome]
    wait_for_event: Callable[..., Optional[WindowEvent]]
    crash_report: Callable[..., Optional[str]]
    pending_reload: PendingReload = field(default_factory=PendingReload)


# Seconds the REPL waits for the render window to say what became of a reload or a launch: a
# reload compiles the scene first (about 5 s), a launch also builds the first frame (usability
# review 2026-10, session 3, F57/F61). Past them the window is reported as unconfirmed.
_RELOAD_CONFIRM_SECONDS = 20.0
_LAUNCH_CONFIRM_SECONDS = 25.0


class WindowWatcher:
    """Reports a render window crash while the REPL waits for input (usability review 2026-10,
    session 4, F88: 3.6's out-of-memory crash came minutes after the turn and was never
    reported, because the check ran only between turns). A daemon thread polls the window the
    loop last handed it; each window (by object identity) is reported at most once, here or by
    `_report_render_crash`.

    It acts only while the REPL is idle at its prompt: the REPL holds `busy()` while it handles
    a line and releases it in `idle()` around `input()`. Session 5 (F113, menger#130): a
    relaunch terminates the old window while a turn runs, and the watcher reported that as
    "crashed - exit 143". The idle hook (`on_idle`) is how a hand edit reloads the window
    without a typed line (F108, msa#47); it returns True when it printed something."""

    POLL_SECONDS = 2.0

    def __init__(
        self, ports: WindowPorts, store: SceneStore, poll_seconds: float = POLL_SECONDS
    ) -> None:
        self._ports = ports
        self._store = store
        self._poll_seconds = poll_seconds
        self._process: Optional[subprocess.Popen[str]] = None
        self._reported: set[int] = set()
        self._lock = threading.Lock()
        self._busy = threading.Lock()
        self._prompt = ""
        self._on_idle: Optional[Callable[[], bool]] = None
        self._slow_reported = 0
        self._frame_failures_reported = 0
        self._stop = threading.Event()
        threading.Thread(target=self._run, name="render-window-watcher", daemon=True).start()

    def watch(self, process: Optional[subprocess.Popen[str]]) -> None:
        with self._lock:
            if process is not self._process:
                self._frame_failures_reported = 0  # a new window starts a new events file
            self._process = process

    @property
    def frame_failures_reported(self) -> int:
        """How many of the window's frame failures were printed here, so the REPL loop's own
        check does not print them again."""
        with self._lock:
            return self._frame_failures_reported

    def already_reported(self, process: Optional[subprocess.Popen[str]]) -> bool:
        with self._lock:
            return process is not None and id(process) in self._reported

    def on_idle(self, callback: Callable[[], bool]) -> None:
        self._on_idle = callback

    @contextmanager
    def busy(self) -> Iterator[None]:
        with self._busy:
            yield

    @contextmanager
    def idle(self, prompt: str) -> Iterator[None]:
        """Inside `busy()`: lets the watcher act while the REPL waits at `prompt`."""
        self._prompt = prompt
        self._busy.release()
        try:
            yield
        finally:
            self._busy.acquire()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(self._poll_seconds):
            if not self._busy.acquire(blocking=False):
                continue
            try:
                printed = self._check_crash()
                printed = self._report_slow_frames() or printed
                printed = self._report_pending_reload() or printed
                if self._on_idle is not None:
                    printed = self._on_idle() or printed
                if printed:
                    _redraw_prompt(self._prompt)
            except Exception:  # noqa: BLE001 -- the watcher must never kill the REPL
                pass
            finally:
                self._busy.release()

    def _report_slow_frames(self) -> bool:
        """Session 5 (F125, menger#133): a 3.4 s-per-frame scene opened blank and stayed slow
        with nothing said. A relaunch starts a new event file, so a shorter list restarts the
        count."""
        reports = slow_frames(render_window_scene_path(self._store.session_dir))
        if len(reports) < self._slow_reported:
            self._slow_reported = 0
        new = reports[self._slow_reported:]
        self._slow_reported = len(reports)
        if not new:
            return False
        earlier = f" ({len(new) - 1} earlier report(s) like it)" if len(new) > 1 else ""
        print(f"\nRender window: slow - {new[-1]}{earlier}", flush=True)
        return True

    def _report_pending_reload(self) -> bool:
        """msa#64: a cold first frame outlasts the REPL's wait ("still rendering"); the window's
        answer comes minutes later, between turns. Looks once per poll, without waiting.

        An answer is reported only if the reload it answers is still the pending one: a turn that
        synced a newer write while this looked has replaced it, and the answer is about a version
        no longer shown. A `frame_failed` carries no scene hash (menger's contract gives one to
        reload events only), so it cannot be tied to the pending reload: it is any frame the window
        failed to build after the reload was synced."""
        awaited = self._ports.pending_reload.awaited
        with self._lock:
            process = self._process
        if awaited is None or process is None:
            return False
        offset, scene_sha256 = awaited
        scene_path = render_window_scene_path(self._store.session_dir)
        event = self._ports.wait_for_event(
            scene_path, process, offset, RELOAD_EVENTS + ("frame_failed",), 0.0,
            scene_sha256=scene_sha256,
        )
        if event is None or event.kind == "rendering":
            return False
        if not self._ports.pending_reload.clear_if(awaited):
            return False
        message = _answer_message(event)
        if message is None:  # a crash: the crash check reports it
            return False
        if event.kind == "frame_failed":
            with self._lock:
                self._frame_failures_reported = len(frame_build_failures(scene_path))
        print(f"\n{message}", flush=True)
        return True

    def _check_crash(self) -> bool:
        with self._lock:
            process = self._process
        if process is None or id(process) in self._reported or process.poll() is None:
            return False
        scene_path = self._store.current_scene_path()
        report = self._ports.crash_report(process, scene_path) if scene_path is not None else None
        with self._lock:
            self._reported.add(id(process))
        if report is None:
            return False
        print(f"\nRender window: crashed - {report}", flush=True)
        return True


def _redraw_prompt(prompt: str) -> None:
    """After output printed over a waiting prompt: the prompt and what the user had typed."""
    try:
        import readline

        typed = readline.get_line_buffer()
    except (ImportError, AttributeError):
        typed = ""
    print(prompt + typed, end="", flush=True)


def _report_render_crash(
    ports: WindowPorts,
    store: SceneStore,
    render_process: Optional[subprocess.Popen[str]],
    watcher: Optional[WindowWatcher] = None,
) -> Optional[subprocess.Popen[str]]:
    """Prints a crashed render window's cause once and stops tracking it (usability review
    2026-09, F12: a crash used to be visible only in render.stderr.log). A window the user
    closed cleanly just stops being tracked. Must not kill the REPL."""
    if render_process is None:
        return None
    if watcher is not None and watcher.already_reported(render_process):
        return None
    try:
        scene_path = store.current_scene_path()
        report = ports.crash_report(render_process, scene_path) if scene_path is not None else None
        if report is not None:
            print(f"Render window: crashed - {report}")
            return None
        return None if render_process.poll() is not None else render_process
    except Exception:  # noqa: BLE001 -- a crash check must not kill the REPL
        return render_process


def _report_frame_build_failures(store: SceneStore, reported: int) -> int:
    """Prints each frame the render window failed to build since the last check (usability
    review 2026-09, F44: menger keeps the last good frame on screen, which looked frozen) and
    returns how many are reported now. A relaunch overwrites render.stderr.log, so a shorter
    list than `reported` starts the count over. Must not kill the REPL."""
    try:
        # The window's logs sit next to the file it was launched against, not the ordinal.
        failures = frame_build_failures(render_window_scene_path(store.session_dir))
    except Exception:  # noqa: BLE001 -- a failure check must not kill the REPL
        return reported
    if len(failures) < reported:
        reported = 0
    for failure in failures[reported:]:
        print(f"Render window: frame failed to build - {failure}")
    return len(failures)


def _launch_window(
    ports: WindowPorts,
    window_path: Path,
    render_launcher_path: str,
    previous_process: Optional[subprocess.Popen[str]],
    note: str = "",
) -> Optional[subprocess.Popen[str]]:
    """Launches (or relaunches) the window and waits until it reports that it is up -- or that
    it could not build its first scene (menger then exits with status 0, which used to look
    like a window the user had closed: F61). Returns the process to track, or None."""
    ports.pending_reload.clear()
    outcome = ports.refresh(window_path, render_launcher_path, previous_process=previous_process)
    if not isinstance(outcome, RenderWindowResult):
        print(_format_render_outcome(outcome))
        return None
    event = ports.wait_for_event(window_path, outcome.process, 0, LAUNCH_EVENTS, _LAUNCH_CONFIRM_SECONDS)
    if event is not None and event.kind in ("startup_failed", "exited"):
        report = ports.crash_report(outcome.process, window_path) or event.detail or "the window ended"
        print(f"Render window: crashed - {report}")
        return None
    print(f"Render window: refreshed{note}")
    return outcome.process


_KIND_CHANGED_NOTE = " (the scene changed between static and animated)"


def _reload_message(event: WindowEvent) -> Optional[str]:
    """What a window's answer to a reload means to the user; None for a kind that is not an
    answer to report here."""
    if event.kind in ("reloaded", "unavailable"):
        # "unavailable": no log to read (a window not started by this adapter) -- as before.
        return "Render window: reloaded"  # the file is already on the "Turn N" line
    if event.kind == "reload_failed":
        return f"Render window: reload failed - {event.detail}; the window keeps the previous scene"
    return None


def _answer_message(event: WindowEvent) -> Optional[str]:
    """What a window's late answer, after the REPL stopped waiting, means to the user: the
    reload wording and the frame failure wording. A scene kind
    change needs a relaunch the idle watcher cannot do: it says so. None for a window that
    ended (the crash check reports it)."""
    if event.kind == "frame_failed":
        return f"Render window: frame failed to build - {event.detail}"
    if event.kind == "kind_changed":
        return (
            f"Render window: not refreshed{_KIND_CHANGED_NOTE} - close the window; "
            "the next turn starts a new one"
        )
    return _reload_message(event)


def _after_reload(
    ports: WindowPorts,
    event: Optional[WindowEvent],
    window_path: Path,
    render_launcher_path: str,
    render_process: Optional[subprocess.Popen[str]],
    offset: int = 0,
    scene_sha256: str = "",
) -> Optional[subprocess.Popen[str]]:
    """Reports what became of a live reload from what the window said about it (F57): the old
    "Render window: reloaded" was printed for any running process, including an animated window
    that never reloaded. `offset` is where the window's events from this reload begin and
    `scene_sha256` the version of the scene it was asked to show."""
    ports.pending_reload.clear()
    kind = event.kind if event is not None else "timeout"
    message = _reload_message(event) if event is not None else None
    if message is not None:
        print(message)
        return render_process
    if kind == "rendering":
        # msa#64: it is up and has not drawn its first frame, so it is neither old nor hung; the
        # idle watcher reports the answer when it comes.
        ports.pending_reload.expect(offset, scene_sha256)
        print(
            "Render window: still rendering its first frame (a cold start can take a minute); "
            "it will say when the reload is shown"
        )
        return render_process
    if kind == "kind_changed":
        return _launch_window(
            ports,
            window_path,
            render_launcher_path,
            render_process,
            note=_KIND_CHANGED_NOTE,
        )
    if kind in ("startup_failed", "exited"):
        report = ports.crash_report(render_process, window_path) or "the window ended"
        print(f"Render window: crashed - {report}")
        return None
    print(
        "Render window: file synced, but the window has not confirmed the reload "
        "(an older menger build, or still compiling)"
    )
    return render_process


def _accept_and_refresh_render(
    ports: WindowPorts,
    store: SceneStore,
    render_launcher_path: str,
    render_process: Optional[subprocess.Popen[str]],
) -> Optional[subprocess.Popen[str]]:
    """Shared post-acceptance helper (story 17 -- factored out of the inline block story 21
    introduced, so the hand-edit-accepted path and the normal run_turn()-accepted path both
    call it instead of duplicating the refresh_render_window()/render_process-update dance).
    Called after ANY accepted TurnResult (from run_turn() or from check_hand_edit()); prints
    the one-line render status and returns the render_process value the caller should track
    from here on.

    F5 (usability review 2026-09): a render window launched against
    `render_window_scene_path()` (a stable path, `sync_render_window_scene()`'d from the
    just-accepted ordinal every turn) is watched and live-reloaded in place by menger itself
    -- so once a window is confirmed running, subsequent turns only need the sync, never a
    terminate-and-relaunch. `refresh_render_window()` (terminate the old process, launch a
    new one) is still used for the session's first turn and to recover from a crashed/closed
    window (`render_process` is `None` or has already exited) -- this coupling requires a
    menger build with F5 support (this sprint's or later); there is no runtime capability
    probe, so an older `menger-app` binary would simply never see its window update in
    place (it would keep working, just showing the first turn's scene until the process is
    replaced by some other path, e.g. a crash).

    Guarded exactly like the call site it replaces: current_scene_path() does a fresh
    filesystem scan (AD-13) and can theoretically raise SceneStoreError, and
    refresh_render_window's own contract doesn't cover exceptions raised before it's even
    called -- a single turn's post-processing must not be able to kill the whole REPL any
    more than run_turn() itself can."""
    try:
        scene_path = store.current_scene_path()
        if scene_path is None:
            # Should never happen: an "accepted" tag is only ever returned after
            # store.accept() has already written the ordinal this reads back -- but
            # current_scene_path()'s own return type is Optional, so this is handled rather
            # than silently trusted.
            raise RuntimeError(
                "accepted turn but current_scene_path() returned None -- this should be "
                "impossible; SceneStore/run_turn's accept-then-report invariant may be "
                "broken"
            )
        # Where the window's log ends now: only what it writes after the sync tells whether
        # this reload worked (F57).
        offset = log_size(render_window_scene_path(store.session_dir))
        window_path = sync_render_window_scene(scene_path, store.session_dir)
        sha = scene_sha256(window_path)  # the window's reload answers name it

        try:
            still_running = render_process is not None and render_process.poll() is None
        except Exception:
            # Best-effort, same convention as refresh_render_window()'s own previous_process
            # check: a racy/unexpected poll() failure falls through to a fresh launch rather
            # than risking a sync with no window to show it.
            still_running = False
        if still_running:
            event = ports.wait_for_event(
                window_path, render_process, offset, RELOAD_EVENTS, _RELOAD_CONFIRM_SECONDS,
                scene_sha256=sha,
            )
            return _after_reload(
                ports, event, window_path, render_launcher_path, render_process, offset, sha
            )
        return _launch_window(ports, window_path, render_launcher_path, render_process)
    except Exception as e:  # noqa: BLE001 -- a render-refresh failure must not kill the REPL
        print(f"Render window: error - {e}")
        return None
