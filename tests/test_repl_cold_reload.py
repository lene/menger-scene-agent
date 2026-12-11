"""msa#64: what the REPL says about a reload while the window is on its cold first frame, and what
the idle watcher says when the window answers later. The window's events are written in the order
menger writes them: `up` when its file watcher starts, `first_frame` when the first frame is drawn
(35 s or more after a cold start), `reloaded` / `reload_failed` for a reload after that, each with
the hash of the scene source it is about (menger commit 8f27e251). The watcher is driven by calling
its poll, so nothing here sleeps."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import repl.window as window_module
from adapters.render_window import (
    RenderWindowResult,
    render_window_scene_path,
    scene_sha256,
    wait_for_window_event,
)
from adapters.scene_store import SceneStore
from repl.window import PendingReload, WindowPorts, WindowWatcher


class _Live:
    pid = 4243

    def poll(self):
        return None


def _emit(store, kind, detail="", **fields):
    """Appends one event as menger's WindowEvents writes it; a launched window's logs exist."""
    scene = render_window_scene_path(store.session_dir)
    scene.parent.mkdir(exist_ok=True)
    line = {"v": 1, "kind": kind, "detail": detail, "time": "t", **fields}
    with open(Path(str(scene) + ".events.jsonl"), "a") as f:
        f.write(json.dumps(line) + "\n")
    (scene.parent / "render.stdout.log").touch()
    (scene.parent / "render.stderr.log").touch()


def _up(store, first_frame_follows=True):
    _emit(store, "up", **({"firstFrameFollows": True} if first_frame_follows else {}))


class _Repl:
    """A session with a live window; `turn` is what the REPL does when a scene is accepted."""

    def __init__(self, tmp_path, monkeypatch):
        monkeypatch.setattr(window_module, "_RELOAD_CONFIRM_SECONDS", 0.02)
        self.store = SceneStore.create_session(tmp_path)
        self.process = _Live()
        self.ports = WindowPorts(
            refresh=lambda *a, **kw: RenderWindowResult(process=self.process),
            wait_for_event=wait_for_window_event,
            crash_report=lambda p, s: None,
            pending_reload=PendingReload(),
        )
        self.watcher = WindowWatcher(self.ports, self.store, poll_seconds=3600.0)
        self.watcher.watch(self.process)
        self.sha = ""

    def turn(self, source):
        """Accepts `source` as the next scene and syncs it to the window, as a turn does; returns
        what the REPL printed. `self.sha` is the hash the window's answer must carry."""
        self.store.accept(source, "a turn")
        window_module._accept_and_refresh_render(self.ports, self.store, "launcher", self.process)
        self.sha = scene_sha256(render_window_scene_path(self.store.session_dir))
        return self.sha

    def idle(self):
        """One poll of the idle watcher; what it returned."""
        return self.watcher._report_pending_reload()

    def stop(self):
        self.watcher.stop()


@pytest.fixture
def repl(tmp_path, monkeypatch):
    session = _Repl(tmp_path, monkeypatch)
    yield session
    session.stop()


SCENE_1 = "object A:\n  val x = 1\n"
SCENE_2 = "object A:\n  val x = 2\n"


def test_a_cold_first_frame_is_still_rendering_not_unconfirmed(repl, capsys):
    _up(repl.store)  # the window is up; its first frame takes 35 s

    repl.turn(SCENE_1)

    out = capsys.readouterr().out
    assert "Render window: still rendering its first frame" in out
    assert "has not confirmed" not in out


def test_the_reload_is_reported_when_it_is_shown_after_the_first_frame(repl, capsys):
    _up(repl.store)
    repl.turn(SCENE_1)
    capsys.readouterr()
    assert repl.idle() is False  # the first frame is still being drawn: nothing to say
    assert capsys.readouterr().out == ""

    _emit(repl.store, "first_frame")
    assert repl.idle() is False  # drawn, but the reload is not shown yet
    _emit(repl.store, "reloaded", "1 object(s)", sceneSha256=repl.sha)

    assert repl.idle() is True
    assert capsys.readouterr().out.count("Render window: reloaded") == 1
    assert repl.idle() is False


def test_a_reload_that_fails_after_the_wait_is_still_a_failure(repl, capsys):
    _up(repl.store)
    repl.turn(SCENE_1)
    capsys.readouterr()
    _emit(repl.store, "first_frame")
    _emit(repl.store, "reload_failed", "compile error", sceneSha256=repl.sha)

    assert repl.idle() is True

    out = capsys.readouterr().out
    assert "Render window: reload failed - compile error" in out
    assert "the window keeps the previous scene" in out


def test_a_scene_kind_change_after_the_wait_is_reported_not_dropped(repl, capsys):
    _up(repl.store)
    repl.turn(SCENE_1)
    capsys.readouterr()
    _emit(repl.store, "kind_changed", "animated", sceneSha256=repl.sha)

    assert repl.idle() is True

    out = capsys.readouterr().out
    assert "the scene changed between static and animated" in out
    assert "close the window" in out


def test_an_answer_about_an_older_write_is_not_the_answer_to_the_latest(repl, capsys):
    _up(repl.store)
    first = repl.turn(SCENE_1)
    second = repl.turn(SCENE_2)
    capsys.readouterr()
    assert first != second
    _emit(repl.store, "first_frame")

    _emit(repl.store, "reloaded", "1 object(s)", sceneSha256=first)
    assert repl.idle() is False  # the first write was shown: that says nothing about the second
    assert capsys.readouterr().out == ""

    _emit(repl.store, "reloaded", "1 object(s)", sceneSha256=second)
    assert repl.idle() is True
    assert capsys.readouterr().out.count("Render window: reloaded") == 1


def test_a_reload_answered_within_the_wait_is_reported_by_the_turn(repl, capsys):
    _up(repl.store)
    _emit(repl.store, "first_frame")
    repl.store.accept(SCENE_1, "a turn")
    sha = scene_sha256(render_window_scene_path(repl.store.session_dir))
    # What the window says while the REPL waits: the scene it was just given, compiled.
    real_wait = repl.ports.wait_for_event

    def wait(*args, **kwargs):
        _emit(repl.store, "reloaded", "1 object(s)", sceneSha256=sha)
        return real_wait(*args, **kwargs)

    ports = WindowPorts(
        refresh=repl.ports.refresh, wait_for_event=wait, crash_report=repl.ports.crash_report,
        pending_reload=repl.ports.pending_reload,
    )

    window_module._accept_and_refresh_render(ports, repl.store, "launcher", repl.process)

    assert capsys.readouterr().out.strip() == "Render window: reloaded"
    assert repl.idle() is False


def test_no_event_at_all_is_still_unconfirmed(repl, capsys):
    _emit(repl.store, "frame_slow", "frame 1/1 took 3.0 s")  # the log exists, nothing else

    repl.turn(SCENE_1)

    out = capsys.readouterr().out
    assert "has not confirmed the reload" in out
    assert "still rendering" not in out
    assert repl.idle() is False


def test_a_slow_warm_frame_is_not_a_first_frame(repl, capsys):
    _up(repl.store)
    _emit(repl.store, "first_frame")
    _emit(repl.store, "frame_slow", "frame 5/60 took 3.4 s")  # the window is warm and slow

    repl.turn(SCENE_1)

    out = capsys.readouterr().out
    assert "still rendering its first frame" not in out
    assert "has not confirmed the reload" in out


def test_an_older_window_without_first_frame_keeps_the_unconfirmed_wording(repl, capsys):
    _up(repl.store, first_frame_follows=False)  # it will never send first_frame

    repl.turn(SCENE_1)

    out = capsys.readouterr().out
    assert "has not confirmed the reload" in out
    assert "still rendering" not in out


def test_an_older_window_answers_without_a_hash_and_is_believed(repl, capsys):
    _up(repl.store, first_frame_follows=False)
    repl.turn(SCENE_1)
    capsys.readouterr()
    assert repl.idle() is False
    _emit(repl.store, "reloaded", "1 object(s)")  # no sceneSha256: menger before msa#64

    # Nothing pends for it, as before: the REPL said "has not confirmed" and moved on.
    assert repl.idle() is False


def test_a_frame_failure_after_the_wait_is_reported_once_and_not_again_by_the_loop(repl, capsys):
    from repl.window import _report_frame_build_failures

    _up(repl.store)
    repl.turn(SCENE_1)
    capsys.readouterr()
    _emit(repl.store, "frame_failed", "no such object")

    assert repl.idle() is True

    out = capsys.readouterr().out
    assert out.count("Render window: frame failed to build - no such object") == 1
    # run_repl seeds the loop's check from the watcher's count, so it stays quiet.
    _report_frame_build_failures(repl.store, repl.watcher.frame_failures_reported)
    assert "frame failed" not in capsys.readouterr().out


def test_a_turn_that_lands_during_the_watchers_poll_keeps_its_pending_reload(repl, capsys):
    _up(repl.store)
    first = repl.turn(SCENE_1)
    capsys.readouterr()
    _emit(repl.store, "first_frame")
    _emit(repl.store, "reloaded", "1 object(s)", sceneSha256=first)
    real_wait = repl.ports.wait_for_event
    newer = ("offset-of-the-newer-write", "hash-of-the-newer-write")

    def wait_while_a_turn_syncs(*args, **kwargs):
        event = real_wait(*args, **kwargs)
        repl.ports.pending_reload.expect(7, newer[1])  # the turn's expect(), after the watcher read
        return event

    ports = WindowPorts(
        refresh=repl.ports.refresh, wait_for_event=wait_while_a_turn_syncs,
        crash_report=repl.ports.crash_report, pending_reload=repl.ports.pending_reload,
    )
    watcher = WindowWatcher(ports, repl.store, poll_seconds=3600.0)
    watcher.watch(repl.process)

    printed = watcher._report_pending_reload()
    watcher.stop()

    assert repl.ports.pending_reload.awaited == (7, newer[1])  # not cleared by the watcher
    assert printed is False  # the answer was about the write the newer turn replaced
    assert capsys.readouterr().out == ""
