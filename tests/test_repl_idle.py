"""What the render-window watcher does while the REPL waits at its prompt (session 5: F108,
msa#47 -- a hand edit reloads the window without a typed line; F113, menger#130 -- a relaunch
during a turn is not a crash)."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

from adapters.render_window import RenderWindowResult, render_window_scene_path
from adapters.scene_store import SceneStore
from core.types import TurnResult
from repl.session import TurnState, _hand_edit_while_idle
from repl.window import WindowPorts, WindowWatcher


class _Ended:
    pid = 4242

    def poll(self):
        return 143


def _watcher(store, report="exit 143: terminated"):
    ports = WindowPorts(refresh=None, wait_for_event=None, crash_report=lambda p, s: report)
    return WindowWatcher(ports, store, poll_seconds=0.01)


def test_the_watcher_stays_quiet_while_the_repl_is_busy(tmp_path, capsys):
    # The window a relaunch terminates mid-turn exits 143; the loop then hands over the new one.
    store = SceneStore.create_session(tmp_path)
    store.accept("object A:\n  val x = 1\n", "first")
    watcher = _watcher(store)
    old = _Ended()

    with watcher.busy():
        watcher.watch(old)
        time.sleep(0.1)
        watcher.watch(None)
        with watcher.idle("> "):
            time.sleep(0.1)
    watcher.stop()

    assert "crashed" not in capsys.readouterr().out
    assert not watcher.already_reported(old)


def test_the_watcher_reports_a_crash_while_idle_and_redraws_the_prompt(tmp_path, capsys):
    store = SceneStore.create_session(tmp_path)
    store.accept("object A:\n  val x = 1\n", "first")
    watcher = _watcher(store)

    with watcher.busy():
        watcher.watch(_Ended())
        with watcher.idle("> "):
            time.sleep(0.1)
    watcher.stop()

    out = capsys.readouterr().out
    assert out.count("Render window: crashed - exit 143: terminated") == 1
    assert out.endswith("> ")


def _ports(results, refreshed):
    def check_hand_edit(store, known, script):
        return results.pop(0) if results else None

    def accept_and_refresh_render(store, launcher, process):
        refreshed.append(store.current_scene())
        return "new window"

    return SimpleNamespace(
        check_hand_edit=check_hand_edit, accept_and_refresh_render=accept_and_refresh_render
    )


def _ctx(store):
    return SimpleNamespace(store=store, script_path=None, render_launcher_path="menger-app")


def test_an_idle_hand_edit_is_promoted_and_the_window_refreshed(tmp_path, capsys):
    store = SceneStore.create_session(tmp_path)
    store.accept("object A:\n  val x = 1\n", "first")
    state = TurnState(prior_scene=store.current_scene())
    refreshed: list = []
    watched: list = []
    watcher = SimpleNamespace(watch=watched.append)
    edited = "object A:\n  val x = 2\n"
    store.current_scene_path().write_text(edited)
    ports = _ports([TurnResult(tag="accepted", messages=[], ordinal=2)], refreshed)

    assert _hand_edit_while_idle(_ctx(store), ports, state, watcher) is True
    assert "Hand edit: accepted (ordinal 2)" in capsys.readouterr().out
    assert refreshed == [edited] and state.prior_scene == edited
    assert watched == ["new window"]
    assert _hand_edit_while_idle(_ctx(store), ports, state, watcher) is False


def test_an_idle_broken_hand_edit_is_reported_once(tmp_path, capsys):
    store = SceneStore.create_session(tmp_path)
    store.accept("object A:\n  val x = 1\n", "first")
    state = TurnState(prior_scene=store.current_scene())
    store.current_scene_path().write_text("object A:\n  import java.io._\n")
    rejected = TurnResult(tag="hand_edit_rejected", messages=["disallowed import"])
    ports = _ports([rejected, rejected], [])
    watcher = SimpleNamespace(watch=lambda p: None)

    assert _hand_edit_while_idle(_ctx(store), ports, state, watcher) is True
    assert _hand_edit_while_idle(_ctx(store), ports, state, watcher) is False
    assert capsys.readouterr().out.count("hand_edit_rejected") == 1


def test_the_watcher_reports_new_slow_frames_once_while_idle(tmp_path, capsys):
    # Session 5 (F125, menger#133): 3.4 s per frame, the window looked blank.
    import json

    from adapters.render_window import render_window_scene_path

    store = SceneStore.create_session(tmp_path)
    events = Path(str(render_window_scene_path(store.session_dir)) + ".events.jsonl")
    events.parent.mkdir()

    def slow(detail):
        return json.dumps({"v": 1, "kind": "frame_slow", "detail": detail, "time": "x"}) + "\n"

    events.write_text(slow("frame 3/501 took 3.4 s") + slow("frame 5/501 took 3.5 s"))
    watcher = _watcher(store)
    with watcher.busy():
        with watcher.idle("> "):
            time.sleep(0.1)
    watcher.stop()

    out = capsys.readouterr().out
    assert out.count("Render window: slow") == 1
    assert "frame 5/501 took 3.5 s (1 earlier report(s) like it)" in out


# --- msa#64: a reload the REPL called "still rendering" is reported when the window says so ----


def _events_file(store, *events):
    import json

    from adapters.render_window import render_window_scene_path

    path = Path(str(render_window_scene_path(store.session_dir)) + ".events.jsonl")
    path.parent.mkdir(exist_ok=True)
    with open(path, "a") as f:
        for kind, detail in events:
            f.write(json.dumps({"v": 1, "kind": kind, "detail": detail, "time": "x"}) + "\n")
    (path.parent / "render.stdout.log").touch()
    (path.parent / "render.stderr.log").touch()


class _Live:
    pid = 4243

    def poll(self):
        return None


def _cold_start(tmp_path, monkeypatch, capsys, action, then):
    """A live window says `frame_slow` within the REPL's wait and `then` only after it. `action`
    is what the REPL does (sync a reload, launch a window); returns what it printed, what the
    idle watcher printed while the window was still silent, and what it printed after `then`."""
    import repl.window as window_module
    from adapters.render_window import wait_for_window_event

    monkeypatch.setattr(window_module, "_RELOAD_CONFIRM_SECONDS", 0.05)
    monkeypatch.setattr(window_module, "_LAUNCH_CONFIRM_SECONDS", 0.05)
    store = SceneStore.create_session(tmp_path)
    store.accept("object A:\n  val x = 1\n", "first")
    process = _Live()

    def wait(scene_file, proc, offset, wanted, timeout):
        if timeout > 0:  # the REPL's own wait, not the watcher's poll
            _events_file(store, ("frame_slow", "frame 1/1 took 33.0 s"))
        return wait_for_window_event(scene_file, proc, offset, wanted, timeout)

    ports = WindowPorts(
        refresh=lambda *a, **kw: RenderWindowResult(process=process),
        wait_for_event=wait,
        crash_report=lambda p, s: None,
    )
    action(window_module, ports, store, process)
    typed = capsys.readouterr().out
    watcher = WindowWatcher(ports, store, poll_seconds=0.01)
    watcher.watch(process)
    with watcher.busy():
        with watcher.idle("> "):
            time.sleep(0.1)  # still rendering: nothing yet
            quiet = capsys.readouterr().out
            _events_file(store, *then)
            time.sleep(0.1)
    watcher.stop()
    return typed, quiet, capsys.readouterr().out


def _reload(window_module, ports, store, process):
    window_module._accept_and_refresh_render(ports, store, "launcher", process)


def _launch(window_module, ports, store, process):
    window_module._launch_window(
        ports, render_window_scene_path(store.session_dir), "launcher", None
    )


def _cold_reload(tmp_path, monkeypatch, then, capsys):
    return _cold_start(tmp_path, monkeypatch, capsys, _reload, then)


def test_a_cold_reload_says_still_rendering_then_reports_the_reload_while_idle(
    tmp_path, monkeypatch, capsys
):
    typed, quiet, later = _cold_reload(tmp_path, monkeypatch, [("reloaded", "duration 35s")], capsys)

    assert "still rendering its first frame" in typed
    assert "has not confirmed" not in typed
    assert "reloaded" not in quiet.replace("slow", "")  # nothing claimed before the window said so
    assert later.count("Render window: reloaded") == 1
    assert later.endswith("> ")


def test_a_cold_reload_that_fails_after_the_wait_is_still_a_failure(tmp_path, monkeypatch, capsys):
    _, _, later = _cold_reload(
        tmp_path, monkeypatch, [("reload_failed", "compile error")], capsys
    )

    assert later.count("Render window: reload failed - compile error") == 1
    assert "keeps the previous scene" in later
    assert "Render window: reloaded" not in later


def test_a_reload_with_no_event_at_all_keeps_the_unconfirmed_message(tmp_path, monkeypatch, capsys):
    import repl.window as window_module
    from adapters.render_window import wait_for_window_event

    monkeypatch.setattr(window_module, "_RELOAD_CONFIRM_SECONDS", 0.05)
    store = SceneStore.create_session(tmp_path)
    store.accept("object A:\n  val x = 1\n", "first")
    _events_file(store)  # the window's log exists, it says nothing
    ports = WindowPorts(
        refresh=None, wait_for_event=wait_for_window_event, crash_report=lambda p, s: None
    )

    window_module._accept_and_refresh_render(ports, store, "launcher", _Live())

    out = capsys.readouterr().out
    assert "has not confirmed the reload" in out
    assert "still rendering" not in out


def test_a_cold_launch_says_up_and_still_rendering_not_refreshed(tmp_path, monkeypatch, capsys):
    typed, _, _ = _cold_start(
        tmp_path, monkeypatch, capsys, _launch, [("reloaded", "duration 35s")]
    )

    assert "Render window: up, still rendering its first frame" in typed
    assert "refreshed" not in typed


def test_a_cold_launch_reports_the_first_frame_when_the_window_says_so(
    tmp_path, monkeypatch, capsys
):
    for kind in ("up", "reloaded"):
        _, _, later = _cold_start(tmp_path, monkeypatch, capsys, _launch, [(kind, "")])

        assert later.count("Render window:") == 1, kind
        assert later.endswith("> ")


def test_a_failed_reload_after_the_wait_is_reported_with_the_reload_wording(
    tmp_path, monkeypatch, capsys
):
    _, _, later = _cold_reload(tmp_path, monkeypatch, [("reload_failed", "boom")], capsys)

    assert (
        "Render window: reload failed - boom; the window keeps the previous scene" in later
    )


def test_a_kind_change_after_the_wait_is_reported_not_dropped(tmp_path, monkeypatch, capsys):
    _, _, later = _cold_reload(tmp_path, monkeypatch, [("kind_changed", "")], capsys)

    assert later.count("the scene changed between static and animated") == 1
    assert "close the window" in later


def test_a_frame_failure_after_the_wait_is_reported_once_and_not_again_by_the_loop(
    tmp_path, capsys
):
    from adapters.render_window import RELOAD_EVENTS
    from repl.window import PendingReload, _report_frame_build_failures

    store = SceneStore.create_session(tmp_path)
    store.accept("object A:\n  val x = 1\n", "first")
    _events_file(store, ("frame_failed", "no such object"))
    from adapters.render_window import wait_for_window_event

    ports = WindowPorts(
        refresh=None,
        wait_for_event=wait_for_window_event,
        crash_report=lambda p, s: None,
        pending_reload=PendingReload(),
    )
    ports.pending_reload.expect(0, RELOAD_EVENTS)
    watcher = WindowWatcher(ports, store, poll_seconds=0.01)
    process = _Live()
    with watcher.busy():
        watcher.watch(process)
        with watcher.idle("> "):
            time.sleep(0.1)
    watcher.stop()

    out = capsys.readouterr().out
    assert out.count("Render window: frame failed to build - no such object") == 1
    # run_repl seeds the loop's check from the watcher's count, so it stays quiet.
    _report_frame_build_failures(store, watcher.frame_failures_reported)
    assert "frame failed" not in capsys.readouterr().out
