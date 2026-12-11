"""Tests for linux_whisper.overlay — GTK3 pill overlay, positioning, facade.

GTK is always mocked here (see the `mock_gtk` fixture in conftest.py) — no
test in this module may require a real GTK installation or a display,
regardless of what happens to be available on the machine running the tests.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest

from linux_whisper.config import OverlayConfig
from linux_whisper.overlay import Overlay, compute_pill_position

pytestmark = pytest.mark.usefixtures("mock_gtk")


# ---------------------------------------------------------------------------
# compute_pill_position — pure arithmetic, no GTK involved
# ---------------------------------------------------------------------------


class TestComputePillPosition:
    """Verified against the two real monitors from the issue's probe:
    DP-1 (472, 0, 2304x1296) and HDMI-1 primary (0, 1296, 3072x1728)."""

    @pytest.mark.parametrize(
        ("monitor", "position", "expected"),
        [
            # HDMI-1: (0, 1296, 3072, 1728)
            ((0, 1296, 3072, 1728), "center", (1436, 2140)),
            ((0, 1296, 3072, 1728), "bottom-center", (1436, 2936)),
            ((0, 1296, 3072, 1728), "top-center", (1436, 1344)),
            # DP-1: (472, 0, 2304, 1296)
            ((472, 0, 2304, 1296), "center", (1524, 628)),
            ((472, 0, 2304, 1296), "bottom-center", (1524, 1208)),
            ((472, 0, 2304, 1296), "top-center", (1524, 48)),
        ],
    )
    def test_position_for_each_monitor(self, monitor, position, expected):
        assert compute_pill_position(*monitor, position) == expected

    def test_unrecognised_position_falls_back_to_center(self):
        monitor = (0, 1296, 3072, 1728)
        assert compute_pill_position(*monitor, "bogus") == compute_pill_position(
            *monitor, "center"
        )

    def test_horizontally_always_centered(self):
        monitor = (0, 1296, 3072, 1728)
        xs = {
            compute_pill_position(*monitor, p)[0]
            for p in ("center", "bottom-center", "top-center")
        }
        assert len(xs) == 1

    def test_custom_pill_and_margin_sizes(self):
        x, y = compute_pill_position(
            0, 0, 1000, 1000, "top-center", pill_width=100, pill_height=50, margin=10
        )
        assert x == 450
        assert y == 10

    def test_narrow_monitor_clamps_x_instead_of_going_negative(self):
        # A 150px-wide monitor with the default 200px pill: unclamped math
        # would put x at monitor_x - 25 — off-screen to the left. It must
        # clamp to the monitor's own left edge instead.
        x, y = compute_pill_position(500, 0, 150, 1080, "center")
        assert x == 500  # monitor's left edge, not 475
        assert y == 520  # (1080 - 40) // 2 — unaffected by the x clamp

    def test_short_monitor_clamps_y_to_top_edge(self):
        # A 30px-tall monitor is shorter than the 40px pill itself — there is
        # no valid on-screen range, so both anchors must pin to the
        # monitor's top edge rather than compute a nonsensical position.
        x, y = compute_pill_position(0, 100, 1920, 30, "top-center", margin=48)
        assert y == 100  # clamped to the monitor's top edge, not 148

        x, y = compute_pill_position(0, 100, 1920, 30, "bottom-center", margin=48)
        assert y == 100  # clamped to the monitor's top edge, not 42

    def test_oversized_margin_clamps_to_bottom_edge_not_off_screen(self):
        # The monitor is tall enough to fit the pill, but the configured
        # margin alone would push top-center's y past the bottom edge.
        x, y = compute_pill_position(0, 0, 1920, 200, "top-center", margin=300)
        assert y == 160  # 200 - 40, the monitor's bottom edge, not 300


class TestTargetMonitor:
    """Which monitor the pill goes on. The real layout of the development
    machine: HDMI-1 primary below, DP-1 above, the stale XWayland pointer
    on DP-1."""

    _HDMI = (0, 1440, 3072, 1728)
    _DP = (284, 0, 2560, 1440)

    @pytest.fixture
    def display(self, mock_gtk):
        import types

        def monitor(geom):
            m = MagicMock()
            m.get_geometry.return_value = types.SimpleNamespace(
                x=geom[0], y=geom[1], width=geom[2], height=geom[3]
            )
            return m

        display = mock_gtk.Gdk.Display.get_default.return_value
        display.get_primary_monitor.return_value = monitor(self._HDMI)
        display.get_monitor_at_point.return_value = monitor(self._DP)
        return display

    def test_wayland_session_uses_primary_not_stale_pointer(self, display, monkeypatch):
        from linux_whisper.overlay import _target_monitor_geometry

        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
        assert _target_monitor_geometry() == self._HDMI
        display.get_monitor_at_point.assert_not_called()

    def test_x11_session_follows_pointer(self, display, monkeypatch):
        from linux_whisper.overlay import _target_monitor_geometry

        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        assert _target_monitor_geometry() == self._DP

    def test_x11_without_pointer_falls_back_to_primary(self, display, monkeypatch):
        from linux_whisper.overlay import _target_monitor_geometry

        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        display.get_monitor_at_point.return_value = None
        assert _target_monitor_geometry() == self._HDMI

    def test_no_primary_falls_back_to_first_monitor(self, display, monkeypatch):
        from linux_whisper.overlay import _target_monitor_geometry

        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
        display.get_primary_monitor.return_value = None
        display.get_monitor.return_value = display.get_monitor_at_point.return_value
        assert _target_monitor_geometry() == self._DP
        display.get_monitor.assert_called_once_with(0)

    def test_pill_is_moved_onto_primary_monitor_under_wayland(
        self, display, mock_gtk, monkeypatch
    ):
        from linux_whisper.overlay import _WINDOW_WIDTH, _OverlayWindow

        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
        window = _OverlayWindow(OverlayConfig().position)
        window.set_recording(True)
        expected = compute_pill_position(
            *self._HDMI, OverlayConfig().position, pill_width=_WINDOW_WIDTH
        )
        window._window.move.assert_called_with(*expected)


# ---------------------------------------------------------------------------
# Overlay facade — availability
# ---------------------------------------------------------------------------


class TestAvailability:
    def test_available_reflects_has_gtk(self):
        overlay = Overlay()
        assert overlay.available is True

    def test_unavailable_when_gtk_missing(self, monkeypatch):
        import linux_whisper.overlay as overlay_module

        monkeypatch.setattr(overlay_module, "_HAS_GTK", False)
        monkeypatch.setattr(
            overlay_module, "_UNAVAILABLE_REASON", "GTK 3.0 unavailable: no gi"
        )
        overlay = Overlay()
        assert overlay.available is False
        assert overlay.unavailable_reason == "GTK 3.0 unavailable: no gi"

    def test_start_noop_when_unavailable(self, monkeypatch):
        import linux_whisper.overlay as overlay_module

        monkeypatch.setattr(overlay_module, "_HAS_GTK", False)
        overlay = Overlay()
        overlay.start()
        assert overlay._thread is None


# ---------------------------------------------------------------------------
# _OverlayWindow — construction never allows focus stealing
# ---------------------------------------------------------------------------


class TestFocusSafety:
    """The highest-risk requirement: text injection targets the focused
    window, so the overlay must never be able to steal focus."""

    def test_window_uses_override_redirect_popup_type(self, mock_gtk):
        from linux_whisper.overlay import _OverlayWindow

        _OverlayWindow("center")
        mock_gtk.Gtk.Window.assert_called_once_with(type=mock_gtk.Gtk.WindowType.POPUP)

    def test_window_never_accepts_focus(self, mock_gtk):
        from linux_whisper.overlay import _OverlayWindow

        window = _OverlayWindow("center")
        window._window.set_accept_focus.assert_called_once_with(False)
        window._window.set_can_focus.assert_called_once_with(False)
        window._window.set_focus_on_map.assert_called_once_with(False)


# ---------------------------------------------------------------------------
# _OverlayWindow — state mutation
# ---------------------------------------------------------------------------


class TestOverlayWindowState:
    def test_set_recording_true_sets_visible_state(self, mock_gtk):
        from linux_whisper.overlay import _OverlayWindow

        window = _OverlayWindow("center")
        window.set_recording(True)
        assert window._visible_state is True

    def test_set_recording_false_clears_speech_and_levels(self, mock_gtk):
        from linux_whisper.overlay import _OverlayWindow

        window = _OverlayWindow("center")
        window.set_recording(True)
        window.set_speech_active(True)
        window.push_audio_level(0.9)

        window.set_recording(False)

        assert window._visible_state is False
        assert window._speech_active is False
        assert all(level == 0.0 for level in window._audio_levels)

    def test_push_audio_level_clamps_to_unit_range(self, mock_gtk):
        from linux_whisper.overlay import _OverlayWindow

        window = _OverlayWindow("center")
        window.push_audio_level(5.0)
        window.push_audio_level(-5.0)
        assert window._audio_levels[-2] == 1.0
        assert window._audio_levels[-1] == 0.0


# ---------------------------------------------------------------------------
# Overlay facade — lifecycle and dispatch to the window
# ---------------------------------------------------------------------------


class TestOverlayLifecycle:
    def test_start_creates_window_and_thread(self, mock_gtk):
        import time

        overlay = Overlay(OverlayConfig(position="bottom-center"))
        overlay.start()
        try:
            assert overlay._ready.is_set()
            assert overlay._window is not None
            mock_gtk.Gtk.Window.assert_called_once()

            # `_ready`/`_window` are both set (in `_run_gtk`'s `finally`)
            # *before* `loop.run()` is ever reached — deleting the
            # production `loop.run()` call entirely would leave every
            # assertion above passing regardless. The fake MainLoop's
            # run() genuinely blocks (see conftest._FakeMainLoop) until
            # stop() quits it, so poll briefly for run() to have been
            # entered rather than joining the thread (which wouldn't
            # return until stop()).
            main_loop = overlay._main_loop
            deadline = time.monotonic() + 1.0
            while not main_loop.run.called and time.monotonic() < deadline:
                time.sleep(0.005)
            main_loop.run.assert_called_once()
        finally:
            overlay.stop()

    def test_show_marks_window_recording(self, mock_gtk):
        overlay = Overlay()
        overlay.start()
        try:
            calls_before = mock_gtk.GLib.idle_add.call_count
            overlay.show()
            # Not just "the state ended up right" — prove it got there via a
            # real dispatch onto the overlay's own context, not a direct
            # cross-thread call that would happen to pass this assertion too.
            assert mock_gtk.GLib.idle_add.call_count > calls_before
            assert overlay._window._visible_state is True
        finally:
            overlay.stop()

    def test_hide_clears_window_recording(self, mock_gtk):
        overlay = Overlay()
        overlay.start()
        try:
            overlay.show()
            calls_before = mock_gtk.GLib.idle_add.call_count
            overlay.hide()
            assert mock_gtk.GLib.idle_add.call_count > calls_before
            assert overlay._window._visible_state is False
        finally:
            overlay.stop()

    def test_set_speech_active_dispatches_to_window(self, mock_gtk):
        overlay = Overlay()
        overlay.start()
        try:
            calls_before = mock_gtk.GLib.idle_add.call_count
            overlay.set_speech_active(True)
            assert mock_gtk.GLib.idle_add.call_count > calls_before
            assert overlay._window._speech_active is True
        finally:
            overlay.stop()

    def test_push_audio_level_dispatches_to_window(self, mock_gtk):
        overlay = Overlay()
        overlay.start()
        try:
            overlay.push_audio_level(0.42)
            assert overlay._window._audio_levels[-1] == pytest.approx(0.42)
        finally:
            overlay.stop()

    def test_show_hide_noop_before_start(self, mock_gtk):
        overlay = Overlay()
        # Should not raise even though no window/thread exists yet.
        overlay.show()
        overlay.hide()
        overlay.set_speech_active(True)
        overlay.push_audio_level(0.5)

    def test_stop_noop_before_start(self, mock_gtk):
        overlay = Overlay()
        # Should not raise.
        overlay.stop()


# ---------------------------------------------------------------------------
# BLOCKER — the overlay must never silently run on the wrong GDK backend.
# Wayland refuses to position an override-redirect window at all, so a
# backend mismatch must disable the overlay loudly rather than show a
# mispositioned pill.
# ---------------------------------------------------------------------------


class TestFirstFrameIsMeaningful:
    """The pill must convey something the instant it is revealed.

    The compositor presents ~18ms after show(), but the pill still read as
    "not there yet" for about a second. Two causes, both here rather than in
    the compositor: the level history was refilled with 32 zeros on hide, and
    at a 30Hz poll rate 32/30 = 1.07s of scrolling was needed before the bars
    reflected anything said; and until then a dark body with zero-height bars
    is nearly invisible on a dark desktop.
    """

    def test_bars_start_visible_on_show(self, mock_gtk):
        from linux_whisper.overlay import _BAR_ON_SHOW, _OverlayWindow

        win = _OverlayWindow("bottom-center")
        # The animation tick would immediately smooth these toward the idle
        # level; this asserts the value the FIRST frame is painted from.
        win._start_tick = lambda: None
        win.set_recording(True)

        assert all(h == _BAR_ON_SHOW for h in win._bar_heights)
        assert _BAR_ON_SHOW > 0.2, "first frame must be legible, not a stub"

    def test_first_sample_seeds_the_whole_history(self, mock_gtk):
        from linux_whisper.overlay import _LEVEL_HISTORY, _OverlayWindow

        win = _OverlayWindow("bottom-center")
        win.set_recording(False)   # fills history with zeros
        win.set_recording(True)    # arms the seed
        win.push_audio_level(0.8)

        levels = list(win._audio_levels)
        assert levels == [0.8] * _LEVEL_HISTORY, (
            "the first sample must populate the whole history, or the bars "
            "spend 1.07s scrolling stale zeros out"
        )

        # Subsequent samples scroll normally.
        win.push_audio_level(0.2)
        assert list(win._audio_levels)[-1] == 0.2
        assert len(win._audio_levels) == _LEVEL_HISTORY


class TestBackendVerification:
    def test_x11_backend_starts_normally(self, mock_gtk, caplog):
        """Sanity check: the happy path (what mock_gtk sets up by default)
        must not trip the new backend guard."""
        overlay = Overlay()
        with caplog.at_level(logging.INFO):
            overlay.start()
        try:
            assert overlay._window is not None
            assert any("Overlay started" in r.message for r in caplog.records)
        finally:
            overlay.stop()

    def test_non_x11_backend_disables_overlay_and_names_it(self, mock_gtk, caplog):
        """Reproduces the exact failure mode from the review: GDK_BACKEND=x11
        set too late (after the tray already opened the default Wayland
        display) leaves GDK on GdkWaylandDisplay. That must be caught and
        the overlay disabled, not silently shown mispositioned."""
        wayland_display_cls = type("WaylandDisplay", (MagicMock,), {})
        mock_gtk.Gdk.Display.get_default.return_value = wayland_display_cls()

        overlay = Overlay()
        with caplog.at_level(logging.WARNING):
            overlay.start()
        try:
            assert overlay._window is None
            warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
            assert warnings, "expected a WARNING when the backend isn't X11"
            assert any("WaylandDisplay" in r.message for r in warnings), (
                "the WARNING must name the actual backend, not just say 'failed'"
            )
        finally:
            overlay.stop()

    def test_non_x11_backend_still_destroys_the_constructed_window(self, mock_gtk):
        """The window is fully constructed before the backend is checked
        (the check needs a live display) — it must be torn down again, not
        leaked, when the check fails."""
        wayland_display_cls = type("WaylandDisplay", (MagicMock,), {})
        mock_gtk.Gdk.Display.get_default.return_value = wayland_display_cls()

        overlay = Overlay()
        overlay.start()
        try:
            mock_gtk.Gtk.Window.return_value.destroy.assert_called_once()
        finally:
            overlay.stop()


# ---------------------------------------------------------------------------
# MAJOR — a failed GTK init must not hang startup and then lie about it.
# ---------------------------------------------------------------------------


class TestStartupFailureIsReportedNotHidden:
    def test_construction_failure_sets_ready_with_no_window(self, mock_gtk, caplog):
        """Window construction must run inside the crash handler, and
        `_ready` must always be set in a `finally` — otherwise `start()`
        blocks for the full 5s timeout on a thread that already died."""
        mock_gtk.Gtk.Window.side_effect = RuntimeError("Gtk couldn't be initialized")
        overlay = Overlay()

        # Call the thread body directly and synchronously — this isolates
        # "does _ready get set on the failure path" from thread-timing.
        with caplog.at_level(logging.WARNING):
            overlay._run_gtk()

        assert overlay._ready.is_set()
        assert overlay._window is None
        assert any("Overlay disabled" in r.message for r in caplog.records)

    def test_start_fails_fast_instead_of_stalling_the_full_timeout(self, mock_gtk, caplog):
        """The original bug: with no display, construction raised, `_ready`
        was never set, and `start()` blocked for the full 5s timeout before
        logging "Overlay started" anyway. This must return almost
        immediately and must not claim success."""
        import time

        mock_gtk.Gtk.Window.side_effect = RuntimeError("Gtk couldn't be initialized")
        overlay = Overlay()

        began = time.monotonic()
        with caplog.at_level(logging.WARNING):
            overlay.start()
        elapsed = time.monotonic() - began
        try:
            assert elapsed < 2.0, "start() stalled — _ready was not set promptly on failure"
            assert not any(r.message == "Overlay started" for r in caplog.records), (
                "start() must not claim success when the window failed to build"
            )
            warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
            assert warnings
        finally:
            overlay.stop()

    def test_start_noop_thread_does_not_stay_alive_after_construction_failure(
        self, mock_gtk
    ):
        mock_gtk.Gtk.Window.side_effect = RuntimeError("boom")
        overlay = Overlay()
        overlay.start()
        try:
            overlay._thread.join(timeout=1.0)
            assert not overlay._thread.is_alive()
        finally:
            overlay.stop()


# ---------------------------------------------------------------------------
# MINOR — the 30fps animation timer must not run forever while hidden.
# ---------------------------------------------------------------------------


class TestAnimationTimerLifecycle:
    def test_showing_attaches_a_tick_timer(self, mock_gtk):
        overlay = Overlay()
        overlay.start()
        try:
            calls_before = mock_gtk.GLib.timeout_add.call_count
            overlay.show()
            assert mock_gtk.GLib.timeout_add.call_count > calls_before
            assert overlay._window._tick_source is not None
        finally:
            overlay.stop()

    def test_hiding_destroys_the_tick_timer_instead_of_leaving_it_running(self, mock_gtk):
        overlay = Overlay()
        overlay.start()
        try:
            overlay.show()
            source_id = overlay._window._tick_source
            overlay.hide()
            mock_gtk.GLib.source_remove.assert_called_once_with(source_id)
            assert overlay._window._tick_source is None
        finally:
            overlay.stop()

    def test_repeated_show_does_not_leak_a_second_timer(self, mock_gtk):
        """Calling show() while already visible (e.g. a duplicate hotkey
        event) must not attach a second competing timer."""
        overlay = Overlay()
        overlay.start()
        try:
            overlay.show()
            first_source = overlay._window._tick_source
            overlay.show()
            assert overlay._window._tick_source is first_source
        finally:
            overlay.stop()


# ---------------------------------------------------------------------------
# MINOR — push_audio_level() must never block the real-time audio monitor.
# ---------------------------------------------------------------------------


class TestPushAudioLevelNonBlocking:
    def test_drops_sample_instead_of_blocking_when_lock_is_held(self, mock_gtk):
        from linux_whisper.overlay import _OverlayWindow

        window = _OverlayWindow("center")
        window._lock.acquire()  # simulate a tick in progress on the GTK thread
        try:
            import time

            started = time.monotonic()
            window.push_audio_level(0.9)  # must return immediately, not block
            elapsed = time.monotonic() - started
        finally:
            window._lock.release()

        assert elapsed < 0.1
        # The sample was dropped, not queued — nothing after the pre-filled
        # history should read back as 0.9.
        assert 0.9 not in window._audio_levels

    def test_still_records_the_sample_when_the_lock_is_free(self, mock_gtk):
        from linux_whisper.overlay import _OverlayWindow

        window = _OverlayWindow("center")
        window.push_audio_level(0.9)
        assert window._audio_levels[-1] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# MAJOR — stop() must quit the overlay's OWN loop, never the shared default
# main loop (which the tray's GTK backend also runs).
# ---------------------------------------------------------------------------


class TestStopUsesItsOwnMainLoop:
    def test_stop_quits_the_overlays_own_loop_object(self, mock_gtk):
        overlay = Overlay()
        overlay.start()
        loop = overlay._main_loop
        assert loop is not None

        overlay.stop()

        loop.quit.assert_called_once()
        # Never the old Gtk.main_quit() posted to the shared default context.
        mock_gtk.Gtk.main_quit.assert_not_called()

    def test_stop_never_touches_gtk_main_quit(self, mock_gtk):
        overlay = Overlay()
        overlay.start()
        overlay.stop()
        mock_gtk.Gtk.main_quit.assert_not_called()

    def test_stop_logs_a_warning_when_the_thread_does_not_join(self, mock_gtk, caplog):
        """If the overlay thread hangs, stop() must say so instead of
        silently discarding the (still-alive) thread handle."""
        overlay = Overlay()
        overlay.start()

        # Simulate a hung thread: join() returns without the thread having
        # finished (a real timeout would do the same — is_alive() stays True).
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(overlay._thread, "join", lambda timeout=None: None)
            mp.setattr(overlay._thread, "is_alive", lambda: True)
            with caplog.at_level(logging.WARNING):
                overlay.stop()

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert any("did not exit" in r.message for r in warnings)
        # The handle must be kept, not discarded, so a stuck thread stays
        # observable instead of vanishing untracked.
        assert overlay._thread is not None


# ---------------------------------------------------------------------------
# BLOCKER (round 2) — a private GLib.MainContext never receives GTK3's
# draw/expose dispatch, so the pill silently never rendered even though
# queue_draw() fired at 30fps. The loop must bind to the *default* context,
# and sources must go through plain idle_add()/timeout_add(), never an
# explicit Source attached to a private GLib.MainContext instance.
#
# Mocks cannot prove GTK actually *delivers* draws for a given context —
# only a real display can (verified manually on the real display, see the
# PR description for draw counts with the tray on and off). What this can
# prove is the mechanism: nothing here constructs a private context, and
# the main loop is explicitly bound to the default one.
# ---------------------------------------------------------------------------


class TestUsesDefaultMainContextNotAPrivateOne:
    def test_main_loop_binds_to_default_context_not_a_private_one(self, mock_gtk):
        overlay = Overlay()
        overlay.start()
        try:
            # GLib.MainContext() is how a *private* context is constructed;
            # the regression is exactly "this got called".
            mock_gtk.GLib.MainContext.assert_not_called()
            # None tells GLib.MainLoop to bind to the global default context.
            mock_gtk.GLib.MainLoop.assert_called_once_with(None)
        finally:
            overlay.stop()

    def test_animation_timer_uses_timeout_add_not_a_private_context_source(self, mock_gtk):
        overlay = Overlay()
        overlay.start()
        try:
            overlay.show()
            mock_gtk.GLib.timeout_source_new.assert_not_called()
            assert mock_gtk.GLib.timeout_add.called
        finally:
            overlay.stop()

    def test_dispatch_uses_idle_add_not_a_private_context_source(self, mock_gtk):
        overlay = Overlay()
        overlay.start()
        try:
            overlay.show()
            mock_gtk.GLib.idle_source_new.assert_not_called()
            assert mock_gtk.GLib.idle_add.called
        finally:
            overlay.stop()


# ---------------------------------------------------------------------------
# MAJOR (round 2) — start()+stop() in immediate succession must not leave
# the GTK thread stuck in loop.run() forever.
# ---------------------------------------------------------------------------


class TestStopRaceAgainstNotYetRunningLoop:
    """`_ready` (which unblocks `start()`) is set in `_run_gtk`'s `finally`
    *before* the thread reaches `loop.run()`. A caller that stops
    immediately after start() returns can therefore reach `stop()` before
    `run()` has actually started. `MainLoop.quit()` called on a loop that
    isn't running yet is silently lost — GLib does not carry a pre-quit
    forward — so a direct `loop.quit()` call here would risk parking the
    daemon thread in `run()` forever, and every later `start()` becoming a
    no-op because that thread is still alive. `stop()` must instead queue
    the quit as a source on the context `run()` is about to iterate, which
    has no such gap.
    """

    def test_stop_schedules_the_quit_through_idle_add_not_a_direct_call(self, mock_gtk):
        overlay = Overlay()
        overlay.start()
        loop = overlay._main_loop
        assert loop is not None

        calls_before = mock_gtk.GLib.idle_add.call_count
        overlay.stop()

        assert mock_gtk.GLib.idle_add.call_count > calls_before
        mock_gtk.GLib.idle_add.assert_any_call(loop.quit)


# ---------------------------------------------------------------------------
# MAJOR (round 2) — teardown must clear the window reference, not just
# destroy the underlying GTK window.
# ---------------------------------------------------------------------------


class TestTeardownClearsTheWindowReference:
    def test_window_reference_is_cleared_after_stop(self, mock_gtk):
        overlay = Overlay()
        overlay.start()
        assert overlay._window is not None

        overlay.stop()

        assert overlay._window is None

    def test_public_methods_are_safe_noops_after_stop(self, mock_gtk):
        """Once stopped, public methods must not dispatch against the
        destroyed window — a restart or a concurrent show() call landing
        after stop() must not resurrect a reference to it."""
        overlay = Overlay()
        overlay.start()
        overlay.stop()

        calls_before = mock_gtk.GLib.idle_add.call_count
        overlay.show()
        overlay.hide()
        overlay.set_speech_active(True)
        overlay.push_audio_level(0.5)
        assert mock_gtk.GLib.idle_add.call_count == calls_before


# ---------------------------------------------------------------------------
# Loading and transcribing looks
# ---------------------------------------------------------------------------


class _RecordingCairo:
    """Cairo context stand-in that records colours and text drawn."""

    def __init__(self, text_width: float = 160.0):
        self.colours: list[tuple] = []
        self.texts: list[str] = []
        self.font_sizes: list[float] = []
        self.rects: list[tuple] = []
        self._text_width = text_width

    def set_source_rgba(self, *rgba):
        self.colours.append(rgba)

    def show_text(self, text):
        self.texts.append(text)

    def set_font_size(self, size):
        self.font_sizes.append(size)

    def text_extents(self, text):
        scale = self.font_sizes[-1] / 12.0
        return (0.0, -9.0 * scale, self._text_width * scale, 9.0 * scale,
                self._text_width * scale, 0.0)

    def arc(self, *args):
        self.rects.append(args)

    def __getattr__(self, name):
        return lambda *a, **k: None


def _visible_window(phase=None):
    from linux_whisper.overlay import _OverlayWindow

    win = _OverlayWindow("bottom-center")
    win._start_tick = lambda: None
    if phase is None:
        win.set_recording(True)
    else:
        win.set_recording(True, phase)
    win._window.get_allocated_width.return_value = 320
    win._window.get_allocated_height.return_value = 40
    return win


class TestPhases:
    def test_show_opens_in_the_requested_phase(self, mock_gtk):
        from linux_whisper.overlay import PHASE_LOADING, PHASE_RECORDING

        assert _visible_window().phase == PHASE_RECORDING
        assert _visible_window(PHASE_LOADING).phase == PHASE_LOADING

    def test_hide_resets_to_the_recording_look(self, mock_gtk):
        from linux_whisper.overlay import PHASE_LOADING, PHASE_RECORDING

        win = _visible_window(PHASE_LOADING)
        win.set_recording(False)
        assert win.phase == PHASE_RECORDING

    def test_set_phase_switches_a_visible_pill(self, mock_gtk):
        from linux_whisper.overlay import PHASE_LOADING, PHASE_TRANSCRIBING

        win = _visible_window(PHASE_LOADING)
        win.set_phase(PHASE_TRANSCRIBING)
        assert win.phase == PHASE_TRANSCRIBING

    def test_set_phase_is_ignored_while_hidden(self, mock_gtk):
        from linux_whisper.overlay import PHASE_RECORDING, PHASE_TRANSCRIBING, _OverlayWindow

        win = _OverlayWindow("bottom-center")
        win.set_phase(PHASE_TRANSCRIBING)  # e.g. a late stop after hide
        assert win.phase == PHASE_RECORDING

    def test_unknown_phase_is_ignored(self, mock_gtk, caplog):
        from linux_whisper.overlay import PHASE_RECORDING

        win = _visible_window()
        with caplog.at_level(logging.WARNING, logger="linux_whisper.overlay"):
            win.set_phase("bogus")
        assert win.phase == PHASE_RECORDING
        assert any("bogus" in r.getMessage() for r in caplog.records)

    def test_facade_show_loading_and_set_phase_dispatch(self, mock_gtk):
        from linux_whisper.overlay import PHASE_LOADING, PHASE_TRANSCRIBING

        overlay = Overlay()
        overlay.start()
        try:
            overlay.show(loading=True)
            assert overlay._window.phase == PHASE_LOADING
            calls_before = mock_gtk.GLib.idle_add.call_count
            overlay.set_phase(PHASE_TRANSCRIBING)
            assert mock_gtk.GLib.idle_add.call_count > calls_before
            assert overlay._window.phase == PHASE_TRANSCRIBING
            overlay.hide()
            overlay.show()
            assert overlay._window.phase == "recording"
        finally:
            overlay.stop()


class TestLoadingLook:
    def test_loading_bars_follow_the_microphone(self, mock_gtk):
        from linux_whisper.overlay import PHASE_LOADING

        win = _visible_window(PHASE_LOADING)
        win.push_audio_level(0.9)
        for _ in range(20):
            win._update_bars()
        assert min(win._bar_heights) > 0.8

    def test_loading_draws_the_caption_in_amber(self, mock_gtk):
        from linux_whisper.overlay import _LOADING_CAPTION, PHASE_LOADING, _Colors

        win = _visible_window(PHASE_LOADING)
        cr = _RecordingCairo()
        assert win._draw(None, cr) is True
        assert cr.texts == [_LOADING_CAPTION]
        assert "keep talking" in _LOADING_CAPTION
        assert _Colors.BORDER_LOADING in cr.colours
        assert _Colors.CAPTION_LOADING in cr.colours

    def test_caption_shrinks_to_fit(self, mock_gtk):
        from linux_whisper.overlay import _CAPTION_FONT_SIZE, PHASE_LOADING

        win = _visible_window(PHASE_LOADING)
        cr = _RecordingCairo(text_width=400.0)  # far too wide at full size
        win._draw(None, cr)
        assert cr.font_sizes[-1] < _CAPTION_FONT_SIZE

    def test_recording_look_has_no_caption_and_normal_border(self, mock_gtk):
        from linux_whisper.overlay import _Colors

        win = _visible_window()
        cr = _RecordingCairo()
        win._draw(None, cr)
        assert cr.texts == []
        assert _Colors.BORDER in cr.colours
        assert _Colors.BORDER_LOADING not in cr.colours

    def test_window_is_click_through(self, mock_gtk, monkeypatch):
        import sys

        fake_cairo = MagicMock()
        monkeypatch.setitem(sys.modules, "cairo", fake_cairo)
        win = _visible_window()
        win._window.input_shape_combine_region.assert_called_once_with(
            fake_cairo.Region.return_value
        )

    def test_pill_still_shows_without_pycairo(self, mock_gtk, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "cairo", None)  # import raises
        win = _visible_window()
        assert win._visible_state is True
        win._window.input_shape_combine_region.assert_not_called()

    def test_window_is_sized_for_the_widest_pill(self, mock_gtk):
        from linux_whisper.overlay import _LOADING_PILL_WIDTH, _PILL_HEIGHT

        win = _visible_window()
        win._window.set_size_request.assert_called_once_with(_LOADING_PILL_WIDTH, _PILL_HEIGHT)


class TestTranscribingLook:
    def test_bars_sweep_instead_of_following_levels(self, mock_gtk):
        from linux_whisper.overlay import PHASE_TRANSCRIBING

        win = _visible_window(PHASE_TRANSCRIBING)
        win.push_audio_level(1.0)  # must be ignored
        peaks = []
        for _ in range(60):
            win._update_bars()
            peaks.append(max(range(len(win._bar_heights)), key=win._bar_heights.__getitem__))
        assert max(win._bar_heights) < 0.8
        assert len(set(peaks)) > 3, "the pulse should move across the bars"

    def test_transcribing_border_is_blue(self, mock_gtk):
        from linux_whisper.overlay import PHASE_TRANSCRIBING, _Colors

        win = _visible_window(PHASE_TRANSCRIBING)
        cr = _RecordingCairo()
        win._draw(None, cr)
        assert _Colors.BORDER_TRANSCRIBING in cr.colours
        assert cr.texts == []


def _hold_timers(mock_gtk) -> None:
    """Let GLib timeouts be fired by the test instead of immediately."""
    mock_gtk.GLib.timeout_add.side_effect = lambda interval, fn, *args: 1


class TestMutedLook:
    def test_muted_draws_a_red_caption_and_no_bars(self, mock_gtk):
        from linux_whisper.overlay import _MUTED_CAPTION, PHASE_MUTED, _Colors

        win = _visible_window(PHASE_MUTED)
        cr = _RecordingCairo()
        assert win._draw(None, cr) is True
        assert cr.texts == [_MUTED_CAPTION]
        assert _Colors.BORDER_MUTED in cr.colours
        assert _Colors.CAPTION_MUTED in cr.colours
        assert _Colors.BAR_IDLE not in cr.colours

    def test_notice_shows_then_hides_itself(self, mock_gtk):
        from linux_whisper.overlay import PHASE_MUTED, _OverlayWindow

        _hold_timers(mock_gtk)
        win = _OverlayWindow("bottom-center")
        win.show_notice(PHASE_MUTED, 4.0)
        assert win._visible_state is True
        assert win.phase == PHASE_MUTED
        delay, expire = mock_gtk.GLib.timeout_add.call_args[0]
        assert delay == 4000
        assert expire() is False  # one-shot
        assert win._visible_state is False

    def test_notice_does_not_hide_a_recording_started_meanwhile(self, mock_gtk):
        from linux_whisper.overlay import PHASE_MUTED, PHASE_RECORDING, _OverlayWindow

        _hold_timers(mock_gtk)
        win = _OverlayWindow("bottom-center")
        win.show_notice(PHASE_MUTED, 4.0)
        _, expire = mock_gtk.GLib.timeout_add.call_args[0]
        win.set_recording(True, PHASE_RECORDING)  # the next dictation
        expire()
        assert win._visible_state is True
        assert win.phase == PHASE_RECORDING

    def test_facade_dispatches_the_notice(self, mock_gtk):
        from linux_whisper.overlay import PHASE_MUTED

        overlay = Overlay()
        overlay.start()
        try:
            _hold_timers(mock_gtk)
            overlay.show_notice(PHASE_MUTED, 4.0)
            assert overlay._window.phase == PHASE_MUTED
        finally:
            overlay.stop()
