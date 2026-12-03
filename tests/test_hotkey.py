"""Tests for linux_whisper.hotkey — key parsing, daemon modes, callbacks."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import pytest

# The evdev stub is set up in conftest.py. Grab the ecodes namespace
# from the stub so we can reference the integer constants in assertions.
_evdev_stub = sys.modules["evdev"]
ecodes = _evdev_stub.ecodes

# Extend the stub with additional key codes that hotkey.py will resolve at
# import time via getattr(ecodes, "KEY_...").  We attach them before importing
# the module under test.
_EXTRA_KEYS = {
    "KEY_FN": 0x1D0,
    "KEY_GRAVE": 41,
    "KEY_MINUS": 12,
    "KEY_EQUAL": 13,
    "KEY_LEFTBRACE": 26,
    "KEY_RIGHTBRACE": 27,
    "KEY_BACKSLASH": 43,
    "KEY_SEMICOLON": 39,
    "KEY_APOSTROPHE": 40,
    "KEY_COMMA": 51,
    "KEY_DOT": 52,
    "KEY_SLASH": 53,
    "KEY_C": 46,
    "KEY_Z": 44,
    "KEY_X": 45,
    "KEY_V": 47,
    "KEY_D": 32,
    "KEY_F": 33,
    "KEY_G": 34,
    "KEY_H": 35,
}

for _name, _val in _EXTRA_KEYS.items():
    if not hasattr(ecodes, _name):
        setattr(ecodes, _name, _val)

from linux_whisper.hotkey import (  # noqa: E402
    HotkeyCombination,
    HotkeyDaemon,
    _find_input_devices,
    _key_name_to_code,
    _normalize_modifier,
)

# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_event(type_: int, code: int, value: int):
    """Create a lightweight event-like object for _handle_event."""
    ev = types.SimpleNamespace(type=type_, code=code, value=value)
    return ev


def _make_daemon(
    hotkey: str = "fn",
    mode: str = "hold",
) -> tuple[HotkeyDaemon, MagicMock, MagicMock]:
    """Return (daemon, on_start_mock, on_stop_mock)."""
    on_start = MagicMock()
    on_stop = MagicMock()
    daemon = HotkeyDaemon(hotkey, mode, on_start, on_stop)
    return daemon, on_start, on_stop


# ── _key_name_to_code ────────────────────────────────────────────────────────


class TestKeyNameToCode:
    """Verify _key_name_to_code resolves names to evdev codes."""

    def test_fn_key(self):
        assert _key_name_to_code("fn") == ecodes.KEY_FN

    def test_ctrl_modifier(self):
        assert _key_name_to_code("ctrl") == ecodes.KEY_LEFTCTRL

    def test_shift_modifier(self):
        assert _key_name_to_code("shift") == ecodes.KEY_LEFTSHIFT

    def test_alt_modifier(self):
        assert _key_name_to_code("alt") == ecodes.KEY_LEFTALT

    def test_super_modifier(self):
        assert _key_name_to_code("super") == ecodes.KEY_LEFTMETA

    def test_meta_modifier(self):
        assert _key_name_to_code("meta") == ecodes.KEY_LEFTMETA

    def test_space_key(self):
        assert _key_name_to_code("space") == ecodes.KEY_SPACE

    def test_enter_key(self):
        assert _key_name_to_code("enter") == ecodes.KEY_ENTER

    def test_letter_e(self):
        assert _key_name_to_code("e") == ecodes.KEY_E

    def test_letter_a(self):
        assert _key_name_to_code("a") == ecodes.KEY_A

    def test_grave_alias(self):
        assert _key_name_to_code("grave") == ecodes.KEY_GRAVE

    def test_backtick_alias(self):
        assert _key_name_to_code("`") == ecodes.KEY_GRAVE

    def test_case_insensitive(self):
        assert _key_name_to_code("CTRL") == ecodes.KEY_LEFTCTRL
        assert _key_name_to_code("Shift") == ecodes.KEY_LEFTSHIFT

    def test_unknown_key_raises(self):
        with pytest.raises(ValueError, match="Unknown key name"):
            _key_name_to_code("nonexistentkey123")


# ── _normalize_modifier ──────────────────────────────────────────────────────


class TestNormalizeModifier:
    """Verify right-hand modifiers are mapped to left-hand equivalents."""

    def test_right_ctrl_to_left(self):
        assert _normalize_modifier(ecodes.KEY_RIGHTCTRL) == ecodes.KEY_LEFTCTRL

    def test_right_shift_to_left(self):
        assert _normalize_modifier(ecodes.KEY_RIGHTSHIFT) == ecodes.KEY_LEFTSHIFT

    def test_right_alt_to_left(self):
        assert _normalize_modifier(ecodes.KEY_RIGHTALT) == ecodes.KEY_LEFTALT

    def test_right_meta_to_left(self):
        assert _normalize_modifier(ecodes.KEY_RIGHTMETA) == ecodes.KEY_LEFTMETA

    def test_non_modifier_passes_through(self):
        assert _normalize_modifier(ecodes.KEY_A) == ecodes.KEY_A

    def test_left_ctrl_passes_through(self):
        assert _normalize_modifier(ecodes.KEY_LEFTCTRL) == ecodes.KEY_LEFTCTRL


# ── HotkeyCombination.parse ──────────────────────────────────────────────────


class TestHotkeyCombinationParse:
    """Verify hotkey string parsing."""

    def test_single_key_fn(self):
        combo = HotkeyCombination.parse("fn")
        assert combo.key == ecodes.KEY_FN
        assert combo.modifiers == frozenset()

    def test_ctrl_shift_e(self):
        combo = HotkeyCombination.parse("ctrl+shift+e")
        assert combo.key == ecodes.KEY_E
        assert combo.modifiers == frozenset({ecodes.KEY_LEFTCTRL, ecodes.KEY_LEFTSHIFT})

    def test_super_grave(self):
        combo = HotkeyCombination.parse("super+grave")
        assert combo.key == ecodes.KEY_GRAVE
        assert combo.modifiers == frozenset({ecodes.KEY_LEFTMETA})

    def test_case_insensitive_parse(self):
        combo = HotkeyCombination.parse("CTRL+SHIFT+E")
        assert combo.key == ecodes.KEY_E
        assert combo.modifiers == frozenset({ecodes.KEY_LEFTCTRL, ecodes.KEY_LEFTSHIFT})

    def test_empty_string_raises(self):
        with pytest.raises(ValueError, match="Empty hotkey string"):
            HotkeyCombination.parse("")

    def test_invalid_key_raises(self):
        with pytest.raises(ValueError, match="Unknown key name"):
            HotkeyCombination.parse("ctrl+nosuchkey")

    def test_repr(self):
        combo = HotkeyCombination.parse("ctrl+e")
        assert repr(combo) == "HotkeyCombination('ctrl+e')"

    def test_whitespace_tolerant(self):
        combo = HotkeyCombination.parse("ctrl + e")
        assert combo.key == ecodes.KEY_E
        assert combo.modifiers == frozenset({ecodes.KEY_LEFTCTRL})

    def test_right_modifier_normalized_in_combo(self):
        """rightctrl should be normalized to leftctrl in the modifiers set."""
        combo = HotkeyCombination.parse("rightctrl+a")
        assert ecodes.KEY_LEFTCTRL in combo.modifiers


# ── HotkeyDaemon construction ────────────────────────────────────────────────


class TestHotkeyDaemonConstruction:
    """Verify daemon construction and mode validation."""

    @pytest.mark.parametrize("mode", ["hold", "toggle", "auto", "vad-auto"])
    def test_valid_modes(self, mode):
        daemon, _, _ = _make_daemon(mode=mode)
        assert daemon._mode == mode

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Invalid mode"):
            HotkeyDaemon("fn", "invalid", MagicMock(), MagicMock())


# ── HotkeyDaemon start/stop lifecycle ────────────────────────────────────────


class TestHotkeyDaemonLifecycle:
    """Verify start/stop behaviour without running the main loop."""

    def test_start_creates_thread(self):
        daemon, _, _ = _make_daemon()
        with patch.object(daemon, "_run"):
            daemon.start()
            assert daemon._thread is not None
            daemon.stop(timeout=1.0)

    def test_stop_clears_thread(self):
        daemon, _, _ = _make_daemon()
        with patch.object(daemon, "_run"):
            daemon.start()
            daemon.stop(timeout=1.0)
            assert daemon._thread is None

    def test_alive_property(self):
        daemon, _, _ = _make_daemon()
        assert daemon.alive is False

    def test_double_start_is_safe(self):
        daemon, _, _ = _make_daemon()
        with patch.object(daemon, "_run"):
            daemon.start()
            daemon.start()  # should log warning but not crash
            daemon.stop(timeout=1.0)


# ── Hold mode ────────────────────────────────────────────────────────────────


class TestHoldMode:
    """Hold-to-talk: key down starts, key up stops."""

    def test_key_down_fires_start(self):
        daemon, on_start, on_stop = _make_daemon(hotkey="fn", mode="hold")
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
        on_start.assert_called_once()
        on_stop.assert_not_called()

    def test_key_up_fires_stop(self):
        daemon, on_start, on_stop = _make_daemon(hotkey="fn", mode="hold")
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 0))
        on_start.assert_called_once()
        on_stop.assert_called_once()

    def test_key_up_without_recording_no_stop(self):
        daemon, on_start, on_stop = _make_daemon(hotkey="fn", mode="hold")
        # Key up without prior key down that started recording
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 0))
        on_start.assert_not_called()
        on_stop.assert_not_called()

    def test_repeat_event_does_not_re_fire_start(self):
        daemon, on_start, _ = _make_daemon(hotkey="fn", mode="hold")
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
        # value=2 is autorepeat
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 2))
        # _fire_start guards against double-start
        on_start.assert_called_once()

    def test_non_ev_key_event_ignored(self):
        daemon, on_start, on_stop = _make_daemon(hotkey="fn", mode="hold")
        # type=3 is EV_ABS, should be ignored
        daemon._handle_event(_make_event(3, ecodes.KEY_FN, 1))
        on_start.assert_not_called()

    def test_wrong_key_ignored(self):
        daemon, on_start, on_stop = _make_daemon(hotkey="fn", mode="hold")
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_A, 1))
        on_start.assert_not_called()


# ── Toggle mode ──────────────────────────────────────────────────────────────


class TestToggleMode:
    """Toggle: first press starts, second press stops."""

    def test_first_down_starts(self):
        daemon, on_start, on_stop = _make_daemon(hotkey="fn", mode="toggle")
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
        on_start.assert_called_once()
        on_stop.assert_not_called()

    def test_second_down_stops(self):
        daemon, on_start, on_stop = _make_daemon(hotkey="fn", mode="toggle")
        # First press: start
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 0))
        # Second press: stop
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
        on_start.assert_called_once()
        on_stop.assert_called_once()

    def test_key_up_does_not_stop_in_toggle(self):
        """In toggle mode, key-up should NOT fire stop."""
        daemon, on_start, on_stop = _make_daemon(hotkey="fn", mode="toggle")
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 0))
        on_stop.assert_not_called()


# ── Modifier tracking ────────────────────────────────────────────────────────


class TestModifierTracking:
    """Verify that combos with modifiers require all modifiers to be held."""

    def test_combo_requires_modifier(self):
        daemon, on_start, _ = _make_daemon(hotkey="ctrl+e", mode="hold")
        # Press E without ctrl — should NOT start
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_E, 1))
        on_start.assert_not_called()

    def test_combo_with_modifier_held(self):
        daemon, on_start, _ = _make_daemon(hotkey="ctrl+e", mode="hold")
        # Hold ctrl, then press e
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_LEFTCTRL, 1))
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_E, 1))
        on_start.assert_called_once()

    def test_right_ctrl_satisfies_ctrl_modifier(self):
        daemon, on_start, _ = _make_daemon(hotkey="ctrl+e", mode="hold")
        # Right ctrl should be normalized and satisfy the "ctrl" modifier
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_RIGHTCTRL, 1))
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_E, 1))
        on_start.assert_called_once()

    def test_modifier_release_stops_recording_in_hold(self):
        daemon, on_start, on_stop = _make_daemon(hotkey="ctrl+e", mode="hold")
        # Hold ctrl + e
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_LEFTCTRL, 1))
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_E, 1))
        on_start.assert_called_once()
        # Release ctrl while e is still held — should fire stop
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_LEFTCTRL, 0))
        on_stop.assert_called_once()

    def test_two_modifiers_required(self):
        daemon, on_start, _ = _make_daemon(hotkey="ctrl+shift+e", mode="hold")
        # Only shift held, press e — should NOT start
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_LEFTSHIFT, 1))
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_E, 1))
        on_start.assert_not_called()

    def test_two_modifiers_both_held(self):
        daemon, on_start, _ = _make_daemon(hotkey="ctrl+shift+e", mode="hold")
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_LEFTCTRL, 1))
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_LEFTSHIFT, 1))
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_E, 1))
        on_start.assert_called_once()


# ── Auto mode ────────────────────────────────────────────────────────────────


class TestAutoMode:
    """Auto: hold > threshold = hold-to-talk; double-tap = toggle."""

    def test_hold_longer_than_threshold_stops_on_release(self):
        daemon, on_start, on_stop = _make_daemon(hotkey="fn", mode="auto")

        with patch("time.monotonic") as mock_mono:
            # Key down at t=0
            mock_mono.return_value = 0.0
            daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
            on_start.assert_called_once()

            # Key up at t=0.5 (> 0.3 threshold)
            mock_mono.return_value = 0.5
            daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 0))
            on_stop.assert_called_once()

    def test_single_short_tap_stops_recording(self):
        daemon, on_start, on_stop = _make_daemon(hotkey="fn", mode="auto")

        with patch("time.monotonic") as mock_mono:
            # Quick tap: down at t=0, up at t=0.1
            mock_mono.return_value = 0.0
            daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
            on_start.assert_called_once()

            mock_mono.return_value = 0.1
            daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 0))
            # Single tap with no previous tap — stops recording
            on_stop.assert_called_once()

    def test_double_tap_enters_toggle_mode(self):
        daemon, on_start, on_stop = _make_daemon(hotkey="fn", mode="auto")

        with patch("time.monotonic") as mock_mono:
            # First tap: down at t=0, up at t=0.1
            mock_mono.return_value = 0.0
            daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
            assert on_start.call_count == 1

            mock_mono.return_value = 0.1
            daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 0))
            assert on_stop.call_count == 1  # first tap stops

            # Second tap: down at t=0.2 (within 0.4 window), up at t=0.25
            mock_mono.return_value = 0.2
            daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
            assert on_start.call_count == 2  # starts again

            mock_mono.return_value = 0.25
            daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 0))
            # Should NOT stop — we're in toggle mode now
            assert on_stop.call_count == 1
            assert daemon._in_toggle_mode is True

    def test_third_tap_stops_toggle_mode(self):
        daemon, on_start, on_stop = _make_daemon(hotkey="fn", mode="auto")

        with patch("time.monotonic") as mock_mono:
            # First tap
            mock_mono.return_value = 0.0
            daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
            mock_mono.return_value = 0.1
            daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 0))

            # Second tap (double-tap)
            mock_mono.return_value = 0.2
            daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
            mock_mono.return_value = 0.25
            daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 0))
            assert daemon._in_toggle_mode is True

            # Third tap: should stop toggle recording
            mock_mono.return_value = 2.0
            daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
            assert on_stop.call_count == 2
            assert daemon._in_toggle_mode is False


# ── VAD-auto mode ────────────────────────────────────────────────────────────


class TestVadAutoMode:
    """vad-auto: press starts recording, stop is external."""

    def test_key_down_starts(self):
        daemon, on_start, on_stop = _make_daemon(hotkey="fn", mode="vad-auto")
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
        on_start.assert_called_once()

    def test_key_up_does_not_stop(self):
        daemon, on_start, on_stop = _make_daemon(hotkey="fn", mode="vad-auto")
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 0))
        on_stop.assert_not_called()

    def test_second_press_while_recording_no_double_start(self):
        daemon, on_start, _ = _make_daemon(hotkey="fn", mode="vad-auto")
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 0))
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
        on_start.assert_called_once()

    def test_notify_external_stop_resets_state(self):
        daemon, on_start, _ = _make_daemon(hotkey="fn", mode="vad-auto")
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
        on_start.assert_called_once()
        daemon.notify_external_stop()
        assert daemon._recording is False


# ── _fire_start / _fire_stop ─────────────────────────────────────────────────


class TestFireCallbacks:
    """Verify _fire_start and _fire_stop invoke callbacks correctly."""

    def test_fire_start_invokes_callback(self):
        daemon, on_start, _ = _make_daemon()
        daemon._fire_start()
        on_start.assert_called_once()
        assert daemon._recording is True

    def test_fire_start_idempotent(self):
        daemon, on_start, _ = _make_daemon()
        daemon._fire_start()
        daemon._fire_start()
        on_start.assert_called_once()

    def test_fire_stop_invokes_callback(self):
        daemon, _, on_stop = _make_daemon()
        daemon._fire_start()
        daemon._fire_stop()
        on_stop.assert_called_once()
        assert daemon._recording is False

    def test_fire_stop_idempotent(self):
        daemon, _, on_stop = _make_daemon()
        daemon._fire_stop()
        on_stop.assert_not_called()

    def test_fire_start_handles_callback_exception(self):
        on_start = MagicMock(side_effect=RuntimeError("boom"))
        on_stop = MagicMock()
        daemon = HotkeyDaemon("fn", "hold", on_start, on_stop)
        daemon._fire_start()
        # Recording should be reset to False after exception
        assert daemon._recording is False

    def test_fire_stop_handles_callback_exception(self):
        on_start = MagicMock()
        on_stop = MagicMock(side_effect=RuntimeError("boom"))
        daemon = HotkeyDaemon("fn", "hold", on_start, on_stop)
        daemon._fire_start()
        daemon._fire_stop()
        # Should not raise, recording should be False
        assert daemon._recording is False


# ── _find_input_devices ──────────────────────────────────────────────────────


class TestFindInputDevices:
    """Verify device discovery with mocked /dev/input."""

    def test_finds_keyboard_device(self):
        mock_dev = MagicMock()
        mock_dev.path = "/dev/input/event0"
        mock_dev.capabilities.return_value = {
            ecodes.EV_KEY: [ecodes.KEY_A, ecodes.KEY_ENTER],
        }

        with patch("linux_whisper.hotkey.Path") as mock_path_cls:
            mock_input_dir = MagicMock()
            mock_input_dir.glob.return_value = ["/dev/input/event0"]
            mock_path_cls.return_value = mock_input_dir

            with patch("linux_whisper.hotkey.InputDevice", return_value=mock_dev):
                devices = _find_input_devices()

        assert devices == [(mock_dev, False)]

    def test_skips_non_keyboard_device(self):
        mock_dev = MagicMock()
        mock_dev.path = "/dev/input/event0"
        # Device has EV_KEY but no common keyboard keys
        mock_dev.capabilities.return_value = {
            ecodes.EV_KEY: [116],  # KEY_POWER only
        }

        with patch("linux_whisper.hotkey.Path") as mock_path_cls:
            mock_input_dir = MagicMock()
            mock_input_dir.glob.return_value = ["/dev/input/event0"]
            mock_path_cls.return_value = mock_input_dir

            with patch("linux_whisper.hotkey.InputDevice", return_value=mock_dev):
                devices = _find_input_devices()

        assert len(devices) == 0
        mock_dev.close.assert_called_once()

    def test_skips_permission_error(self):
        with patch("linux_whisper.hotkey.Path") as mock_path_cls:
            mock_input_dir = MagicMock()
            mock_input_dir.glob.return_value = ["/dev/input/event0"]
            mock_path_cls.return_value = mock_input_dir

            with patch(
                "linux_whisper.hotkey.InputDevice",
                side_effect=PermissionError("no access"),
            ):
                devices = _find_input_devices()

        assert len(devices) == 0


    @staticmethod
    def _scan(*devs):
        with patch("linux_whisper.hotkey.Path") as mock_path_cls:
            mock_input_dir = MagicMock()
            mock_input_dir.glob.return_value = [d.path for d in devs]
            mock_path_cls.return_value = mock_input_dir
            with patch("linux_whisper.hotkey.InputDevice", side_effect=list(devs)):
                return _find_input_devices()

    @staticmethod
    def _dev(path, name, keys):
        dev = MagicMock()
        dev.path = path
        dev.name = name
        dev.capabilities.return_value = {ecodes.EV_KEY: keys}
        return dev

    def test_pointer_is_found_as_pointer(self):
        kbd = self._dev("/dev/input/event0", "kbd", [ecodes.KEY_A, ecodes.KEY_ENTER])
        mouse = self._dev("/dev/input/event1", "Logitech USB Optical Mouse", [ecodes.BTN_LEFT])
        assert self._scan(kbd, mouse) == [(kbd, False), (mouse, True)]

    def test_keyboard_with_mouse_buttons_is_a_keyboard(self):
        # Remapper virtual keyboards report both letters and BTN_LEFT.
        dev = self._dev("/dev/input/event0", "XWayKeyz", [ecodes.KEY_A, ecodes.BTN_LEFT])
        assert self._scan(dev) == [(dev, False)]

    def test_ydotool_device_is_skipped(self):
        dev = self._dev("/dev/input/event20", "ydotool virtual device", [ecodes.KEY_A])
        assert self._scan(dev) == []
        dev.close.assert_called_once()


# ── input_generation: "has the user done anything since?" ───────────────────


class TestInputGeneration:
    """The counter advances on user input, never on the hotkey or our own typing."""

    @pytest.mark.parametrize(
        ("hotkey", "events", "expected"),
        [
            # Ordinary key press.
            ("fn", [(ecodes.KEY_A, 1)], 1),
            ("fn", [(ecodes.KEY_ENTER, 1), (ecodes.KEY_ENTER, 0)], 1),
            # Release and autorepeat do not count again.
            ("fn", [(ecodes.KEY_A, 1), (ecodes.KEY_A, 2), (ecodes.KEY_A, 2), (ecodes.KEY_A, 0)], 1),
            # The hotkey's principal key does not count.
            ("fn", [(ecodes.KEY_FN, 1), (ecodes.KEY_FN, 0)], 0),
            # Modifiers alone do not count; the hotkey combo does not count.
            ("ctrl+shift+e", [
                (ecodes.KEY_LEFTCTRL, 1), (ecodes.KEY_LEFTSHIFT, 1), (ecodes.KEY_E, 1),
                (ecodes.KEY_E, 0), (ecodes.KEY_LEFTSHIFT, 0), (ecodes.KEY_LEFTCTRL, 0),
            ], 0),
            ("fn", [(ecodes.KEY_RIGHTALT, 1), (ecodes.KEY_RIGHTALT, 0)], 0),
            # The principal key without its modifiers is ordinary typing.
            ("ctrl+e", [(ecodes.KEY_E, 1), (ecodes.KEY_E, 0)], 1),
            ("ctrl+e", [(ecodes.KEY_LEFTCTRL, 1), (ecodes.KEY_E, 1), (ecodes.KEY_E, 0)], 0),
            # A shortcut counts once, for its non-modifier key.
            ("fn", [(ecodes.KEY_LEFTCTRL, 1), (ecodes.KEY_V, 1), (ecodes.KEY_V, 0)], 1),
            # A remapper's virtual keyboard re-emits mouse buttons as keys.
            ("fn", [(ecodes.BTN_LEFT, 1), (ecodes.BTN_LEFT, 0)], 1),
        ],
    )
    def test_keyboard_events(self, hotkey, events, expected):
        daemon, _, _ = _make_daemon(hotkey, "hold")
        for code, value in events:
            daemon._handle_event(_make_event(ecodes.EV_KEY, code, value))
        assert daemon.input_generation == expected

    def test_non_key_events_do_not_count(self):
        daemon, _, _ = _make_daemon()
        daemon._handle_event(_make_event(0, 0, 0))  # EV_SYN
        daemon._handle_event(_make_event(2, 0, 5))  # EV_REL
        assert daemon.input_generation == 0

    def test_hotkey_still_fires(self):
        daemon, on_start, on_stop = _make_daemon("fn", "hold")
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
        daemon._handle_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 0))
        on_start.assert_called_once()
        on_stop.assert_called_once()

    @pytest.mark.parametrize(
        ("code", "value", "expected"),
        [
            (ecodes.BTN_LEFT, 1, 1),
            (ecodes.BTN_RIGHT, 1, 1),
            (ecodes.BTN_MIDDLE, 1, 1),
            (ecodes.BTN_LEFT, 0, 0),
            (ecodes.BTN_LEFT, 2, 0),
            (0x113, 1, 1),  # BTN_SIDE: back/forward navigates, so it counts too
            (0x113, 0, 0),
        ],
    )
    def test_pointer_buttons(self, code, value, expected):
        daemon, _, _ = _make_daemon()
        daemon._handle_pointer_event(_make_event(ecodes.EV_KEY, code, value))
        assert daemon.input_generation == expected

    def test_pointer_motion_does_not_count(self):
        daemon, _, _ = _make_daemon()
        daemon._handle_pointer_event(_make_event(2, 0, 5))  # EV_REL
        assert daemon.input_generation == 0

    def test_pointer_never_triggers_the_hotkey(self):
        # Even a pointer that reports the hotkey's code (some mice expose extra
        # keys) only feeds the counter.
        daemon, on_start, on_stop = _make_daemon("fn", "hold")
        daemon._handle_pointer_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1))
        daemon._handle_pointer_event(_make_event(ecodes.EV_KEY, ecodes.KEY_FN, 0))
        on_start.assert_not_called()
        on_stop.assert_not_called()


class TestRunRoutesPointerEvents:
    """_run sends pointer events to the counter and keyboard events to the hotkey."""

    def test_routing(self, monkeypatch):
        import linux_whisper.hotkey as hk

        class _Dev:
            def __init__(self, path, fd, events):
                self.path, self.fd, self._events = path, fd, events
                self.name, self.phys, self.uniq = path, "", ""

            def read(self):
                events, self._events = self._events, []
                return events

            def close(self):
                pass

        kbd = _Dev("/dev/input/event0", 10, [
            _make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1),
            _make_event(ecodes.EV_KEY, ecodes.KEY_A, 1),
        ])
        mouse = _Dev("/dev/input/event1", 11, [
            _make_event(ecodes.EV_KEY, ecodes.KEY_FN, 1),
            _make_event(ecodes.EV_KEY, ecodes.BTN_LEFT, 1),
        ])
        daemon, on_start, _ = _make_daemon("fn", "hold")
        monkeypatch.setattr(hk, "_find_input_devices", lambda: [(kbd, False), (mouse, True)])

        def fake_select(fds, *_args):
            if not kbd._events and not mouse._events:
                daemon._stop_event.set()
            return [kbd.fd, mouse.fd], [], []

        monkeypatch.setattr(hk.select, "select", fake_select)
        daemon._run()

        on_start.assert_called_once()  # from the keyboard's fn, not the mouse's
        # Keyboard KEY_A, plus both mouse presses: any pointer button counts.
        assert daemon.input_generation == 3


class TestRescanTracksPointers:
    def test_pointer_paths_follow_the_scan(self, monkeypatch):
        import linux_whisper.hotkey as hk

        kbd = _FakeDevice("/dev/input/event0", fd_ino=1)
        mouse = _FakeDevice("/dev/input/event1", name="mouse", fd_ino=2)
        monkeypatch.setattr(hk, "_find_input_devices", lambda: [(kbd, False), (mouse, True)])
        _patch_inodes(monkeypatch, [kbd, mouse])
        current: dict = {}
        pointers = {"/dev/input/event9"}
        hk.HotkeyDaemon._rescan_devices(current, pointers)
        assert set(current) == {"/dev/input/event0", "/dev/input/event1"}
        assert pointers == {"/dev/input/event1"}


# ── Device rescan: stale-handle recovery ───────────────────────────────────


class _FakeDevice:
    """Minimal InputDevice stand-in for rescan tests.

    ``fd_ino`` is the inode the held descriptor refers to; ``node_ino`` is the
    inode currently at ``path``. They differ exactly when the device has been
    destroyed and recreated at the same path — the case that broke the daemon.
    """

    def __init__(self, path, name="kbd", phys="usb-1", uniq="", fd_ino=1, node_ino=None):
        self.path = path
        self.name = name
        self.phys = phys
        self.uniq = uniq
        self.fd = fd_ino  # stand-in; patched fstat/stat key off this
        self.fd_ino = fd_ino
        self.node_ino = fd_ino if node_ino is None else node_ino
        self.closed = False

    def close(self):
        self.closed = True


def _patch_inodes(monkeypatch, devices):
    """Route os.fstat/os.stat to the fake devices' inode bookkeeping."""
    import os as _os

    import linux_whisper.hotkey as hk

    by_fd = {d.fd: d for d in devices}
    # Last writer wins, mirroring devtmpfs: the newest node is what `path` resolves to.
    by_path = {}
    for d in devices:
        by_path[d.path] = d

    class _St:
        def __init__(self, ino):
            self.st_ino = ino

    def fake_fstat(fd):
        dev = by_fd.get(fd)
        if dev is None:
            raise OSError(9, "Bad file descriptor")
        return _St(dev.fd_ino)

    def fake_stat(path):
        dev = by_path.get(path)
        if dev is None:
            raise OSError(2, "No such file or directory")
        return _St(dev.node_ino)

    # Replace `os` for the hotkey module only: pytest itself calls os.fstat during a test.
    class _FakeOs:
        fstat = staticmethod(fake_fstat)
        stat = staticmethod(fake_stat)

        def __getattr__(self, name):
            return getattr(_os, name)

    monkeypatch.setattr(hk, "os", _FakeOs())


class TestRescanStaleHandles:
    """A device recreated at the same path must replace the tracked handle.

    Bluetooth keyboards and key-remapper virtual devices are destroyed and
    recreated at the *same* /dev/input/eventN number. Keying only on path meant
    the replacement looked already-tracked, the fresh handle was discarded, and
    a dead one was kept forever — the hotkey stopped working with no error and
    no recovery short of a restart.
    """

    @staticmethod
    def _rescan(current, found, monkeypatch):
        import linux_whisper.hotkey as hk

        monkeypatch.setattr(hk, "_find_input_devices", lambda: [(d, False) for d in found])
        _patch_inodes(monkeypatch, list(current.values()) + list(found))
        hk.HotkeyDaemon._rescan_devices(current)

    def test_dead_handle_at_same_path_is_replaced(self, monkeypatch):
        # Held fd points at inode 1; the node at that path is now inode 2.
        dead = _FakeDevice("/dev/input/event6", fd_ino=1, node_ino=2)
        fresh = _FakeDevice("/dev/input/event6", fd_ino=2, node_ino=2)
        current = {"/dev/input/event6": dead}

        self._rescan(current, [fresh], monkeypatch)

        assert current["/dev/input/event6"] is fresh
        assert dead.closed is True
        assert fresh.closed is False

    def test_live_handle_at_same_path_is_kept(self, monkeypatch):
        existing = _FakeDevice("/dev/input/event6", fd_ino=7)
        duplicate = _FakeDevice("/dev/input/event6", fd_ino=7)
        current = {"/dev/input/event6": existing}

        self._rescan(current, [duplicate], monkeypatch)

        # The duplicate handle must be closed, not leaked.
        assert current["/dev/input/event6"] is existing
        assert duplicate.closed is True
        assert existing.closed is False

    def test_different_device_at_same_path_is_replaced(self, monkeypatch):
        # Same path, still "alive", but a different device entirely.
        old = _FakeDevice("/dev/input/event17", name="XWayKeyz (virtual) Keyboard", fd_ino=3)
        new = _FakeDevice(
            "/dev/input/event17", name="XWayKeyz (virtual) paste-injection", fd_ino=3
        )
        current = {"/dev/input/event17": old}

        self._rescan(current, [new], monkeypatch)

        assert current["/dev/input/event17"] is new
        assert old.closed is True

    def test_new_device_is_tracked(self, monkeypatch):
        fresh = _FakeDevice("/dev/input/event20")
        current = {}
        self._rescan(current, [fresh], monkeypatch)
        assert current["/dev/input/event20"] is fresh

    def test_vanished_device_is_dropped_and_closed(self, monkeypatch):
        gone = _FakeDevice("/dev/input/event20")
        current = {"/dev/input/event20": gone}
        self._rescan(current, [], monkeypatch)
        assert current == {}
        assert gone.closed is True

    def test_duplicate_paths_in_one_scan_do_not_leak(self, monkeypatch):
        a = _FakeDevice("/dev/input/event6", fd_ino=5)
        b = _FakeDevice("/dev/input/event6", fd_ino=5)
        current = {}
        self._rescan(current, [a, b], monkeypatch)
        assert len(current) == 1
        assert b.closed is True or a.closed is True

    def test_rescan_survives_a_device_that_raises_on_close(self, monkeypatch):
        class Nasty(_FakeDevice):
            def close(self):
                raise OSError("already gone")

        dead = Nasty("/dev/input/event6", fd_ino=1, node_ino=2)
        fresh = _FakeDevice("/dev/input/event6", fd_ino=2, node_ino=2)
        current = {"/dev/input/event6": dead}

        self._rescan(current, [fresh], monkeypatch)  # must not raise
        assert current["/dev/input/event6"] is fresh


class TestHandleFreshness:
    """An ioctl probe cannot detect this — the stale fd keeps answering."""

    def test_current_handle(self, monkeypatch):
        from linux_whisper.hotkey import HotkeyDaemon

        dev = _FakeDevice("/dev/input/event6", fd_ino=4)
        _patch_inodes(monkeypatch, [dev])
        assert HotkeyDaemon._handle_is_current(dev) is True

    def test_replaced_node_is_detected(self, monkeypatch):
        from linux_whisper.hotkey import HotkeyDaemon

        dev = _FakeDevice("/dev/input/event6", fd_ino=4, node_ino=9)
        _patch_inodes(monkeypatch, [dev])
        assert HotkeyDaemon._handle_is_current(dev) is False

    def test_vanished_node_is_detected(self, monkeypatch):
        import linux_whisper.hotkey as hk
        from linux_whisper.hotkey import HotkeyDaemon

        dev = _FakeDevice("/dev/input/event6", fd_ino=4)
        _patch_inodes(monkeypatch, [dev])
        monkeypatch.setattr(
            hk.os, "stat", lambda p: (_ for _ in ()).throw(OSError(2, "gone"))
        )
        assert HotkeyDaemon._handle_is_current(dev) is False

    def test_identity_uses_name_phys_uniq(self):
        from linux_whisper.hotkey import HotkeyDaemon

        a = _FakeDevice("/dev/input/event6", name="kbd", phys="usb-1", uniq="AA")
        b = _FakeDevice("/dev/input/event6", name="kbd", phys="usb-1", uniq="BB")
        assert HotkeyDaemon._device_identity(a) != HotkeyDaemon._device_identity(b)


# ── SYN_DROPPED recovery ───────────────────────────────────────────────────


class _SynDev:
    """Keyboard stand-in that replays queued reads and reports a key state."""

    def __init__(self, path, fd, reads=(), active=()):
        self.path, self.fd = path, fd
        self.name, self.phys, self.uniq = path, "", ""
        self._reads = [list(r) for r in reads]
        self.active = list(active)
        self.active_calls = 0

    def read(self):
        return self._reads.pop(0) if self._reads else []

    def active_keys(self):
        self.active_calls += 1
        return list(self.active)

    def close(self):
        pass


def _syn(code):
    return _make_event(ecodes.EV_SYN, code, 0)


def _key(code, value):
    return _make_event(ecodes.EV_KEY, code, value)


_DROPPED = _syn(ecodes.SYN_DROPPED)
_REPORT = _syn(ecodes.SYN_REPORT)


def _run_until_drained(daemon, monkeypatch, keyboards=(), pointers=()):
    import linux_whisper.hotkey as hk

    devs = list(keyboards) + list(pointers)
    monkeypatch.setattr(
        hk,
        "_find_input_devices",
        lambda: [(d, False) for d in keyboards] + [(d, True) for d in pointers],
    )

    def fake_select(fds, *_args):
        if not any(d._reads for d in devs):
            daemon._stop_event.set()
        return [d.fd for d in devs if d._reads], [], []

    monkeypatch.setattr(hk.select, "select", fake_select)
    daemon._run()


class TestSynDroppedRecovery:
    """A hotkey release lost to a kernel buffer overflow must not leave recording stuck."""

    @pytest.mark.parametrize("mode", ["hold", "auto"])
    def test_lost_release_stops_recording(self, mode, monkeypatch):
        daemon, on_start, on_stop = _make_daemon("fn", mode)
        now = [100.0]
        monkeypatch.setattr("linux_whisper.hotkey.time.monotonic", lambda: now[0])
        daemon._handle_event(_key(ecodes.KEY_FN, 1))
        on_start.assert_called_once()
        now[0] = 130.0  # the start callback blocked this thread for 30 s
        # The release and later typing overflowed the buffer while blocked.
        kbd = _SynDev(
            "/dev/input/event0", 10, reads=[[_DROPPED, _key(ecodes.KEY_A, 0), _REPORT]]
        )
        _run_until_drained(daemon, monkeypatch, [kbd])
        on_stop.assert_called_once()
        assert daemon._recording is False
        assert daemon._principal_held is False

    def test_key_still_held_keeps_recording(self, monkeypatch):
        daemon, on_start, on_stop = _make_daemon("fn", "hold")
        daemon._handle_event(_key(ecodes.KEY_FN, 1))
        kbd = _SynDev("/dev/input/event0", 10, reads=[[_DROPPED, _REPORT]], active=[ecodes.KEY_FN])
        _run_until_drained(daemon, monkeypatch, [kbd])
        on_stop.assert_not_called()
        assert daemon._recording is True

    def test_key_held_on_another_keyboard_keeps_recording(self, monkeypatch):
        daemon, _, on_stop = _make_daemon("fn", "hold")
        daemon._handle_event(_key(ecodes.KEY_FN, 1))
        dropped = _SynDev("/dev/input/event0", 10, reads=[[_DROPPED, _REPORT]], active=[])
        holding = _SynDev("/dev/input/event1", 11, active=[ecodes.KEY_FN])
        _run_until_drained(daemon, monkeypatch, [dropped, holding])
        on_stop.assert_not_called()

    def test_events_before_report_are_discarded(self, monkeypatch):
        daemon, on_start, _ = _make_daemon("fn", "hold")
        kbd = _SynDev(
            "/dev/input/event0",
            10,
            reads=[[_DROPPED, _key(ecodes.KEY_FN, 1), _key(ecodes.KEY_A, 1), _REPORT]],
            active=[],
        )
        _run_until_drained(daemon, monkeypatch, [kbd])
        on_start.assert_not_called()
        assert daemon.input_generation == 1  # the drop, not each discarded press

    def test_discarding_spans_reads_and_ends_at_report(self, monkeypatch):
        daemon, on_start, _ = _make_daemon("fn", "hold")
        kbd = _SynDev(
            "/dev/input/event0",
            10,
            reads=[
                [_DROPPED, _key(ecodes.KEY_A, 1)],
                [_key(ecodes.KEY_B, 1), _REPORT, _key(ecodes.KEY_FN, 1), _REPORT],
            ],
            active=[],
        )
        _run_until_drained(daemon, monkeypatch, [kbd])
        assert kbd.active_calls == 1
        on_start.assert_called_once()  # the press after the report is real
        assert daemon.input_generation == 1

    def test_missed_press_never_starts_recording(self, monkeypatch):
        daemon, on_start, on_stop = _make_daemon("fn", "hold")
        kbd = _SynDev(
            "/dev/input/event0",
            10,
            reads=[[_DROPPED, _REPORT], [_key(ecodes.KEY_FN, 0), _REPORT]],
            active=[ecodes.KEY_FN],
        )
        _run_until_drained(daemon, monkeypatch, [kbd])
        on_start.assert_not_called()
        on_stop.assert_not_called()

    def test_double_tap_toggle_survives_resync(self, monkeypatch):
        daemon, _, on_stop = _make_daemon("fn", "auto")
        daemon._recording = True
        daemon._in_toggle_mode = True
        daemon._principal_held = True
        kbd = _SynDev("/dev/input/event0", 10, reads=[[_DROPPED, _REPORT]], active=[])
        _run_until_drained(daemon, monkeypatch, [kbd])
        on_stop.assert_not_called()
        assert daemon._recording is True

    def test_toggle_mode_ignores_lost_release(self, monkeypatch):
        daemon, _, on_stop = _make_daemon("fn", "toggle")
        daemon._handle_event(_key(ecodes.KEY_FN, 1))
        kbd = _SynDev("/dev/input/event0", 10, reads=[[_DROPPED, _REPORT]], active=[])
        _run_until_drained(daemon, monkeypatch, [kbd])
        on_stop.assert_not_called()
        assert daemon._recording is True

    def test_lost_modifier_release_stops_combo(self, monkeypatch):
        daemon, on_start, on_stop = _make_daemon("ctrl+e", "hold")
        daemon._handle_event(_key(ecodes.KEY_LEFTCTRL, 1))
        daemon._handle_event(_key(ecodes.KEY_E, 1))
        on_start.assert_called_once()
        kbd = _SynDev(
            "/dev/input/event0", 10, reads=[[_DROPPED, _REPORT]], active=[ecodes.KEY_E]
        )
        _run_until_drained(daemon, monkeypatch, [kbd])
        on_stop.assert_called_once()
        assert daemon._held_modifiers == set()

    def test_right_modifier_counts_as_held(self, monkeypatch):
        daemon, _, on_stop = _make_daemon("ctrl+e", "hold")
        daemon._handle_event(_key(ecodes.KEY_LEFTCTRL, 1))
        daemon._handle_event(_key(ecodes.KEY_E, 1))
        kbd = _SynDev(
            "/dev/input/event0",
            10,
            reads=[[_DROPPED, _REPORT]],
            active=[ecodes.KEY_RIGHTCTRL, ecodes.KEY_E],
        )
        _run_until_drained(daemon, monkeypatch, [kbd])
        on_stop.assert_not_called()
        assert daemon._held_modifiers == {ecodes.KEY_LEFTCTRL}

    def test_pointer_drop_does_not_resync(self, monkeypatch):
        daemon, _, on_stop = _make_daemon("fn", "hold")
        daemon._handle_event(_key(ecodes.KEY_FN, 1))
        kbd = _SynDev("/dev/input/event0", 10, active=[])
        mouse = _SynDev(
            "/dev/input/event1", 11, reads=[[_DROPPED, _key(ecodes.BTN_LEFT, 1), _REPORT]]
        )
        _run_until_drained(daemon, monkeypatch, [kbd], [mouse])
        assert kbd.active_calls == 0
        on_stop.assert_not_called()
        assert daemon.input_generation == 1

    def test_unreadable_keyboard_is_skipped(self, monkeypatch):
        daemon, _, on_stop = _make_daemon("fn", "hold")
        daemon._handle_event(_key(ecodes.KEY_FN, 1))

        class _Gone(_SynDev):
            def active_keys(self):
                raise OSError("gone")

        kbd = _SynDev("/dev/input/event0", 10, reads=[[_DROPPED, _REPORT]], active=[])
        _run_until_drained(daemon, monkeypatch, [kbd, _Gone("/dev/input/event1", 11)])
        on_stop.assert_called_once()

    def test_report_without_drop_does_nothing(self, monkeypatch):
        daemon, _, on_stop = _make_daemon("fn", "hold")
        daemon._handle_event(_key(ecodes.KEY_FN, 1))
        kbd = _SynDev("/dev/input/event0", 10, reads=[[_REPORT, _REPORT]], active=[])
        _run_until_drained(daemon, monkeypatch, [kbd])
        assert kbd.active_calls == 0
        on_stop.assert_not_called()

    def test_repeated_drops_count_once_until_report(self, monkeypatch):
        daemon, _, _ = _make_daemon("fn", "hold")
        kbd = _SynDev("/dev/input/event0", 10, reads=[[_DROPPED, _DROPPED, _REPORT]], active=[])
        _run_until_drained(daemon, monkeypatch, [kbd])
        assert daemon.input_generation == 1

    def test_replaced_device_does_not_inherit_discarding(self, monkeypatch):
        import linux_whisper.hotkey as hk

        daemon, on_start, _ = _make_daemon("fn", "hold")
        old = _SynDev("/dev/input/event0", 10, reads=[[_DROPPED]], active=[])
        new = _SynDev("/dev/input/event0", 11, reads=[[_key(ecodes.KEY_FN, 1), _REPORT]])
        scans = iter([[(old, False)], [(new, False)]])
        current = {"devs": [old]}

        def fake_rescan(devices, pointer_paths):
            found = next(scans, None)
            if found is not None:
                devices.clear()
                devices.update({d.path: d for d, _ in found})
                current["devs"] = [d for d, _ in found]

        monkeypatch.setattr(daemon, "_rescan_devices", fake_rescan)
        monkeypatch.setattr(hk, "_DEVICE_POLL_INTERVAL", 0.0)

        def fake_select(fds, *_args):
            devs = current["devs"]
            if not any(d._reads for d in devs) and not old._reads:
                daemon._stop_event.set()
            return [d.fd for d in devs if d._reads], [], []

        monkeypatch.setattr(hk.select, "select", fake_select)
        daemon._run()
        on_start.assert_called_once()  # the new device's press is not discarded
        assert new.active_calls == 0
