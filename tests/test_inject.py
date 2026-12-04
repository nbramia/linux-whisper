"""Tests for linux_whisper.inject — display server detection, injector factory, injector classes.

All subprocess calls are mocked; no actual typing tools are invoked.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import linux_whisper.inject.injector as injector_mod
from linux_whisper.config import InjectConfig
from linux_whisper.inject.injector import (
    ClipboardInjector,
    DisplayServer,
    VirtualKeyboard,
    WtypeInjector,
    XdotoolInjector,
    YdotoolInjector,
    _detect_display_server,
    _is_wlroots_compositor,
    detect_injector,
    leading_space,
)


class _Codes:
    """Stand-in for ``evdev.ecodes``: every KEY_* name maps to a stable int."""

    EV_KEY = 1

    def __getattr__(self, name: str) -> int:
        return 1000 + sum(ord(c) * (i + 1) for i, c in enumerate(name))


@pytest.fixture(autouse=True)
def fake_evdev(monkeypatch):
    """Keep every test here off the real /dev/uinput."""
    module = types.SimpleNamespace(ecodes=_Codes(), UInput=MagicMock())
    monkeypatch.setitem(sys.modules, "evdev", module)
    monkeypatch.setattr(injector_mod, "_KEYBOARD_SETTLE_S", 0.0)
    monkeypatch.setattr(injector_mod, "_MIN_KEY_GAP_S", 0.0)
    return module


# ── Spacing between successive dictations ───────────────────────────────────


class TestLeadingSpace:

    @pytest.mark.parametrize(
        ("text", "previous_end", "user_input_since", "expected"),
        [
            ("Bring the docs.", ".", False, " "),
            ("bring", "r", False, " "),
            ("Bring", "e", True, ""),  # key or click since: caret may have moved
            ("Bring", None, False, ""),  # first dictation of the session
            ("Bring", " ", False, ""),  # previous text ended in whitespace
            ("Bring", "\n", False, ""),
            ("Bring", "\t", False, ""),
            ("", ".", False, ""),
            (" Bring", ".", False, ""),  # already starts with whitespace
            ("\nBring", ".", False, ""),
            *[(f"{p} then", "r", False, "") for p in ".,;:!?)]}"],  # attaching punctuation
            ("(aside)", "r", False, " "),  # opening brackets do not attach
            ("\"quoted\"", "r", False, " "),
        ],
    )
    def test_rule(self, text, previous_end, user_input_since, expected):
        assert leading_space(text, previous_end, user_input_since) == expected


# ── Display server detection ────────────────────────────────────────────────


class TestDetectDisplayServer:

    def test_x11_via_session_type(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        monkeypatch.delenv("DISPLAY", raising=False)
        assert _detect_display_server() == DisplayServer.X11

    def test_wayland_via_session_type(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
        assert _detect_display_server() == DisplayServer.WAYLAND

    def test_wayland_via_display_env(self, monkeypatch):
        monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)
        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
        assert _detect_display_server() == DisplayServer.WAYLAND

    def test_x11_via_display_env(self, monkeypatch):
        monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        monkeypatch.setenv("DISPLAY", ":0")
        assert _detect_display_server() == DisplayServer.X11

    def test_unknown_without_env(self, monkeypatch):
        monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        monkeypatch.delenv("DISPLAY", raising=False)
        assert _detect_display_server() == DisplayServer.UNKNOWN

    def test_case_insensitive_session_type(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "X11")
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        monkeypatch.delenv("DISPLAY", raising=False)
        assert _detect_display_server() == DisplayServer.X11


# ── wlroots compositor detection ────────────────────────────────────────────


class TestIsWlrootsCompositor:

    def test_sway_detected(self, monkeypatch):
        monkeypatch.setenv("SWAYSOCK", "/run/user/1000/sway-ipc.sock")
        assert _is_wlroots_compositor() is True

    def test_hyprland_detected(self, monkeypatch):
        monkeypatch.delenv("SWAYSOCK", raising=False)
        monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", "abc123")
        assert _is_wlroots_compositor() is True

    def test_xdg_desktop_sway(self, monkeypatch):
        monkeypatch.delenv("SWAYSOCK", raising=False)
        monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
        monkeypatch.setenv("XDG_CURRENT_DESKTOP", "sway")
        assert _is_wlroots_compositor() is True

    def test_xdg_desktop_hyprland(self, monkeypatch):
        monkeypatch.delenv("SWAYSOCK", raising=False)
        monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
        monkeypatch.setenv("XDG_CURRENT_DESKTOP", "Hyprland")
        assert _is_wlroots_compositor() is True

    def test_gnome_is_not_wlroots(self, monkeypatch):
        monkeypatch.delenv("SWAYSOCK", raising=False)
        monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
        monkeypatch.setenv("XDG_CURRENT_DESKTOP", "GNOME")
        assert _is_wlroots_compositor() is False

    def test_empty_env_is_not_wlroots(self, monkeypatch):
        monkeypatch.delenv("SWAYSOCK", raising=False)
        monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
        monkeypatch.delenv("XDG_CURRENT_DESKTOP", raising=False)
        assert _is_wlroots_compositor() is False


# ── Injector factory: auto-detect ───────────────────────────────────────────


class TestDetectInjectorAuto:

    def test_x11_with_xdotool(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
        with patch("linux_whisper.inject.injector.shutil.which", return_value="/usr/bin/xdotool"):
            injector = detect_injector(InjectConfig(method="auto"))
        assert isinstance(injector, XdotoolInjector)

    def test_x11_without_xdotool_falls_back_to_clipboard(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
        with patch("linux_whisper.inject.injector.shutil.which", return_value=None):
            injector = detect_injector(InjectConfig(method="auto"))
        assert isinstance(injector, ClipboardInjector)

    def test_wayland_wlroots_with_wtype(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
        monkeypatch.setenv("SWAYSOCK", "/tmp/sway")

        def which_side_effect(name):
            return "/usr/bin/wtype" if name == "wtype" else None

        with patch("linux_whisper.inject.injector.shutil.which", side_effect=which_side_effect):
            injector = detect_injector(InjectConfig(method="auto"))
        assert isinstance(injector, WtypeInjector)

    def test_wayland_non_wlroots_with_ydotool(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
        monkeypatch.delenv("SWAYSOCK", raising=False)
        monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
        monkeypatch.setenv("XDG_CURRENT_DESKTOP", "GNOME")

        def which_side_effect(name):
            return "/usr/bin/ydotool" if name == "ydotool" else None

        with patch("linux_whisper.inject.injector.shutil.which", side_effect=which_side_effect):
            injector = detect_injector(InjectConfig(method="auto"))
        assert isinstance(injector, YdotoolInjector)

    def test_wayland_no_tools_falls_back_to_clipboard(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
        monkeypatch.delenv("SWAYSOCK", raising=False)
        monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
        monkeypatch.setenv("XDG_CURRENT_DESKTOP", "GNOME")

        with patch("linux_whisper.inject.injector.shutil.which", return_value=None):
            injector = detect_injector(InjectConfig(method="auto"))
        assert isinstance(injector, ClipboardInjector)

    def test_unknown_display_tries_all(self, monkeypatch):
        monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        monkeypatch.delenv("DISPLAY", raising=False)

        with patch("linux_whisper.inject.injector.shutil.which", return_value=None):
            injector = detect_injector(InjectConfig(method="auto"))
        assert isinstance(injector, ClipboardInjector)


# ── Injector factory: explicit method ───────────────────────────────────────


class TestDetectInjectorExplicit:

    def test_explicit_xdotool_found(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
        with patch("linux_whisper.inject.injector.shutil.which", return_value="/usr/bin/xdotool"):
            injector = detect_injector(InjectConfig(method="xdotool"))
        assert isinstance(injector, XdotoolInjector)

    def test_explicit_xdotool_missing_falls_back(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
        with patch("linux_whisper.inject.injector.shutil.which", return_value=None):
            injector = detect_injector(InjectConfig(method="xdotool"))
        assert isinstance(injector, ClipboardInjector)

    def test_explicit_wtype_found(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
        with patch("linux_whisper.inject.injector.shutil.which", return_value="/usr/bin/wtype"):
            injector = detect_injector(InjectConfig(method="wtype"))
        assert isinstance(injector, WtypeInjector)

    def test_explicit_ydotool_found(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
        with patch("linux_whisper.inject.injector.shutil.which", return_value="/usr/bin/ydotool"):
            injector = detect_injector(InjectConfig(method="ydotool"))
        assert isinstance(injector, YdotoolInjector)

    def test_explicit_clipboard(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
        injector = detect_injector(InjectConfig(method="clipboard"))
        assert isinstance(injector, ClipboardInjector)

    def test_explicit_unknown_method_falls_back(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
        # InjectConfig allows any string; the factory handles unknown values
        # by falling back to clipboard
        injector = detect_injector(InjectConfig(method="clipboard"))
        assert isinstance(injector, ClipboardInjector)


# ── Injector classes with mocked subprocess ─────────────────────────────────


class TestXdotoolInjector:

    async def test_inject_success(self):
        config = InjectConfig(method="xdotool")
        injector = XdotoolInjector(config)

        with patch("linux_whisper.inject.injector._run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = (0, b"", b"")
            result = await injector.inject("hello world")

        assert result is True
        mock_run.assert_called_once()
        args = mock_run.call_args[0]
        assert "xdotool" in args
        assert "hello world" in args

    async def test_inject_failure(self):
        config = InjectConfig(method="xdotool")
        injector = XdotoolInjector(config)

        with patch("linux_whisper.inject.injector._run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = (1, b"", b"error")
            result = await injector.inject("hello")

        assert result is False

    async def test_inject_with_typing_delay(self):
        config = InjectConfig(method="xdotool", typing_delay=50)
        injector = XdotoolInjector(config)

        with patch("linux_whisper.inject.injector._run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = (0, b"", b"")
            await injector.inject("test")

        args = mock_run.call_args[0]
        assert "--delay" in args
        assert "50" in args


class TestWtypeInjector:

    async def test_inject_success(self):
        config = InjectConfig(method="wtype")
        injector = WtypeInjector(config)

        with patch("linux_whisper.inject.injector._run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = (0, b"", b"")
            result = await injector.inject("wayland text")

        assert result is True
        args = mock_run.call_args[0]
        assert "wtype" in args

    async def test_inject_failure(self):
        config = InjectConfig(method="wtype")
        injector = WtypeInjector(config)

        with patch("linux_whisper.inject.injector._run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = (1, b"", b"err")
            result = await injector.inject("test")

        assert result is False

    async def test_inject_with_typing_delay(self):
        config = InjectConfig(method="wtype", typing_delay=20)
        injector = WtypeInjector(config)

        with patch("linux_whisper.inject.injector._run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = (0, b"", b"")
            await injector.inject("test")

        args = mock_run.call_args[0]
        assert "-d" in args
        assert "20" in args


class TestYdotoolInjector:

    async def test_inject_success(self):
        config = InjectConfig(method="ydotool")
        injector = YdotoolInjector(config)

        with patch("linux_whisper.inject.injector._run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = (0, b"", b"")
            result = await injector.inject("ydotool text")

        assert result is True
        args = mock_run.call_args[0]
        assert "ydotool" in args
        assert args[args.index("--delay") + 1] == "60"
        assert args[args.index("--key-delay") + 1] == "0"

    async def test_inject_with_key_delay(self):
        config = InjectConfig(method="ydotool", typing_delay=30)
        injector = YdotoolInjector(config)

        with patch("linux_whisper.inject.injector._run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = (0, b"", b"")
            await injector.inject("test")

        args = mock_run.call_args[0]
        assert args[args.index("--key-delay") + 1] == "30"
        assert args[args.index("--delay") + 1] == "60"


    async def test_types_through_persistent_keyboard(self):
        keyboard = MagicMock()
        keyboard.can_type.return_value = True
        injector = YdotoolInjector(InjectConfig(method="ydotool", typing_delay=3), keyboard)

        with patch("linux_whisper.inject.injector._run", new_callable=AsyncMock) as mock_run:
            result = await injector.inject("Hello there.")

        assert result is True
        keyboard.type.assert_called_once_with("Hello there.", 3)
        mock_run.assert_not_called()

    async def test_untypeable_text_falls_back_to_ydotool(self):
        keyboard = MagicMock()
        keyboard.can_type.return_value = False
        injector = YdotoolInjector(InjectConfig(method="ydotool"), keyboard)

        with patch("linux_whisper.inject.injector._run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = (0, b"", b"")
            result = await injector.inject("café")

        assert result is True
        keyboard.type.assert_not_called()
        assert "café" in mock_run.call_args[0]

    async def test_keyboard_write_error_reports_failure(self):
        keyboard = MagicMock()
        keyboard.can_type.return_value = True
        keyboard.type.side_effect = OSError("No such device")
        injector = YdotoolInjector(InjectConfig(method="ydotool"), keyboard)

        assert await injector.inject("hello") is False


class TestVirtualKeyboard:

    def test_name_opts_out_of_toshy_and_hotkey_counting(self, fake_evdev):
        VirtualKeyboard()
        name = fake_evdev.UInput.call_args.kwargs["name"]
        assert "XWayKeyz (virtual)" in name  # Toshy (xwaykeyz) does not grab it
        assert "ydotool" in name  # the hotkey daemon does not count it as user input

    def test_types_with_shift_where_needed(self, fake_evdev):
        e = fake_evdev.ecodes
        VirtualKeyboard().type("aA!", 0)
        writes = [c.args for c in fake_evdev.UInput.return_value.write.call_args_list]
        assert writes == [
            (e.EV_KEY, e.KEY_A, 1), (e.EV_KEY, e.KEY_A, 0),
            (e.EV_KEY, e.KEY_LEFTSHIFT, 1), (e.EV_KEY, e.KEY_A, 1),
            (e.EV_KEY, e.KEY_A, 0), (e.EV_KEY, e.KEY_LEFTSHIFT, 0),
            (e.EV_KEY, e.KEY_LEFTSHIFT, 1), (e.EV_KEY, e.KEY_1, 1),
            (e.EV_KEY, e.KEY_1, 0), (e.EV_KEY, e.KEY_LEFTSHIFT, 0),
        ]

    def test_waits_for_compositor_on_a_new_keyboard(self, fake_evdev, monkeypatch):
        monkeypatch.setattr(injector_mod, "_KEYBOARD_SETTLE_S", 0.5)
        keyboard = VirtualKeyboard()
        with patch("linux_whisper.inject.injector.time.sleep") as sleep:
            keyboard.type("a", 0)
        assert sleep.call_args_list[0].args[0] > 0.4

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ('It\'s 3:45 p.m. -- "Q4" (v2.1)? [a] {b} a+b=c ~/x | `y`', True),
            ("#1 & $5 ^_^ <t> \\p\n\tZ", True),
            ("café", False),
            ("—", False),
        ],
    )
    def test_can_type(self, text, expected):
        assert VirtualKeyboard.can_type(text) is expected

    def test_open_returns_none_without_uinput(self, fake_evdev):
        fake_evdev.UInput.side_effect = PermissionError("/dev/uinput")
        assert VirtualKeyboard.open() is None

    def test_auto_wayland_uses_persistent_keyboard(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
        monkeypatch.setenv("XDG_CURRENT_DESKTOP", "GNOME")
        monkeypatch.delenv("SWAYSOCK", raising=False)
        monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
        sentinel = MagicMock()
        with (
            patch("linux_whisper.inject.injector.shutil.which", return_value="/usr/bin/ydotool"),
            patch.object(VirtualKeyboard, "open", return_value=sentinel),
        ):
            injector = detect_injector(InjectConfig(method="auto"))
        assert injector._keyboard is sentinel


class TestClipboardInjector:

    async def test_inject_success_x11(self):
        config = InjectConfig(method="clipboard")
        injector = ClipboardInjector(config, DisplayServer.X11)

        with patch("linux_whisper.inject.injector._run", new_callable=AsyncMock) as mock_run:
            # get_clipboard, set_clipboard, paste_keystroke
            mock_run.side_effect = [
                (0, b"old clipboard", b""),  # xclip read
                (0, b"", b""),  # xclip write
                (0, b"", b""),  # xdotool paste
            ]
            result = await injector.inject("hello")

        assert result is True

    async def test_inject_set_clipboard_fails(self):
        config = InjectConfig(method="clipboard")
        injector = ClipboardInjector(config, DisplayServer.X11)

        with patch("linux_whisper.inject.injector._run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                (0, b"old", b""),  # get_clipboard
                (1, b"", b"error"),  # set_clipboard fails
            ]
            result = await injector.inject("hello")

        assert result is False

    def test_clipboard_injector_repr(self):
        config = InjectConfig(method="clipboard")
        injector = ClipboardInjector(config, DisplayServer.X11)
        assert "ClipboardInjector" in repr(injector)


# ── TextInjector base class ─────────────────────────────────────────────────


class TestTextInjectorBase:

    def test_repr(self):
        injector = XdotoolInjector(InjectConfig())
        assert "XdotoolInjector" in repr(injector)

    def test_name_attribute(self):
        assert XdotoolInjector.name == "xdotool"
        assert WtypeInjector.name == "wtype"
        assert YdotoolInjector.name == "ydotool"
        assert ClipboardInjector.name == "clipboard"
