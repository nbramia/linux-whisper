"""Global hotkey daemon using evdev for kernel-level input capture.

Reads from /dev/input/event* devices to detect key combinations regardless of
display server (works on both X11 and Wayland).

Requirements:
    The running user must be in the ``input`` group to read from /dev/input/::

        sudo usermod -aG input $USER

    Then log out and back in for the group change to take effect.

Supported modes (set in ``Config.mode``):
    * ``hold``     -- hold-to-talk: recording starts on key-down, stops on key-up
    * ``toggle``   -- press combo once to start, press again to stop
    * ``vad-auto`` -- press combo to start; stop is handled externally by VAD
"""

from __future__ import annotations

import contextlib
import logging
import os
import select
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Final

from evdev import InputDevice, InputEvent, ecodes

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

# Re-scan /dev/input/ this often to pick up newly attached keyboards.
_DEVICE_POLL_INTERVAL: Final[float] = 3.0

# How long select() blocks before checking the stop flag.
# Lower = faster hotkey response, slightly more CPU wake-ups when idle.
_SELECT_TIMEOUT: Final[float] = 0.05  # 50ms max key detection latency


# ---------------------------------------------------------------------------
# Key-name → evdev code mapping
# ---------------------------------------------------------------------------

# Modifier keys that can appear on the left side of a combo string.
_MODIFIER_MAP: Final[dict[str, int]] = {
    "ctrl": ecodes.KEY_LEFTCTRL,
    "leftctrl": ecodes.KEY_LEFTCTRL,
    "rightctrl": ecodes.KEY_RIGHTCTRL,
    "shift": ecodes.KEY_LEFTSHIFT,
    "leftshift": ecodes.KEY_LEFTSHIFT,
    "rightshift": ecodes.KEY_RIGHTSHIFT,
    "alt": ecodes.KEY_LEFTALT,
    "leftalt": ecodes.KEY_LEFTALT,
    "rightalt": ecodes.KEY_RIGHTALT,
    "meta": ecodes.KEY_LEFTMETA,
    "super": ecodes.KEY_LEFTMETA,
    "leftmeta": ecodes.KEY_LEFTMETA,
    "rightmeta": ecodes.KEY_RIGHTMETA,
}

# Left/right equivalences — we treat either side as the same modifier.
_MODIFIER_PAIRS: Final[dict[int, int]] = {
    ecodes.KEY_RIGHTCTRL: ecodes.KEY_LEFTCTRL,
    ecodes.KEY_RIGHTSHIFT: ecodes.KEY_LEFTSHIFT,
    ecodes.KEY_RIGHTALT: ecodes.KEY_LEFTALT,
    ecodes.KEY_RIGHTMETA: ecodes.KEY_LEFTMETA,
}


# Normalized modifier codes the daemon tracks as held.
_TRACKED_MODIFIERS: Final[frozenset[int]] = frozenset(
    {ecodes.KEY_LEFTCTRL, ecodes.KEY_LEFTSHIFT, ecodes.KEY_LEFTALT, ecodes.KEY_LEFTMETA}
)


def _normalize_modifier(code: int) -> int:
    """Map right-hand modifiers to their left-hand canonical form."""
    return _MODIFIER_PAIRS.get(code, code)


def _key_name_to_code(name: str) -> int:
    """Resolve a human-friendly key name to an evdev key code.

    Raises ``ValueError`` if the name cannot be resolved.
    """
    lower = name.lower().strip()

    # Check modifiers first.
    if lower in _MODIFIER_MAP:
        return _MODIFIER_MAP[lower]

    # Common aliases for non-alphanumeric keys.
    aliases: dict[str, str] = {
        "`": "GRAVE",
        "backtick": "GRAVE",
        "grave": "GRAVE",
        "~": "GRAVE",
        "fn": "FN",
        "-": "MINUS",
        "=": "EQUAL",
        "[": "LEFTBRACE",
        "]": "RIGHTBRACE",
        "\\": "BACKSLASH",
        ";": "SEMICOLON",
        "'": "APOSTROPHE",
        ",": "COMMA",
        ".": "DOT",
        "/": "SLASH",
    }
    if lower in aliases:
        lower = aliases[lower]

    # Try KEY_<NAME> in ecodes (e.g. "e" → KEY_E, "f1" → KEY_F1).
    attr = f"KEY_{lower.upper()}"
    code = getattr(ecodes, attr, None)
    if code is not None:
        return code

    raise ValueError(
        f"Unknown key name '{name}'. Expected a modifier (ctrl, shift, alt, meta/super) "
        f"or a key name recognised by evdev (e.g. 'e', 'f1', 'space')."
    )


# ---------------------------------------------------------------------------
# Hotkey combo parsing
# ---------------------------------------------------------------------------

class HotkeyCombination:
    """Parsed representation of a hotkey string like ``ctrl+shift+e``."""

    __slots__ = ("modifiers", "key", "raw")

    def __init__(self, modifiers: frozenset[int], key: int, raw: str) -> None:
        self.modifiers: Final = modifiers
        self.key: Final = key
        self.raw: Final = raw

    @classmethod
    def parse(cls, combo_str: str) -> HotkeyCombination:
        """Parse a ``+``-delimited hotkey string.

        The last token is treated as the principal key; all preceding tokens
        are modifiers.  Example: ``ctrl+shift+e``.

        Raises ``ValueError`` on invalid input.
        """
        parts = [p.strip() for p in combo_str.lower().split("+") if p.strip()]
        if not parts:
            raise ValueError("Empty hotkey string")

        if len(parts) == 1:
            code = _key_name_to_code(parts[0])
            return cls(modifiers=frozenset(), key=code, raw=combo_str)

        *mod_names, key_name = parts
        mod_codes = frozenset(_normalize_modifier(_key_name_to_code(n)) for n in mod_names)
        key_code = _key_name_to_code(key_name)
        return cls(modifiers=mod_codes, key=key_code, raw=combo_str)

    def __repr__(self) -> str:
        return f"HotkeyCombination('{self.raw}')"


# ---------------------------------------------------------------------------
# Device discovery
# ---------------------------------------------------------------------------

# Devices whose name contains this are ydotool's own virtual keyboard.  The
# app types through it, so its events must never count as user input.
_IGNORED_DEVICE_MARKER: Final[str] = "ydotool"


def _find_input_devices() -> list[tuple[InputDevice, bool]]:
    """Return ``(device, is_pointer)`` for every keyboard and pointer device.

    A keyboard reports ``KEY_A`` or ``KEY_ENTER``; a pointer reports
    ``BTN_LEFT`` but no ``KEY_A``.  Pointers are only watched for button
    presses, never for the hotkey.  ydotool's virtual keyboard is skipped.
    Silently skips devices that cannot be opened (permission errors, etc.).
    """
    devices: list[tuple[InputDevice, bool]] = []
    input_dir = Path("/dev/input")
    for path in sorted(input_dir.glob("event*")):
        try:
            dev = InputDevice(str(path))
        except (PermissionError, OSError) as exc:
            logger.debug("Cannot open %s: %s", path, exc)
            continue

        name = str(getattr(dev, "name", "") or "")
        key_caps: list[int] = dev.capabilities(verbose=False).get(ecodes.EV_KEY, [])
        if _IGNORED_DEVICE_MARKER in name.lower():
            dev.close()
        elif ecodes.KEY_A in key_caps or ecodes.KEY_ENTER in key_caps:
            # Only devices that report common keyboard keys, not e.g. a power
            # button that only reports KEY_POWER.
            devices.append((dev, False))
        elif ecodes.BTN_LEFT in key_caps:
            devices.append((dev, True))
        else:
            dev.close()

    return devices


# ---------------------------------------------------------------------------
# Hotkey daemon
# ---------------------------------------------------------------------------

class HotkeyDaemon:
    """Background thread that listens for a global hotkey combo via evdev.

    Parameters
    ----------
    hotkey_str:
        Human-readable combo, e.g. ``"ctrl+shift+e"``.
    mode:
        One of ``"hold"``, ``"toggle"``, or ``"vad-auto"``.
    on_start_recording:
        Called (from the daemon thread) when recording should begin.
    on_stop_recording:
        Called (from the daemon thread) when recording should end.
        Not used in ``vad-auto`` mode.

    Notes
    -----
    * The user must be in the ``input`` group to open ``/dev/input/event*``.
    * Devices are periodically re-scanned so hot-plugged keyboards are picked
      up automatically.
    * Call :meth:`start` to launch the daemon thread and :meth:`stop` to shut
      it down cleanly.
    """

    VALID_MODES: Final = ("auto", "hold", "toggle", "vad-auto")

    def __init__(
        self,
        hotkey_str: str,
        mode: str,
        on_start_recording: Callable[[], None],
        on_stop_recording: Callable[[], None],
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Invalid mode '{mode}', expected one of {self.VALID_MODES}")

        self._combo: Final = HotkeyCombination.parse(hotkey_str)
        self._mode: Final = mode
        self._on_start: Final = on_start_recording
        self._on_stop: Final = on_stop_recording

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        # Tracked state for modifier keys currently held down (normalized).
        self._held_modifiers: set[int] = set()
        # Whether the principal key is physically down right now.
        self._principal_held: bool = False
        # Track whether we are in a recording started by this daemon.
        self._recording: bool = False

        # Advances on every key press other than the hotkey and bare modifiers,
        # and on every mouse-button press.  Written only by the daemon thread and
        # read from the asyncio thread (int reads are atomic in CPython).
        self.input_generation: int = 0

        # Auto-mode state: detects hold vs double-tap automatically.
        # - Hold: press and hold > _HOLD_THRESHOLD_S → stop on key-up
        # - Double-tap: two quick taps within _DOUBLE_TAP_WINDOW_S → toggle on, next tap toggles off
        self._key_down_time: float = 0.0  # monotonic time of last key-down
        self._last_tap_up_time: float = 0.0  # monotonic time of last quick tap key-up
        self._in_toggle_mode: bool = False  # currently in double-tap toggle recording
        # seconds: hold longer than this = hold mode
        self._HOLD_THRESHOLD = 0.3
        # seconds: a second tap within this window = double-tap
        self._DOUBLE_TAP_WINDOW = 0.4

        logger.info(
            "HotkeyDaemon configured: combo=%s  mode=%s",
            self._combo.raw,
            self._mode,
        )

    # -- public API ---------------------------------------------------------

    def start(self) -> None:
        """Start the daemon thread.  Safe to call multiple times."""
        if self._thread is not None and self._thread.is_alive():
            logger.warning("HotkeyDaemon already running")
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="hotkey-daemon",
            daemon=True,
        )
        self._thread.start()
        logger.info("HotkeyDaemon started")

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the daemon to stop and wait for it to finish."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning("HotkeyDaemon thread did not exit within %.1fs", timeout)
            self._thread = None
        logger.info("HotkeyDaemon stopped")

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # -- internal -----------------------------------------------------------

    def _run(self) -> None:
        """Main loop executed in the daemon thread."""
        devices: dict[str, InputDevice] = {}
        pointer_paths: set[str] = set()
        # Devices whose events are being discarded after a SYN_DROPPED.
        discarding: set[str] = set()
        last_scan: float = 0.0

        try:
            while not self._stop_event.is_set():
                # Periodic device rescan.
                now = time.monotonic()
                if now - last_scan >= _DEVICE_POLL_INTERVAL:
                    before = {path: devices.get(path) for path in discarding}
                    self._rescan_devices(devices, pointer_paths)
                    # A removed or replaced device's discard state is stale.
                    discarding.intersection_update(
                        path for path, dev in before.items() if devices.get(path) is dev
                    )
                    last_scan = now

                if not devices:
                    # No keyboards found — wait and retry.
                    self._stop_event.wait(timeout=_DEVICE_POLL_INTERVAL)
                    continue

                # select() on all open file descriptors.
                fds = {dev.fd: dev for dev in devices.values()}
                try:
                    readable, _, _ = select.select(
                        list(fds.keys()), [], [], _SELECT_TIMEOUT
                    )
                except (ValueError, OSError):
                    # A device fd was closed underneath us.  Force a rescan.
                    last_scan = 0.0
                    continue

                for fd in readable:
                    dev = fds.get(fd)
                    if dev is None:
                        continue
                    is_pointer = dev.path in pointer_paths
                    handle = self._handle_pointer_event if is_pointer else self._handle_event
                    try:
                        for event in dev.read():
                            if event.type == ecodes.EV_SYN:
                                self._handle_syn(event, dev, devices, pointer_paths, discarding)
                            elif dev.path not in discarding:
                                handle(event)
                    except OSError:
                        # Device disconnected.
                        logger.info("Device disconnected: %s", dev.path)
                        discarding.discard(dev.path)
                        self._close_device(devices, dev.path)
                        last_scan = 0.0  # trigger immediate rescan
        except Exception:
            logger.exception("HotkeyDaemon thread crashed")
        finally:
            self._close_all_devices(devices)

    # -- device management --------------------------------------------------

    @staticmethod
    def _handle_is_current(dev: InputDevice) -> bool:
        """True if *dev*'s fd still refers to the device now at ``dev.path``.

        Compares inodes rather than probing the device, because **neither of the
        obvious checks works**:

        * ``select()`` never marks a destroyed device readable, so the
          ``OSError`` from ``read()`` that would trigger recovery never fires.
        * An ioctl on the stale fd still *succeeds* — the character device stays
          alive as long as anyone holds it open, so ``capabilities()`` happily
          returns the old device's data forever.

        When a device is destroyed and recreated, devtmpfs allocates a **new
        inode** for ``/dev/input/eventN`` even when the number is reused. That
        is the only signal that reliably distinguishes "same device, idle" from
        "replaced by an impostor at the same path".
        """
        try:
            return os.fstat(dev.fd).st_ino == os.stat(dev.path).st_ino
        except (OSError, ValueError):
            return False

    @staticmethod
    def _device_identity(dev: InputDevice) -> tuple[str, str, str]:
        """Stable identity for *dev*, used to spot a same-path replacement."""
        return (
            getattr(dev, "name", "") or "",
            getattr(dev, "phys", "") or "",
            getattr(dev, "uniq", "") or "",
        )

    @staticmethod
    def _rescan_devices(
        current: dict[str, InputDevice], pointer_paths: set[str] | None = None
    ) -> None:
        """Refresh the tracked device set.

        Keying purely on path is not sufficient.  Bluetooth keyboards and
        virtual devices from key remappers are destroyed and recreated at the
        *same* ``/dev/input/eventN`` number, so a path-only check treats the
        replacement as already-tracked, discards the fresh handle, and keeps a
        dead one forever.  The hotkey then stops working with no error logged
        and no recovery short of a restart.

        Pointer devices are tracked the same way; *pointer_paths* is refilled
        with the paths that hold one, so their events go to the input counter
        rather than the hotkey state machine.
        """
        found = _find_input_devices()

        # Deduplicate by path first so a single scan cannot leak handles.
        fresh_by_path: dict[str, InputDevice] = {}
        fresh_pointers: set[str] = set()
        for dev, is_pointer in found:
            if dev.path in fresh_by_path:
                HotkeyDaemon._safe_close(dev)
                continue
            fresh_by_path[dev.path] = dev
            if is_pointer:
                fresh_pointers.add(dev.path)
        if pointer_paths is not None:
            pointer_paths.clear()
            pointer_paths.update(fresh_pointers)

        for path, fresh in fresh_by_path.items():
            existing = current.get(path)

            if existing is None:
                logger.debug("Tracking new input device: %s (%s)", path, fresh.name)
                current[path] = fresh
                continue

            current_handle = HotkeyDaemon._handle_is_current(existing)
            same = HotkeyDaemon._device_identity(existing) == HotkeyDaemon._device_identity(
                fresh
            )
            if current_handle and same:
                # Genuinely the same live device — keep the handle we already
                # have and drop the duplicate.
                HotkeyDaemon._safe_close(fresh)
                continue

            logger.info(
                "Replacing %s handle (%s): %s",
                path,
                "stale fd" if not current_handle else "device changed",
                fresh.name,
            )
            HotkeyDaemon._safe_close(existing)
            current[path] = fresh

        # Remove devices whose path vanished entirely.
        for path in [p for p in current if p not in fresh_by_path]:
            logger.debug("Removing vanished device: %s", path)
            HotkeyDaemon._safe_close(current.pop(path))

    @staticmethod
    def _safe_close(dev: InputDevice | None) -> None:
        """Close *dev*, ignoring an already-closed or already-gone device."""
        if dev is None:
            return
        with contextlib.suppress(OSError, ValueError):
            dev.close()

    @staticmethod
    def _close_device(devices: dict[str, InputDevice], path: str) -> None:
        dev = devices.pop(path, None)
        if dev is not None:
            with contextlib.suppress(OSError):
                dev.close()

    @staticmethod
    def _close_all_devices(devices: dict[str, InputDevice]) -> None:
        for dev in devices.values():
            with contextlib.suppress(OSError):
                dev.close()
        devices.clear()

    # -- event handling -----------------------------------------------------

    def _handle_syn(
        self,
        event: InputEvent,
        dev: InputDevice,
        devices: dict[str, InputDevice],
        pointer_paths: set[str],
        discarding: set[str],
    ) -> None:
        """Recover from events the kernel dropped for *dev*.

        When this thread stops reading for long enough (``on_start_recording``
        can block it for half a minute while the STT model loads), the
        device's kernel buffer overflows. The kernel then discards the queued
        events and sends ``SYN_DROPPED`` in their place, and the hotkey's
        release can be among them; the recording would then never stop. Per
        the evdev protocol, events up to the next ``SYN_REPORT`` are
        incomplete and are discarded too, and the key state is read back from
        the device after it. Dropped events from any device count as one
        ``input_generation`` step.
        """
        if event.code == ecodes.SYN_DROPPED:
            if dev.path not in discarding:
                logger.warning("Kernel dropped input events from %s", dev.path)
                # The lost events may include typing or clicks; count them as
                # input so the next dictation does not assume the caret stayed.
                self.input_generation += 1
            discarding.add(dev.path)
        elif event.code == ecodes.SYN_REPORT and dev.path in discarding:
            discarding.discard(dev.path)
            if dev.path not in pointer_paths:
                self._resync_key_state(devices, pointer_paths)

    def _resync_key_state(
        self, devices: dict[str, InputDevice], pointer_paths: set[str]
    ) -> None:
        """Reconcile tracked key state with what the keyboards report now.

        Reads every keyboard, not just the one that dropped events, because
        the hotkey and its modifiers can be held on different keyboards. A
        missed release is replayed, which stops a hold-to-talk recording. A
        missed press is only recorded as held: it never starts a recording.
        """
        active: set[int] = set()
        for path, kbd in devices.items():
            if path in pointer_paths:
                continue
            try:
                active.update(kbd.active_keys())
            except OSError:
                logger.debug("Cannot read key state of %s", path, exc_info=True)

        held = {_normalize_modifier(code) for code in active} & _TRACKED_MODIFIERS
        released = self._held_modifiers - held
        self._held_modifiers = held
        principal_down = self._combo.key in active
        logger.info(
            "Resynced key state: hotkey %s, recording=%s",
            "down" if principal_down else "up",
            self._recording,
        )

        if self._principal_held and not principal_down:
            self._principal_held = False
            if self._recording:
                self._on_key_up()
        elif principal_down:
            self._principal_held = True

        if (
            released & self._combo.modifiers
            and self._mode in ("hold", "auto")
            and self._recording
            and not self._in_toggle_mode
        ):
            self._fire_stop()

    def _handle_pointer_event(self, event: InputEvent) -> None:
        """Count any button press from a pointer device; nothing else.

        Every button counts, not just left/right/middle: side buttons navigate
        or change focus, which moves the caret just as well.
        """
        if event.type == ecodes.EV_KEY and event.value == 1:
            self.input_generation += 1

    def _handle_event(self, event: InputEvent) -> None:
        """Process a single evdev input event from a keyboard device."""
        if event.type != ecodes.EV_KEY:
            return

        code: int = event.code
        # value: 0 = up, 1 = down, 2 = repeat (autorepeat)
        value: int = event.value

        normalized = _normalize_modifier(code)

        # Track modifier state.
        is_modifier = normalized in _TRACKED_MODIFIERS

        if is_modifier:
            if value in (1, 2):  # down or repeat
                self._held_modifiers.add(normalized)
            elif value == 0:  # up
                self._held_modifiers.discard(normalized)
                # In hold mode, releasing a modifier while principal key is
                # held should also stop recording.
                if (
                    self._mode in ("hold", "auto")
                    and self._recording
                    and not self._in_toggle_mode
                    and normalized in self._combo.modifiers
                ):
                    self._fire_stop()
            return

        # Non-modifier key.  Anything but the hotkey means the user has done
        # something since the last dictation (moved the caret, typed, ...).
        # The principal key without its modifiers is ordinary typing.
        if value == 1 and (code != self._combo.key or not self._modifiers_satisfied()):
            self.input_generation += 1

        if code == self._combo.key:
            if value == 1:  # key down
                self._principal_held = True
                if self._modifiers_satisfied():
                    self._on_key_down()
            elif value == 0:  # key up
                self._principal_held = False
                if self._modifiers_satisfied() or self._recording:
                    self._on_key_up()

    def _modifiers_satisfied(self) -> bool:
        """Return True when all required modifier keys are currently held."""
        return self._combo.modifiers.issubset(self._held_modifiers)

    def _on_key_down(self) -> None:
        """Handle hotkey press — dispatches based on mode."""
        now = time.monotonic()

        if self._mode in ("auto", "hold"):
            # Auto mode: detect hold vs double-tap
            if self._in_toggle_mode and self._recording:
                # Currently in double-tap recording — this tap ends it
                self._in_toggle_mode = False
                self._fire_stop()
                return
            # Start recording immediately (hold-mode assumption)
            self._key_down_time = now
            self._fire_start()

        elif self._mode == "toggle":
            if self._recording:
                self._fire_stop()
            else:
                self._fire_start()

        elif self._mode == "vad-auto" and not self._recording:
            self._fire_start()

    def _on_key_up(self) -> None:
        """Handle hotkey release."""
        now = time.monotonic()

        if self._mode == "hold":
            # Pure hold mode — always stop on key-up
            if self._recording:
                self._fire_stop()
            return

        if self._mode not in ("auto",):
            # Toggle and vad-auto don't care about key-up
            return

        # Auto mode: determine if this was a hold or a tap
        held_duration = now - self._key_down_time

        if self._in_toggle_mode:
            # In toggle mode, key-up is ignored (stop happens on next key-down)
            return

        if not self._recording:
            return

        if held_duration >= self._HOLD_THRESHOLD:
            # Long hold — stop recording (normal hold-to-talk)
            self._fire_stop()
            self._last_tap_up_time = 0.0
        else:
            # Quick tap — check for double-tap
            time_since_last_tap = now - self._last_tap_up_time

            if self._last_tap_up_time > 0 and time_since_last_tap < self._DOUBLE_TAP_WINDOW:
                # Double-tap detected — enter toggle mode, stay recording
                self._in_toggle_mode = True
                self._last_tap_up_time = 0.0
                logger.info("Double-tap detected — toggle mode, recording until next tap")
            else:
                # Single tap — stop recording, remember tap time
                self._fire_stop()
                self._last_tap_up_time = now

    def _fire_start(self) -> None:
        if self._recording:
            return
        self._recording = True
        logger.debug("Hotkey combo pressed — firing on_start_recording")
        try:
            self._on_start()
        except Exception:
            logger.exception("on_start_recording callback raised")
            self._recording = False

    def _fire_stop(self) -> None:
        if not self._recording:
            return
        self._recording = False
        logger.debug("Hotkey released/toggled — firing on_stop_recording")
        try:
            self._on_stop()
        except Exception:
            logger.exception("on_stop_recording callback raised")

    def notify_external_stop(self) -> None:
        """Call this when an external system (e.g. VAD) has stopped recording.

        Resets internal bookkeeping so the daemon can accept new triggers.
        """
        self._recording = False
        self._toggle_active = False
