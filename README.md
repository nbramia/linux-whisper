# Linux Whisper

Local voice dictation for Linux. Press a hotkey, speak naturally with filler words and self-corrections, release, and polished text appears at the cursor in under a second. Runs entirely on-device with zero network calls. Built for developers and power users on X11 and Wayland.

## How It Works

1. **Press the hotkey** (default: `Fn`). In auto mode, the system detects your intent: hold > 300ms for hold-to-talk, double-tap for toggle mode. A 1 s pre-roll buffer captures audio from *before* the keypress so the first syllable is never lost.
2. **Speak naturally.** Say "um", repeat yourself, change your mind mid-sentence. Silero VAD v6 monitors speech in real time. The tray icon and floating overlay show when speech is detected.
3. **Release the hotkey.** Audio goes through a 6-stage pipeline: STT transcription (whisper.cpp with GPU acceleration), then a four-stage polish pipeline that removes filler words, adds punctuation, formats numbers/dates, and conditionally invokes a local LLM to resolve self-corrections.
4. **Text appears at the cursor** in whatever application is focused, via xdotool (X11), wtype (wlroots), ydotool (any Wayland), or clipboard fallback.

## Features

- **Auto mode** (default): hold fn > 300ms for hold-to-talk, double-tap for toggle. Plus explicit hold, toggle, and VAD-auto-stop modes via kernel-level evdev (works on X11 and Wayland)
- **GPU-accelerated STT**: whisper.cpp with ROCm HIP on AMD GPUs. ~5-10x faster than CPU (0.3s vs 2.5s for 5s audio). Automatic CPU fallback when GPU is unavailable
- **GPU-accelerated LLM**: Qwen3-4B-Instruct-2507 via llama-cpp with ROCm offload (~2x speedup)
- **Automatic gain control**: normalizes quiet/whispered speech before STT for consistent transcription quality
- **Voice snippets**: say a trigger phrase ("my email") to instantly expand configured text, bypassing the full pipeline
- **Context-aware tone**: detects the focused application (Slack, email, terminal, etc.) and adjusts LLM output tone accordingly
- **Number/date formatting**: spoken forms like "three hundred and fifty" or "march twenty second" are automatically converted to "350" and "March 22nd"
- **Multiple STT backends**: whisper.cpp (default, GPU), Parakeet TDT v3 (CPU ONNX, faster but weaker on dictation), faster-whisper (CTranslate2, CPU), Moonshine v2 (ONNX, streaming)
- **Hot-swappable models** from the system tray menu with automatic config persistence
- **Four-stage polish pipeline**: BERT disfluency removal, ELECTRA/rule-based punctuation, spoken-form formatting, conditional LLM correction
- **Pre-roll buffer** (1 s) captures audio before the hotkey press
- **Text injection** auto-detects display server and compositor, types at about 0.4 ms per character (a 350-character paragraph lands in under 0.2 s), and puts one space between successive dictations typed into the same spot
- **Long dictations finish as fast as short ones**: each completed 30-second window is transcribed while you are still speaking, so only the last window remains after release
- **No stalls**: the LLM is loaded in the background at startup and released when idle (it runs in its own process, so releasing it also gives its GPU queues back), and whisper's timestamp overruns are clamped instead of failing the dictation Its pages stay locked in RAM, so a busy machine cannot swap it out between dictations.
- **System tray** with state icons, model/mode switcher, snippets menu, latency stats
- **Floating GTK3 pill overlay** (via XWayland) with animated audio level bars driven by live mic input — the primary recording indicator; positioned at `bottom-center` (default), `center`, or `top-center` via config, never steals input focus
- **Full YAML configuration** with validation

## Architecture

```
Press hotkey         Capture audio        Transcribe            Polish text            Inject
   (evdev)          (sounddevice)       (whisper.cpp)      (BERT+rules+fmt+LLM)    (xdotool/wtype)
     |                   |                   |                    |                     |
     v                   v                   v                    v                     v
 +--------+   +------------------+   +---------------+   +------------------+   +------------+
 | Stage 1|-->| Stage 2          |-->| Stage 3       |-->| Stage 4a/4b/4d/4c|-->| Stage 5    |
 | Hotkey |   | Audio + VAD      |   | STT Engine    |   | Polish Pipeline  |   | Text       |
 | <5ms   |   | Ring buf+preroll |   | ~300ms (GPU)  |   | 4a: <15ms BERT   |   | Injection  |
 |        |   | Silero VAD <1ms  |   | ~2.5s  (CPU)  |   | 4b: <15ms rules  |   | <20ms      |
 +--------+   +------------------+   | AGC applied   |   | 4d: <1ms format  |   +------------+
                                     +---------------+   | 4c: ~200ms LLM*  |
                                                         +------------------+

 * Stage 4c only runs when self-corrections are detected.
 ** Snippet matches bypass the entire polish pipeline.

 With GPU (default):  ~350ms total (simple) / ~550ms (with LLM)
 CPU-only fallback:   ~2.6s total (simple) / ~2.9s (with LLM)
```

**Process isolation:** The GPU STT engine (whisper.cpp/pywhispercpp) runs in a separate subprocess to avoid a ROCm shared-library conflict with onnxruntime (used by Silero VAD, BERT, ELECTRA). The worker process loads the model once, stays warm between transcriptions, and communicates via deadline-bounded stdin/stdout frames. A startup, pipe, protocol, or inference failure terminates and reaps that worker before the next stream creates a replacement; malformed success payloads are failures, while genuine no-speech remains a normal empty result. Segment times beyond the measured clip are clamped to its duration (whisper.cpp predicts them on silence-padded audio); negative, non-finite, or reversed timings are protocol failures. After `stt.gpu_idle_unload_s` seconds (default 1200, i.e. 20 minutes) with no stream in progress and no transcription, the worker is stopped, releasing its GPU memory and its hardware SDMA queue for other GPU jobs; the next dictation starts a fresh worker and pays the model load once (about 4 s, but up to ~30 s when the GPU is busy). The worker is also loaded in the background when the service starts, so the first dictation does not wait for it. Set it to `0` to keep the worker loaded indefinitely. Dictations longer than 30 seconds are transcribed while you speak: each completed 30 s window, cut at a pause, goes to the worker in the background, so after release only the last window remains and a long dictation finishes about as fast as a short one. Gain control is applied per window. This is transparent — the `WhisperGPUEngine` implements the same `STTEngine` protocol as all other backends.

The polish pipeline uses a hybrid approach:

- **Stage 4a** -- BERT token classifier (or regex fallback) removes filler words, repetitions, and false starts. Unambiguous fillers ("um", "uh", "hmm") are always stripped; ordinary words that only sometimes function as fillers ("like", "so", "right", "well", "actually", "basically", "literally", "anyway") are stripped only when context marks them as disfluent (comma-bounded, opening the utterance right after a leading unambiguous filler and followed by a clause starter, or utterance-initial/final with a comma) — otherwise they're kept as content. These cues are comma-based, so they only fire once punctuation is present in the input. Cannot hallucinate.
- **Stage 4b** -- ELECTRA classifier (or rule-based fallback) adds punctuation and fixes capitalization. Cannot hallucinate.
- **Stage 4d** -- Rule-based formatter converts spoken numbers, dates, times, currency, emails, and phone numbers to their written forms.
- **Stage 4c** -- Qwen3-4B-Instruct-2507 LLM via llama-cpp resolves self-corrections ("at 2, actually 4" becomes "at 4"). Only invoked when Stage 4a flags self-correction patterns. Context-aware: adapts tone based on the focused application. The self-correction detector fires only on real change-of-mind markers ("no wait", "actually no", "I mean", "or rather", "scratch that", a marker after a comma or pause, or a marker whose repair repeats the reparandum); a bare "no", "actually", "sorry" or "wait" inside a clause does not wake the LLM. The model is loaded in the background once the app is ready, so no dictation pays the load; after `polish.llm_idle_unload_s` seconds (default 1200) without a call it is released to free ~2.5GB and its GPU queue, and the next recording start reloads it in the background. Has a 3-second deadline shared by waiting for a load in progress and the inference itself, and a 2x length hallucination guard.

This split means 80%+ of dictations never touch a generative model.

## STT Models

| Model | Backend | Params | WER | Speed (GPU) | Speed (CPU) | Use Case |
|-------|---------|--------|-----|-------------|-------------|----------|
| **large-v3-turbo** | whisper.cpp | 809M | 7.25% | **~300ms/5s** | ~2.5s/5s | **Default.** Best quality. |
| distil-large-v3.5 | whisper.cpp / faster-whisper | 756M | 7.10% | ~250ms/5s | ~2s/5s | English-only, slightly better WER. |
| moonshine-medium | moonshine | 244.9M | 6.65% | N/A | ONNX streaming | Low latency, streaming capable. |
| moonshine-tiny | moonshine | 33.6M | 12.01% | N/A | ONNX streaming | Instant inference, lower accuracy. |

The default is whisper.cpp with `large-v3-turbo` and ROCm GPU acceleration. On systems without a supported GPU, it falls back to CPU automatically. Models are hot-swappable from the system tray menu at runtime.

## Installation

### Requirements

- Linux with X11 or Wayland
- Python >= 3.12
- For GPU acceleration: AMD GPU with ROCm support (tested on Radeon 8060S / gfx1151 / RDNA 3.5)

### System dependencies

```bash
# Debian/Ubuntu
sudo apt install libportaudio2 xdotool wl-clipboard

# For Wayland (wlroots compositors like Sway/Hyprland)
sudo apt install wtype

# For Wayland (GNOME/KDE): the app types through its own virtual keyboard
# (python-evdev, part of the hotkey extra) and falls back to ydotool for
# characters outside a US layout. The ydotoold daemon is not needed.
sudo apt install ydotool
```

### Install from source

```bash
git clone https://github.com/nbramia/linux-whisper.git
cd linux-whisper
pip install -e ".[full]"
```

The `[full]` extra installs all optional dependencies. Install individual extras as needed:

```bash
pip install -e ".[audio,vad,hotkey,tray]"                # Core without ML backends
pip install -e ".[audio,vad,hotkey,tray,whisper]"         # Add whisper.cpp STT
pip install -e ".[audio,vad,hotkey,tray,whisper,llm]"     # Add LLM polish stage
```

### GPU acceleration (AMD ROCm)

The default `pywhispercpp` and `llama-cpp-python` packages include ROCm support. For optimal LLM performance, rebuild llama-cpp-python with HIP:

```bash
CMAKE_ARGS="-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151" \
  pip install llama-cpp-python --force-reinstall --no-cache-dir
```

Replace `gfx1151` with your GPU's architecture (check with `rocminfo`).

### Input group setup

The hotkey daemon reads from `/dev/input/event*` via evdev, which requires membership in the `input` group:

```bash
sudo usermod -aG input $USER
```

Log out and back in for the group change to take effect. Verify with:

```bash
linux-whisper listen-keys
```

### Initialize configuration

```bash
linux-whisper config init
```

This creates `~/.config/linux-whisper/config.yaml` with sensible defaults.

### Systemd user service (auto-start on login)

Install the unit shipped in [`contrib/systemd/linux-whisper.service`](contrib/systemd/linux-whisper.service),
adjusting `ExecStart` if `linux-whisper` is not in `~/.local/bin`:

```bash
mkdir -p ~/.config/systemd/user
cp contrib/systemd/linux-whisper.service ~/.config/systemd/user/
```

The unit caps memory: it is throttled past 8 GB and killed and restarted past
10 GB, against normal use of 3-6 GB, so a leak in native audio code can never
drag the whole machine into swap.

Enable and start:

```bash
systemctl --user daemon-reload
systemctl --user enable --now linux-whisper
```

## Configuration

Config file: `~/.config/linux-whisper/config.yaml`

```yaml
# Hotkey — any key name recognized by evdev, with optional modifiers.
hotkey: "fn"

# Mode: how the hotkey triggers recording.
#   auto     — hold > 300ms = hold-to-talk, double-tap = toggle (default)
#   hold     — hold to record, release to stop
#   toggle   — press once to start, press again to stop
#   vad-auto — press to start, silence auto-stops
mode: "auto"

# Speech-to-text engine
stt:
  backend: "whisper-cpp"       # whisper-cpp | parakeet | faster-whisper | moonshine
  model: "whisper-large-v3-turbo"
  device: "rocm"               # rocm (GPU) | cpu — auto-falls back to CPU
  threads: 0                   # CPU threads (0 = auto)
  gpu_idle_unload_s: 1200      # stop the GPU worker after 20 min idle (0 = never)
  vocabulary: []               # your own terms whisper mishears: [LifeOS, Tailscale, worktree]

# Polish pipeline — cleans up raw transcripts
polish:
  enabled: true                # false to get raw STT output
  disfluency: true             # Stage 4a: remove fillers and repetitions
  punctuation: true            # Stage 4b: add punctuation and capitalization
  formatting: true             # Stage 4d: format numbers, dates, times, currency
  llm: true                    # Stage 4c: resolve self-corrections via LLM
  llm_always: false            # true = run LLM on every utterance
  context_awareness: true      # detect focused app, adjust LLM tone
  llm_backend: "llama-cpp"
  llm_model: "Qwen3-4B-Instruct-2507-Q4_K_M"
  llm_device: "rocm"           # rocm (GPU) | cpu
  llm_threads: 0
  llm_idle_unload_s: 1200      # release the LLM after 20 min without a call (0 = never)

# Audio capture
audio:
  sample_rate: 16000
  vad_threshold: 0.6
  silence_timeout: 0.5
  feedback_sounds: true
  buffer_size: 512
  auto_gain: true              # AGC for quiet/whispered speech

# Text injection
inject:
  method: "auto"               # auto | xdotool | ydotool | wtype | clipboard
  typing_delay: 0              # ms per character on every typing backend; 0 is honoured
  auto_space: true             # space before a dictation that follows the previous one

# System tray
tray:
  enabled: true
  show_preview: false

# Floating recording pill — the primary recording indicator
overlay:
  enabled: true
  position: "bottom-center"    # bottom-center | center | top-center

# Voice snippets — trigger phrases that expand to saved text
snippets:
  # "my email": "nathan@example.com"
  # "meeting followup": |
  #   Hi team,
  #   Following up on our meeting...
```

## Spacing between dictations

The polish stage strips surrounding whitespace, so without help two
dictations in a row would run together ("Meet at four.Bring the docs.").
With `inject.auto_space: true` (the default) the app puts **one space in
front** of a dictation when it knows the caret still sits right after its
previous one:

- the previous injection succeeded and ended in a non-whitespace character,
- no key other than the hotkey (and bare modifiers) and no mouse button has
  been pressed since it started typing, and
- the new text does not start with whitespace or attaching punctuation
  (`. , ; : ! ? ) ] }`).

Otherwise the text is typed as is. In practice no space is added for the
first dictation of a session, after you press Enter or any other key, after
a mouse click anywhere, after a failed injection, before punctuation you dictate on its own, or after
text that already ended in whitespace. A space is never added at the end of
a dictation. Voice snippets follow the same rule.

The caret cannot be read on GNOME Wayland, so the "has anything happened
since" signal comes from the hotkey daemon, which reads keyboards and mice
through evdev and ignores the app's own virtual keyboard. One gap: libinput
synthesises **touchpad taps** in userspace, so a tap-to-click never reaches
evdev as a button press. After moving the caret with a tap, a following
dictation may get a space it should not; a physical click, or any key,
avoids it. Set `auto_space: false` to turn the behaviour off.

## Hotkeys and keyboard remappers

If the hotkey feels delayed — recording seems to start late, or the recording
pill appears about a second after you press the key — suspect a keyboard
remapper before suspecting this app.

Remappers such as **Toshy/xwaykeyz**, Kinto, keyd, kanata and kmonad take an
`EVIOCGRAB` (exclusive grab) on your real keyboard and re-emit every event
through a *virtual* uinput device. linux-whisper can then only see the
re-emitted copy. When the hotkey is a **modifier** the remapper must hold the
press to see whether a combo follows, and that hold lands directly on your
dictation latency.

Measured on a Magic Keyboard with Toshy running: `fn` as the hotkey put the
pill about **a second** behind the keypress. Stopping `toshy-config.service`
made it instant; switching to `capslock` (a normal keycode, not a modifier
the remapper has to disambiguate) made it instant with Toshy still running.

Two things make this hard to diagnose, and both are worth knowing:

- **Every in-app measurement looks fine.** The delay is upstream of anything
  the app can see. evdev timestamps come from the *virtual* device and are
  stamped when the remapper replays the event, so even
  "kernel timestamp → handler" reads as sub-millisecond.
- **The pre-roll hides half the symptom.** Stage 2 keeps 1 s of audio from
  *before* the keypress, so a late start still captures your opening words.
  Recording feels responsive while the visual indicator is plainly late,
  which misdirects the search toward the overlay.

To check whether a remapper is in your input path:

```bash
# Is one running?
ps -eo pid,cmd | grep -Ei 'xwaykeyz|keyd|kanata|kinto|kmonad'

# A virtual keyboard device alongside your real one is the tell:
python3 -c "import evdev; [print(d.path, repr(d.name)) for d in map(evdev.InputDevice, evdev.list_devices())]"

# Decisive test — stop the remapper, try the hotkey, start it again:
systemctl --user stop toshy-config.service
systemctl --user start toshy-config.service
```

**Or shorten the remapper's hold.** Toshy's is `suspend` in the `timeouts(...)`
block of `~/.config/toshy/toshy_config.py` (inside the `keymapper_api` slice,
so it survives upgrades). The development machine keeps `fn` with
`suspend = 0.2`, which puts the press 0.2 s behind the key, inside the 1 s
pre-roll. A hold shorter than `suspend` reaches the app only on release, as a
tap. Restart `toshy-config.service` with `XDG_SESSION_TYPE=wayland` in the
systemd user environment, or it starts without window context.

**Prefer a non-modifier key for the hotkey.** `capslock`, a function key, or
a modifier *combo* (e.g. `super+space`) all resolve immediately; a bare
modifier such as `fn`, `rightalt` or `rightctrl` is the case a remapper has
to buffer.

## CLI Reference

```
linux-whisper [--version] [--config PATH] [-v|-vv] COMMAND
```

| Command | Description |
|---------|-------------|
| `run` | Start the dictation service (default if no command given) |
| `run --no-tray` | Start without system tray icon |
| `models list` | List available models with download status |
| `models download MODEL_ID` | Download a model |
| `models default MODEL_ID` | Set the default STT model |
| `config init` | Create default config file |
| `config show` | Print current resolved configuration |
| `config path` | Print config file path |
| `config validate` | Validate config and report errors |
| `listen-keys` | Show live key events from all input devices (diagnostic) |

Verbosity: `-v` for INFO, `-vv` for DEBUG.

`--config PATH` is honoured by every subcommand that touches config —
`run`, and all of `config init`/`show`/`path`/`validate`. `config path`
prints whichever path is in effect (the `--config` override if given,
otherwise the default). Passing `--config PATH` for a file that doesn't
exist is an error (`Config file not found: PATH`) for `show` and
`validate`, rather than a silent fallback to the default config — a
typo'd path should not be mistaken for a validated one. `run` and `config
init` keep their existing behaviour when no `--config` is given: a missing
*default* config file (no override) still falls back to built-in defaults,
which is the normal experience before running `config init`.

## Recording Overlay

A floating pill appears (on the primary monitor under Wayland, under your pointer on X11) when recording
starts, shows live audio-level bars driven by the actual microphone signal,
and disappears once the text is typed — the primary recording indicator,
positioned per `overlay.position` in config. It runs on GTK3 via XWayland
(GTK4 has no window-positioning API on Wayland, and GNOME's Mutter compositor
doesn't implement `wlr-layer-shell`) and never takes input focus, so dictated
text always lands in whatever application you're actually typing into.

It has four looks:
- **Normal:** live bars, green while you speak.
- **Amber, "Loading model · keep talking":** the speech model is still loading. That happens only if you start dictating right after the service starts, because the model loads in the background at startup. Everything you say meanwhile is recorded and transcribed, and the bars show it.
- **Blue, with a sweeping pulse:** the key has been released and the text is being transcribed. It lasts until the text is typed.
- **Red, "Microphone is muted":** the microphone is muted, so nothing is being recorded. It appears half a second into a muted recording and stays for a few seconds after release, alongside a desktop notification. Nothing is typed. Unmute the microphone and dictate again.

Clicks pass through the pill.

Getting onto XWayland requires forcing `GDK_BACKEND=x11` before this process
imports anything GTK-related — including the system tray, which is also
GTK3-backed and starts first. The app verifies this actually took effect
(rather than assuming it did) and disables the overlay with a warning naming
the real backend if it didn't, instead of showing a pill Wayland has already
refused to position. If GTK 3.0 / PyGObject isn't installed at all, or the
backend override doesn't take effect, or GTK fails to initialize, startup
logs a warning and the app runs without the pill — the system tray remains
as a fallback indicator in every case.

## System Tray

The tray icon reflects application state:

| Icon | State | Meaning |
|------|-------|---------|
| Gray circle + mic | Idle | Ready, waiting for hotkey |
| Red circle + mic | Recording (silent) | Hotkey held, no speech detected yet |
| Green circle + mic + arcs | Recording (speech) | Hotkey held, speech detected |
| Amber circle + mic | Processing | Transcribing and polishing |
| Dark red circle + X | Error | Pipeline failure |

Right-click context menu:

- **Copy Last** -- copies the most recent transcription to the clipboard
- **Model** -- submenu to hot-swap STT model at runtime (persists to config)
- **Mode** -- submenu to switch between auto, hold, toggle, and VAD-auto modes
- **Snippets** -- shows configured voice snippet triggers
- **Latency** -- displays last and rolling-average end-to-end latency
- **Quit** -- clean shutdown

## Development

### Project structure

```
src/linux_whisper/
    __init__.py
    app.py              # Main orchestrator, wires all stages
    audio.py            # Ring buffer, Silero VAD, audio capture, AGC, feedback tones
    cli.py              # CLI entry point and subcommands
    config.py           # YAML config loading, validation, dataclasses
    focus.py            # Focused app detection (X11/Sway/Hyprland), context-aware prompts
    hotkey.py           # evdev global hotkey daemon
    snippets.py         # Voice snippet matching (fuzzy, case-insensitive)
    memlock.py          # Locks touched pages in RAM so a loaded machine cannot swap dictation out
    state.py            # Async state machine (IDLE/RECORDING/PROCESSING/ERROR)
    overlay.py          # GTK3 (via XWayland) floating pill with audio level bars
    tray.py             # pystray system tray with icon generation
    stt/
        engine.py       # STTEngine protocol and factory
        whisper_gpu.py  # GPU STT engine — spawns isolated worker subprocess
        whisper_gpu_worker.py  # Worker process — loads pywhispercpp (ROCm)
        whisper_cpp.py  # whisper.cpp CPU backend (in-process)
        faster_whisper.py  # CTranslate2 INT8 backend (CPU-only)
        moonshine.py    # ONNX Runtime backend (streaming)
    polish/
        pipeline.py     # Four-stage orchestrator
        disfluency.py   # BERT ONNX / regex filler removal
        punctuation.py  # ELECTRA ONNX / rule-based punctuation
        formatting.py   # Rule-based number/date/time/currency/email formatting
        llm.py          # Qwen3-4B-Instruct-2507 via llama-cpp-python (ROCm GPU offload), in a child process
        llm_worker.py   # The child process hosting the model; ending it frees its GPU queues
    inject/
        injector.py     # Display server detection, xdotool/wtype/persistent keyboard + ydotool/clipboard, dictation spacing
tests/
    conftest.py         # Shared fixtures, optional dependency stubs
    test_app.py         # Pipeline orchestration, state transitions, latency
    test_audio.py       # Ring buffer, tones, AGC
    test_cli.py
    test_config.py
    test_focus.py       # Focused app detection
    test_hotkey.py      # Key parsing, all 4 modes, callbacks
    test_inject.py
    test_polish.py      # All polish stages + pipeline integration
    test_snippets.py    # Snippet matching
    test_state.py
    test_stt.py         # STT engine protocol + device config
    benchmarks/         # Model benchmark harness and the guarded typing harness (not run by pytest)
```

### Running tests

```bash
pip install -e ".[dev]"
pytest
pytest --cov=linux_whisper
```

Test markers:

```bash
pytest -m "not slow"          # Skip tests that load models
pytest -m "not integration"   # Skip full-pipeline integration tests
```

### Linting

```bash
ruff check src tests
ruff format src tests
```

### Agent-assisted development

This project uses a [Claude Code](https://claude.ai/claude-code) agent framework for development. The agent can autonomously plan, implement, test, review, and merge changes through an orchestrated skill system with explicit escalation rules for safety-critical areas of the codebase.

See [AGENTS.md](AGENTS.md) for the agent operating rules and [.claude/skills/](.claude/skills/) for the skill definitions.

## Technical Decisions

**Why GPU-first with CPU fallback.** The primary target is AMD systems with ROCm-capable GPUs. whisper.cpp and llama.cpp both support HIP via ggml. GPU STT brings latency from ~2.5s to ~300ms for a 5-second recording. On systems without ROCm, the same code paths fall back to CPU automatically.

**Why hybrid polish instead of a single LLM.** A single generative LLM would pay 300-500ms latency on every utterance, even trivial ones. Filler removal and punctuation are sequence-labeling tasks where encoder models are faster, deterministic, and cannot hallucinate. The LLM only activates for the ~20% of utterances containing self-corrections, saving latency and RAM for the common case.

**Why pre-roll buffer.** Users often start speaking the instant they press the hotkey, or even slightly before. The ring buffer continuously captures audio, and the 1 s pre-roll is fed into the STT engine at recording start. Without this, the first word is consistently clipped.

**Why evdev for hotkeys.** Alternatives like pynput are X11-only. The keyboard library requires root. D-Bus global shortcut portals are desktop-specific. evdev reads directly from `/dev/input/event*` and works universally on X11 and Wayland with only `input` group membership.

**Why no PyTorch.** All inference runs through ONNX Runtime, whisper.cpp, or llama.cpp. PyTorch would add ~1.2 GB of framework overhead and CUDA dependencies for no benefit.

## License

The **code** is MIT licensed. See [LICENSE](LICENSE) for details.

The **models** Linux Whisper downloads are separately licensed and are not covered
by this project's MIT grant. Check them against your own use case:

| Model | Used for | License |
|-------|----------|---------|
| Whisper large-v3-turbo | STT (default) | MIT |
| Silero VAD v6 | Voice activity detection | MIT |
| Qwen3-4B-Instruct-2507 | Self-correction (stage 4c) | Apache 2.0 |
| Parakeet TDT 0.6B v3 | STT (optional backend) | **CC-BY-4.0 — attribution required** |
| Moonshine | STT (optional backend) | See upstream model card |

Parakeet is the one to watch: CC-BY-4.0 requires attribution if you redistribute,
which the other defaults do not.
