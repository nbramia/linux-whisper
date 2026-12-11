# Linux Whisper — Agent Operating Rules

Local voice dictation for Linux. 6-stage pipeline: hotkey (evdev) → audio capture (sounddevice + Silero VAD) → STT (whisper.cpp on GPU) → polish (BERT disfluency + ELECTRA punctuation + formatting + conditional LLM) → text injection (xdotool/wtype/ydotool). Runs entirely on-device, targets < 800ms end-to-end.

Read `architecture.md` for pipeline details, `vision.md` for design principles, `pyproject.toml` for dependencies.

## Development Conventions

- Python 3.12+. Use `X | Y` unions, `match` where appropriate.
- Type hints on all function signatures, return types, and class attributes.
- `@dataclass(frozen=True, slots=True)` for config and value objects.
- `typing.Protocol` for interfaces — not ABC.
- `asyncio` for coordination. CPU-bound work goes in `asyncio.to_thread`.
- `logging.getLogger(__name__)` — never `print`.
- No PyTorch. All inference via ONNX Runtime, whisper.cpp (`pywhispercpp`), or llama-cpp.
- Ruff: rules `E, F, I, N, W, UP, B, SIM, TCH`. Line length 100.
- Tests: pytest, use fixtures, `@pytest.mark.parametrize`, markers `slow` and `integration`.
- Mock external dependencies in tests (audio devices, evdev, display servers, ONNX/GGUF models). Use `conftest.py` stubs.
- Conventional commits: `feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`.
- Branch naming: `<type>/<issue>-<short-description>`.
- **Maintain documentation as you go.** A change that alters behaviour, models, latency, or config updates `architecture.md`, `README.md`, and this file in the *same* PR — never as a follow-up.

## Pull Requests and Merging

- **Verification gate before opening a PR:** `python -m pytest tests/`,
  `ruff check src/ tests/`, and `python -c "import linux_whisper"`. A change to
  the CLI also runs `linux-whisper --help` and `linux-whisper config validate`.
- **PR body:** a summary of what and why, a bullet list of changes,
  `Closes #N` / `Refs #N`, the pasted test and lint output, and a
  latency/memory impact line — state "no impact on latency budgets or memory
  usage" explicitly when there is none.
- **Size:** under 200 changed lines across 1–3 files is the target, 200–500 is
  acceptable, and 500+ lines or 8+ files needs a justification in the
  description. A new pipeline stage, a refactor that has to be atomic, or
  generated code are good justifications.
- **Issue acceptance criteria** always include the pytest and ruff gates, and
  add a latency or memory criterion for anything touching audio, STT, or the
  polish pipeline.
- **Merging:** squash-merge and delete the branch. Use a regular merge only when
  the individual commits tell a story worth keeping. Never merge a draft PR, a
  PR with failing CI, or a branch whose suite does not pass — rebase on `main`
  and re-run pytest and ruff after resolving conflicts.

## Dependency Rebuilds

`llama-cpp-python` is built **from source with HIP** for gfx1151, not installed from a wheel:

```bash
cp -r ~/.pyenv/versions/3.12.12/lib/python3.12/site-packages/llama_cpp/lib ~/llama_cpp_lib.bak
CMAKE_BUILD_PARALLEL_LEVEL=8 \
CMAKE_ARGS="-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151" FORCE_CMAKE=1 \
  pip install --no-binary :all: --force-reinstall llama-cpp-python==<version>
```

Back up `llama_cpp/lib` first — rollback is then a file copy rather than a 20-minute rebuild.

**`--force-reinstall` upgrades transitive dependencies whether or not they need it.** The 0.3.34 rebuild silently moved numpy 2.4.6 → 2.5.2, which broke `numba` ("needs NumPy 2.4 or less") for every other project in this interpreter. llama-cpp-python does not even pin numpy. After any rebuild, check the pip conflict block and re-pin what moved:

```bash
python -c "import numba, scipy, onnxruntime, onnx_asr, pywhispercpp, llama_cpp"
```

LifeOS is unaffected by all of this — it lives in `~/.venvs/lifeos/`, never imports `llama_cpp`, and reaches its Gemma model over HTTP on port 8080. Do not point linux-whisper at that server: it serves a different model and LifeOS depends on it.

## Benchmarking Model Changes

Any change that swaps a model, quantisation, or inference backend must be gated on `tests/benchmarks/` — never merged on the assumption it is better.

```bash
python -m tests.benchmarks.run --suite all --label candidate --out /tmp/cand.json
python -m tests.benchmarks.run --compare tests/benchmarks/baseline/current.json /tmp/cand.json
```

`--compare` exits non-zero on regression. Rules:

- The harness needs real models and real audio, so it is **excluded from the default pytest run**. Only the pure scoring functions are unit-tested (`tests/test_benchmarks.py`).
- Latency numbers are hardware-specific — a baseline captured on one machine cannot gate a run from another.
- Re-baseline only *after* a candidate passes and merges. Keep the superseded baseline file.
- `passthrough` text fixtures must come out byte-identical. An edit there is the pipeline paraphrasing, which `vision.md` treats as a correctness bug — fail the candidate even if every other metric improved.
- Any non-zero `thinking_leaks` fails a run outright, regardless of other metrics.

**GPU rules for benchmark runs on nathan-linux.** Every process that touches the GPU holds one SDMA queue for its whole life. The topology allows 6 (the kernel 8), and llama-server, the LifeOS API and the whisper worker hold 3 at rest. Running three model servers and a whisper worker beside them got queue allocations refused ("No more SDMA queue to allocate"), the failure that preceded the July host freeze.

1. Before starting, count holders with `ls /sys/class/kfd/kfd/proc | wc -l`, and run only when at least 2 are free.
2. Run one GPU process at a time, and reuse it across models and runs instead of starting one per model or per run.
3. Stay clear of 03:30 to about 05:00 (LifeOS nightly sync and reindex) and of the vault index job, which runs every 15 minutes.
4. Afterwards, check that no benchmark process is left in `/sys/class/kfd/kfd/proc`, and that `journalctl -k --since -1h | grep SDMA` shows no refusal.

**Score on Nathan's own voice.** The validation set for any STT, polish or model change is `~/.local/share/linux-whisper/validation/nathan-2026-12`: 58 clips Nathan recorded on 2026-12-08, reading sentences taken from his own Claude Code prompts (references are the sentences as written; a backup lives in `~/Code/Sync/state/linux-whisper-validation/`). Score with `--fixtures-dir` pointed at it, and report a paired bootstrap interval with the point WER: at 58 clips, differences under about ±2 points are not resolvable. It is his voice and phrasing: never commit it here (this repo is public) or to any public mirror. The older `~/dictation-fixtures` holds 28 prompts an agent wrote, read on 2026-08-10.

## Escalation Rules

The agent can autonomously plan, implement, test, review, and merge changes. It **must stop and ask a human** before proceeding if any of these apply:

| Trigger | Why |
|---------|-----|
| Changes touch audio pipeline timing or latency-critical paths | The real-time audio callback runs on a dedicated thread at 32ms intervals. Latency regressions are silent and hard to diagnose. |
| Changes modify the `STTEngine` protocol in `stt/engine.py` | This is the contract across all 4 backends (whisper-cpp GPU, whisper-cpp CPU, faster-whisper, moonshine). Changing it requires updating all simultaneously. |
| Changes affect hotkey handling or evdev integration | Hotkey runs in a kernel-level input thread. Bugs here freeze the entire application or miss keypresses system-wide. |
| Changes modify state machine transitions in `state.py` | The state machine guards against illegal transitions (e.g., recording while processing). Incorrect changes cause silent pipeline corruption. |
| Adding a new dependency to `pyproject.toml` | Dependencies affect install size, startup time, and cross-platform compatibility. ROCm shared-library conflicts are real (see pywhispercpp/onnxruntime isolation). |
| Changes to the CLI interface or config schema | Config changes affect all existing users' YAML files. CLI changes affect the systemd service and documentation. |
| Any acceptance criterion is ambiguous or untestable | Implementing against vague criteria wastes effort and produces code that can't be verified. |
| Tests require real audio devices or model downloads | Tests must run in CI without hardware. Mock everything external. |

## Skill System

`/implement` takes a change from request to merged: subagents build it, another model tries to break it, it gets verified for real, and `ship <pr>` lands it.

### Standalone skills

| Skill | Purpose |
|-------|---------|
| `/draft-issue` | Create well-structured issues optimized for `/implement` |

## Hotkey Latency and Keyboard Remappers

Before investigating hotkey or overlay latency in this codebase, check for a
keyboard remapper. Toshy/xwaykeyz, keyd, kanata and similar tools `EVIOCGRAB`
the real keyboard and re-emit through a virtual uinput device; a **modifier**
hotkey then gets held while the remapper disambiguates a possible combo.

On the development machine this put `fn` about a second behind the keypress.
It is not observable from inside the app: evdev timestamps come from the
virtual device and are stamped at replay, so `kernel timestamp -> handler`
measures ~0.2ms while the real delay sits upstream of it. The 1 s audio
pre-roll independently masks the recording half of the symptom, leaving only
a visibly late overlay and pointing the investigation at the wrong component.

The decisive test is external: stop the remapper's service, try the hotkey,
start it again. Prefer a non-modifier hotkey (`capslock`, a function key, or a
modifier *combo*) over a bare modifier. Nathan keeps `fn`, so the development
machine runs Toshy with `suspend = 0.2` (default 1 s) and the app keeps 1 s of
pre-roll. Measure the remapper's hold with a uinput keyboard that has a full
letter set (Toshy grabs only "keyboard-ish" devices), reading event
timestamps on the remapper's virtual output.

## Audio Stack Restarts

On the development machine, PipeWire and WirePlumber are restarted routinely, for example by Bluetooth changes from other tools. When that happens the input stream's callbacks stop, and PortAudio can then leak native memory without bound. `AudioPipeline`'s watchdog reopens the stream after 1.5 s without callbacks; see "Losing the input device" in `architecture.md`. To test it, restart the audio stack under a running pipeline (`systemctl --user restart pipewire wireplumber filter-chain`) and watch RSS for at least 90 s: the leak starts 15–75 s after the restart. Do it only while Nathan is idle (`gdbus call --session --dest org.gnome.Mutter.IdleMonitor --object-path /org/gnome/Mutter/IdleMonitor/Core --method org.gnome.Mutter.IdleMonitor.GetIdletime`), because it breaks every audio client on the machine. The memory caps in `contrib/systemd/linux-whisper.service` are the backstop. Keep them in the shipped unit.

## Memory Pressure

When the development machine is loaded (CI, many agent sessions, swap full), an idle dictation process gets swapped out and the next fn press stalls on disk for seconds: the audio watchdog fires, the kernel drops keyboard events, and the dictation is lost. The main process therefore locks the pages it touches (`memlock.py`, `mlock2(MLOCK_ONFAULT)` per mapping), the unit sets `CPUWeight=1000`, and homelab's `MemoryMin` on the user slice protects the rest. Do not lock the GPU worker or put the stage 4c model on the GPU: both were in place when the amdgpu ring resets of 2026-12-08 happened, and Nathan had them reversed. Check `VmLck`/`VmSwap` in `/proc/<pid>/status` and the "Keeping the ... in RAM" log lines when investigating a stall. Never provoke an OOM kill on nathan-linux to test this: it pages Nathan. Memory caps and `homelab-ci.slice` belong to homelab, as does any `MemoryMin` protection on `user.slice`.

## Latency Budgets

Referenced during planning to assess whether a change is safe.

| Stage | GPU (default) | CPU fallback |
|-------|--------------|-------------|
| 1. Hotkey detection | < 5ms | < 5ms |
| 2. Audio + VAD + AGC | < 10ms | < 10ms |
| 3. STT (whisper.cpp large-v3-turbo), after release | ~285ms; ≤ one 30 s window for long dictations | ~2.5s |
| 4a. Disfluency removal | < 15ms | < 15ms |
| 4b. Punctuation | < 15ms | < 15ms |
| 4d. Number/date formatting | < 1ms | < 1ms |
| 4c. LLM correction (conditional) | ~150ms | ~370ms nominal; over the 3 s budget measured under load (the development machine runs it on CPU since 2026-12-08) |
| 5. Text injection (persistent keyboard, 110 chars) | ~45ms (~0.4ms/char) | same |
| **Total (simple, 110 chars)** | **~385ms** | **~2.6s** |
| **Total (with LLM)** | **~535ms** | **~2.9s** |

The default STT backend is whisper.cpp large-v3-turbo on the ROCm GPU, in a subprocess worker (the pywhispercpp/onnxruntime `libamdhip64` conflict is why). The worker is stopped after `stt.gpu_idle_unload_s` idle seconds (default 1200, `0` = never) to free its VRAM and SDMA queue, so the first dictation after a long idle pays a model reload (the app also preloads the worker in the background at startup, so this rarely hits the first dictation after a start; the LLM preload is chained after it, because a llama.cpp load that overlaps the worker's startup handshake wedged the engine lock in testing): ~4s on an idle GPU, measured up to 31s on the development machine, blocking the hotkey thread throughout (the daemon recovers from the input events the kernel drops meanwhile by resyncing key state on `SYN_DROPPED`). The app feeds audio to the engine during recording, and the GPU engine transcribes each completed 30 s window (cut at the quietest 200 ms of its last 5 s) on a background thread while the user is still speaking, applying gain control per window. Only the tail is left at release, so dictations over 30 s finish in about the time of one window (~0.25 s in `finalize` for 65-83 s, against ~1.2 s for one whole-recording request). A tail with nothing above the noise floor is skipped, because whisper hallucinates on silence; so is a whole recording under one window, which would otherwise type "Thank you." for a muted microphone or an empty tap. The stage 4c LLM is preloaded in the background when the app is ready and released after `polish.llm_idle_unload_s` idle seconds (default 1200, `0` = never); it runs in a child process (`polish/llm_worker.py`) so that release ends the process, the only way ROCm gives back a process's GPU queues; each recording start reloads it in the background, so the 4c budget below assumes a warm model. The self-correction detector in `polish/disfluency.py` gates that stage: keep the benchmark's `llm_invocations` equal to its `self-correction` fixture count.

**Benchmark corpora do not decide the default; recorded dictation does.** Parakeet TDT v3 beat whisper on LibriSpeech (0.54% vs 1.48% WER, 191ms vs 285ms p50) and was made default on that basis — then lost 49.3% to 21.5% on 28 real dictation clips. LibriSpeech contains no digits, symbols, or filenames, so it never tested inverse text normalisation, which is most of what dictation is. Always confirm an STT change against `--fixtures-dir` recordings before touching the default.

## Key Files

| File | Role |
|------|------|
| `app.py` | Main orchestrator — wires all pipeline stages, manages async lifecycle |
| `config.py` | Frozen dataclass config, YAML loading, validation |
| `state.py` | Async state machine: IDLE → RECORDING → PROCESSING → IDLE |
| `hotkey.py` | evdev global hotkey daemon, 4 modes (auto/hold/toggle/vad-auto); `input_generation` counts other key and mouse-button presses for dictation spacing; resyncs key state from the devices after a kernel `SYN_DROPPED` |
| `audio.py` | Ring buffer, Silero VAD, AGC, feedback tones, sounddevice capture; watchdog that reopens a lost input stream; bounded chunk queue |
| `stt/engine.py` | `STTEngine` protocol + factory. All backends implement this. |
| `stt/whisper_gpu.py` | GPU STT — subprocess isolation, pipe-based IPC with worker |
| `polish/pipeline.py` | Four-stage orchestrator: disfluency → punctuation → formatting → LLM |
| `polish/llm.py` | Qwen3 4B via llama-cpp in a child process (`llm_worker.py`) so idle unload frees its GPU queues, ROCm GPU offload, context-aware prompts |
| `focus.py` | Focused app detection (X11/Sway/Hyprland) for tone adaptation |
| `snippets.py` | Voice snippet matching — fuzzy, bypasses polish pipeline |
| `inject/injector.py` | Display server detection, 4 injection backends (Wayland types through one virtual keyboard kept open from startup, named so Toshy does not grab it), `leading_space` rule for successive dictations |
| `overlay.py` | GTK3 (via XWayland) floating recording pill — primary recording indicator, on the primary monitor under Wayland (XWayland's pointer position is stale there), never takes focus, click-through; four looks: recording, amber "loading model", blue "transcribing", red "microphone is muted" (a recording of exact zeros is reported, not transcribed) |
