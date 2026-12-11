# Linux Whisper — Architecture

## Hardware Profile

The primary development target is an AMD-based Linux workstation:

| Component | Spec |
|-----------|------|
| CPU | AMD Ryzen AI MAX+ 395 — 16 cores / 32 threads |
| ISA Extensions | AVX-512 (including BF16, VNNI), AVX2, SSE4.2 |
| RAM | 64GB unified (shared with iGPU) |
| GPU | Radeon 8060S (RDNA 3.5 iGPU, gfx1151) — ROCm driver loaded |
| NPU | XDNA2 (AMD Ryzen AI) — future acceleration target |
| GPU Compute | ROCm recognized (rocminfo/rocm-smi work), but PyTorch ROCm for gfx1151 is experimental |

**Key constraint:** No NVIDIA GPU. All CUDA-dependent tools (faster-whisper GPU mode, CTranslate2 CUDA, NeMo) are unavailable.

**Key advantage:** ROCm 7.2 with gfx1151 support enables GPU-accelerated inference via ggml's HIP backend. Both whisper.cpp (STT) and llama.cpp (LLM) run on the Radeon 8060S iGPU. AVX-512 with VNNI and BF16 provide fast CPU fallback. 64GB unified RAM eliminates memory pressure.

## System Overview

```
┌───────────────────────────────────────────────────────────────────────┐
│                          Linux Whisper                                │
│                                                                       │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────────────────┐   │
│  │  Input    │→│  Audio    │→│   STT    │→│  Polish Pipeline    │   │
│  │  Manager  │  │  Pipeline │  │  Engine  │  │  (hybrid 4-stage)  │   │
│  └──────────┘  └──────────┘  └──────────┘  └─────────┬───────────┘   │
│       ↑                                               │               │
│  ┌──────────┐                                   ┌─────▼───────────┐   │
│  │  Hotkey   │                                   │  Text Injector  │   │
│  │  Daemon   │                                   │  (X11/Wayland)  │   │
│  └──────────┘                                   └─────────────────┘   │
│       ↑                                               │               │
│  ┌──────────┐                                   ┌─────▼───────────┐   │
│  │  System   │                                   │  Focused App    │   │
│  │  Tray     │                                   │  (any text      │   │
│  └──────────┘                                   │   field)        │   │
│                                                  └─────────────────┘   │
└───────────────────────────────────────────────────────────────────────┘
```

## Pipeline Stages

The end-to-end pipeline has 6 stages. Each stage has a latency budget:

| Stage | Component | Latency (GPU) | Latency (CPU) | Notes |
|-------|-----------|--------------|---------------|-------|
| 1 | Hotkey detection | < 5ms | < 5ms | Kernel-level evdev input event |
| 2 | Audio capture + VAD + AGC | < 10ms | < 10ms | PipeWire stream, Silero VAD, auto gain control |
| 3 | Speech-to-text | **~285ms** | ~2.5s | whisper.cpp large-v3-turbo (GPU via ROCm HIP); after release, only the last ≤30 s window is left (GPU) |
| 4a | Disfluency removal | < 15ms | < 15ms | BERT token classifier / regex fallback |
| 4b | Punctuation + caps | < 15ms | < 15ms | ELECTRA-small classifier / rule-based |
| 4d | Number/date formatting | < 1ms | < 1ms | Rule-based spoken-form conversion |
| 4c | Self-correction + grammar | **~150ms** | ~370ms | Qwen3-4B-Instruct-2507 Q4_K_M (GPU), only when needed |
| -- | Focused app detection | < 10ms | < 10ms | xdotool/swaymsg/hyprctl subprocess |
| 5 | Text injection | **~45ms** | ~45ms | Persistent virtual keyboard: ~0.4ms per character (110-char sentence); xdotool/wtype/clipboard |
| **Total (simple)** | | **~385ms** | ~2.6s | **No self-corrections detected**, 110-character sentence |
| **Total (complex)** | | **~535ms** | ~2.9s | **Self-corrections present → LLM invoked** |

Stage 3 (STT) receives audio while recording: the app feeds each 36 ms chunk to the engine as it arrives, after the pre-roll fed at recording start. The default backend is **whisper.cpp large-v3-turbo** with ROCm GPU acceleration via ggml's HIP backend, running in a **separate subprocess** to avoid a shared-library conflict with onnxruntime (both link `libamdhip64`). The `WhisperGPUEngine` spawns a worker process that loads pywhispercpp, communicates via deadline-bounded stdin/stdout frames, and stays warm between transcriptions — until it has been idle (no stream in progress, no transcription) for `stt.gpu_idle_unload_s` seconds, 20 minutes by default. It is then stopped through the normal shutdown path, so its ~4GB of VRAM and one of the GPU's eight hardware SDMA queues go back to other GPU jobs (each of the three resident engines — the dictation app and two voice relays — otherwise pins a queue forever, starving nightly embedding jobs). `start_stream` cancels the countdown and `finalize`/`reset` restart it, so a stream is never unloaded mid-recording; the next stream after an unload starts a fresh worker through the normal replacement path, adding the model load to that one dictation: about 4 s on an idle GPU, but loads of 14–31 s have been measured on this machine. To keep that load out of the first dictation after a start, the app calls the engine's optional `preload()` once it is ready (and after a backend switch). That loads the worker on a background thread and then starts the idle countdown. Only after that does the stage 4c LLM preload start, chained through `preload(then=...)`. A llama.cpp load running alongside the worker's startup handshake made the preload thread vanish mid-`select()` on this machine, leaving the engine lock held, so every later dictation blocked. Never load the two at once. A stream started during that load waits for it rather than starting a second worker, and a failed preload is logged and retried by the first stream. That load runs inside `start_stream` on the hotkey thread, so the hotkey daemon stops reading input while it waits (see the Hotkey Daemon section). One lock guards the worker handle against the timer thread but is released during inference, so a hotkey-thread `start_stream` never waits behind a transcription, and an in-flight transcription blocks unloading just as an open stream does. The timer holds only a weak reference so a discarded engine is still collected. `0` disables unloading. A startup, IPC, protocol, malformed-success payload, or inference failure kills and reaps the process before a later stream starts a replacement, while a completed recognition with no segments remains a normal silence result. Successful frames must reproduce the worker's joined segment text and must have finite, non-negative, ordered timings; an end time (or start time) beyond the measured clip is clamped to the clip duration, because whisper.cpp predicts it on silence-padded audio, and the transcription is kept. On systems without ROCm, it falls back to CPU automatically.

**Vocabulary prompt (`stt.vocabulary`).** The worker passes the configured words to whisper.cpp as its initial prompt (`"LifeOS, Tailscale, worktree."`), set once when the model loads because pywhispercpp keeps construction parameters for every later call; the CPU whisper.cpp backend does the same, and other backends ignore it. whisper treats the prompt as text that came just before the audio, so it spells the user's own terms the user's way without adding words. On Nathan's 58-clip validation set, a list of 25 terms taken from his whole prompt history (not from the clips' errors) together with the spoken-symbol and comma fixes in stage 4 cut word errors from 9.2% to 7.0% (paired bootstrap 95% interval −4.0 to −0.5 points; 13 clips better, 3 worse), fixing "TLCL" to Tailscale, "Life of us" to LifeOS and "sub-agents" to subagents, at no latency cost. Its side effects were "Mac Mini" pulled towards "MacMani" by "MacBook", "auth" written "OAuth", and spoken punctuation written out more often, which stage 4d now converts.

**Windowed transcription of long dictations (GPU engine).** Whenever the audio not yet sent reaches one whisper window (30 s), `feed_audio` cuts it at the centre of the lowest-energy 200 ms frame in the window's last 5 s, hands the part before the cut to a background thread, and carries the rest into the next window. Each window thread waits for the previous one, so windows reach the worker in audio order, holds the IPC lock only for its request/response pair, and counts as in flight, so the idle-unload timer cannot fire mid-window. `feed_audio` itself only appends to a buffer and starts the thread; finished windows' segments come back from later `feed_audio` calls as partials. At release, `finalize` joins the windows, transcribes the remaining tail (at most one window) and returns the full result, with segment times offset to the recording timeline. The wait after release is therefore about that of a single window whatever the dictation's length: measured with dictation fixtures fed in real time, `finalize` takes ~0.25-0.27 s for 65 s and 83 s recordings, against 1.14-1.27 s for the same recording sent as one request. Each window is decoded without whisper's own long-form seeking, which on ten 64-97 s fixture concatenations gives 16.1% corpus WER against 23.9% for one whole-recording request. A tail is skipped rather than sent when no 100 ms of it (a partial last frame counts) is louder than twice the stream's noise floor (its quietest 200 ms) and none is louder than an absolute 0.01 of full scale (−40 dBFS), because whisper invents text such as "Thank you." for audio that holds no speech. Audio whose loudest 100 ms stays under 0.004 of full scale (−48 dBFS) counts as silent whatever the floor, since in a very quiet room the floor can be 0.0009 and a faint rustle then doubles it. On the 28 dictation fixtures, trailing silence peaks at 0.0049–0.0077 and final words at 0.016 or more. The ceiling is above the app's 0.004 speech-meter threshold on purpose, because real trailing silence on this microphone exceeds 0.004. A recording shorter than one window is sent as one request at `finalize`, unless the same test, against the recording's own quietest 200 ms, finds nothing in it: room noise only, or the zeros a muted microphone delivers. Then nothing is transcribed or typed, instead of "Thank you.". A failed window reaps the worker through the normal path, later windows of that stream are not sent, and `finalize` raises the failure once. Gain control (`audio.auto_gain`) is applied by the GPU engine to each window and to the tail, since the whole recording does not exist when the first window leaves; for the other backends, which only buffer, the app still collects the recording and applies gain to all of it at release.

Parakeet TDT v3 is also available and is faster, but loses badly on real dictation because it does not do inverse text normalisation — see "Parakeet TDT Backend" under Testing Strategy. Stages 4a, 4b, and 4d are fast encoder/rule-based models. Stage 4c (generative LLM) is only invoked when the disfluency detector flags self-corrections. Voice snippet matches bypass the entire polish pipeline.

---

## Stage 1: Input Manager

### Hotkey Daemon

Captures global hotkeys regardless of focused application.

**Implementation:** `evdev` — reads directly from `/dev/input/event*` devices. This works on both X11 and Wayland without requiring root (user must be in the `input` group). No dependency on desktop environment.

The daemon also opens pointer devices, for button presses only, and counts key and mouse-button presses other than the hotkey and bare modifiers in `input_generation`; the spacing rule in Stage 5 reads it. ydotool's virtual keyboard is never opened.

**Dropped input events:** the start callback runs on the daemon thread and can block it for as long as an STT model load takes. If input keeps arriving meanwhile, the device's kernel buffer overflows; the kernel then discards the queued events, which can include the hotkey's release, and sends `SYN_DROPPED` instead. Without recovery a hold-to-talk recording would never stop. The daemon follows the evdev protocol: it discards that device's events up to the next `SYN_REPORT`, then reads the real key state of every keyboard (`active_keys()`, all keyboards because the hotkey and its modifiers can be on different ones). A hotkey or combo modifier that is no longer down gets its release replayed, which stops a hold or auto-hold recording; toggle and double-tap recordings ignore releases as usual. A press that was lost is only recorded as held and never starts a recording. Pointer devices that drop events are not resynced. A drop on any device counts as one `input_generation` step, since the lost events may have been typing or clicks.

**Why not alternatives:**
- `keyboard` (Python lib): Requires root on Linux
- `pynput`: X11-only, broken on Wayland
- `xbindkeys`: X11-only
- D-Bus global shortcuts portal: GNOME/KDE only, not universal

**Modes:**
- **Auto (default):** Automatically detects hold vs double-tap. Hold the key for longer than 300ms and it behaves as hold-to-talk (stops on release). Double-tap quickly and it enters toggle mode (stays recording until the next tap). Best of both worlds with zero configuration.
- **Hold:** Recording starts on key-down, stops on key-up. Simplest, most reliable.
- **Toggle:** First press starts recording, second press stops. Better for long dictation.
- **VAD-auto-stop:** Recording starts on key-down, stops automatically when silence is detected for N seconds. Best for hands-free.

**Default hotkey:** `Ctrl+Shift+E` (low conflict, ergonomic).

### State Machine

```
     ┌─────────┐  hotkey down   ┌───────────┐  hotkey up    ┌────────────┐
     │  IDLE   │──────────────→│ RECORDING │─────────────→│ PROCESSING │
     └─────────┘               └───────────┘              └──────┬─────┘
          ↑                                                       │
          └───────────────────────────────────────────────────────┘
                              text injected / error
```

---

## Stage 2: Audio Pipeline

### Capture

**Backend:** PipeWire (with PulseAudio compatibility fallback).

PipeWire is the default audio server on modern Linux (Fedora 34+, Ubuntu 22.10+, Arch). We use the PipeWire API directly via `sounddevice` (which wraps PortAudio, which supports PipeWire). Fallback to PulseAudio for older systems.

**Format:**
- Sample rate: 16kHz (native for all target STT models)
- Channels: Mono
- Bit depth: 16-bit signed integer (converted to float32 for model input)
- Buffer size: 512 samples (32ms at 16kHz) — balances latency vs. overhead

### Losing the input device

PortAudio reaches PipeWire through ALSA's `pipewire` plugin. When the audio stack restarts (`systemctl --user restart pipewire wireplumber`, which Bluetooth changes on this machine do routinely), the open stream does not fail: its callbacks stop. Between 15 and 75 seconds later, PortAudio's ALSA thread can fall into an xrun-recovery loop (`PaAlsaStream_HandleXrun` → `AlsaRestart` → `snd_pcm_prepare`, failing forever) that leaks native memory at about 200 MB/s while printing four stderr lines per iteration. No Python object grows, so no queue bound can stop it.

`AudioPipeline` therefore supervises the stream. A watchdog task checks every 0.5 s and treats the input as lost when no callback has arrived for 1.5 s (they normally arrive every 32 ms) or PortAudio has ended the stream. It aborts the stream, which takes about 10 ms and never waits on the dead device, and opens a new one on the default device. A reopen counts only once the new stream delivers a callback. Failed or silent reopens retry with backoff from 0.5 s, doubling to a 10 s ceiling. The watchdog acts before the xrun loop can start, and no PortAudio re-initialisation is needed: a plain reopen reconnects to the new PipeWire. A recording in progress keeps its pre-roll and continues on the new stream, with a gap of about 2 s.

Chunks pass from the callback thread to the event loop through a queue bounded at two minutes of audio (3,333 windows, matching the ring buffer). If the consumer falls that far behind, the oldest chunk is dropped and a warning logged. The end-of-recording marker is always the newest entry, so it survives.

The shipped systemd unit (`contrib/systemd/linux-whisper.service`) also caps memory (`MemoryHigh=8G`, `MemoryMax=10G`), so a leak in any native library is contained to the service and cannot exhaust the machine.

**GPU resets and losing the desktop session.** On the development machine the amdgpu driver has hung the graphics ring under heavy load ("ring gfx_0.0.0 timeout", then "MES failed to respond"), and the failed ring reset escalated to a full GPU reset: twice on 2026-12-08, each time while a whisper transcription was running on a loaded machine, once also crashing the desktop session. The GPU worker's memory lock and the GPU-resident stage 4c model, both in place at the time, were reversed afterwards (see the next paragraph and Stage 4c). A reset kills the GPU worker mid-transcription (and the LLM child, when it ran on the GPU); the app reaps them and starts a new worker on the next dictation. The worker's stdout is a copy made before anything loads, with fd 1 pointed at stderr, because ggml's abort prints a gdb backtrace to stdout, which on the protocol pipe arrived as a multi-megabyte "response". When Xwayland goes down with the session, GTK ends the process (the pill and tray draw through it). The unit is `PartOf=graphical-session.target`, so it stops with the session and starts again at the next login instead of restarting into an empty `DISPLAY`. And if it does start without a display, the tray and overlay are skipped with a warning rather than failing start-up (pystray connects to X at import), so dictation still works.

**Memory pressure from other work.** Between dictations the app is idle, so when other work fills the machine's memory the kernel swaps out and evicts its pages: on the development machine, after seven idle hours with builds and agent sessions running, the main process was 65 MB resident with 44 MB in swap, and the GPU worker 143 MB resident with 105 MB in swap. The next fn press then waited on a saturated disk (30% of the time stalled on IO) for every page the hotkey thread, the audio callback and the overlay touched. The whole process stalled for about 8 s: the watchdog declared the input lost, the kernel dropped the keyboard's events, the key-state resync found the hotkey down and recorded 23 s of nothing. So the main process, once every thread and stream exists (right after "Ready"), locks its memory with `mlock2(MLOCK_ONFAULT)` on each mapping that holds memory (`memlock.py`): a page is pinned once touched, so its working set (about 120 MB) stays resident without faulting in the 2.5 GB of address space it maps. Reserved holes and GPU device mappings are skipped because `RLIMIT_MEMLOCK` counts locked address space. The GPU worker is not locked. It was for a few hours on 2026-12-08, and both GPU resets of that day (see "GPU resets" above) came in that window, each during a transcription on a heavily loaded machine; nothing in the journal showed a ring timeout from early November until then. The diagnosis is only moderately confident, but pinned worker memory under memory and disk pressure is the main suspect, so it was taken off, and homelab's `MemoryMin` protection on the user slice now keeps the service resident instead. Later mappings are not locked, so growth is never refused. A refused lock is logged and the app runs unprotected; the 8 GB memlock limit on the development machine is ample, but most distributions default to 8 MB. The LLM child is not locked either. The unit also sets `CPUWeight=1000`, so dictation's threads run before other user services (agent sessions) when the CPU is contended. Neither reaches work outside the user session, such as CI in a system slice: cgroup memory protection (`MemoryMin`) would, but it only takes effect when every ancestor cgroup up to `user.slice` grants it, which needs root.

### Voice Activity Detection (VAD)

**Model:** Silero VAD v6

**Window size is 576 samples (36ms at 16kHz), not 512.** v5 used 512; v6 requires 576. This is a trap rather than a detail: the v6 graph accepts a 512-sample window without raising, then returns ~0.001 for every window including unambiguous speech. Voice activity detection is silently dead while logs, tests, and hold-to-talk dictation all still look healthy — only VAD-driven auto-stop breaks. Measured on LibriSpeech test-clean: 0.0% of speech frames cross the 0.6 threshold at 512, versus 69-90% at 576.

The model declares its input dimension dynamically, so the window size cannot be read from the graph. `tests/benchmarks/run.py --suite vad` is the guard: it scores speech detection rate plus false-positive rates on silence and low-level noise, and the compare gate fails when the speech rate collapses.

The capture blocksize (`audio.buffer_size`, 512) and the VAD window are deliberately independent — an accumulator re-chunks capture blocks into VAD windows.

- ~1ms inference per 32ms audio chunk on CPU
- Detects speech onset within 50ms
- Detects speech offset within 200ms (configurable)
- Pre-trained, no fine-tuning needed
- Used for: auto-stop mode, trimming silence from start/end of recordings, filtering noise-only activations

**Ring Buffer:**
Audio is captured into a lock-free ring buffer. The VAD runs on every chunk. When the hotkey is released (or VAD auto-stop triggers), the buffer contents between the first and last speech frames are extracted and sent to Stage 3.

For streaming mode, audio chunks are forwarded to the STT engine in real time as they pass VAD, without waiting for the recording to end. The GPU whisper engine uses this to transcribe completed 30 s windows while the user is still speaking (see Pipeline Stages).

### Audio Feedback

Start/stop cues are played via `sounddevice` output stream:
- **Recording start:** Short rising tone (50ms, 880Hz→1760Hz)
- **Recording stop:** Short falling tone (50ms, 1760Hz→880Hz)
- Generated programmatically — no audio file dependencies

---

## Stage 3: Speech-to-Text Engine

### Model Strategy

We support multiple STT backends selected at startup. The engine interface is abstract — all backends implement the same protocol. The default is optimized for our target hardware (CPU with AVX-512, no NVIDIA GPU).

#### Primary: faster-whisper large-v3-turbo (Default)

| Attribute | Value |
|-----------|-------|
| Parameters | 809M |
| Architecture | Whisper encoder-decoder, INT8 via CTranslate2 |
| Avg WER (Open ASR datasets) | 7.25% |
| Mode | Batch (processes complete audio after recording ends) |
| Runtime | CTranslate2 (INT8 quantization, AVX-512 optimized) |
| RAM | ~4GB (Q8) |
| Languages | 99 languages |

**Why faster-whisper large-v3-turbo:**
- **Best transcription quality on CPU.** Noticeably better output than smaller models in practice.
- **Built-in Silero VAD filter** handles silence trimming well, reducing noise-only segments.
- **CTranslate2 INT8** leverages AVX-512 VNNI for fast quantized inference on the target CPU.
- **No PyTorch dependency.** CTranslate2 is a standalone C++ inference engine.
- **Hot-swappable** from the system tray menu at runtime without restarting the application.

#### Alternative: Moonshine v2 Medium (Low-Latency Streaming)

| Attribute | Value |
|-----------|-------|
| Parameters | 244.9M |
| Architecture | Sliding-window streaming encoder |
| Avg WER | 6.65% |
| Streaming | Native — 80ms algorithmic lookahead |
| Runtime | ONNX Runtime (CPU) |
| RAM | ~500MB |

For users who prefer streaming output (words appear as you speak) or need lower memory usage. Designed for CPU/edge with 6.65% WER at 245M params.

#### Alternative: Moonshine v2 Tiny (Minimal)

| Attribute | Value |
|-----------|-------|
| Parameters | 33.6M |
| TTFT | ~50ms |
| WER | 12.01% (avg) |
| RAM | ~150MB |

For users who prioritize speed over accuracy (short commands, quick notes). The 50ms TTFT is near-imperceptible.

#### Fallback: whisper.cpp (Highest Accuracy)

For batch-mode transcription via GGML quantization.

| Model | Params | Avg WER | Quantization | RAM | CPU Performance |
|-------|--------|---------|-------------|-----|-----------------|
| large-v3-turbo Q8_0 | 809M | 7.25% | 8-bit GGML | ~4GB | Fast on AVX-512 |
| large-v3-turbo Q5_1 | 809M | ~7.3% | 5-bit GGML | ~2.5GB | Fastest |
| distil-large-v3.5 Q8_0 | 756M | 7.10% | 8-bit GGML | ~3.5GB | English only, best WER in Whisper family |

whisper.cpp has explicit AVX-512 optimization paths and runs well on this CPU. Not streaming, but fast enough for short utterances in batch mode.

#### Future: ROCm GPU Acceleration

The Radeon 8060S iGPU is visible to ROCm (gfx1151) and reports as a compute-capable agent. However:
- PyTorch is currently installed with CUDA 12.8 backend, not ROCm
- gfx1151 (RDNA 3.5) is a brand-new target — framework support is experimental
- If ROCm + PyTorch stabilizes for gfx1151, faster-whisper or Moonshine could potentially offload to the iGPU

This is a v0.3+ exploration item, not a launch dependency.

#### Future: XDNA2 NPU Acceleration

The Ryzen AI MAX+ 395 includes an XDNA2 Neural Processing Unit. AMD's Ryzen AI SDK is maturing but Linux support is still early. If/when ONNX Runtime gains XDNA2 execution provider support on Linux, Moonshine v2 (already ONNX) could run on the NPU with near-zero CPU impact.

### Benchmark Context: Open ASR Leaderboard (March 2026)

For reference, current top models and where our choices sit:

| Rank | Model | Avg WER | Params | CPU-Viable | Notes |
|------|-------|---------|--------|------------|-------|
| 1 | IBM Granite 4.0 1B Speech | 5.52% | ~2B | Possible but heavy | New #1, just released Mar 2026 |
| 2 | NVIDIA Canary-Qwen 2.5B | 5.63% | 2.5B | No (NeMo/CUDA) | |
| 5 | NVIDIA Canary-1B-Flash | 6.35% | 883M | No (NeMo/CUDA) | |
| 6 | NVIDIA Parakeet-TDT 0.6B v3 | 6.34% | 600M | Yes (INT8 ONNX via `onnx-asr`) | ← Available, not default |
| — | Moonshine v2 Medium | 6.65% | 245M | Yes — designed for it | ← Our alternative (streaming) |
| 8 | Distil-Whisper v3.5 | 7.10% | 756M | Yes (faster-whisper) | ← Available option |
| 9 | Whisper large-v3 | 7.14% | 1.55B | Slow | |
| 10 | Whisper large-v3-turbo | 7.25% | 809M | Yes (faster-whisper INT8) | ← Previous default, still supported |

The "CPU-Viable: No (NeMo/CUDA)" note against Parakeet was true when this table was written and is not any more — `onnx-asr` runs the INT8 ONNX export on plain ONNX Runtime with no NeMo and no CUDA.

Note what this table does **not** measure: every WER here comes from read-prose corpora containing no digits, symbols, or filenames. See "Parakeet TDT Backend" below for why that inverted the ranking on real dictation.

Our default (faster-whisper large-v3-turbo) offers the best practical quality on CPU with INT8 quantization. Moonshine v2 Medium remains available for users who want streaming output or lower memory usage.

### Engine Interface

```python
class STTEngine(Protocol):
    def start_stream(self) -> None:
        """Prepare for streaming audio input."""

    def feed_audio(self, chunk: np.ndarray) -> list[TranscriptSegment]:
        """Feed an audio chunk, return any new transcript segments."""

    def finalize(self) -> TranscriptResult:
        """Signal end of audio, return final transcript."""

    def reset(self) -> None:
        """Reset state for next utterance."""
```

All backends implement this interface. Batch backends buffer internally and only return results from `finalize()`. The GPU whisper.cpp engine transcribes completed 30 s windows in the background as audio is fed, returns their segments from later `feed_audio()` calls as partials, and returns the full ordered transcript from `finalize()`.

### Model Management

Models are downloaded from Hugging Face Hub on first use and cached in `~/.cache/linux-whisper/models/`. The app sets `HF_HUB_OFFLINE=1` after initial download to guarantee offline operation.

A CLI command handles model management:
```bash
linux-whisper models list          # Show available/downloaded models
linux-whisper models download <id> # Download a specific model
linux-whisper models default <id>  # Set the default model
```

---

## Stage 4: Polish Pipeline (Hybrid 3-Stage)

This is what separates dictation from transcription. Rather than sending everything through a single generative LLM (like Wispr Flow does with cloud Llama), we use a hybrid pipeline that's faster, more predictable, and cannot hallucinate for the most common operations.

### Why Hybrid?

| Approach | Pros | Cons |
|----------|------|------|
| Single LLM for everything | Simple architecture | Can hallucinate, add words, paraphrase; always pays LLM latency even for trivial cleanup |
| Encoder-only models | Deterministic, fast (~10ms), zero hallucination risk | Can't resolve self-corrections or rephrase |
| **Hybrid (our approach)** | **Fast path for 80%+ of cases; LLM only when genuinely needed** | **Slightly more complex pipeline** |

### Stage 4a: Disfluency Removal (BERT Token Classifier)

**Task:** Tag and remove filler words, repetitions, and false starts.

**Model:** Fine-tuned BERT-base for disfluency detection (~110M params, ~440MB)

- Sequence labeling (BIO tags), not generation — **cannot hallucinate or add content**
- Trained on Fisher/Switchboard corpora for English disfluency detection
- Identifies: filled pauses ("um", "uh"), discourse markers ("like", "you know", "I mean", "basically"), repetitions ("I I I think"), false starts ("we should go to the— let's stay here")
- F1 ~91% on Switchboard benchmark
- Inference: ~10ms on CPU for typical utterance length
- Can use a compressed 6-layer distilled variant (~1.3MB at INT8) with F1 ~88.4% if memory is critical

**Example:**
```
Input:  "um so I was I was thinking we should uh probably move it"
Output: "I was thinking we should probably move it"
Tags:   [RM][RM][KEEP][KEEP][RM][RM][KEEP][KEEP][KEEP][RM][KEEP][KEEP][KEEP]
```

### Stage 4b: Punctuation & Capitalization (ELECTRA-Small)

**Task:** Add punctuation (commas, periods, question marks) and fix capitalization.

**Model:** Two consecutive ELECTRA-small models (~14M params each, ~60MB total)

- Token classification: each token gets a punctuation label (NONE, COMMA, PERIOD, QUESTION) + capitalization label
- Latency of just 4 tokens — suitable for streaming output
- **Outperforms GPT services** on punctuation restoration benchmarks (Polacek et al., Interspeech 2023)
- No risk of content modification — only inserts punctuation characters and adjusts case
- Inference: ~5ms on CPU

**Alternative:** NVIDIA NeMo Punctuation DistilBERT (~207MB) — handles the same task with a single model. Slightly heavier but well-tested.

**Example:**
```
Input:  "i was thinking we should probably move it to friday can you update the ticket"
Output: "I was thinking we should probably move it to Friday. Can you update the ticket?"
```

**What runs on the development machine:** the ELECTRA models are not installed there, so the rule fallback runs: sentence capitalisation, a final period, and a comma before clause words ("and", "or", "so", "if", "then"...). The comma rule applies only to unpunctuated text (CTC backends). whisper already punctuates, and on Nathan's own dictations the rule put a comma before nearly every "and" ("Go back, and review the issue, and..."): 32 such commas over 58 clips whose references hold 2. Input containing any of `.,;:?!` is therefore treated as punctuated by the STT engine and keeps its commas.

**Stage 4d also writes spoken symbols** (`_format_spoken_symbols` in `polish/formatting.py`): "slash goal" becomes `/goal`, a run like "src slash linux underscore whisper slash stt slash parakeet dot py" becomes `src/linux_whisper/stt/parakeet.py` ("in slash var slash log" keeps "in": `in /var/log`), "max underscore default underscore threads" becomes `max_default_threads`, "the dot env file" becomes `.env`, and "quote ... end quote" (or "unquote", "close quote") becomes quotation marks. whisper usually writes these itself, but not always, and its vocabulary prompt (below) makes it spell them out more often. A bare "quote" ("we should quote the customer") is left alone.

### Stage 4c: Self-Correction Resolution & Grammar (Generative LLM)

**Task:** Resolve self-corrections ("at 2... actually 4") and fix grammar that encoder models can't handle.

**Trigger:** Only invoked when Stage 4a detects a self-correction. For simple dictation without one, this stage is **skipped entirely**. The detector (`_detect_self_corrections` in `polish/disfluency.py`) fires only on markers that signal a change of mind, because every positive pays the slowest stage in the pipeline. Any one of these is enough:

1. An explicit correction phrase: "no wait", "actually no", "no sorry", "I mean", "or rather", "scratch that" (and mirror orders such as "wait no").
2. A pause before the marker — comma, spaced dash or ellipsis — as in "Tuesday, sorry, Wednesday", unless the next word makes it a stock phrase ("sorry for the delay", "no problem", "wait for the build").
3. A bare marker whose repair repeats the reparandum: the first word after it repeats a content word just before it ("meet at 3 sorry meet at 5"), or it sits between two values of the same kind — numbers, weekdays, months ("at two actually make it four").
4. A mid-sentence restart on a dash or ellipsis whose next word repeats the reparandum: the word right before the pause ("I want the -- the other one") or a content word among the three before it ("go to the... go to the park"). A dash on its own is punctuation ("Hi John — sorry for the delay"), and `--` or an en dash glued to a word is a flag or a range, not a pause.

Every rule also needs a non-filler word before the marker, so "you know I mean the deploy..." is a filler run, not a correction. Bare "no", "actually", "sorry" and "wait" inside a clause ("There's no way that works", "I'm sorry about the delay") do not trigger it. The polish benchmark wakes 4c on exactly its five `self-correction` fixtures.

**Model lifecycle:** The model is loaded on a daemon thread as soon as the app reports ready (`LLMCorrector.preload`), so no dictation pays the multi-second load. If a self-correction arrives while the load is still running, `process` waits for it; waiting for the load and the inference share one 3s deadline, and the text comes back unchanged when it runs out. The model runs in a child process (`polish/llm_worker.py`, JSON lines over its pipes), because ROCm returns a process's GPU queues, including one of the GPU's eight SDMA queues, only when the process exits: closing the model in place, or `hipDeviceReset`, left the queue allocated, so the app's main process held it for life after the first load. The child also runs one 1-token inference before reporting ready, because the first call in a fresh process took over 3 s (longer than a correction's whole budget); warm corrections take 130–190 ms, as they did in-process. After `polish.llm_idle_unload_s` seconds without an LLM call (default 1200; `0` = never) the model is closed, which ends the child and releases its ~2.5GB and its GPU queues; every recording start calls `preload` again (a lock check, or a thread start when unloaded), so the model is back by the time the recording ends. As with the GPU whisper worker, the idle timer holds a weak reference and a generation counter, the lock is never held across a load or an inference, and an in-flight inference — including one whose caller already timed out — blocks unloading. `close()` at shutdown drops the model at once but leaves ending the child to the last in-flight inference, so the model is never stopped under a running inference. `llm_device: cpu` runs the same child on the CPU with no GPU devices visible to it (`HIP_VISIBLE_DEVICES=-1`), because the ROCm build of llama.cpp otherwise opens a GPU context, SDMA queue included, even with no layers offloaded. The development machine has run this way since 2026-12-08, after two GPU resets with the model on the GPU. The cost: in a test on 2026-12-05, with the machine loaded, every CPU correction exceeded the 3 s budget, and a correction that times out leaves the text as transcribed.

**Model Selection:**

We evaluated sub-4B models on **IFEval** (instruction following) as the critical benchmark — the model must follow "do NOT paraphrase" instructions precisely.

| Model | IFEval | Q4_K_M Size | Est. Speed (AVX-512) | Notes |
|-------|--------|-------------|---------------------|-------|
| **Gemma 3 4B IT** | **90.2** | 3.4GB | ~40-60 tok/s | Best instruction following by far |
| Qwen3 4B Instruct | ~87.8 | 2.5GB | ~50-70 tok/s | Strong all-around, smaller footprint |
| Phi-4-mini (3.8B) | ~83.7 | 2.5GB | ~50-70 tok/s | Best reasoning per param |
| Llama 3.2 3B Instruct | 77.4 | 2.0GB | ~60-80 tok/s | Lighter but weaker on instruction following |
| Qwen 2.5 3B Instruct | 58.2 | 2.0GB | ~60-80 tok/s | Poor instruction following at this size |

**Primary: Qwen3-4B-Instruct-2507 (Q4_K_M)**
- IFEval ~87.8 — second-best instruction following, critical for "do NOT paraphrase"
- 2.5GB Q4_K_M — 0.9GB lighter than Gemma 3 4B with only ~2.4% lower IFEval
- ~50-70 tok/s on AVX-512 — generates 20-50 cleanup tokens in 300-700ms
- Strong multilingual foundation for future language support
- Served via `llama-cpp-python` (GGUF format), kept warm in RAM
- **Instruct-only.** The original Qwen3-4B was a hybrid-reasoning checkpoint that needed a `/no_think` suffix appended to every system prompt to suppress reasoning traces. That workaround is gone.

**The prompt's "delete nothing else" rule is load-bearing.** Without it this checkpoint compresses past the self-correction — dropping qualifiers like "just" and leading subjects like "Let's" — which reads as a summary rather than a transcript. Benchmarked: adding the rule moved exact-match from 40.9% to 45.5%.

**Why not Qwen3.5-4B?** Not for the reason originally recorded. `llama-cpp-python` was rebuilt from source with HIP for gfx1151 (0.3.16 → 0.3.34, vendoring llama.cpp from July 2026), and Qwen3.5-4B now loads and runs on ROCm. It was then benchmarked against Qwen3-4B-Instruct-2507 on the polish suite and **lost on latency for no measurable quality gain**:

| | Qwen3-4B-Instruct-2507 | Qwen3.5-4B |
|---|---|---|
| polish WER | 0.1070 | 0.1070 |
| exact match | 62.5% | 62.5% |
| stage 4c p50 | **141ms** | 262ms |
| polish total p95 | **200ms** | 338ms |

31 of 32 fixtures produced byte-identical output. The one that differed favoured Qwen3.5 semantically — on `self-correction-quantity` it kept the repair ("fifteen") where 2507 kept the reparandum ("fifty") — but both scored the same WER because neither converts the number to a digit (see #32).

So the extra capability does not show on a task this narrow, and +138ms p95 is not worth one fixture. **2507 stays the default.** Qwen3.5-4B remains selectable via `polish.llm_model` if the polish task ever widens.

The rebuild was still worth doing: it is what makes Qwen3-ASR available for the STT fallback path, and it removes the version ceiling on every future model.

**Why not Qwen2.5-1.5B-Instruct?** It is instruct-only and less than half the size (1.1GB Q4_K_M, ~1.4GB peak RSS vs ~2.7GB), and it was benchmarked against 2507 on the polish suite, back to back on the same host. It is faster but **fails the compare gate on quality**:

| | Qwen3-4B-Instruct-2507 | Qwen2.5-1.5B-Instruct |
|---|---|---|
| polish WER | **0.0752** | 0.1018 |
| exact match | **72.7%** | 69.7% |
| punctuation F1 | **0.9655** | 0.9438 |
| stage 4c p50 | 277ms | **210ms** |
| stage 4c p95 | 548ms | **302ms** |

It resolved three of the five self-corrections and left the other two half-done ("Deploy to staging, no wait deploy to production."). A faster stage that leaves the abandoned half in the text defeats its purpose, so **2507 stays the default**.

**Alternative: Gemma 3 4B IT (Q4_K_M)**
- IFEval 90.2 — absolute best instruction adherence in the sub-4B class
- 3.4GB Q4_K_M — heavier but worth it if instruction following proves critical in testing
- Swap-in replacement; same interface

**Why not larger models:** The LLM task is constrained — it resolves self-corrections and fixes grammar on a ~20-50 token transcript. A 4B model with a good system prompt handles this reliably. Larger models would blow the latency budget without meaningful quality gain.

### Prompt Architecture

```
System: You clean up dictated text. Preserve the speaker's exact words and meaning.

Rules:
- Resolve self-corrections: keep only the speaker's final intent
  Example: "at 2 no actually at 4" → "at 4"
- Fix grammar: subject-verb agreement, articles, tense
- Do NOT remove filler words (already handled)
- Do NOT add punctuation (already handled)
- Do NOT paraphrase, rephrase, or add content
- Do NOT add greetings, sign-offs, or pleasantries
- Output ONLY the cleaned text, nothing else

Input: {transcript_from_4b}
Output:
```

The prompt is deliberately narrow. Filler removal and punctuation are already done by stages 4a/4b, so the LLM only handles what encoder models can't: semantic self-correction resolution and grammar repair.

### Pipeline Flow

```
Raw STT transcript
    │
    ▼
┌─────────────────────────┐
│ 4a: BERT Disfluency     │  ~10ms, always runs
│     Remove fillers,     │
│     tag self-corrections│
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│ 4b: ELECTRA Punctuation │  ~5ms, always runs
│     Add .,?! and caps   │
└───────────┬─────────────┘
            │
            ▼
        ┌───────────┐
        │ Self-corr  │──── No ──→ [Done: inject text]
        │ detected?  │
        └─────┬─────┘
              │ Yes
              ▼
┌─────────────────────────┐
│ 4c: Qwen3-4B-Instr LLM │  ~150ms, conditional
│     Resolve corrections │
│     Fix grammar         │
└───────────┬─────────────┘
            │
            ▼
      [Done: inject text]
```

### Bypass Mode

For users who want raw transcription without any post-processing, a config flag (`polish.enabled: false`) skips Stage 4 entirely.

Individual stages can also be toggled:
```yaml
polish:
  disfluency: true   # 4a
  punctuation: true   # 4b
  llm: true           # 4c (auto-triggered or always-on)
  llm_always: false   # force LLM on every utterance, not just self-corrections
```

---

## Stage 5: Text Injection

### The Problem

Injecting text into an arbitrary focused application on Linux is surprisingly hard. The approach varies by display server.

### X11: xdotool

```bash
xdotool type --clearmodifiers -- "$text"
```

`xdotool type` synthesizes X11 key events. `--clearmodifiers` ensures held modifier keys (from the hotkey) don't interfere. Reliable, well-tested, works in virtually all X11 applications.

### Wayland: ydotool + wtype

Wayland's security model intentionally prevents applications from synthesizing input events in other windows. Two approaches:

**Option A: persistent virtual keyboard, with `ydotool` as its fallback** (the default on GNOME and KDE Wayland)
- The `ydotool` injector creates one uinput keyboard (python-evdev) at startup and types every dictation through it, with a US key layout; the user must be in the `input` group
- Works across all Wayland compositors
- Text with a character outside a US layout (`é`, `—`), or a session where `/dev/uinput` cannot be opened, goes through `ydotool type` instead. The `ydotoold` daemon is not used: in ydotool 1.0 it delivers each key event as a datagram and drops most of them at any delay short enough to be useful

Why a persistent keyboard: Ubuntu's ydotool 0.1.8 without `ydotoold` creates a fresh virtual keyboard per call and types after a fixed start delay (`--delay 60`). When the compositor has not opened the new device by then, the whole dictation is lost while the app logs it as injected. Idle, a 10 ms delay typed 0 of 15 sentences, 25 ms 2 of 15, 40 ms 14 of 15 and 60 ms 40 of 40; during real dictations, with GNOME busier, 60 ms lost about 1 in 10. A keyboard opened at startup has no such race. The first dictation within 0.5 s of startup waits out the remainder of that half second.

The keyboard's name contains `XWayKeyz (virtual)`, the marker Toshy (xwaykeyz) gives its own output device. Toshy grabs every other keyboard-like device as it appears, and text typed through it came out garbled and slow. The name also contains `ydotool`, so the hotkey daemon skips it and the app's own typing never counts as user input (see Spacing below).

Typing delays: characters are at least 0.3 ms apart, which keeps the pace at ydotool's own (~0.4 ms a character, ~45 ms for 110 characters); unpaced, a busy client can be outrun. `typing_delay` (ms per character) raises the gap and is passed to `ydotool type` as `--key-delay` on the fallback path. `typing_delay: 0` typed 60 of 60 punctuation-heavy sentences exactly in GTK. Raise it to 1 if an application drops characters.

**Option B: `wtype`** (wlroots compositors only: Sway, Hyprland, etc.)
- Uses `wlr-virtual-keyboard-unstable-v1` protocol
- No root/uinput needed
- Does NOT work on GNOME Wayland or KDE Wayland

**Option C: Clipboard injection fallback**
- Copy text to clipboard via `wl-copy`
- Simulate `Ctrl+V` via `ydotool`
- Works everywhere but clobbers the user's clipboard (mitigated by saving/restoring)

**Strategy:** Detect the display server and compositor at startup. Use `wtype` if available (wlroots), fall back to the persistent keyboard / `ydotool`, with clipboard injection as a last resort.

### Spacing Between Successive Dictations

The polish stage strips surrounding whitespace, so two dictations in a row would otherwise land as "Meet at four.Bring the docs.". The character before the caret cannot be read here: GNOME Wayland exposes no focused-window API, and the accessibility tree of the Electron and Chromium windows people dictate into reports no focused text object. The only reliable knowledge at injection time is what the app typed last and whether the user has touched the keyboard or mouse since.

`App._inject_text` therefore prepends one space, through `leading_space(text, previous_end, user_input_since)` in `inject/injector.py`, exactly when:

- the previous injection succeeded and its last character (`previous_end`) is not whitespace,
- the hotkey daemon's `input_generation` counter is unchanged since that injection started, on the same daemon instance (a mode change replaces the daemon, which counts as input), and
- the new text is non-empty and does not start with whitespace or one of `.,;:!?)]}`.

Otherwise the text is typed unchanged. The counter is read before `inject()` is called, so a key or click while ydotool is typing prevents the next space. A failed injection may have typed part of its text, so it clears the remembered state and the next dictation gets no space. There is no trailing-space mode: a space only ever goes in front, and only when the previous text is known to be right behind the caret. Polished text and voice snippets both reach `_inject_text`, so both follow the rule. `inject.auto_space: false` turns it off.

`HotkeyDaemon.input_generation` advances on every key-down that is not a modifier and not the hotkey itself (repeats and releases do not count; the hotkey's principal key pressed without its modifiers is ordinary typing and does count), and on every button press from a pointer device, side buttons included, since they navigate or change focus. Pointers (EV_KEY devices with `BTN_LEFT` and no `KEY_A`) are opened alongside keyboards, kept through the same rescan and stale-handle checks, and routed only to the counter, never to the hotkey state machine. Devices whose name contains "ydotool" are skipped, so the app's own typing never counts as user input. The counter is a plain int written only by the daemon thread and read from the asyncio thread.

No space is added for the first dictation of a session, after Enter or any other key, after a mouse click, before dictated attaching punctuation, or after text ending in whitespace. Known gap: libinput synthesises touchpad taps in userspace, so a tap-to-click never appears as an evdev button press, and a dictation after moving the caret with a tap may get a space it should not.

`python -m tests.benchmarks.typing_harness gtk --successive 3` types three fixture sentences as separate injections with the rule applied and checks the window holds them joined by single spaces with none in front.

### Input Method Framework (Future)

The most robust long-term solution is implementing an IBus or Fcitx5 input method. This integrates natively with the Linux input stack and works on both X11 and Wayland without hacks. However, it's significantly more complex to implement and is deferred to a later version.

---

## Recording Overlay

A floating pill (200x40, rounded, 16 animated audio-level bars) that appears on
recording start and disappears on stop — WisprFlow-style, so feedback lives
where you're looking instead of the top bar. Renders via GTK3 + Cairo, kept
isolated from asyncio and the real-time audio thread in its own daemon thread.

**Four looks.** The pill shows what the app is doing:
- **Recording:** the normal pill, with a grey border and bars that follow the microphone. The bars turn green while speech is detected.
- **Loading model:** shown when a recording starts before the STT model has loaded. The pill widens to 320 px, its border and bars turn amber, and it reads "Loading model · keep talking". The bars still follow the microphone, because everything said during the load is recorded and transcribed. The app reads the engine's optional `is_loaded` flag (not part of the `STTEngine` protocol; engines without it count as loaded). It shows this look from the hotkey thread before `start_stream()` blocks. While the load runs, it feeds the bars from a level loop gated on its own flag, because the state machine reaches RECORDING only after the load. A release during the load is not seen until the load ends (issue #83), so the pill stays amber until then.
- **Transcribing:** from the moment the recording stops until the text is typed. The border turns blue, and a pulse sweeps across the bars about once a second instead of following the microphone.
- **Microphone muted:** a muted PipeWire source delivers exact zeros, which a live microphone never does: room noise alone was about 60/32768 on the development machine's lavalier. Once 0.5 s of the level loop's samples are all zero, the recording pill widens, turns red and reads "Microphone is muted". It goes back to the normal look as soon as a non-zero sample arrives. At release, a recording whose chunks held no non-zero sample at all is not sent to STT. The app logs a warning, shows the red pill for 4 s (`Overlay.show_notice`, whose timed hide is skipped if a new recording has changed the look meanwhile), and sends a desktop notification through `notify-send` when it is installed. Without this, a muted microphone looked like a broken app: each dictation was silently dropped as "nothing above the noise floor".

The window is always 320x40, as wide as the loading pill; the narrower pills are drawn centred in it. It has an empty X input shape, so clicks go through the pill and its transparent margins to the window underneath.

**Why GTK3, not GTK4 layer-shell.** GTK4 removed `gtk_window_move()` outright
and has no positioning API on Wayland without `wlr-layer-shell`, which Mutter
(GNOME's compositor) does not implement — that rules out a GNOME layer-shell
overlay at any GTK4 version. The one path that positions correctly, verified
on GNOME 46 / Mutter: **GTK3 running through XWayland**, with
`GDK_BACKEND=x11` and `Gtk.WindowType.POPUP` for an override-redirect window.

**Forcing X11, correctly.** `GDK_BACKEND=x11` must be set **before this
process imports anything GTK-related at all**, not merely before a window is
constructed — verified against a real GNOME/Wayland session, PyGObject
resolves and locks in the GDK backend as a side effect of
`from gi.repository import Gdk` itself, at *import* time, even with no
`Gtk.init()` call and no window ever built. Two consequences drove the
implementation:

- The write happens in `App.setup()`, as a bare `os.environ["GDK_BACKEND"] =
  "x11"`, *before* `_setup_tray()` — and before importing `overlay.py` or
  `tray.py` at all, since both import `Gdk`/`Gtk` at module scope (the system
  tray is GTK3-backed via `pystray._appindicator`) and `_setup_tray()` runs
  before `_setup_overlay()`. A helper function living inside `overlay.py`
  cannot do this job: importing `overlay.py` to reach it already runs that
  module's own `from gi.repository import Gdk` line first.
- `overlay.py` never assumes the override took effect. After constructing its
  window, `Overlay._run_gtk()` checks `type(Gdk.Display.get_default()).__name__`
  and disables the overlay (logging a WARNING naming the actual backend)
  instead of showing a pill Wayland has already refused to position — see
  Failure modes below.

**Focus safety.** `Gtk.WindowType.POPUP` never takes input focus, and the
window additionally calls `set_accept_focus(False)`, `set_can_focus(False)`,
and `set_focus_on_map(False)`. This is load-bearing, not cosmetic: text
injection (Stage 5) delivers to whatever window has focus, so an overlay that
could steal focus would redirect dictated text into itself instead of the
target application.

**Positioning.** In a Wayland session (`WAYLAND_DISPLAY` set) the pill goes
on the **primary monitor**. It is an XWayland window, and XWayland only learns
the pointer position while the pointer is over another XWayland window; over
native Wayland windows the position it reports stays where the pointer last
left an X11 window, which on the development machine put the pill on the
other screen. Wayland gives an unprivileged client no way to ask where the
pointer or the focused window is (`xdotool getactivewindow` fails too). On
X11 the monitor under the pointer (`Gdk.Display.get_monitor_at_point()`) is
used, with the primary monitor as the fallback. `move()` is
re-asserted after `show_all()`, since the window manager can reposition the
window on map. `overlay.position` (`bottom-center` default, `center`, `top-center`)
controls the vertical anchor; horizontal placement is always centered on the
monitor; `compute_pill_position()` clamps the result to the monitor's bounds
so a monitor narrower or shorter than the pill can't push it off-screen.

**Its own GLib main loop — on the shared default context.** The overlay
thread holds its own `GLib.MainLoop`, but that loop is bound to the
process-wide *default* `GLib.MainContext`, the same one the system tray's
GTK loop pumps — not a private context. A private context was tried first,
to keep the overlay fully isolated from the tray, and it broke rendering
outright: GTK3's draw/expose events are wired to the default context only,
so a private context never delivers them. Measured against a real window on
the real display with the tray disabled: the animation timer fired at a
correct 30fps and called `queue_draw()` 60 times, and `draw` fired zero
times; switching the same window back to the default context, everything
else unchanged, produced 45+ draws immediately. `show()`/`hide()`/
`set_speech_active()` go through `GLib.idle_add()` and the animation timer
through `GLib.timeout_add()` — both attach to the default context.

The trade-off this leaves: a GTK source attached here may end up dispatched
by whichever thread's `MainLoop.run()` is currently iterating the shared
context — this overlay's own thread, or the tray's, if the tray is enabled.
That's inherent to running two GLib loops in one process and is exposure the
tray already introduces on its own; a second main-loop *object* doesn't
avoid it, only serialises every mutation through the context consistently
instead of calling GTK directly across threads. What holding a separate
`GLib.MainLoop` instance *does* fix is `stop()` quitting the wrong loop:
`MainLoop.quit()` only quits that specific object, so this overlay's
`stop()` can never take the tray's loop down with it (the original bug,
back when `stop()` posted `Gtk.main_quit()` to the shared default loop).
`stop()` doesn't call `quit()` directly, though — `_ready` (which unblocks
`start()`) is set before the thread reaches `loop.run()`, so a caller that
starts and immediately stops can reach `stop()` before `run()` has actually
started; GLib does not carry a pre-quit forward, so a direct `quit()` there
would be lost and the thread would sit in `run()` forever. `stop()` instead
schedules the quit via `GLib.idle_add(loop.quit)`, which queues on the
context the instant it's called and fires as soon as `run()` starts pumping,
whatever the exact timing.

**Animation timer lifecycle.** The 30fps bar-animation timer is attached only
while the pill is visible — `set_recording(True)` attaches it, `(False)`
destroys it — instead of running forever and polling visibility, so a hidden
overlay costs nothing between recordings.

**Live levels.** `push_audio_level()` is called from the audio monitor loop
in `app.py` (the same `asyncio` loop that drives `set_speech_active()` for
the tray), sampling at 30Hz to match the pill's redraw rate. What it pushes
is a level normalised in **dB above an adaptive noise floor**, not raw
amplitude: ambient RMS on a typical mic is ~0.002 and ordinary speech only
reaches ~0.02-0.06, so raw amplitude mapped onto a 0.0-1.0 bar height left
the bars visually flat regardless of how loud the speaker was. 30dB above the
floor fills a bar.

The noise floor adapts **only while speech is not detected**. Adapting it
unconditionally makes it climb toward the speaker's own voice during a long
utterance until the speech test can no longer be satisfied — measured at a
steady 0.05 RMS, the previous unconditional version declared "no speech" 6.9s
into continuous talking and never recovered. Speech detection uses separate
on/off thresholds (hysteresis) so the indicator does not chatter at the
boundary.

The pill's bars track this level at all times, with fast attack and slower
release; `set_speech_active()` only selects the bar **colour**. Gating the
animation itself on the speech flag meant the pill spent most of a dictation
running a decorative sine "breathing" loop unrelated to the microphone.

It is never called from the sounddevice
callback — that thread runs at 32ms intervals and is a documented escalation
boundary. Unlike `show()`/`hide()`/`set_speech_active()`, it is **not**
marshalled onto the overlay thread: it writes straight into a lock-guarded
deque, and uses a non-blocking `try_acquire` — if the overlay thread is
mid-animation-frame, the sample is dropped rather than stalling the real-time
audio monitor.

**Failure modes.** `Overlay.start()` never claims success it can't back up:

- *GDK backend mismatch* (the X11 override didn't take effect — see above):
  `_run_gtk()` destroys the window it just built, logs a WARNING naming the
  actual backend, and `start()` reports the overlay as unavailable.
- *GTK init failure* (no display, GTK 3.0 missing at runtime despite passing
  the import check, etc.): window construction happens inside the same
  try/except as the backend check, and `_ready` is always set in a `finally`
  — so `start()` returns promptly with a WARNING instead of blocking for its
  full 5s timeout and then logging success anyway (the original bug).
- *GTK 3.0 / PyGObject not installed at all*: `_setup_overlay()` logs a
  WARNING naming the reason and the app continues without the pill (the
  system tray remains as a fallback indicator).

In every case the system tray remains as a fallback recording indicator.

---

## System Tray Integration

The floating overlay above is the primary recording indicator; the tray
remains for the context menu, mode/model switching, and latency stats.

**Library:** `pystray` with AppIndicator backend (GNOME/Unity) or StatusNotifier backend (KDE).

**States:**
| State | Icon | Tooltip |
|-------|------|---------|
| Idle | Gray microphone | "Linux Whisper — Ready" |
| Recording | Red microphone (animated pulse) | "Recording..." |
| Processing | Yellow microphone | "Transcribing..." |
| Error | Red exclamation | Error description |

**Menu:**
- **Copy Last** — copies the most recent transcription to the clipboard
- **Model** — submenu to hot-swap STT model at runtime (persists to config)
- **Mode** — submenu to switch between auto (default — hold vs double-tap detection), hold, toggle, and VAD-auto modes (persists to config)
- Latency stats (last / avg / p95)
- Settings (opens config file)
- Quit

---

## Configuration

YAML config file at `~/.config/linux-whisper/config.yaml`:

```yaml
# Hotkey
hotkey: "ctrl+shift+e"
mode: "auto"  # auto | hold | toggle | vad-auto

# STT Engine
stt:
  backend: "faster-whisper"  # faster-whisper | moonshine | whisper-cpp
  model: "large-v3-turbo"  # large-v3-turbo | distil-large-v3.5 | medium.en | small.en | moonshine-medium | moonshine-tiny
  threads: 8  # CPU threads for inference (0 = auto)
  gpu_idle_unload_s: 1200  # GPU worker idle unload in seconds (0 = never)
  vocabulary: []           # words whisper should expect, e.g. [LifeOS, Tailscale, worktree]

# Polish Pipeline
polish:
  enabled: true
  disfluency: true       # 4a: BERT filler/repetition removal
  punctuation: true       # 4b: ELECTRA punctuation + capitalization
  llm: true               # 4c: Qwen3-4B-Instruct-2507 self-correction + grammar
  llm_always: false       # true = run LLM on every utterance; false = only on self-corrections
  llm_backend: "llama-cpp"
  llm_model: "Qwen3-4B-Instruct-2507-Q4_K_M"
  llm_threads: 8          # CPU threads for LLM inference (0 = auto)
  llm_idle_unload_s: 1200 # release the LLM after this many seconds without a call (0 = never)

# Audio
audio:
  sample_rate: 16000
  vad_threshold: 0.5
  silence_timeout: 2.0  # seconds, for VAD auto-stop
  feedback_sounds: true

# Text Injection
inject:
  method: "auto"  # auto | xdotool | ydotool | wtype | clipboard
  typing_delay: 0  # ms per character on every typing backend; 0 is honoured (no added delay)
  auto_space: true  # one space before a dictation that directly follows the previous one

# UI
tray:
  enabled: true
  show_preview: false  # floating overlay with streaming transcript

# Recording overlay (floating pill with audio level bars)
overlay:
  enabled: true
  position: "bottom-center"  # bottom-center | center | top-center
```

---

## Technology Stack

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| Language | Python 3.12+ | Ecosystem (ML libs), rapid iteration, adequate perf with native extensions |
| Audio capture | `sounddevice` (PortAudio) | Cross-backend (PipeWire, PulseAudio, ALSA), well-maintained |
| VAD | Silero VAD v6 | ~0.1ms inference, best open-source VAD, CPU-native |
| STT (default) | faster-whisper (CTranslate2) | INT8 quantization, AVX-512 optimized, large-v3-turbo, 7.25% WER |
| STT (streaming) | Moonshine v2 (ONNX Runtime) | Native streaming, CPU-designed, 245M params, 6.65% WER |
| STT (batch alt) | `whisper.cpp` (via Python bindings) | AVX-512 optimized, GGML quantization |
| Disfluency | BERT token classifier (ONNX) | Deterministic filler removal, ~10ms, zero hallucination |
| Punctuation | ELECTRA-small (ONNX) | Token classification, ~5ms, outperforms GPT on this task |
| LLM | `llama-cpp-python` | GGUF quantized Qwen3-4B-Instruct-2507, AVX-512 optimized, ~50-70 tok/s |
| Text injection | `ydotool` / `xdotool` / `wtype` | Covers X11 + all major Wayland compositors |
| System tray | `pystray` | AppIndicator + StatusNotifier support |
| Hotkey | `evdev` | Kernel-level, works on X11 + Wayland, no root needed |
| Config | `PyYAML` | Simple, human-readable |
| Packaging | `uv` (deps) + systemd user service | Modern Python tooling, auto-start on login |

### Why Python?

The latency-critical paths (STT inference, LLM inference, audio capture) are all backed by native code (ONNX Runtime C++, llama.cpp C++, PortAudio C). Python is only the orchestration layer — reading configs, managing state, calling into native backends. The overhead is negligible (<5ms for the Python glue between stages).

If profiling reveals Python overhead is significant, the hotkey daemon and audio pipeline can be extracted to a Rust/C companion process communicating via Unix socket.

### Why Not PyTorch?

PyTorch is conspicuously absent from this stack. Reasons:

1. **Runtime overhead:** PyTorch's CUDA context alone is 500-1,200MB. Even on CPU, the framework initialization adds ~1.2GB RAM and 2-5 seconds to startup.
2. **We don't need it.** Moonshine v2 runs on ONNX Runtime. The BERT and ELECTRA models export to ONNX trivially. llama.cpp has its own inference engine. Silero VAD can run via ONNX too.
3. **Dependency hell.** PyTorch pulls in CUDA/ROCm libraries, numpy version constraints, and ~2GB of packages. ONNX Runtime + llama.cpp is ~200MB total.

The one exception: if we add ROCm GPU acceleration in v0.3+, PyTorch-ROCm may become necessary for some model backends. This would be an optional dependency, not a requirement.

---

## Memory Budget

STT and encoder models stay warm in RAM for instant response. The LLM (Qwen3-4B-Instruct-2507) is **preloaded in the background** once the app is ready and **released after `polish.llm_idle_unload_s`** (20 minutes) without a call, which ends its child process and frees its GPU queues; the next recording start reloads it. It shares the iGPU with the whisper worker and the LifeOS Gemma server, so while resident its ~2.5GB is a real cost; set `polish.llm: false` to never load it.

| Component | RAM (Resident) | Notes |
|-----------|---------------|-------|
| faster-whisper large-v3-turbo (CTranslate2 INT8) | ~4,000MB | Default STT model |
| BERT disfluency (ONNX) | ~110MB | Or ~1.3MB with INT8 distilled variant |
| ELECTRA punctuation (ONNX) | ~60MB | Two 14M-param models |
| Parakeet TDT 0.6B v3 INT8 (ONNX) | ~1,200MB | Default STT backend, resident in the main process |
| Qwen3-4B-Instruct-2507 Q4_K_M (llama.cpp) | ~2,500MB | **Preloaded at ready**, released after 20 min without a call |
| llama.cpp runtime overhead | ~100MB | Only when LLM is loaded |
| ONNX Runtime overhead | ~100MB | Shared across all ONNX models |
| Silero VAD | ~5MB | Tiny model |
| Python + app overhead | ~200MB | asyncio, evdev, sounddevice, pystray |
| **Total (idle, no LLM)** | **~4,475MB** | **~7% of 64GB** |
| **Total (LLM warm)** | **~7,075MB** | **From ready until 20 min after the last LLM call** |

### Comparison with Alternatives

| Configuration | Idle RAM | LLM-warm RAM | Trade-off |
|---------------|----------|-------------|-----------|
| Moonshine Tiny + no polish | ~350MB | — | Fastest, lowest quality |
| Moonshine Medium + encoder cleanup only | ~870MB | — | Low latency, streaming, no self-correction handling |
| **faster-whisper large-v3-turbo + polish (default)** | **~1,500MB** | **~4,000MB** | **Best quality. LLM lazy-loaded.** |
| faster-whisper large-v3-turbo + Gemma 3 4B | ~1,500MB | ~4,900MB | Best instruction following |

---

## Process Architecture

```
┌──────────────────────────────────────┐
│           Main Process               │
│    (Python asyncio event loop)       │
│                                      │
│  ├─ Hotkey listener (evdev)          │  ← dedicated thread
│  ├─ Audio capture (sounddevice)      │  ← callback thread (PortAudio)
│  ├─ VAD (Silero, ONNX)              │  ← runs in audio callback
│  ├─ System tray (pystray)            │  ← dedicated thread
│  │                                   │
│  ├─ STT inference (faster-whisper)    │  ← async task, CPU threads
│  ├─ Disfluency removal (BERT, ONNX)  │  ← async task, CPU (fast)
│  ├─ Punctuation (ELECTRA, ONNX)      │  ← async task, CPU (fast)
│  ├─ LLM inference (llama.cpp)        │  ← async task, CPU threads
│  └─ Text injection                   │  ← async task, subprocess
└──────────────────────────────────────┘
```

The main process uses `asyncio` for coordination. CPU-bound inference runs in thread pools. The audio callback thread is real-time priority and does minimal work (buffer copy + VAD check).

### Thread Allocation

With 16 cores / 32 threads available:

| Task | Threads | Notes |
|------|---------|-------|
| Audio callback | 1 | Real-time priority, minimal work |
| Hotkey listener | 1 | Blocks on evdev read |
| System tray | 1 | GTK/Qt event loop |
| STT inference | 8 | ONNX Runtime intra-op parallelism |
| LLM inference | 8 | llama.cpp thread pool |
| BERT + ELECTRA | 2 | Small models, fast enough single-threaded |
| asyncio event loop | 1 | Coordination only |
| **Total active during transcription** | **~14** | **Leaves headroom for system** |

STT and LLM never run simultaneously (they're sequential in the pipeline), so their thread pools don't compete. During idle, only the hotkey listener and audio callback threads are active.

### Concurrency Model

1. **Audio callback** (real-time thread): Copies audio to ring buffer. Runs Silero VAD (~1ms). Sets event flag on speech onset/offset.
2. **STT task** (async): Awaits complete audio from ring buffer, feeds to faster-whisper batch engine, collects final transcript.
3. **Polish pipeline** (async): Awaits final transcript from STT. Runs BERT disfluency → ELECTRA punctuation → (conditional) LLM correction. Sequential, fast.
4. **Injector task** (async): Awaits polished text, invokes text injection subprocess.

Tasks are chained via `asyncio.Queue` for backpressure-free handoff.

---

## Error Handling

| Failure | Recovery |
|---------|----------|
| Model not downloaded | Prompt user to run `linux-whisper models download` |
| Audio device not found | Show error in tray, list available devices |
| Hotkey conflict | Warn at startup, suggest alternative |
| Text injection fails | Fall back to clipboard mode, notify user |
| STT returns empty | Discard silently (noise-only activation) |
| LLM generates garbage | Fall back to encoder-only output (4a + 4b) for this utterance |
| LLM times out (>3s), or is still loading after 3s | Return encoder-only output, log warning |
| ONNX Runtime error | Fall back to whisper.cpp backend |
| Out of memory | Shouldn't happen with 64GB, but: unload LLM, switch to encoder-only mode |

---

## Security Considerations

- **Audio data:** Never written to disk unless `save_transcripts` is explicitly enabled. Ring buffer is overwritten on every utterance.
- **Clipboard:** When using clipboard injection, the original clipboard contents are saved and restored after injection. Clipboard is cleared of transcript text after a 5-second delay.
- **Input group:** The `evdev` hotkey listener requires the user to be in the `input` group. This grants read access to all input devices (keyboards, mice). Document this tradeoff clearly.
- **Model downloads:** Performed over HTTPS from Hugging Face Hub. SHA256 checksums verified. After download, `HF_HUB_OFFLINE=1` is enforced.
- **No telemetry.** No analytics. No phone-home. Ever.

---

## Testing Strategy

### Unit Tests
- VAD accuracy on synthetic audio (speech + silence + noise)
- BERT disfluency detection on annotated test set
- ELECTRA punctuation accuracy on unpunctuated transcripts
- LLM prompt formatting and output parsing (rejects hallucinated content)
- Config loading and validation
- State machine transitions
- Self-correction detection heuristic accuracy

### Integration Tests
- Full pipeline: audio file → STT → polish → text output (no injection)
- Latency benchmarks with regression detection (per-stage and end-to-end)
- Memory usage monitoring (ensure no leaks over 1000+ transcriptions)
- ONNX Runtime memory stability (CTranslate2 has known leak issues; verify ONNX doesn't)

### Parakeet TDT Backend (available, not default)

`parakeet` held the default slot briefly on LibriSpeech numbers and lost it on real dictation. The reversal is the most important measurement in this document, because it shows the corpus was answering a different question than the one that matters.

**On LibriSpeech (read audiobook prose):**

| | whisper.cpp large-v3-turbo | Parakeet TDT 0.6B v3 |
|---|---|---|
| test-clean WER | 1.48% | **0.54%** |
| test-other WER | 1.43% | 1.43% |
| latency p50 | 285ms | **191ms** |

**On 28 recorded dictation clips — real voice, the actual use case:**

| subset | Parakeet | whisper.cpp |
|--------|----------|-------------|
| all 28 clips | 49.3% | **21.5%** |
| 22 literal-reference clips | 45.3% | **17.4%** |
| — code / filenames (13) | 64.3% | **25.6%** |
| — plain prose (5) | 4.9% | **0.0%** |

whisper wins every subset, by 2.5x on technical material.

**LibriSpeech got it wrong because it contains no digits, symbols, filenames, or technical vocabulary.** It therefore never tests inverse text normalisation — and ITN is most of what dictation is:

| dictated | Parakeet | whisper.cpp |
|---|---|---|
| "twenty three minutes … forty dollars" | `twenty three minutes and cost forty dollars` | `23 minutes and cost $40` |
| "max underscore default underscore threads" | `max underscore default underscore threads` | `max_default_threads` |
| "zero point three point three four" | `zero point three point three four` | `0.3.34` |
| "server hyphen test dot s h" | *(empty)* | `server-test.sh` |
| "R O C M … G G M L" | `R O C M … G G M L` | `ROCM … GGML` |

Parakeet transcribes the spoken form; whisper renders the written form. For dictation only the written form is useful.

**Parakeet also returns empty transcripts on some clips** — two of 28 produced nothing at all, deterministically across repeated runs. That is silent data loss, not a degraded transcript.

Parakeet stays selectable via `stt.backend: parakeet` and is genuinely faster with a real edge on clean read prose. It runs INT8 ONNX on the **CPU** execution provider (the GPU path would need onnxruntime's ROCm EP, the same `libamdhip64` conflict that put `whisper_gpu` in a subprocess). Its default thread count is capped at 8 — `cpu_count()` oversubscribes it badly, costing ~80% latency.

**Licence:** CC-BY-4.0, not MIT. **Memory:** ~1.2GB resident in the main process, versus whisper.cpp's ~4GB in the GPU subprocess.

### Model Benchmarks

`tests/benchmarks/` scores the real stack — real models, real audio — and gates every model swap. It is deliberately outside the default pytest run, since CI must mock all models.

```bash
python -m tests.benchmarks.run --suite all --label candidate --out /tmp/cand.json
python -m tests.benchmarks.run --compare tests/benchmarks/baseline/current.json /tmp/cand.json
```

| Suite | Fixtures | Scores |
|-------|----------|--------|
| `stt` | LibriSpeech `test-clean`, or user clips via `--fixtures-dir` | WER, per-utterance latency, RTFx |
| `polish` | Text pairs, no audio needed | WER vs expected, exact match, punctuation F1, capitalisation, per-stage latency |

`--compare` exits non-zero on regression, so it works as a merge gate. Baselines are hardware-specific. See `tests/benchmarks/README.md`.

**Fallback behaviour matters when reading results.** Stages 4a and 4b degrade to regex and rule-based implementations when their ONNX models are absent from `~/.cache/linux-whisper/models/`. This is silent apart from an INFO log, and sub-millisecond stage latencies in a benchmark run are the tell. A polish benchmark taken without those models scores the fallbacks, not the models described above.

### Manual Tests
- Text injection in: Firefox, Chrome, VS Code, terminal (kitty, alacritty), Slack (Electron), LibreOffice, Obsidian
- X11 and Wayland (GNOME, KDE, Sway, Hyprland)
- Hold-to-talk, toggle, VAD-auto modes
- Long dictation (2+ minutes continuous)
- Noisy environment (fan, music, keyboard)
- Edge cases: empty utterance, single word, numbers, URLs, code snippets
- Self-correction edge cases: multiple corrections, corrections at start/end, nested corrections

---

## Dependencies

```toml
[project]
name = "linux-whisper"
requires-python = ">=3.12"
dependencies = [
    # Core
    "sounddevice>=0.5",
    "numpy>=2.0",
    "pyyaml>=6.0",
    "pystray>=0.19",
    "Pillow>=10.0",

    # VAD + Encoder models
    "onnxruntime>=1.19",   # Runs Silero VAD, Moonshine, BERT, ELECTRA

    # STT
    "moonshine>=0.2",      # Moonshine v2 streaming

    # LLM
    "llama-cpp-python>=0.3",  # Qwen3-4B-Instruct-2507 GGUF inference

    # Input
    "evdev>=1.7",
]

[project.optional-dependencies]
whisper = [
    "whispercpp>=0.1",    # whisper.cpp Python bindings
]
rocm = [
    "onnxruntime-rocm>=1.19",  # ROCm GPU acceleration for ONNX models
]
```

System packages (installed via package manager):
```bash
# Text injection
sudo apt install xdotool ydotool wtype wl-clipboard

# Audio
sudo apt install libportaudio2
```

Managed via `uv` with a `pyproject.toml`. Single source of truth.
