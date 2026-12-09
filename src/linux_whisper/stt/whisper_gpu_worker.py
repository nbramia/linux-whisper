#!/usr/bin/env python3
"""Isolated GPU worker for whisper.cpp STT inference.

Runs as a completely separate subprocess.  CRITICAL: pywhispercpp must
be imported BEFORE numpy to avoid a ROCm shared-library segfault.

Communication: length-prefixed JSON over stdin/stdout pipes, with raw
audio bytes sent inline after transcribe commands.
"""

# ── IMPORT ORDER MATTERS ──────────────────────────────────────────────
# pywhispercpp's ROCm/HIP C extension segfaults if numpy is loaded first, so
# it MUST be imported before numpy and before anything that pulls numpy in.
#
# `isort: off` is load-bearing, not decoration. A comment alone does not stop
# an auto-formatter: ruff's I001 fix silently moved this import below numpy
# and shipped a SIGSEGV that killed transcription outright. `noqa: E402` does
# not cover I001. Do not remove these markers, and do not "tidy" this block.
# tests/test_stt.py asserts this ordering.
# isort: off
import os

# The protocol gets its own copy of stdout, and fd 1 then points at stderr.
# When a GPU fault aborts whisper.cpp, ggml prints a gdb backtrace to stdout;
# on the protocol pipe that arrived as a multi-megabyte "response" and failed
# the dictation with a protocol error instead of a clean worker death
# (2026-12-08, after an amdgpu reset).
_PROTOCOL_OUT = os.fdopen(os.dup(1), "wb", buffering=0)
os.dup2(2, 1)

from pywhispercpp.model import Model as _WhisperModel  # noqa: E402,F401

import json  # noqa: E402
import logging  # noqa: E402
import struct  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
# isort: on

# ── Logging ───────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)
logger = logging.getLogger("whisper_gpu_worker")


# ── Wire protocol ────────────────────────────────────────────────────

def _recv_msg(stdin) -> dict | None:
    header = stdin.read(4)
    if len(header) < 4:
        return None
    length = struct.unpack(">I", header)[0]
    data = stdin.read(length)
    if len(data) < length:
        return None
    return json.loads(data)


def _send_msg(stdout, msg: dict) -> None:
    data = json.dumps(msg).encode()
    stdout.write(struct.pack(">I", len(data)))
    stdout.write(data)
    stdout.flush()


# ── Main loop ────────────────────────────────────────────────────────

def main() -> None:
    stdin = sys.stdin.buffer
    stdout = _PROTOCOL_OUT

    # First message: init with model path
    init_msg = _recv_msg(stdin)
    if init_msg is None or init_msg.get("cmd") != "init":
        logger.error("Expected init message, got: %s", init_msg)
        return

    model_path = init_msg["model_path"]
    n_threads = init_msg.get("n_threads", 4)

    logger.info("Loading model: %s (threads=%d)", model_path, n_threads)
    # pywhispercpp keeps parameters set at construction for every later
    # transcribe call, so the vocabulary prompt is given once, here.
    extra = {"initial_prompt": init_msg["initial_prompt"]} if init_msg.get("initial_prompt") else {}
    model = _WhisperModel(
        model_path, n_threads=n_threads, redirect_whispercpp_logs_to=False, **extra
    )
    logger.info("Model loaded — GPU worker ready")

    _send_msg(stdout, {"status": "ready"})

    while True:
        msg = _recv_msg(stdin)
        if msg is None:
            break

        cmd = msg.get("cmd")
        if cmd == "shutdown":
            logger.info("Shutdown")
            break

        if cmd == "transcribe":
            audio_len = msg["audio_length"]
            pcm_bytes = stdin.read(audio_len)
            audio = (
                np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
                / 32768.0
            )
            duration = len(audio) / 16000.0

            logger.info("Transcribing %.1fs audio...", duration)
            try:
                segs = model.transcribe(audio)
                out_segs = []
                parts = []
                for s in segs:
                    t = s.text.strip()
                    if t:
                        out_segs.append(
                            {"text": t, "t0": s.t0 / 100.0, "t1": s.t1 / 100.0}
                        )
                        parts.append(t)
                _send_msg(stdout, {
                    "status": "ok",
                    "segments": out_segs,
                    "full_text": " ".join(parts),
                    "duration": duration,
                })
            except Exception as e:
                logger.exception("Transcription failed")
                _send_msg(stdout, {
                    "status": "error",
                    "error": str(e),
                    "duration": duration,
                })


if __name__ == "__main__":
    main()
