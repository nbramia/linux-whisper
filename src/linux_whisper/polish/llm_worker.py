"""Child process that hosts the stage 4c LLM for ``polish/llm.py``.

ROCm keeps a process's GPU queues until the process exits: freeing the model
(or ``hipDeviceReset``) leaves its SDMA queue allocated. Hosting the model
here, instead of in the app or a relay, lets an idle unload give the queue
back by ending this process.

Protocol, one JSON object per line. Parent → child: first an ``init`` line
(``model_path``, ``n_ctx``, ``n_threads``, ``n_threads_batch``,
``n_gpu_layers``), then one ``{"kwargs": {...}}`` line per
``create_chat_completion`` call. Child → parent: ``{"status": "ready",
"n_gpu_layers": n}`` once loaded, then ``{"status": "ok", "response": ...}``
or ``{"status": "error", "error": ...}`` per call. The child exits when its
stdin closes.

Run as a script, not ``-m``, so the ``linux_whisper`` package is never
imported here.
"""

import json
import os
import sys


def main() -> None:
    # The protocol gets its own copy of stdout; fd 1 then points at stderr so
    # anything llama.cpp prints from C cannot corrupt the protocol.
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)

    init = json.loads(sys.stdin.readline())
    from llama_cpp import Llama, llama_supports_gpu_offload

    n_gpu_layers = init["n_gpu_layers"]
    if n_gpu_layers and not llama_supports_gpu_offload():
        print("GPU offload unavailable; running the LLM on CPU", file=sys.stderr)
        n_gpu_layers = 0
    model = Llama(
        model_path=init["model_path"],
        n_ctx=init["n_ctx"],
        n_threads=init["n_threads"],
        n_threads_batch=init["n_threads_batch"],
        n_gpu_layers=n_gpu_layers,
        verbose=False,
    )
    # The first call in a fresh process does one-off GPU setup that took over
    # 3 s, longer than a correction's whole budget; pay it here, during the
    # background load, instead of in the first dictation that needs the model.
    model.create_chat_completion(messages=[{"role": "user", "content": "ok"}], max_tokens=1)
    proto.write(json.dumps({"status": "ready", "n_gpu_layers": n_gpu_layers}) + "\n")

    for line in sys.stdin:
        try:
            response = model.create_chat_completion(**json.loads(line)["kwargs"])
            reply = {"status": "ok", "response": response}
        except Exception as exc:  # reported to the parent, which falls back to the input text
            reply = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        proto.write(json.dumps(reply) + "\n")


if __name__ == "__main__":
    main()
