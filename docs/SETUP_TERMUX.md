# Setup on Android (Termux)

Tested on a Redmi 13 with 6 GB RAM. Two environments cooperate: **plain
Termux** runs the language models (it holds the `llama-cpp` package) and
**Debian in proot** runs Hephaestus. Both see `127.0.0.1`.

## 1. Plain Termux: models

    pkg update
    pkg install llama-cpp termux-api git
    llama-server --help | grep -i models      # must list --models-preset

**Important: cores.** Android may let Termux use only some cores. Check:

    nproc
    grep Cpus_allowed_list /proc/self/status

Always start `llama-server` with `threads = $(nproc)` taken in plain Termux
(Debian can report 8 when Termux may use 2). Using more threads than cores
made it about 200 times slower on the test phone.

Download once (about 0.5 GB and 1.3 GB, plus 37 MB for the embedder); each
`llama-server -hf ...` call downloads on first use, then caches under
`~/.cache/huggingface`.

Create `~/hephaestus-server.sh` (replace the paths if your cache differs):

    #!/data/data/com.termux/files/usr/bin/bash
    termux-wake-lock
    N=$(nproc)
    llama-server -hf ggml-org/bge-small-en-v1.5-Q8_0-GGUF:Q8_0 --embeddings --pooling cls -c 512 -ub 512 -np 1 -t 1 --host 127.0.0.1 --port 8082 > "$HOME/embedder.log" 2>&1 &
    A=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen3.5-0.8B-GGUF/snapshots/*/Qwen3.5-0.8B-Q4_K_M.gguf)
    B=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen3.5-2B-GGUF/snapshots/*/Qwen3.5-2B-Q4_K_M.gguf)
    printf '[small]\nmodel = %s\nctx-size = 2048\nthreads = %s\nparallel = 1\n\n[big]\nmodel = %s\nctx-size = 2048\nthreads = %s\nparallel = 1\n' "$A" "$N" "$B" "$N" > ~/hephaestus-models.ini
    exec llama-server --models-preset ~/hephaestus-models.ini --models-max 1 --host 127.0.0.1 --port 8080

    chmod +x ~/hephaestus-server.sh

Run it in its own Termux session: `~/hephaestus-server.sh`. Check from another
session: `curl -s http://127.0.0.1:8082/health` should print `{"status":"ok"}`.

## 2. Debian (proot): Hephaestus

    proot-distro login debian
    apt update && apt install -y python3 python3-venv git unzip
    python3 -m venv ~/hephaestus-venv
    source ~/hephaestus-venv/bin/activate
    cd ~ && git clone https://github.com/AustinEDi/hephaestus
    cd hephaestus && pip install -e ".[dev]"
    pytest -q && ruff check .

Create `~/hephaestus-worker.sh`:

    #!/bin/bash
    source ~/hephaestus-venv/bin/activate
    export HEPHAESTUS_MODEL_A=small HEPHAESTUS_MODEL_B=big
    export HEPHAESTUS_EMBED_URL=http://127.0.0.1:8082
    exec hephaestus-worker

    chmod +x ~/hephaestus-worker.sh

Run it (do not `source` it, so the exports stay inside). Keep the database in
the Debian home, not on `/sdcard`.

## 3. Check it

In another Debian session, with the venv active:

    hephaestus-check                       # expects "pong" in a second or so
    python examples/try_extract.py         # made-up invoice, about 25 s
    hephaestus-chat -c stats

## 4. Updating from a step zip

    cd ~/hephaestus; source ~/hephaestus-venv/bin/activate
    unzip -o /sdcard/Dev/imports/hephaestus-step-NN.zip
    pip install -e ".[dev]"
    pytest -q && ruff check .
    git add -A && git commit -m "Step N: ..." && git push

## 5. Keeping it alive

- Run `termux-wake-lock` (the server script does) and exclude Termux from
  battery optimisation, or Android stops it.
- Expect about 29 tokens/s reading and 11 writing on the 0.8B, and about 12 and
  4.5 on the 2B. Plan for about 25 to 35 s for one invoice extraction.
- One big model is loaded at a time (`--models-max 1`); the embedder is a
  separate small server so it never evicts them.
