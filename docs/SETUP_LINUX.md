# Setup on a Linux laptop or desktop

Tested approach: Python 3.9 or newer, llama.cpp, plain terminal. 8 GB RAM runs
the `laptop-light` profile, 16 GB the `laptop` profile.

## 1. Install the pieces

Debian or Ubuntu:

    sudo apt update && sudo apt install -y python3 python3-venv git

llama.cpp: use your package manager if it has it, otherwise a release binary
from https://github.com/ggml-org/llama.cpp/releases or build it:

    git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
    cmake -B build && cmake --build build --config Release -j
    sudo cp build/bin/llama-server /usr/local/bin/      # or add build/bin to PATH
    llama-server --help | grep -i models                # must list --models-preset

On Homebrew systems: `brew install llama.cpp`.

## 2. Install Hephaestus

    git clone https://github.com/AustinEDi/hephaestus
    cd hephaestus
    python3 -m venv .venv && source .venv/bin/activate
    pip install -e ".[dev]"
    pytest -q && ruff check .

## 3. Write the settings and scripts

    hephaestus-setup --dry-run        # shows RAM, usable cores, profile, files
    hephaestus-setup                  # writes ~/.hephaestus/
    # or pick a profile and use .gguf files you already downloaded:
    hephaestus-setup --profile laptop --models-dir ~/models

Profiles: `phone` (0.8B + 2B), `laptop-light` (2B + 4B), `laptop` (4B + 9B).
Without `--models-dir` llama-server downloads the models on first use. If it
rejects the `hf-repo` key, download the files and use `--models-dir`.

## 4. Run

Terminal 1 (models and embedder):

    ~/.hephaestus/start-server.sh

Terminal 2 (worker; activate the venv first so `hephaestus-worker` is found):

    source /path/to/hephaestus/.venv/bin/activate
    ~/.hephaestus/start-worker.sh

Terminal 3:

    hephaestus-check
    hephaestus-chat -c stats

## 5. Move your data from the phone

Stop the worker on both machines, copy `~/.hephaestus/hephaestus.db` across.
Cache entries are keyed by model name, so results from another model are never
reused.

## 6. Run at login (optional)

Create a systemd user service for each script, or use `tmux`/`screen`:

    tmux new -d -s heph-server '~/.hephaestus/start-server.sh'
    tmux new -d -s heph-worker 'source /path/to/.venv/bin/activate && ~/.hephaestus/start-worker.sh'
