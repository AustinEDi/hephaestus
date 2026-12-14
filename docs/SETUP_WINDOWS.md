# Setup on Windows 10 or 11

Uses PowerShell for setup and plain `.bat` files for running.

## 1. Install the pieces

    winget install Python.Python.3.13
    winget install Git.Git
    winget install llama.cpp

Close and reopen PowerShell, then check:

    python --version
    llama-server --help | findstr /i models

If `winget install llama.cpp` is not available, download the Windows zip from
https://github.com/ggml-org/llama.cpp/releases, unzip it, and add that folder
to your PATH. If `llama-server --help` does not list `--models-preset`, use a
newer release.

## 2. Install Hephaestus

    git clone https://github.com/AustinEDi/hephaestus
    cd hephaestus
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"
    pytest -q
    ruff check .

If PowerShell refuses to run the activation script:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use
`.venv\Scripts\activate.bat` in `cmd`.

## 3. Write the settings and scripts

    hephaestus-setup --dry-run
    hephaestus-setup
    # or, with .gguf files you downloaded:
    hephaestus-setup --profile laptop --models-dir C:\models

Files go to `%USERPROFILE%\.hephaestus\`: `models.ini`, `hephaestus.bat`
(settings), `start-server.bat`, `start-worker.bat`.

## 4. Run

Window 1:

    %USERPROFILE%\.hephaestus\start-server.bat

It starts the embedder in a minimised window and the model server in this one.
Wait for "listening".

Window 2 (activate the venv first so `hephaestus-worker` is found):

    cd hephaestus
    .venv\Scripts\activate.bat
    %USERPROFILE%\.hephaestus\start-worker.bat

Window 3:

    cd hephaestus
    .venv\Scripts\activate.bat
    hephaestus-check
    hephaestus-chat -c stats

## 5. Notes

- Windows Defender can slow the first model load; allow the llama.cpp folder.
- Closing a window stops that part. Use Task Scheduler "At log on" tasks that
  run the two `.bat` files if you want it always on.
- Keep the database in `%USERPROFILE%\.hephaestus`; it is a single file you can
  copy to or from another machine while the worker is stopped.
- Real client data must not be committed to Git; keep test data made up.
