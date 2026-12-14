# Hephaestus

A local LLM job service for small devices (built for a phone in Termux, runs
on Linux and Windows too). Other programs submit text jobs to a queue; one
worker runs them one at a time, using small local models for reading and plain
scripts for checking.

**Guides:** [User guide](docs/USER_GUIDE.md) |
[Setup on Termux](docs/SETUP_TERMUX.md) |
[Setup on Linux](docs/SETUP_LINUX.md) |
[Setup on Windows](docs/SETUP_WINDOWS.md)

## Install

    pip install -e ".[dev]"

No runtime dependencies: only the Python standard library (sqlite3).

## Run the worker

    hephaestus-worker            # runs until Ctrl+C
    hephaestus-worker --once     # process what is queued, then exit

Run only one worker. If it stops mid-job, that job is retried at the next
start (at most 3 attempts, then it is marked failed).

## Use it from another program

    from hephaestus import Client

    with Client("sernet") as hep:
        job_id = hep.submit("count_words", "one two three")
        job = hep.wait(job_id, timeout=60)
        print(job.status, job.result)   # done {'words': 3, 'chars': 13}

Tasks: see the user guide for the full list and parameters.

## normalize and redact (no model)

    hep.submit("normalize", "R4 310,55", {"kind": "amount"})
    # -> {"kind": "amount", "value": "4310.55", "ok": True}

Kinds: `amount`, `date` (add `"day_first": False` for month-first), `phone`,
`sa_id`, `vat`, `company`. An unclear value gives `"value": None, "ok": False`;
it is never guessed. `company` returns a comparison key (lower case, no
punctuation, no "Pty"/"Ltd"), not a display name.

    hep.submit("redact", "Call 060 849 2258, ID 8001015009087")
    # -> {"text": "Call [PHONE_1], ID [ID_1]", "counts": {...}}

Masks SA ID numbers (real date and checksum), card numbers (Luhn), email
addresses, bank account numbers after a label like "Account no", and SA phone
numbers. Optional `{"kinds": ["email", "phone"]}` limits what is masked.
The queue task returns the masked text only, never the originals, because job
results are stored. Python code inside Hephaestus can call
`redact.redact()` to get the original-to-placeholder mapping, keep it in
memory, and `redact.restore()` it onto a model's answer.

Both tasks are never cached (they are instant, and redact results contain
client text). Shared regexes and checksums live in `patterns.py`.

## The cache

If the same task runs again on the same input and parameters, the stored
result is returned and the task does not run (`job.cache_hit` is True).

- **Key**: a hash of task name, task version, parameters and input text.
- **Expiry**: every entry expires (default 30 days per task). Expired entries
  are never served, and the worker deletes them at start and then hourly.
- **Task version**: when a task's prompt or logic changes, bump its version in
  `tasks.register(name, version=...)`; old results then stop being reused.
- **Never cached**: failed jobs, jobs submitted with `no_cache=True`, and tasks
  registered with `ttl_days=0`.
- **Privacy**: the cache stores the result, never the input text. Use
  `hep.submit(..., no_cache=True)` for sensitive content so even the result is
  not kept.

## Chunking and finding (no model)

- `chunk`: params `max_chars` (4000), `overlap_chars` (0). Cuts at paragraph,
  line, sentence or word boundaries; every chunk is an exact slice
  (`text == original[start:end]`).
- `find`: params `kinds` (date, amount, email, phone, sa_id, vat, invoice_no)
  and `day_first`. Returns candidates with positions and a normalized `value`;
  it never decides which candidate is the right one.

Both are never cached and never log input text.

## The model (step 6)

Hephaestus does not load a model itself. It talks to a local `llama-server`
(llama.cpp) on `127.0.0.1:8080`, one model at a time. Tasks only ever call
`engine.get_engine().complete(...)`, so the model can be swapped freely.

Setup on the phone (Termux, outside the Debian proot; the proot shares the
phone's localhost, so Hephaestus in Debian can reach it):

    pkg update && pkg install llama-cpp
    llama-server -hf unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M -c 4096 \
        --host 127.0.0.1 --port 8080

The first start downloads the model (about 0.5 GB); later starts reuse it.
Wait for "server is listening", then in the Debian session:

    hephaestus-check          # prints OK and the speed in tokens per second

Settings: `HEPHAESTUS_LLM_URL` (default `http://127.0.0.1:8080`) and
`HEPHAESTUS_LLM_TIMEOUT` (seconds, default 300). The `prompt` task sends text
straight to the model; it is a diagnostic, not a product task. Model answers
have any `<think>` block removed. Prompts and answers are never logged.

### Slow server? Check the CPU cores

Android can limit Termux to a few CPU cores (a Redmi 13 gave it only 2). If
`llama-server` runs with more threads than cores it becomes about 200 times
slower (0.05 instead of 10 tokens/s). Start it with the number of cores you
actually have, and restart it if that number changes:

    llama-server -m <model.gguf> -np 1 -c 2048 -t $(nproc) \
        --host 127.0.0.1 --port 8080

`hephaestus-check` prints the core count. Set Termux battery use to "No
restrictions" and keep `termux-wake-lock` on.

## Extract (step 7)

`extract` pulls named fields out of a document and checks every answer:

    c.submit("extract", text, {"schema": "invoice"})
    c.submit("extract", text, {"fields": [
        "customer_name",
        {"name": "due_date", "kind": "date", "required": True},
    ]})

Schemas: `invoice`, `quote`. Kinds: text, date, amount, email, phone, sa_id,
vat, invoice_no. The model must copy each value from the document; a value
that is not in the text, or that fails its kind's validation, is rejected and
reported with a reason (never guessed). Each accepted field carries `start`
and `end` positions in the original text as evidence. `complete` is False if a
required field is missing, which is what later routing uses to try a bigger
model. Results are cached for 30 days; use `no_cache=True` for sensitive
documents. The model name is part of the cache key, so changing the model never serves old results.

## Reading tasks (step 8)

Each one lets the model propose and plain code check, as `extract` does.

- `classify` params `labels` (list, or {name: help text}). The label must be
  yours and the model must quote words from the text that justify it; the quote
  is checked. Result `label`, `confident`, `evidence`, `truncated` (only the
  first chunk is read), `reason`.
- `summarize` params `max_bullets` (5), `focus`, `chunk_chars` (3000). Long
  text is summarized in pieces, then combined. Every number in the summary is
  checked against the source; ones that are not there are listed in
  `unsupported_numbers`.
- `ask_document` params `question` (required), `top_k` (2), `chunk_chars`
  (1500). Passages are picked by keyword scoring, not by the model. `supported`
  is True only if the model's quote is really in the document; `evidence` gives
  its position.
- `compare` takes two documents: `Client.submit_compare(a, b, params)`. With
  `schema` or `fields` both documents are run through `extract` and the values
  are compared by code (same / different / only_a / only_b). Without fields it
  is a plain line diff with the numbers that appear on one side only;
  `explain: true` adds a model-written summary of the diff, number-checked.

Model tasks put the model's name (from `llama-server`) in the cache key, so a
result made by the 0.8B model is never served after you switch to another
model, and nothing is cached while the model is unknown.

## Two models (step 9)

Every model job is tried on the small model (tier A) first. Each task has a
check (extract: required fields found and nothing rejected; classify:
confident; summarize: no invented numbers; ask_document: supported). If the
check fails and a bigger model (tier B) is configured, the job is **parked**
(status `escalate`) and retried on the big model only when no queued jobs are
left, so the models are not swapped in and out for every job. The result says
which model answered:

    "route": {"tier": "B", "escalated": true, "ok": true}

`ok: false` means even the final answer failed its checks: treat it as needing
review. If the big model is unreachable the first answer is kept, with a note.
`Client.wait` does not return a parked job. `compare` and `prompt` have no check
and never escalate.

Configure tier B with environment variables before starting the worker:

    HEPHAESTUS_MODEL_A=small  HEPHAESTUS_MODEL_B=big     # one server, two models
    HEPHAESTUS_LLM_URL_B=http://127.0.0.1:8081           # or a second server

One server, two models (llama-server "router mode", loads one model at a time).
Check your build has it: `llama-server --help | grep -i models`. Then, in
Termux:

    A=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen3.5-0.8B-GGUF/snapshots/*/Qwen3.5-0.8B-Q4_K_M.gguf)
    B=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen3.5-2B-GGUF/snapshots/*/Qwen3.5-2B-Q4_K_M.gguf)
    cat > ~/hephaestus-models.ini <<EOF
    [small]
    model = $A
    ctx-size = 2048
    threads = $(nproc)

    [big]
    model = $B
    ctx-size = 2048
    threads = $(nproc)
    EOF
    llama-server --models-preset ~/hephaestus-models.ini --models-max 1 \
        --host 127.0.0.1 --port 8080

The model name is part of the cache key: change the preset name when you change
the file behind it.

## Semantic cache, entity matcher, job-log chat (step 10)

**Embedder (off by default).** A 37 MB model turns text into a vector so that
near-identical documents can be recognised. Run it as its own tiny server in
Termux (separate from the language models, so `--models-max 1` never evicts
them), then tell the worker where it is:

    llama-server -hf ggml-org/bge-small-en-v1.5-Q8_0-GGUF:Q8_0 --embeddings \
        --pooling cls -c 512 -ub 512 -np 1 -t 1 --host 127.0.0.1 --port 8082
    export HEPHAESTUS_EMBED_URL=http://127.0.0.1:8082

Without `HEPHAESTUS_EMBED_URL` nothing below uses a model.

**Semantic cache.** `extract` and `classify` results are stored with the
document's vector. A new document reuses a stored result only if all of these
hold: same task, version, params, models and embedder; the same sequence of
digits (so R4 310,55 never matches R4 310,56); cosine similarity >= 0.97
(`HEPHAESTUS_SEMANTIC_THRESHOLD`); length within 25%; and the task's own
re-check passes on the new text (every extracted value must still be found in
it, positions are updated). Only results that passed their checks are stored.
A reused result carries `"reused": {"similarity": ..., "entry": id}` and the
job is flagged `cache_hit`. `no_cache=True` skips it.

**Entity matcher.** Task `entity_match` (params `kind` = company, `top`,
`register`). Returns `decision` match / possible / new plus scored candidates.
It never merges anything: `register: true` only adds the name when it is new.

**Job-log chat.** `hephaestus-chat` (read-only database connection):

    queue | failed [today] | jobs <program> [N] | job N [full] | why N
    stats | entities [kind] | ask: <question> | help | quit

`why N` explains a job from its stored record. `ask:` runs a normal
`ask_document` job over one metadata line per job (never client text) and cites
job numbers; an answer with no supporting line is marked unverified. It needs
the worker running. `hephaestus-chat -c "stats"` runs one command and exits.

## Laptop profile (step 11)

`hephaestus-setup` looks at the RAM and the cores this process may really use,
then writes `models.ini`, a settings file and start scripts into
`~/.hephaestus/` (never overwrites without `--force`, never starts anything):

    hephaestus-setup --dry-run                 # see what it would write
    hephaestus-setup                           # profile chosen from RAM
    hephaestus-setup --profile laptop --models-dir ~/models

| profile | small | big | context | wants RAM |
|---|---|---|---|---|
| phone | Qwen3.5-0.8B | Qwen3.5-2B | 2048 | about 3 GB |
| laptop-light | Qwen3.5-2B | Qwen3.5-4B | 4096 | about 6 GB |
| laptop | Qwen3.5-4B | Qwen3.5-9B | 4096 | about 10 GB |

Without `--models-dir` the preset uses `hf-repo`, so llama-server downloads the
models on first use. Then run `start-server` in one window, `start-worker` in
another, and `hephaestus-check`. On Windows install llama.cpp with
`winget install llama.cpp`; the scripts are `.bat` files. Moving between
machines: copy the database file; the cache keys include the model names, so
results from other models are never reused.

## Retention

Finished jobs (done or failed) older than 90 days have their `input` and
`result` blanked and `scrubbed_at` set. The record stays (id, program, task,
params, status, error, times, cache_hit) so stats and the audit trail survive.
Queued and running jobs are never touched.

- Change it with `hephaestus-worker --retention-days N` or the
  `HEPHAESTUS_RETENTION_DAYS` environment variable; `0` keeps everything.
- Runs when the worker starts and then hourly.
- SQLite `secure_delete` is on, so blanked text is overwritten in the file.
- Use `no_cache=True` for sensitive jobs so no copy sits in the cache either.

## How it behaves

- **One SQLite file**, default `~/.hephaestus/hephaestus.db` (override with the
  `HEPHAESTUS_DB` environment variable or `--db`). Keep it in the Debian home,
  not on `/sdcard`. Older database files are upgraded automatically.
- **Fair queue**: programs take turns, so one busy program cannot starve the
  others. Priority orders jobs inside one program only.
- **A failing task never stops the worker**: the job is marked failed with the
  error text and the worker carries on.
- **Logs never contain input text**, only job id, program, task and status.

## Layout

    src/hephaestus/jobs.py     the database and the queue (claim, recover)
    src/hephaestus/cache.py    the exact-match result cache
    src/hephaestus/client.py   what other programs import
    src/hephaestus/worker.py   the loop that runs jobs
    src/hephaestus/tasks.py    task registry
    src/hephaestus/patterns.py shared regexes and checksums (Luhn, SA ID)
    src/hephaestus/normalize.py amounts, dates, phones, IDs, VAT, company keys
    src/hephaestus/redact.py   masks personal identifiers
    src/hephaestus/engine.py   the only code that talks to a model (llama-server)
    src/hephaestus/extract.py  field extraction with grounding and validation
    src/hephaestus/reader.py   classify, summarize, ask_document, compare
    src/hephaestus/chunker.py  splits long text into exact-slice chunks
    src/hephaestus/find.py     locates dates, amounts, IDs, invoice numbers
    src/hephaestus/embed.py    optional embedder client (vectors)
    src/hephaestus/semcache.py near-duplicate result reuse, with safety gates
    src/hephaestus/entities.py entity registry and matcher
    src/hephaestus/chat.py     job-log chat (hephaestus-chat)
    src/hephaestus/setup.py    machine profiles, presets, launch scripts
    src/hephaestus/tables.py   table finder with arithmetic checks
    docs/                      user guide and setup guides
    tests/                     pytest

## Build steps

1. Queue, client library, worker with dummy tasks (done)
2. Exact cache with expiry (done)
3. Normalizer and redactor (done)
4. Chunker and regex finder (done)
5. Job retention (done)
6. Engine interface with one small model (done)
7. `extract` with verifier and grounding check (done)
8. `classify`, `summarize`, `ask_document`, `compare` (done)
9. Two-tier routing and escalation (done)
10. Semantic cache, entity matcher, job-log chat (done)
11. Laptop profile (done)
12. Table extractor, user guide and setup guides (this step)
