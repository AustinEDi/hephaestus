# Hephaestus user guide

Hephaestus is a local job service. Your programs put text jobs in a queue, one
worker runs them one at a time, and the results come back as JSON. Small local
language models do the reading; plain scripts do the checking.

## 1. How it fits together

    your program --submit--> [ SQLite queue ] --> worker --> task script
                                                     |            |
                                                     |        (some tasks) ask the model
                                                     v
                                             result stored in the same file

- **One database file** (`~/.hephaestus/hephaestus.db`, or `HEPHAESTUS_DB`).
  Keep one file per client business.
- **One worker.** Never run two against the same file.
- **Fair queue.** Programs take turns; priority only orders jobs inside one
  program.
- **Text in, JSON out.** OCR happens elsewhere (Anvent); Hephaestus never reads
  images or PDFs.
- **The model proposes, code verifies.** Extracted values must be found
  word-for-word in the source text and pass format checks, or they are marked
  `ok: false`. Nothing is guessed.

## 2. Using it from Python

    from hephaestus import Client

    with Client("sernet") as hep:                    # your program's name
        job_id = hep.submit("extract", text, {"schema": "invoice"})
        job = hep.wait(job_id, timeout=600)
        print(job.status)                            # done / failed
        print(job.result)

`submit(task, text, params=None, priority=0, no_cache=False)`.
`hep.get(job_id)` returns the job without waiting. `hep.submit_compare(a, b,
params)` queues a compare. A job has `status`, `result`, `error`, `cache_hit`,
and the times. Use `no_cache=True` for sensitive text.

Statuses: `queued`, `running`, `escalate` (parked, waiting for the big model),
`done`, `failed`. `wait()` keeps waiting through `escalate`.

## 3. The tasks

**No model (instant):**

| task | params | result |
|---|---|---|
| `normalize` | `kind`: amount, date, phone, sa_id, vat, company; `day_first` | `{"kind","value","ok"}`; unclear gives `value: null` |
| `redact` | optional `kinds` | masked text and counts only, never the originals |
| `chunk` | `max_chars` (4000), `overlap_chars` | chunks with exact offsets |
| `find` | optional `kinds`, `day_first` | dates, amounts, emails, phones, IDs, VAT, invoice numbers with offsets |
| `table` | `min_rows` (2) | tables found in the text, with header, rows, summary rows, `totals`, `problems`, `ok` |
| `entity_match` | `kind` (company), `top`, `register` | `decision`: match / possible / new, with scored candidates |

**With the model:**

| task | params | result |
|---|---|---|
| `extract` | `schema`: invoice or quote, or `fields` list | each field: value, source text and offsets, `ok`, reason; plus `complete` and `missing` |
| `classify` | `labels` (list or name: help) | label, `confident`, evidence quote |
| `summarize` | `max_bullets` (5), `focus` | bullets; numbers not found in the source are listed in `unsupported_numbers` |
| `ask_document` | `question` | answer, `supported`, evidence quote and offsets |
| `compare` | `schema` or `fields`, or nothing (line diff); `explain` | differences between two documents |

Every model result has `route`: `{"tier": "A" or "B", "escalated": bool,
"ok": bool}`. **`ok: false` means the answer failed its own checks and needs a
human look.** Tier A is the small fast model. If its checks fail, the job is
parked and retried on the big model once the queue is empty.

### The table task

Finds rows split by tabs, `|` or two or more spaces. It checks quantity x price
= amount per row, that item amounts add up to the subtotal, and subtotal + VAT
= total. A failed check is reported in `problems`, never corrected. Rows that
do not match the table's column count have `ragged: true`.

### The entity matcher

`match` means the normalised names are the same or nearly so. `possible` means
a human should decide. `new` means nothing close. Hephaestus never merges
anything on its own. `register: true` adds the name only when it is new.

## 4. The job-log chat

    hephaestus-chat                      # interactive
    hephaestus-chat -c "failed today"    # one command, then exit

Commands: `queue`, `failed [today]`, `jobs <program> [N]`, `job N [full]`,
`why N`, `stats`, `entities [kind]`, `ask: <question>`, `help`, `quit`.

Everything except `ask:` is read straight from the database, so the answers are
exact. `ask:` runs a normal job over one metadata line per job and cites job
numbers; an answer without a supporting line is marked unverified. `ask:`
needs the worker running. The chat never prints client text, only its length.

## 5. Caches

- **Exact cache:** same task, version, params, text and models gives the stored
  result. Failed jobs are never cached. Default life 30 days.
- **Semantic cache:** only when the embedder is running
  (`HEPHAESTUS_EMBED_URL`). A near-identical document (a rescan) can reuse an
  `extract` or `classify` result if the digits are identical, similarity is
  at least 0.97, the length is within 25%, and every stored value is still
  found in the new text. Reused results carry `"reused"` and `cache_hit`.

## 6. Privacy and retention

- Finished jobs older than 90 days have their input and result blanked; the
  record stays. Change with `--retention-days` or `HEPHAESTUS_RETENTION_DAYS`
  (0 = keep).
- Logs never contain input text.
- The database is one local file. Back it up by copying it while the worker is
  stopped. Do not put real client data in the repository or the test kit.

## 7. Settings (environment variables)

| variable | meaning |
|---|---|
| `HEPHAESTUS_DB` | database file |
| `HEPHAESTUS_LLM_URL` | model server (default http://127.0.0.1:8080) |
| `HEPHAESTUS_MODEL_A` / `_B` | preset names of the small and big model |
| `HEPHAESTUS_LLM_URL_B` | separate server for the big model |
| `HEPHAESTUS_LLM_TIMEOUT` | seconds to wait for the model |
| `HEPHAESTUS_EMBED_URL` | embedder server; unset = semantic cache and embedding matching off |
| `HEPHAESTUS_SEMANTIC_THRESHOLD` | default 0.97 |
| `HEPHAESTUS_RETENTION_DAYS` | default 90 |

`hephaestus-setup` writes these into a settings file for you.

## 8. Commands

| command | purpose |
|---|---|
| `hephaestus-setup` | write the model preset, settings and start scripts |
| `hephaestus-worker` | run the worker (`--once`, `--db`, `--retention-days`) |
| `hephaestus-check` | test the model server |
| `hephaestus-chat` | ask about past jobs |

## 9. Troubleshooting

| symptom | cause and fix |
|---|---|
| Job stays `queued` | the worker is not running; start it |
| `cannot reach the model server` | start the model server; check `HEPHAESTUS_LLM_URL` |
| Very slow (under 1 token/s) | too many threads for the cores you may use; set `threads` to the usable core count (see the Termux guide) |
| First request is slow | the model is loading; the first request after a load takes 10 to 25 s extra |
| `ok: false` on a result | the answer failed its checks; read `reason` on the field and review by hand |
| Job `escalate` for a long time | it waits until the queue is empty, then the big model loads |
| `database is locked` | two workers on one file; stop one |
| Tests fail only on your machine | a `HEPHAESTUS_*` variable in your shell; the tests clear them since step 10 |
| Semantic cache never reuses | embedder not running or `HEPHAESTUS_EMBED_URL` unset; `hephaestus-chat -c stats` shows its entries and reuses |
