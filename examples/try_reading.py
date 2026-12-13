"""Try classify, summarize, ask_document and compare on a text file.

    python examples/try_reading.py report.txt "What stance is recommended?"

Needs the worker and llama-server running. Uses no_cache so every run is live.
"""

import sys

from hephaestus import Client

text = open(sys.argv[1]).read()
question = sys.argv[2] if len(sys.argv) > 2 else "What is this document about?"
labels = {"market_report": "analysis of financial markets",
          "invoice": "a bill for goods or services",
          "contract": "an agreement between parties",
          "other": "anything else"}

with Client("example") as c:
    ids = {
        "classify": c.submit("classify", text, {"labels": labels}, no_cache=True),
        "summarize": c.submit("summarize", text, {"max_bullets": 4}, no_cache=True),
        "ask": c.submit("ask_document", text, {"question": question}, no_cache=True),
        "compare": c.submit_compare(text, text + "\nAn extra closing line 2027.",
                                    no_cache=True),
    }
    jobs = {name: c.wait(i, timeout=900) for name, i in ids.items()}

for name, job in jobs.items():
    print(f"\n== {name} ({job.status})")
    print(job.error or {k: v for k, v in job.result.items() if k != "passages"})
