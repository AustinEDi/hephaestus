"""Try `extract` on a made-up invoice (needs the worker and llama-server running).

    python examples/try_extract.py            # built-in sample
    python examples/try_extract.py file.txt   # your own text file
"""

import sys
import time

from hephaestus import Client

SAMPLE = """TAX INVOICE
Acme Supplies (Pty) Ltd
VAT No: 4123456789
Tel 011 555 0199

Invoice No: INV-20431
Date: 03/11/2026
Due date: 03/12/2026
Bill to: Beta Traders

Item                     Qty   Price      Amount
Copy paper A4 (box)        5   R120,00    R600,00
Toner cartridge            2   R1 450,00  R2 900,00

Subtotal                                  R3 500,00
VAT 15%                                   R525,00
Total                                     R4 025,00
"""


def main() -> None:
    text = open(sys.argv[1]).read() if len(sys.argv) > 1 else SAMPLE
    with Client("example") as client:
        started = time.time()
        job_id = client.submit("extract", text, {"schema": "invoice"}, no_cache=True)
        job = client.wait(job_id, timeout=600)
    print(f"status: {job.status} in {time.time() - started:.1f}s")
    if job.error:
        print("error:", job.error)
        return
    for name, entry in job.result["fields"].items():
        mark = "ok " if entry["ok"] else "-- "
        print(f"{mark}{name:14} {entry['value']!s:28} {entry['reason'] or ''}")
    print("complete:", job.result["complete"], "| model calls:",
          job.result["model_calls"])


if __name__ == "__main__":
    main()
