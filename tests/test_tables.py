from hephaestus import Client, tables, worker

INVOICE = """TAX INVOICE
Acme Supplies (Pty) Ltd
Invoice No: INV-20431

Item                     Qty   Price      Amount
Copy paper A4 (box)        5   R120,00    R600,00
Toner cartridge            2   R1 450,00  R2 900,00

Subtotal                                  R3 500,00
VAT 15%                                   R525,00
Total                                     R4 025,00
Thank you for your business.
"""


def one(text, **kw):
    found = tables.extract_tables(text, **kw)
    assert len(found) == 1
    return found[0]


def test_invoice_table_is_found_and_checks_out():
    t = one(INVOICE)
    assert t["header"] == ["Item", "Qty", "Price", "Amount"]
    assert [r["cells"] for r in t["rows"]] == [
        ["Copy paper A4 (box)", "5", "R120,00", "R600,00"],
        ["Toner cartridge", "2", "R1 450,00", "R2 900,00"]]
    assert t["totals"] == {"subtotal": "3500.00", "vat": "525.00",
                           "total": "4025.00"}
    assert t["problems"] == [] and t["ok"] is True
    assert all(r["arithmetic_ok"] for r in t["rows"])


def test_offsets_point_at_the_source_text():
    t = one(INVOICE)
    assert INVOICE[t["rows"][0]["start"]:t["rows"][0]["end"]].startswith("Copy")
    assert INVOICE[t["start"]:t["end"]].startswith("Item")
    assert INVOICE[t["end"]:].strip().startswith("Thank you")


def test_a_wrong_row_amount_is_reported_not_fixed():
    bad = INVOICE.replace("R2 900,00", "R2 950,00")
    t = one(bad)
    kinds = {p["kind"] for p in t["problems"]}
    assert "row_arithmetic" in kinds and "items_sum" in kinds
    assert t["rows"][1]["cells"][-1] == "R2 950,00"
    assert t["rows"][1]["arithmetic_ok"] is False and t["ok"] is False


def test_a_wrong_total_is_reported():
    t = one(INVOICE.replace("R4 025,00", "R4 052,00"))
    assert [p["kind"] for p in t["problems"]] == ["total"]


def test_pipe_and_tab_tables():
    piped = ("| Item | Qty | Price | Amount |\n| Pens | 10 | 5.00 | 50.00 |\n"
             "| Ink | 2 | 20.00 | 40.00 |\n")
    t = one(piped)
    assert t["header"] == ["Item", "Qty", "Price", "Amount"] and t["ok"]
    tabbed = "Item\tQty\tPrice\tAmount\nPens\t10\t5.00\t50.00\nInk\t2\t20.00\t40.00\n"
    assert one(tabbed)["rows"][1]["cells"] == ["Ink", "2", "20.00", "40.00"]


def test_ragged_rows_are_flagged():
    text = ("Item   Qty   Price   Amount\nPens   10   5.00   50.00\n"
            "Ink   20.00   40.00\nPaper  3  2.00  6.00\n")
    t = one(text)
    assert [r["ragged"] for r in t["rows"]] == [False, True, False]
    assert t["ok"] is False


def test_prose_and_single_rows_are_not_tables():
    assert tables.extract_tables("Just a sentence.\nAnother one here.") == []
    one_row = "Item   Qty   Price\nPens   10   5.00\n"
    assert tables.extract_tables(one_row) == []
    assert len(tables.extract_tables(one_row, min_rows=1)) == 1


def test_two_tables_are_separate():
    text = INVOICE + "\n\nPayment history\n\nDate  Ref  Paid\n" \
        "01/11/2026  A1  100.00\n02/11/2026  A2  50.00\n"
    assert len(tables.extract_tables(text)) == 2


def test_no_number_in_the_last_cell_means_no_totals_check():
    text = "Name   Role   Team\nAnn   Dev   Blue\nBob   Ops   Red\n"
    t = one(text)
    assert t["totals"] == {} and t["problems"] == [] and t["rows"][0]["cells"][0]


def test_empty_input():
    assert tables.table_result("") == {"tables": [], "count": 0, "problems": 0}


def test_table_task_through_the_worker(db_path):
    with Client("sernet", db_path) as c:
        good = c.submit("table", INVOICE)
        bad = c.submit("table", INVOICE.replace("R525,00", "R500,00"),
                       {"min_rows": 2})
        worker.run(db_path, stop_when_idle=True)
        assert c.get(good).result["problems"] == 0
        assert c.get(bad).result["problems"] == 1
        broken = c.submit("table", "x", {"min_rows": "many"})
        worker.run(db_path, stop_when_idle=True)
        assert c.get(broken).status == "failed"
        assert "whole number" in c.get(broken).error


def test_problem_text_uses_two_decimals():
    t = one(INVOICE.replace("R2 900,00", "R2 950,00"))
    row = [p for p in t["problems"] if p["kind"] == "row_arithmetic"][0]
    assert "is 2900.00," in row["detail"]
