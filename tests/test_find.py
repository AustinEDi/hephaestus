import pytest

from hephaestus.find import KINDS, find

ID = "8001015009087"


def one(text, kind, **kw):
    hits = [m for m in find(text, [kind], **kw)]
    return hits


def test_amounts():
    got = one("Total R4 310,55 due, was ZAR 1,200.00 and 99.50 net", "amount")
    assert [m.value for m in got] == ["4310.55", "1200.00", "99.50"]


def test_amount_negatives_and_non_amounts():
    assert one("5 items in 2026", "amount") == []
    assert one("on 03.11.2026", "amount") == []
    assert one("version 1.2.3", "amount") == []


def test_dates():
    got = one("Dated 2026-11-03, due 3 Nov 2026 and 03/11/2026.", "date")
    assert [m.value for m in got] == ["2026-11-03", "2026-11-03", "2026-11-03"]


def test_date_day_first_switch():
    assert one("03/11/2026", "date")[0].value == "2026-11-03"
    assert one("03/11/2026", "date", day_first=False)[0].value == "2026-03-11"


def test_impossible_dates_are_dropped():
    assert one("on 13/13/2026", "date") == []


def test_email_lowercased():
    m = one("Mail Billing@Acme.CO.za now", "email")[0]
    assert (m.text, m.value) == ("Billing@Acme.CO.za", "billing@acme.co.za")


def test_phone():
    m = one("Call 082 555 0123 today", "phone")[0]
    assert m.value == "+27825550123"


def test_sa_id_checks_luhn():
    assert one(f"ID {ID}", "sa_id")[0].value == ID
    assert one("ID 8001015009088", "sa_id") == []


def test_vat_needs_label():
    m = one("VAT No: 4123 456 789", "vat")[0]
    assert (m.text, m.value) == ("4123 456 789", "4123456789")
    assert one("Ref 4123456789", "vat") == []


def test_invoice_numbers():
    got = one("Invoice No: INV-20431\nQuote # Q-77/2026.", "invoice_no")
    assert [m.value for m in got] == ["INV-20431", "Q-77/2026"]


def test_invoice_date_is_not_an_invoice_number():
    assert one("Invoice date: 2026-11-03", "invoice_no") == []
    assert one("Invoice attached", "invoice_no") == []


def test_offsets_order_and_filter():
    text = "Invoice INV-9 on 2026-11-03 total R10.00 to a@b.co"
    hits = find(text)
    assert all(text[m.start : m.end] == m.text for m in hits)
    assert hits == sorted(hits, key=lambda m: (m.start, m.end, m.kind))
    assert {m.kind for m in hits} == {"invoice_no", "date", "amount", "email"}
    assert {m.kind for m in find(text, ["email"])} == {"email"}


def test_unknown_kind():
    with pytest.raises(ValueError):
        find("x", ["colour"])


def test_realistic_header():
    text = (
        "TAX INVOICE\nInvoice No: INV-20431\nDate: 03/11/2026\n"
        "VAT No: 4123456789\nTel 011 555 0199\nTotal: R4 310,55\n"
    )
    by_kind = {}
    for m in find(text):
        by_kind.setdefault(m.kind, []).append(m.value)
    assert by_kind["invoice_no"] == ["INV-20431"]
    assert by_kind["date"] == ["2026-11-03"]
    assert by_kind["vat"] == ["4123456789"]
    assert by_kind["amount"] == ["4310.55"]
    assert by_kind["phone"] == ["+27115550199"]


def test_kinds_constant():
    assert "invoice_no" in KINDS
