import json

import pytest

from hephaestus import Client, cache, engine, jobs, worker
from hephaestus.engine import FakeEngine
from hephaestus.extract import (
    INVOICE,
    FieldSpec,
    extract,
    parse_fields,
)

DOC = """TAX INVOICE
Acme Supplies (Pty) Ltd
VAT No: 4123456789
Invoice No: INV-20431
Date: 03/11/2026
Bill to: Beta Traders
Total: R4 310,55
"""


@pytest.fixture(autouse=True)
def reset_engine():
    yield
    engine.set_engine(None)


def say(**values):
    """A fake model that always answers with these values."""
    return FakeEngine([json.dumps(values)])


FIELDS = [
    FieldSpec("invoice_no", "invoice_no", required=True),
    FieldSpec("invoice_date", "date", required=True),
    FieldSpec("supplier_name", required=True),
    FieldSpec("total", "amount", required=True),
]

GOOD = dict(
    invoice_no="INV-20431",
    invoice_date="03/11/2026",
    supplier_name="Acme Supplies (Pty) Ltd",
    total="R4 310,55",
)


def test_good_answers_are_grounded_and_normalized():
    engine.set_engine(say(**GOOD))
    out = extract(DOC, FIELDS)
    assert out["complete"] is True and out["missing"] == []
    f = out["fields"]
    assert f["invoice_date"]["value"] == "2026-11-03"
    assert f["total"]["value"] == "4310.55" and f["total"]["text"] == "R4 310,55"
    assert f["invoice_no"]["value"] == "INV-20431"
    for entry in f.values():
        assert DOC[entry["start"]:entry["end"]] == entry["text"]
    assert out["model_calls"] == 1


def test_value_not_in_document_is_rejected():
    engine.set_engine(say(**{**GOOD, "supplier_name": "Totally Invented Ltd"}))
    out = extract(DOC, FIELDS)
    entry = out["fields"]["supplier_name"]
    assert entry["value"] is None and entry["ok"] is False
    assert entry["reason"] == "value is not in the document"
    assert out["missing"] == ["supplier_name"] and out["complete"] is False


def test_null_means_not_found():
    engine.set_engine(say(**{**GOOD, "invoice_no": None}))
    entry = extract(DOC, FIELDS)["fields"]["invoice_no"]
    assert (entry["ok"], entry["reason"]) == (False, "not found")


def test_invalid_kind_is_rejected_even_if_present():
    doc = DOC + "Due: 13/13/2026\n"
    fields = [FieldSpec("due_date", "date")]
    engine.set_engine(say(due_date="13/13/2026"))
    entry = extract(doc, fields)["fields"]["due_date"]
    assert entry["ok"] is False and entry["reason"] == "not a valid date"


def test_cleaned_value_is_grounded_through_the_finder():
    engine.set_engine(say(**{**GOOD, "total": "4310.55",
                             "invoice_date": "2026-11-03"}))
    f = extract(DOC, FIELDS)["fields"]
    assert f["total"]["text"] == "R4 310,55" and f["total"]["ok"]
    assert f["invoice_date"]["text"] == "03/11/2026"


def test_a_cleaned_value_that_is_not_in_the_text_is_rejected():
    engine.set_engine(say(**{**GOOD, "total": "999.00"}))
    assert extract(DOC, FIELDS)["fields"]["total"]["ok"] is False


def test_whitespace_and_case_differences_still_ground():
    engine.set_engine(say(**{**GOOD, "supplier_name": "acme  supplies (pty) ltd"}))
    entry = extract(DOC, FIELDS)["fields"]["supplier_name"]
    assert entry["ok"] and entry["text"] == "Acme Supplies (Pty) Ltd"


def test_bad_json_and_cut_off_replies_are_reported_not_raised():
    engine.set_engine(FakeEngine(["this is not json"]))
    out = extract(DOC, FIELDS)
    assert out["complete"] is False
    assert out["fields"]["total"]["reason"] == "model reply was not valid JSON"
    engine.set_engine(FakeEngine(["[1, 2]"]))
    assert extract(DOC, FIELDS)["complete"] is False


def test_long_documents_are_chunked_and_found_fields_are_not_asked_again():
    filler = "Some unrelated line of text here.\n" * 40
    doc = DOC + "\n" + filler + "\nDue date: 30/11/2026\n"
    fields = [FieldSpec("invoice_no", "invoice_no"), FieldSpec("due_date", "date")]

    def model(prompt):
        if "30/11/2026" in prompt and '"due_date"' in prompt:
            return json.dumps({"invoice_no": None, "due_date": "30/11/2026"})
        return json.dumps({"invoice_no": "INV-20431", "due_date": None})

    fake = FakeEngine(model)
    engine.set_engine(fake)
    out = extract(doc, fields, chunk_chars=400)
    assert out["chunks"] > 2
    f = out["fields"]
    assert f["invoice_no"]["value"] == "INV-20431"
    assert f["due_date"]["value"] == "2026-11-30"
    assert doc[f["due_date"]["start"]:f["due_date"]["end"]] == "30/11/2026"
    later = [c for c in fake.calls[1:]]
    assert later and all('"invoice_no"' not in c["prompt"] for c in later)


def test_stops_asking_when_everything_is_found():
    fake = say(**GOOD)
    engine.set_engine(fake)
    extract(DOC + "x\n" * 3000, FIELDS, chunk_chars=500)
    assert len(fake.calls) == 1


def test_prompt_and_schema_sent_to_the_model():
    fake = say(**GOOD)
    engine.set_engine(fake)
    extract(DOC, FIELDS)
    call = fake.calls[0]
    assert "Never guess" in call["system"] and call["temperature"] == 0.0
    assert DOC.strip() in call["prompt"]
    assert call["json_schema"]["required"] == [f.name for f in FIELDS]


def test_day_first_switch():
    engine.set_engine(say(invoice_date="03/11/2026"))
    spec = [FieldSpec("invoice_date", "date")]
    got = extract(DOC, spec, day_first=False)["fields"]["invoice_date"]
    assert got["value"] == "2026-03-11"


def test_other_kinds():
    doc = "Mail Billing@Acme.co.za or call 082 555 0123, ID 8001015009087."
    fields = [FieldSpec("email", "email"), FieldSpec("phone", "phone"),
              FieldSpec("id", "sa_id")]
    engine.set_engine(say(email="Billing@Acme.co.za", phone="082 555 0123",
                          id="8001015009087"))
    f = extract(doc, fields)["fields"]
    assert f["email"]["value"] == "billing@acme.co.za"
    assert f["phone"]["value"] == "+27825550123"
    assert f["id"]["value"] == "8001015009087"


def test_parse_fields():
    assert parse_fields({"schema": "invoice"}) == list(INVOICE)
    got = parse_fields({"fields": ["a_b", {"name": "d", "kind": "date",
                                           "required": True}]})
    assert [(f.name, f.kind, f.required) for f in got] == [
        ("a_b", "text", False), ("d", "date", True)]
    for bad in ({}, {"schema": "nope"}, {"fields": []}, {"fields": ["Bad Name"]},
                {"fields": [{"name": "a", "kind": "colour"}]},
                {"fields": ["a", "a"]}):
        with pytest.raises(ValueError):
            parse_fields(bad)


def test_extract_task_through_the_queue_and_cache(db_path):
    fake = say(invoice_no="INV-20431", invoice_date="03/11/2026",
               due_date=None, supplier_name="Acme Supplies (Pty) Ltd",
               supplier_vat="4123456789", customer_name="Beta Traders",
               total="R4 310,55", vat_amount=None)
    engine.set_engine(fake)
    with Client("sernet", db_path) as client:
        first = client.submit("extract", DOC, {"schema": "invoice"})
        second = client.submit("extract", DOC, {"schema": "invoice"})
        secret = client.submit("extract", DOC, {"schema": "invoice"},
                               no_cache=True)
        bad = client.submit("extract", DOC, {"schema": "nope"})
        worker.run(db_path, stop_when_idle=True)
        a, b, c, d = (client.get(i) for i in (first, second, secret, bad))
    assert a.status == jobs.DONE and a.result["complete"] is True
    assert a.result["fields"]["supplier_vat"]["value"] == "4123456789"
    assert b.cache_hit is True and b.result == a.result
    assert c.cache_hit is False
    assert len(fake.calls) == 2  # the cached job never reached the model
    assert d.status == jobs.FAILED and "unknown schema" in d.error
    conn = jobs.connect(db_path)
    assert cache.stats(conn)["entries"] == 1
    conn.close()


def test_a_value_inside_a_longer_word_is_not_grounded():
    engine.set_engine(say(supplier_name="Acme"))
    doc = "Supplied by Acmeville Traders"
    entry = extract(doc, [FieldSpec("supplier_name")])["fields"]["supplier_name"]
    assert entry["ok"] is False
