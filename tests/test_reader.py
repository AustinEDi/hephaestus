import json

import pytest

from hephaestus import Client, engine, jobs, reader, worker
from hephaestus.engine import FakeEngine

REPORT = """Weekly Market Outlook
Published by Kopano Capital Research, 11 December 2026

The JSE All Share index closed the week at 84,215.40, up 1.8% on the week,
led by mining and bank shares. The rand strengthened to R17.62 against the
US dollar after softer US inflation data raised hopes of rate cuts.

We recommend a neutral stance on equities and a modest overweight in
short-dated government bonds.
"""


@pytest.fixture(autouse=True)
def reset_engine():
    yield
    engine.set_engine(None)


def use(script):
    fake = FakeEngine(script)
    engine.set_engine(fake)
    return fake


def answer(**kw):
    return json.dumps(kw)


# --- classify

LABELS = {"market_report": "analysis of markets", "invoice": "a bill"}


def test_classify_with_grounded_quote():
    use([answer(label="market_report", quote="closed the week at 84,215.40")])
    out = reader.classify(REPORT, LABELS)
    assert out["label"] == "market_report" and out["confident"] is True
    ev = out["evidence"]
    assert REPORT[ev["start"]:ev["end"]] == ev["text"]
    assert out["truncated"] is False


def test_classify_quote_not_in_document_is_not_confident():
    use([answer(label="invoice", quote="Amount due immediately")])
    out = reader.classify(REPORT, LABELS)
    assert out["label"] == "invoice" and out["confident"] is False
    assert out["reason"] == "supporting quote is not in the document"


def test_classify_unknown_and_bad_replies():
    use([answer(label="unknown", quote=None)])
    out = reader.classify(REPORT, LABELS)
    assert out["label"] is None and out["reason"] == "model chose unknown"
    use([answer(label="poem", quote="x")])
    assert reader.classify(REPORT, LABELS)["label"] is None
    use(["not json"])
    assert reader.classify(REPORT, LABELS)["reason"].startswith("model reply")


def test_classify_sends_schema_with_labels_and_flags_long_documents():
    fake = use([answer(label="invoice", quote=None)])
    reader.classify(REPORT * 20, LABELS, chunk_chars=500)
    enum = fake.calls[0]["json_schema"]["properties"]["label"]["enum"]
    assert enum == ["market_report", "invoice", "unknown"]
    assert reader.classify(REPORT * 20, LABELS, chunk_chars=500)["truncated"]


def test_parse_labels():
    assert reader.parse_labels({"labels": ["a", "b"]}) == {"a": "", "b": ""}
    assert reader.parse_labels({"labels": {"a": "x", "b": "y"}})["a"] == "x"
    for bad in ({}, {"labels": ["a"]}, {"labels": ["a", "a"]},
                {"labels": ["a", "unknown"]}, {"labels": "ab"}):
        with pytest.raises(ValueError):
            reader.parse_labels(bad)


# --- summarize / numbers


def test_unsupported_numbers():
    src = "Closed at 84,215.40 up 1.8% with R4 310,55 paid in 2026."
    assert reader.unsupported_numbers("84 215.40 and 4,310.55 and 1.8", src) == []
    assert reader.unsupported_numbers("up 2.9% to 85,000", src) == [
        "2.9", "85,000"]
    assert reader.unsupported_numbers("3 bullets, 1 item", src) == []


def test_single_chunk_summary_and_number_check():
    use(["- Index closed at 84,215.40.\n- Rand at R17.62.\n- Up 9.9% overall."])
    out = reader.summarize(REPORT, max_bullets=5)
    assert out["bullets"][0] == "Index closed at 84,215.40."
    assert out["summary"].startswith("- Index")
    assert out["unsupported_numbers"] == ["9.9"]
    assert out["model_calls"] == 1 and out["chunks"] == 1


def test_map_reduce_summary():
    fake = use(lambda p: "- point one\n- point two")
    out = reader.summarize(REPORT * 6, max_bullets=3, chunk_chars=600)
    assert out["chunks"] > 2
    assert out["model_calls"] == out["chunks"] + 1
    assert "combine" not in fake.calls[0]["prompt"].lower()
    assert "partial summaries" in fake.calls[-1]["prompt"]
    assert len(out["bullets"]) <= 3


def test_summary_focus_and_limits():
    fake = use(["- a"])
    reader.summarize(REPORT, focus="risks")
    assert "risks" in fake.calls[0]["prompt"]
    assert fake.calls[0]["max_tokens"] == 60 * 5 + 40
    with pytest.raises(ValueError):
        reader.summarize("  ")


# --- ask_document


def test_ask_with_supporting_quote():
    use([answer(answer="A neutral stance on equities",
                quote="We recommend a neutral stance on equities")])
    out = reader.ask_document(REPORT, "What stance is recommended?")
    assert out["supported"] is True and out["answer"].startswith("A neutral")
    ev = out["evidence"]
    assert REPORT[ev["start"]:ev["end"]] == ev["text"]


def test_ask_unsupported_and_unanswered():
    use([answer(answer="Buy everything", quote="Buy everything now")])
    out = reader.ask_document(REPORT, "What to do?")
    assert out["answer"] == "Buy everything" and out["supported"] is False
    use([answer(answer=None, quote=None)])
    out = reader.ask_document(REPORT, "Who won the cup?")
    assert out["answer"] is None and out["reason"] == "not answered in the document"
    use(["nope"])
    assert reader.ask_document(REPORT, "x?")["reason"].startswith("model reply")


def test_ask_flags_invented_numbers():
    use([answer(answer="It rose 12.5%", quote="up 1.8% on the week")])
    out = reader.ask_document(REPORT, "How much did it rise?")
    assert out["unsupported_numbers"] == ["12.5"] and out["supported"] is True


def test_ask_picks_the_passage_that_matches_the_question():
    filler = "Nothing relevant happens in this part of the file.\n" * 30
    doc = filler + "The warranty period is 24 months from delivery.\n" + filler
    fake = use([answer(answer="24 months",
                       quote="The warranty period is 24 months from delivery.")])
    out = reader.ask_document(doc, "How long is the warranty period?",
                              chunk_chars=500, top_k=1)
    assert "warranty" in fake.calls[0]["prompt"]
    assert out["supported"] is True and len(out["passages"]) == 1


# --- compare


def test_join_and_split():
    joined = reader.join_for_compare("a text", "b text")
    assert reader.split_for_compare(joined) == ("a text", "b text")
    with pytest.raises(ValueError):
        reader.split_for_compare("no separator here")
    with pytest.raises(ValueError):
        reader.join_for_compare(reader.COMPARE_SEPARATOR, "b")


def test_compare_text_mode_needs_no_model():
    engine.set_engine(None)
    a = "Total R100,00\nDue 01/12/2026\nThanks"
    b = "Total R120,00\nDue 01/12/2026\nThanks\nNew clause 15 days"
    out = reader.compare(reader.join_for_compare(a, b))
    assert out["same"] is False and out["model_calls"] == 0
    assert out["removed"] == ["Total R100,00"]
    assert out["added"] == ["Total R120,00", "New clause 15 days"]
    assert out["numbers_only_in_a"] == ["100,00"]
    assert "120,00" in out["numbers_only_in_b"]
    same = reader.compare(reader.join_for_compare(a, a))
    assert same["same"] is True and same["similarity"] == 1.0


def test_compare_text_explanation_is_checked():
    use(["- The total went from R100 to R999"])
    out = reader.compare(reader.join_for_compare("Total R100", "Total R120"),
                         explain=True)
    assert out["explanation"].startswith("- The total")
    assert out["unsupported_numbers"] == ["999"]


def test_compare_fields_mode():
    fields = [reader.extract.FieldSpec("total", "amount", required=True),
              reader.extract.FieldSpec("due", "date"),
              reader.extract.FieldSpec("customer")]
    docs = {"Total: R100,00 Due 01/12/2026": answer(
                total="R100,00", due="01/12/2026", customer=None),
            "Total: R120,00": answer(total="R120,00", due=None, customer=None)}

    def model(prompt):
        for text, reply in docs.items():
            if text in prompt:
                return reply
        return answer(total=None, due=None, customer=None)

    use(model)
    out = reader.compare(
        reader.join_for_compare(*docs), fields)
    rows = out["fields"]
    assert rows["total"]["status"] == "different"
    assert (rows["total"]["a"], rows["total"]["b"]) == ("100.00", "120.00")
    assert rows["due"]["status"] == "only_a"
    assert rows["customer"]["status"] == "missing_both"
    assert out["different"] == ["total", "due"] and out["same"] is False


def test_compare_rejects_empty_and_huge():
    with pytest.raises(ValueError):
        reader.compare(reader.join_for_compare("a", " "))
    big = "line\n" * (reader.MAX_LINES + 1)
    with pytest.raises(ValueError):
        reader.compare(reader.join_for_compare(big, "b"))


# --- through the queue


def test_tasks_through_the_queue(db_path):
    use(lambda p: answer(label="market_report", quote="Weekly Market Outlook")
        if "Labels" in p else "- ok")
    with Client("example", db_path) as c:
        ids = [
            c.submit("classify", REPORT, {"labels": ["market_report", "invoice"]}),
            c.submit("summarize", REPORT, {"max_bullets": 2}),
            c.submit_compare(REPORT, REPORT + "extra line"),
            c.submit("ask_document", REPORT, {}),
            c.submit("summarize", REPORT, {"max_bullets": 99}),
        ]
        worker.run(db_path, stop_when_idle=True)
        got = [c.get(i) for i in ids]
    assert got[0].result["label"] == "market_report" and got[0].result["confident"]
    assert got[1].result["bullets"] == ["ok"]
    assert got[2].result["added"] == ["extra line"] or got[2].result["added"]
    assert got[3].status == jobs.FAILED and "question" in got[3].error
    assert got[4].status == jobs.FAILED and "max_bullets" in got[4].error


def test_cache_key_includes_the_model(db_path):
    class Named(FakeEngine):
        def __init__(self, name):
            super().__init__(["- ok"])
            self.name_ = name

        def identity(self):
            return self.name_

    def run_with(model):
        engine.set_engine(Named(model))
        with Client("example", db_path) as c:
            i = c.submit("summarize", REPORT)
            worker.run(db_path, stop_when_idle=True)
            return c.get(i).cache_hit

    assert run_with("small") is False
    assert run_with("small") is True
    assert run_with("bigger") is False  # a different model: no stale reuse
    assert run_with("") is False        # unknown model: never cached
    assert run_with("") is False
