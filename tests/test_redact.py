import pytest

from hephaestus import redact

ID = "8001015009087"
CARD = "4111 1111 1111 1111"


def test_text_without_identifiers_is_unchanged():
    result = redact.redact("Invoice INV-20431 total R4 310,55 due 2026-11-03")
    assert result.text == "Invoice INV-20431 total R4 310,55 due 2026-11-03"
    assert result.mapping == {}
    assert result.counts == {}


def test_phone_and_email_are_masked():
    result = redact.redact("Call 060 849 2258 or mail jo@example.co.za now")
    assert result.text == "Call [PHONE_1] or mail [EMAIL_1] now"
    assert result.counts == {"phone": 1, "email": 1}
    assert result.mapping == {
        "[PHONE_1]": "060 849 2258",
        "[EMAIL_1]": "jo@example.co.za",
    }


def test_plus_27_phone_is_masked():
    assert redact.redact("tel +27 60 849 2258.").text == "tel [PHONE_1]."


def test_a_valid_id_is_masked_but_a_bad_checksum_is_not():
    assert redact.redact(f"ID {ID}").text == "ID [ID_1]"
    assert redact.redact("ID 8001015009088").text == "ID 8001015009088"


def test_an_id_written_in_groups_is_masked():
    assert redact.redact("ID 800101 5009 087 end").text == "ID [ID_1] end"


def test_a_card_number_is_masked_and_a_random_long_number_is_not():
    assert redact.redact(f"card {CARD}").text == "card [CARD_1]"
    assert redact.redact("ref 1234 5678 9012 3456").text == "ref 1234 5678 9012 3456"


def test_account_numbers_are_masked_only_after_a_label():
    masked = redact.redact("Bank account no: 1234 5678 901 branch 250655")
    assert masked.text == "Bank account no: [ACCOUNT_1] branch 250655"
    unlabelled = redact.redact("order 1234567890 shipped")
    assert unlabelled.text == "order 1234567890 shipped"


def test_a_date_after_the_word_account_is_not_an_account_number():
    text = "account 2026-11-03 statement"
    assert redact.redact(text).text == text


def test_the_same_value_gets_the_same_placeholder():
    result = redact.redact("jo@x.co and again jo@x.co and ann@x.co")
    assert result.text == "[EMAIL_1] and again [EMAIL_1] and [EMAIL_2]"
    assert result.counts == {"email": 3}
    assert len(result.mapping) == 2


def test_numbering_follows_position_in_the_text():
    result = redact.redact("b@x.co then a@x.co")
    assert result.mapping == {"[EMAIL_1]": "b@x.co", "[EMAIL_2]": "a@x.co"}


def test_an_id_is_not_also_taken_as_a_phone_or_card():
    result = redact.redact(f"Person {ID} phone 0608492258")
    assert result.text == "Person [ID_1] phone [PHONE_1]"
    assert result.counts == {"id": 1, "phone": 1}


def test_kinds_limits_what_is_masked():
    text = "jo@x.co 060 849 2258"
    assert redact.redact(text, kinds=["email"]).text == "[EMAIL_1] 060 849 2258"
    assert redact.redact(text, kinds=[]).text == text


def test_unknown_kinds_are_refused():
    with pytest.raises(ValueError):
        redact.redact("x", kinds=["email", "shoe_size"])


def test_restore_puts_the_originals_back():
    original = f"Call 060 849 2258, mail jo@x.co, ID {ID}, card {CARD}."
    result = redact.redact(original)
    assert "060" not in result.text
    assert "jo@x.co" not in result.text
    assert ID not in result.text
    assert CARD not in result.text
    assert redact.restore(result.text, result.mapping) == original


def test_restore_works_on_a_model_answer():
    result = redact.redact("Contact jo@x.co")
    answer = "The contact is [EMAIL_1]."
    assert redact.restore(answer, result.mapping) == "The contact is jo@x.co."


def test_restore_does_not_confuse_placeholder_1_with_placeholder_10():
    emails = " ".join(f"u{i}@x.co" for i in range(1, 12))
    result = redact.redact(emails)
    assert redact.restore(result.text, result.mapping) == emails


def test_empty_text():
    result = redact.redact("")
    assert result.text == ""
    assert result.counts == {}
