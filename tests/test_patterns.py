import pytest

from hephaestus import patterns

VALID_ID = "8001015009087"  # fake, but with a real birth date and checksum


@pytest.mark.parametrize(
    "digits, expected",
    [
        ("4111111111111111", True),
        ("4111111111111112", False),
        ("8001015009087", True),
        ("", False),
        ("41111a1111111111", False),
    ],
)
def test_luhn(digits, expected):
    assert patterns.luhn_ok(digits) is expected


def test_a_valid_sa_id_is_accepted():
    assert patterns.sa_id_ok(VALID_ID)


def test_a_2000s_birth_year_is_accepted():
    assert patterns.sa_id_ok("0501015800086")


@pytest.mark.parametrize(
    "digits",
    [
        "8001015009088",  # wrong check digit
        "8013015009087",  # month 13
        "8002305009087",  # 30 February
        "800101500908",  # 12 digits
        "80010150090871",  # 14 digits
        "8001015009x87",  # not all digits
        "8001015009287",  # citizenship digit must be 0 or 1
    ],
)
def test_malformed_sa_ids_are_rejected(digits):
    assert not patterns.sa_id_ok(digits)


def test_patterns_find_what_they_should():
    assert patterns.EMAIL.search("write to jo.bloggs@example.co.za today")
    assert patterns.PHONE.search("call 060 849 2258")
    assert patterns.PHONE.search("call +27 60 849 2258")
    assert patterns.SA_ID.search("id 800101 5009 087")
    assert patterns.ACCOUNT.search("Account no: 1234 5678 901").group("number") == (
        "1234 5678 901"
    )
    assert not patterns.ACCOUNT.search("account 12345")  # too short to be one
