import pytest

from hephaestus import normalize


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("R4 310,55", "4310.55"),
        ("R 4,310.55", "4310.55"),
        ("ZAR 4310.55", "4310.55"),
        ("4.310,55", "4310.55"),
        ("1 234", "1234.00"),
        ("R1,234", "1234.00"),
        ("R1,234,567.80", "1234567.80"),
        ("R12,50", "12.50"),
        ("R0.125", "0.13"),
        ("(R1 200.00)", "-1200.00"),
        ("-R50", "-50.00"),
        ("R 99", "99.00"),
        ("1.005", "1005.00"),
        ("0,00", "0.00"),
    ],
)
def test_amounts(raw, expected):
    assert normalize.normalize_amount(raw) == expected


@pytest.mark.parametrize("raw", ["", "abc", "R", "1,2,3", "12.34.5", "1.234,56,7"])
def test_unreadable_amounts_are_none(raw):
    assert normalize.normalize_amount(raw) is None


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2026-11-03", "2026-11-03"),
        ("03/11/2026", "2026-11-03"),
        ("03-11-2026", "2026-11-03"),
        ("03.11.2026", "2026-11-03"),
        ("03/11/26", "2026-11-03"),
        ("3 Nov 2026", "2026-11-03"),
        ("3rd November 2026", "2026-11-03"),
        ("03 November, 2026", "2026-11-03"),
        ("Nov 3, 2026", "2026-11-03"),
        ("November 3rd 2026", "2026-11-03"),
        ("20261103", "2026-11-03"),
        ("31/12/2026", "2026-12-31"),
        ("11/13/2026", "2026-11-13"),  # 13 cannot be a month, so it is the day
        ("29/02/2028", "2028-02-29"),
        ("01/01/70", "1970-01-01"),
    ],
)
def test_dates(raw, expected):
    assert normalize.normalize_date(raw) == expected


@pytest.mark.parametrize(
    "raw", ["", "soon", "13/13/2026", "29/02/2026", "32 Jan 2026", "3 Foo 2026"]
)
def test_unreadable_dates_are_none(raw):
    assert normalize.normalize_date(raw) is None


def test_month_first_order_when_asked():
    assert normalize.normalize_date("03/11/2026", day_first=False) == "2026-03-11"
    assert normalize.normalize_date("03/11/2026", day_first=True) == "2026-11-03"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("060 849 2258", "+27608492258"),
        ("0608492258", "+27608492258"),
        ("+27 60 849 2258", "+27608492258"),
        ("0027608492258", "+27608492258"),
        ("27608492258", "+27608492258"),
        ("(011) 555-0123", "+27115550123"),
        ("+44 20 7946 0958", "+442079460958"),
    ],
)
def test_phones(raw, expected):
    assert normalize.normalize_phone(raw) == expected


@pytest.mark.parametrize("raw", ["", "12345", "+27 6 849 2258", "060 849 225"])
def test_unreadable_phones_are_none(raw):
    assert normalize.normalize_phone(raw) is None


def test_sa_id():
    assert normalize.normalize_sa_id("800101 5009 087") == "8001015009087"
    assert normalize.normalize_sa_id("8001015009088") is None
    assert normalize.normalize_sa_id("") is None


def test_vat():
    assert normalize.normalize_vat("4123456789") == "4123456789"
    assert normalize.normalize_vat("VAT No: 4 123 456 789") == "4123456789"
    assert normalize.normalize_vat("3123456789") is None
    assert normalize.normalize_vat("412345678") is None


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("ACME Limited", "acme"),
        ("Acme Ltd.", "acme"),
        ("Delta (Pty) Ltd", "delta"),
        ("Smith & Sons CC", "smith and sons"),
        ("Smith and Sons", "smith and sons"),
        ("  Big   Co  ", "big co"),
        ("Ltd", "ltd"),  # nothing else left, so keep what is there
    ],
)
def test_company_keys(raw, expected):
    assert normalize.normalize_company(raw) == expected


def test_company_variants_get_the_same_key():
    assert normalize.normalize_company("ACME Limited") == normalize.normalize_company(
        "Acme Ltd."
    )


def test_company_with_nothing_in_it_is_none():
    assert normalize.normalize_company("  !!  ") is None


def test_dispatcher():
    assert normalize.normalize("amount", "R1 000,50") == "1000.50"
    assert normalize.normalize("date", "03/11/2026", day_first=False) == "2026-03-11"
    with pytest.raises(ValueError):
        normalize.normalize("colour", "red")


def test_every_listed_kind_works_through_the_dispatcher():
    for kind in normalize.KINDS:
        normalize.normalize(kind, "x")  # must not raise
