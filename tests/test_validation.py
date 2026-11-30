import pytest

from src.data_processing.validation import ValidationError, parse_csv_bytes, safe_filename


def test_valid_csv():
    df = parse_csv_bytes(b" a , b\n1,2\n3,4\n", "x.csv")
    assert list(df.columns) == ["a", "b"] and len(df) == 2


@pytest.mark.parametrize("data,name", [
    (b"", "x.csv"),                       # empty
    (b"a,b\n1,2\n", "x.exe"),             # wrong extension
    (b"\x00\x01\x02binary", "x.csv"),     # binary
    (b"a,b\n", "x.csv"),                  # header only
    (b"only_one_column\n1\n2\n", "x.csv"),
    (b"a,b\n1,2,3,4\n5\n\"unclosed", "x.csv"),  # corrupted
])
def test_rejects_bad_files(data, name):
    with pytest.raises(ValidationError):
        parse_csv_bytes(data, name)


def test_size_and_row_limits():
    with pytest.raises(ValidationError):
        parse_csv_bytes(b"a,b\n" + b"1,2\n" * 10, "x.csv", max_rows=5)
    with pytest.raises(ValidationError):
        parse_csv_bytes(b"a,b\n1,2\n", "x.csv", max_mb=0.0000001)


def test_latin1_fallback():
    assert len(parse_csv_bytes("a,b\n\xe9,2\n".encode("latin-1"), "x.csv")) == 1


def test_safe_filename():
    assert safe_filename("../../etc/pass wd<>.csv") == "pass_wd__.csv"
