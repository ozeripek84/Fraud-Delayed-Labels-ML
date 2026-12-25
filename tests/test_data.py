import hashlib
import io
import urllib.error
import zipfile

import pytest

from fraud_delayed_labels import data


def test_missing_values_and_types(raw, table):
    assert table["bank_months_count"].isna().sum() == (raw["bank_months_count"] == -1).sum() > 0
    assert table["intended_balcon_amount"].min() >= 0
    assert list(table["housing_status"].cat.categories) == data.CATEGORIES["housing_status"]
    assert data.CONSTANT not in table
    assert {data.TARGET, data.MONTH}.isdisjoint(data.features(table))


def test_an_unknown_word_is_an_error(raw):
    with pytest.raises(ValueError, match="source: unknown value"):
        data.clean(raw.assign(source="PHONE"))


@pytest.fixture
def publisher(monkeypatch, tmp_path):
    """publisher(answer): the page answers with these bytes, or with this error."""
    monkeypatch.setattr(data, "DATA", tmp_path / "data")

    def answer(what):
        def urlopen(url, timeout):
            if isinstance(what, Exception):
                raise what
            return io.BytesIO(what)

        monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)

    return answer


def test_download(publisher, raw, monkeypatch):
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as z:
        z.writestr("Base.csv", raw.to_csv(index=False))
    publisher(packed.getvalue())
    monkeypatch.setattr(data, "SHA256", hashlib.sha256(packed.getvalue()).hexdigest())
    assert len(data.load()) == len(raw)
    assert set(data.load([2, 5])[data.MONTH]) == {2, 5}


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (urllib.error.HTTPError("u", 403, "Forbidden", {}, None), "HTTP 403"),
        (b"<html>Please sign in</html>", "not a zip file"),
    ],
)
def test_a_page_that_wants_an_account_stops_with_instructions(publisher, answer, reason):
    publisher(answer)
    with pytest.raises(SystemExit, match="Download Base.csv by hand") as error:
        data.fetch()
    assert reason in str(error.value) and "No other data is used instead" in str(error.value)
    assert not list(data.DATA.iterdir())  # nothing half-finished is left behind


def test_another_version_of_the_data_is_refused(publisher):
    packed = io.BytesIO()
    zipfile.ZipFile(packed, "w").writestr("Base.csv", "other")
    publisher(packed.getvalue())
    with pytest.raises(SystemExit, match="not the version"):
        data.fetch()
