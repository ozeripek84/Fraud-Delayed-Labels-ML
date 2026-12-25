"""Bank Account Fraud (BAF), base version: one million applications for a bank account, 8 months.

The data never enters the repository. `fetch` gets it from its publisher's page, without an account.
"""

import hashlib
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "sgpjesus/bank-account-fraud-dataset-neurips-2022/Base.csv"
)
SHA256 = "3fec019ec7050060c5b8288562ebaaa4a0b76ed18741c4e4ccd2d13ccd12c02c"

BY_HAND = """The publisher's page did not give the file ({reason}). No other data is used instead.
Download Base.csv by hand from
  https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022
as a zip file, save it as {archive} and start again."""

TARGET, MONTH = "fraud_bool", "month"
CATEGORIES = {  # in a fixed order, so that a code means the same in every model
    "payment_type": ["AA", "AB", "AC", "AD", "AE"],
    "employment_status": ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
    "housing_status": ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
    "source": ["INTERNET", "TELEAPP"],
    "device_os": ["linux", "macintosh", "other", "windows", "x11"],
}
MISSING = {  # the publisher writes a missing value as a negative number
    "prev_address_months_count": -1,
    "current_address_months_count": -1,
    "bank_months_count": -1,
    "session_length_in_minutes": -1,
    "device_distinct_emails_8w": -1,
}
CONSTANT = "device_fraud_count"  # zero in every row


def fetch() -> Path:
    """Download once, check that it is the file that was measured, and keep it as parquet."""
    file = DATA / "base.parquet"
    if file.exists():
        return file
    DATA.mkdir(exist_ok=True)
    archive = DATA / "base.zip"
    if not archive.exists():
        part = archive.with_suffix(".part")
        try:
            with urllib.request.urlopen(URL, timeout=120) as page, part.open("wb") as out:
                shutil.copyfileobj(page, out)
        except urllib.error.HTTPError as e:
            raise SystemExit(BY_HAND.format(reason=f"HTTP {e.code}", archive=archive)) from e
        if not zipfile.is_zipfile(part):  # a page that asks for an account, for example
            part.unlink()
            raise SystemExit(BY_HAND.format(reason="not a zip file", archive=archive))
        part.rename(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"{archive} is not the version of the data that was measured here.")
    with zipfile.ZipFile(archive) as z, z.open("Base.csv") as csv:
        table = pd.read_csv(csv)
    clean(table).to_parquet(file, index=False)
    archive.unlink()
    return file


def clean(table: pd.DataFrame) -> pd.DataFrame:
    """Missing values become missing, words become fixed categories, numbers become small."""
    table = table.drop(columns=CONSTANT, errors="ignore").copy()
    for column, code in MISSING.items():
        table[column] = table[column].where(table[column] != code)
    negative = table["intended_balcon_amount"] < 0
    table["intended_balcon_amount"] = table["intended_balcon_amount"].mask(negative)
    for column, values in CATEGORIES.items():
        unknown = set(table[column].dropna()) - set(values)
        if unknown:
            raise ValueError(f"{column}: unknown value {sorted(unknown)}")
        table[column] = pd.Categorical(table[column], categories=values)
    for column in table.columns.difference(CATEGORIES):
        whole = column in (TARGET, MONTH)
        table[column] = table[column].astype("int8" if whole else "float32")
    return table


def load(months: list[int] | None = None) -> pd.DataFrame:
    """The table, in order of month. The file has no finer time than the month."""
    where = None if months is None else [(MONTH, "in", months)]
    return pd.read_parquet(fetch(), filters=where).sort_values(
        MONTH, kind="stable", ignore_index=True
    )


def features(table: pd.DataFrame) -> pd.DataFrame:
    """What a model may see. Not the label and not the month: a new month was never in training."""
    return table.drop(columns=[TARGET, MONTH])
