"""
Ce script a pour objectif le traitement des données du projet SWELL-KW.
"""

from pathlib import Path

import pandas as pd

SENSOR_FILES: dict[str, str] = {
    "ulog": "A - Computer interaction features (Ulog - All Features per minute)-Sheet_1.csv",
    "facereader": "B - Facial expressions features (FaceReaderAllData_final (NaN is 999))-sheet_1.csv",
    "posture": "C - Body posture features (Kinect - final (annotated and selected))-sheet_2.csv",
    "physio": "D - Physiology features (HR_HRV_SCL - final).csv",
}


def load_swell_data(data_dir: Path) -> pd.DataFrame:
    raise NotImplementedError


def load_ulog(path: Path) -> pd.DataFrame:

    data = pd.read_csv(
        path, encoding="utf-8", decimal=".", sep=",", na_values=["#VALUE!"]
    )
    data = _drop_unused_cols(data).copy()

    return data


def load_facereader(path: Path) -> pd.DataFrame:

    data = pd.read_csv(path, encoding="utf-8", sep=";", decimal=",", na_values=[999])
    data = _drop_unused_cols(data)

    return data


def load_posture(path: Path) -> pd.DataFrame:

    data = pd.read_csv(path, encoding="utf-8", sep=",", decimal=".")
    data = _drop_unused_cols(data)

    return data


def load_physio(path: Path) -> pd.DataFrame:

    data = pd.read_csv(
        path,
        encoding="utf-8",
        sep=",",
        decimal=".",
        na_values=[999],
        dtype={"timestamp": str},
    )
    data = _drop_unused_cols(data)
    data = data.rename(columns={"C": "Blok"})
    data["timestamp"] = data["timestamp"].str.pad(width=18, side="right", fillchar="0")

    return data


# Helper privé


def _drop_unused_cols(df: pd.DataFrame) -> pd.DataFrame:

    cols = [c for c in df.columns if c.startswith("Unnamed") or c == "Added"]

    df = df.drop(columns=cols)

    return df
