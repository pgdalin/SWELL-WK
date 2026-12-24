"""
Test unitaire pour le module cogload_ml.io.
"""

from pathlib import Path

import pandas as pd

from cogload_ml.io import (
    SENSOR_FILES,
    load_facereader,
    load_physio,
    load_posture,
    load_swell_data,
    load_ulog,
)

# Traitement individuel des fichiers capteurs.


def test_load_cog_load_trimming_excel(tmp_path: Path) -> None:
    # Création d'un CSV synthétique afin de tester la fonction.
    csv_file = tmp_path / "ulog.csv"
    csv_file.write_text(
        "PP,Blok,Condition,timestamp,SnMouseDistance,Unnamed: 20\n"
        "PP1,1,N,20120918T131600000,12.5,\n"
        "PP1,1,N,20120918T131700000,#VALUE!,\n",
        encoding="utf-8",
    )

    df = load_ulog(csv_file)

    assert "Unnamed: 20" not in df.columns
    assert pd.api.types.is_float_dtype(df["SnMouseDistance"])
    assert df.loc[0, "SnMouseDistance"] == 12.5
    assert pd.isna(df.loc[1, "SnMouseDistance"])


def test_facereader_trimming_excel(tmp_path: Path) -> None:
    # Création de données synthétiques pour tester la fonction
    csv_file = tmp_path / "facereader.csv"
    csv_file.write_text(
        "PP;C;Condition;timestamp;added;Unnamed:20\n"
        "PP1;1;R;20120918T131600000;58,2;999\n"
        "PP1;2;R;20120918T131600000;999;849,34\n"
    )

    df = load_facereader(csv_file)

    assert {"Unnamed:20", "Added"}.isdisjoint(df.columns)


def test_load_posture_trimming_excel(tmp_path: Path) -> None:
    # Création d'un fichier CSV synthétique pour tester la fonction
    csv_file = tmp_path / "posture.csv"
    csv_file.write_text(
        "PP;Blok;Condition;timestamp;Added;Unnamed:20;Distance\n"
        "PP1;1;N;20120918T131600000;58,2;999;23,34\n"
        "PP1;2;N;20120918T131700000;999;849,34;34,21\n"
    )

    df = load_posture(csv_file)

    assert {"Unnamed:20", "Added"}.isdisjoint(df.columns)


def test_load_physio_trimming_excel(tmp_path: Path) -> None:
    # Création d'un fichier CSV synthétique pour tester la fonction
    csv_file = tmp_path / "physio.csv"
    csv_file.write_text(
        "PP,C,Condition,timestamp,HR,Unnamed:20\n"
        "PP1,1,R,20120918T131600000,58.2,999\n"
        "PP1,2,R,20120918T132,999,849.34\n"
    )

    df = load_physio(csv_file)

    assert "Unnamed: 20" not in df.columns
    assert "Blok" in df.columns


# Jointure de tous les fichiers capteurs.


def test_load_swell_data(tmp_path: Path) -> None:
    # Création et jointure d'un fichier synthétique afin de tester la fonction

    csv_file_1 = tmp_path / SENSOR_FILES["ulog"]
    csv_file_2 = tmp_path / SENSOR_FILES["posture"]
    csv_file_3 = tmp_path / SENSOR_FILES["facereader"]
    csv_file_4 = tmp_path / SENSOR_FILES["physio"]

    csv_file_1.write_text(
        "PP,Blok,Condition,timestamp,SnMouseDistance,Unnamed: 20\n"
        "PP1,1,N,20120918T131600000,999,\n"
        "PP1,2,N,20120918T131700000,#VALUE!,\n",
        encoding="utf-8",
    )

    csv_file_2.write_text(
        "PP,Blok,Condition,timestamp,Added,Unnamed:20,Distance\n"
        "PP1,1,N,20120918T131600000,58.2,999,23.34\n"
        "PP1,2,N,20120918T131700000,999,849.34,34.21\n"
    )

    csv_file_3.write_text(
        "PP;Blok;Condition;timestamp;Added;Unnamed:20;Neutral\n"
        "PP1;1;N;20120918T131600000;58,2;999;1\n"
        "PP1;2;N;20120918T131700000;999;849,34;0\n"
    )

    csv_file_4.write_text(
        "PP,C,Condition,timestamp,HR,Unnamed:20\n"
        "PP1,1,N,20120918T131600000,999,999\n"
        "PP1,2,N,20120918T1317,56.3,849.34\n"
        "PP2,2,N,20120918T1317000000,89.2,3840.2\n"
    )

    df = load_swell_data(tmp_path)

    assert len(df) == 2
    assert df[(df == 999).any(axis=1)].empty
    assert {"C", "Unnamed: 20", "Added"}.isdisjoint(df.columns)
    assert {"Distance", "Neutral"}.issubset(df.columns)
    assert pd.api.types.is_float_dtype(df["SnMouseDistance"])
    assert pd.isna(df.loc[0, "HR"])
    assert (df["timestamp"].str.len() == 18).all()
    assert df.loc[1, "HR"] == 56.3
    assert df.columns.is_unique
    assert not df.columns.str.endswith(("_x", "_y")).any()
