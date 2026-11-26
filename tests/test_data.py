import numpy as np
import pandas as pd
import pytest

from clustering_studio.data import (
    identify_dataset,
    load_table,
    numeric_columns,
    scale_points,
    select_xy,
    subsample_indices,
    suggest_columns,
)


def test_headerless_whitespace_three_columns(tmp_path):
    p = tmp_path / "flame.txt"
    p.write_text("1.5   2.5  1\n3.0\t4.0\t2\n5.5 6.5 1\n", encoding="utf-8")
    df = load_table(p)
    assert list(df.columns) == ["x", "y", "label"]
    assert df.shape == (3, 3)
    assert df["x"].tolist() == [1.5, 3.0, 5.5]


def test_headerless_tab_two_columns(tmp_path):
    p = tmp_path / "d.txt"
    p.write_text("1\t2\n3\t4\n", encoding="utf-8")
    df = load_table(p)
    assert list(df.columns) == ["x", "y"]


def test_semicolon_decimal_comma_with_text_column(tmp_path):
    p = tmp_path / "mall_customers.csv"
    p.write_text(
        "CustomerID;Genre;Annual Income (k$);Spending Score (1-100)\n"
        "1;Male;15,5;39\n2;Female;16;81\n3;Female;17,25;6\n",
        encoding="utf-8",
    )
    df = load_table(p)
    assert numeric_columns(df) == ["CustomerID", "Annual Income (k$)", "Spending Score (1-100)"]
    assert df["Annual Income (k$)"].tolist() == [15.5, 16.0, 17.25]
    assert suggest_columns(df, p.stem) == ("Annual Income (k$)", "Spending Score (1-100)")


def test_missing_values_are_dropped_with_index_mapping(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("a,b,c\n1,2,x\n,5,y\n7,8,z\n", encoding="utf-8")
    df = load_table(p)
    pts, idx = select_xy(df, "a", "b")
    assert pts.tolist() == [[1.0, 2.0], [7.0, 8.0]]
    assert idx.tolist() == [0, 2]


def test_same_feature_rejected():
    with pytest.raises(ValueError):
        select_xy(pd.DataFrame({"a": [1.0], "b": [2.0]}), "a", "a")


def test_empty_file(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_table(p)


def test_headerless_iris_uses_petal_columns(tmp_path):
    p = tmp_path / "iris.data"
    p.write_text("5.1,3.5,1.4,0.2,Iris-setosa\n7.0,3.2,4.7,1.4,Iris-versicolor\n", encoding="utf-8")
    df = load_table(p)
    assert suggest_columns(df, "iris") == ("col3", "col4")


def test_identify_dataset():
    assert identify_dataset("Old_Faithful").name == "Old Faithful"
    assert identify_dataset("R15").name == "R15"
    assert identify_dataset("data_banknote_authentication").group == "B"
    assert identify_dataset("something_else") is None


def test_subsample_deterministic_sorted_unique():
    a = subsample_indices(5000, 1000, seed=42)
    b = subsample_indices(5000, 1000, seed=42)
    assert (a == b).all() and len(a) == 1000 and len(set(a.tolist())) == 1000
    assert (np.diff(a) > 0).all()
    assert (subsample_indices(50, 1000) == np.arange(50)).all()


def test_scaling():
    p = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 30.0]])
    mm = scale_points(p, "minmax")
    assert mm.min() == 0.0 and mm.max() == 1.0
    z = scale_points(p, "zscore")
    assert np.allclose(z.mean(axis=0), 0) and np.allclose(z.std(axis=0), 1)
    const = scale_points(np.array([[1.0, 2.0], [1.0, 3.0]]), "zscore")
    assert np.isfinite(const).all()
    assert (scale_points(p, "none") == p).all()
    with pytest.raises(ValueError):
        scale_points(p, "log")


def test_header_detection_ignores_text_class_column(tmp_path):
    # Başlıksız dosyada metin sınıf sütunu başlık sanılmamalı
    p = tmp_path / "x.data"
    p.write_text("1.0,2.0,a\n3.0,4.0,b\n", encoding="utf-8")
    df = load_table(p)
    assert df.shape == (2, 3) and df["x"].tolist() == [1.0, 3.0]
