import numpy as np
import pandas as pd
import pytest

from churn_retention import ranking


def test_list_size():
    assert [ranking.list_size(5634, c) for c in ranking.CAPACITIES] == [282, 563, 1127, 1859]
    assert ranking.list_size(10, 25) == 10 and ranking.list_size(10, 1) == 1 and ranking.list_size(10, 1.0) == 10
    for bad in (0.0, 1.5, -0.1, -3, True):
        with pytest.raises(ValueError):
            ranking.list_size(10, bad)


@pytest.mark.parametrize("text,value", [("20%", .2), ("0.2", .2), (" 100% ", 1.0), ("500", 500), ("1", 1)])
def test_capacity_text(text, value):
    got = ranking.parse_capacity(text)
    assert got == value and type(got) is type(value)


@pytest.mark.parametrize("text", ["0", "0%", "-5", "150%", "1.5", "1.0", "", "abc", "nan", "nan%", "inf"])
def test_bad_capacity_text(text):
    with pytest.raises(ValueError, match="not valid"):
        ranking.parse_capacity(text)


def test_ties_do_not_depend_on_row_order():
    s, y = np.array([.9, .5, .5, .5, .1]), np.array([1, 1, 0, 0, 0])
    assert ranking.expected_hits(s, y, 2) == pytest.approx(1 + 1 / 3)
    assert ranking.expected_hits(s[::-1], y[::-1], 2) == pytest.approx(1 + 1 / 3)
    assert ranking.at_capacity(np.zeros(5), y, 3)["lift"] == pytest.approx(1)


def test_list_ignores_row_order_and_segment():
    ids, score, seg = np.array(["b", "a", "d", "c"]), np.array([.4, .4, .9, .1]), np.array(["SH", "SL", "LL", "LH"])
    a = ranking.contact_list(ids, score, seg, 3)
    assert list(a.customer_id) == ["d", "a", "b"] and list(a.priority) == [1, 2, 3]
    p = [3, 1, 0, 2]
    pd.testing.assert_frame_equal(a, ranking.contact_list(ids[p], score[p], seg[p], 3))
    assert list(ranking.contact_list(ids, score, ["SH"] * 4, 3).customer_id) == ["d", "a", "b"]


def test_bad_lists_rejected():
    with pytest.raises(ValueError):
        ranking.contact_list(["a", "a"], [.1, .2], ["SH", "SH"], 1)
    with pytest.raises(ValueError):
        ranking.contact_list(["a", "b"], [.1, np.nan], ["SH", "SH"], 1)


def test_band_edges():
    assert list(ranking.risk_band([.19, .20, .35, .50])) == ranking.BANDS
