import pytest

from churn_retention.schema import FEATURES
from churn_retention.validation import InputError, validate_customers


def test_good_file_passes(sample):
    out, warnings = validate_customers(sample)
    assert list(out) == ["customerID"] + FEATURES and len(out) == 40 and not warnings


def test_text_is_trimmed_and_extra_columns_dropped(sample):
    clean, _ = validate_customers(sample)
    messy = sample.assign(Contract=" " + sample.Contract + " ", note="x")
    assert validate_customers(messy)[0].equals(clean)


def test_missing_columns_named(sample):
    with pytest.raises(InputError, match="Contract, PaymentMethod"):
        validate_customers(sample.drop(columns=["Contract", "PaymentMethod"]))


def test_empty_file(sample):
    with pytest.raises(InputError, match="no customers"):
        validate_customers(sample.head(0))


@pytest.mark.parametrize("col,value,message", [
    ("tenure", -1, "tenure"), ("tenure", 2.5, "whole number"), ("tenure", None, "tenure"), ("tenure", "ten", "tenure"),
    ("MonthlyCharges", 0, "above 0"), ("MonthlyCharges", float("inf"), "above 0"), ("Contract", "Weekly", "allowed values"),
    ("PaymentMethod", None, "allowed values"), ("SeniorCitizen", 2, "allowed values"), ("customerID", " ", "empty"), ("customerID", "DEMO-002", "duplicated")])
def test_bad_values_rejected_with_line_number(sample, col, value, message):
    df = sample.astype(object)
    df.loc[0, col] = value
    with pytest.raises(InputError, match=message) as e:
        validate_customers(df)
    assert "lines 2" in str(e.value)


def test_contradicting_services_rejected(sample):
    i = sample.index[sample.InternetService == "No"][0]
    sample.loc[i, "TechSupport"] = "Yes"
    with pytest.raises(InputError, match="TechSupport: does not agree with InternetService"):
        validate_customers(sample)


def test_every_problem_is_listed(sample):
    df = sample.astype(object)
    df.loc[0, "tenure"], df.loc[1, "Contract"] = -1, "Weekly"
    with pytest.raises(InputError) as e:
        validate_customers(df)
    assert "tenure" in str(e.value) and "Contract" in str(e.value)


def test_extrapolation_is_a_warning(sample):
    sample.loc[0, "tenure"] = 90
    assert "extrapolated" in validate_customers(sample)[1][0]
