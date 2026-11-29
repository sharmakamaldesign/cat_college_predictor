"""Tests for the cross-college aggregator (predict_all_colleges)."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from iim_call_predictor.predictor import predict_all_colleges

FULL_CANDIDATE: Dict[str, Any] = {
    "tenth_pct": 92,
    "twelfth_pct": 88,
    "ug_pct": 75,
    "work_ex_months": 24,
    "gender": "Female",
    "category": "GENERAL",
    "pwd": False,
    "cat_overall_percentile": 99.5,
    "cat_varc_percentile": 96,
    "cat_dilr_percentile": 96,
    "cat_qa_percentile": 96,
    "ug_discipline": "Engineering & Technology",
    "cat_varc_raw_score": 30,
    "cat_dilr_raw_score": 25,
    "cat_qa_raw_score": 28,
}

IIMM_ONLY_CANDIDATE: Dict[str, Any] = {
    "ug_pct": 72,
    "category": "NC_OBC",
    "pwd": False,
    "cat_overall_percentile": 91,
    "cat_varc_percentile": 88,
    "cat_dilr_percentile": 85,
    "cat_qa_percentile": 82,
}


def test_response_shape_and_success() -> None:
    response = predict_all_colleges(FULL_CANDIDATE)
    assert response["success"] is True
    assert response["message"] == "Prediction generated successfully."
    assert "eligible_colleges" in response["data"]


def test_strong_candidate_appears_for_all_colleges() -> None:
    response = predict_all_colleges(FULL_CANDIDATE)
    by_name = {c["college_name"]: c for c in response["data"]["eligible_colleges"]}

    assert set(by_name) == {"IIM Ahmedabad", "IIM Mumbai", "IIM Calcutta", "IIM Bangalore", "IIM Lucknow", "IIM Shillong", "IIM Rohtak", "IIM Raipur", "IIM Tiruchirappalli", "IIM Udaipur", "IIM Kashipur", "IIM Nagpur", "IIM Visakhapatnam", "IIM Bodh Gaya", "IIM Amritsar", "IIM Sambalpur", "IIM Sirmaur", "IIM Jammu", "IIM Guwahati", "IIM Indore"}
    for entry in by_name.values():
        assert set(entry) == {"college_name", "city", "predicted_call_probability", "recommendation"}
    # All colleges now have real, non-zero call thresholds -> a strong candidate reads High/Safe.
    for name in by_name:
        assert by_name[name]["predicted_call_probability"] == "High", name
        assert by_name[name]["recommendation"] == "Safe", name

    assert by_name["IIM Ahmedabad"]["city"] == "Ahmedabad"
    assert by_name["IIM Mumbai"]["city"] == "Mumbai"
    assert by_name["IIM Calcutta"]["city"] == "Kolkata"
    assert by_name["IIM Bangalore"]["city"] == "Bangalore"
    assert by_name["IIM Lucknow"]["city"] == "Lucknow"
    assert by_name["IIM Shillong"]["city"] == "Shillong"
    assert by_name["IIM Rohtak"]["city"] == "Rohtak"
    assert by_name["IIM Raipur"]["city"] == "Raipur"
    assert by_name["IIM Tiruchirappalli"]["city"] == "Tiruchirappalli"
    assert by_name["IIM Udaipur"]["city"] == "Udaipur"
    assert by_name["IIM Kashipur"]["city"] == "Kashipur"
    assert by_name["IIM Nagpur"]["city"] == "Nagpur"
    assert by_name["IIM Visakhapatnam"]["city"] == "Visakhapatnam"
    assert by_name["IIM Bodh Gaya"]["city"] == "Bodh Gaya"
    assert by_name["IIM Amritsar"]["city"] == "Amritsar"
    assert by_name["IIM Sambalpur"]["city"] == "Sambalpur"
    assert by_name["IIM Sirmaur"]["city"] == "Sirmaur"
    assert by_name["IIM Jammu"]["city"] == "Jammu"
    assert by_name["IIM Guwahati"]["city"] == "Guwahati"
    assert by_name["IIM Indore"]["city"] == "Indore"


def test_college_missing_required_fields_is_skipped_with_warning() -> None:
    response = predict_all_colleges(IIMM_ONLY_CANDIDATE)
    names = {c["college_name"] for c in response["data"]["eligible_colleges"]}

    assert "IIM Ahmedabad" not in names
    assert "IIM Calcutta" not in names
    assert "IIM Bangalore" not in names
    assert "IIM Lucknow" not in names
    assert "IIM Shillong" not in names
    assert "IIM Nagpur" not in names  # needs CAT raw scores
    assert "IIM Visakhapatnam" not in names
    assert "IIM Amritsar" not in names
    assert "IIM Sambalpur" not in names
    assert "IIM Guwahati" not in names
    assert "IIM Indore" not in names
    assert any("iima" in w for w in response.get("warnings", []))
    assert any("iimc" in w for w in response.get("warnings", []))
    assert any("iimb" in w for w in response.get("warnings", []))
    assert any("iiml" in w for w in response.get("warnings", []))
    assert any("iimshillong" in w for w in response.get("warnings", []))
    assert any("iimnagpur" in w for w in response.get("warnings", []))
    assert any("iimv:" in w for w in response.get("warnings", []))
    assert any("iimamritsar" in w for w in response.get("warnings", []))
    assert any("iimsambalpur" in w for w in response.get("warnings", []))
    assert any("iimguwahati" in w for w in response.get("warnings", []))
    assert any("iimindore" in w for w in response.get("warnings", []))
    assert "IIM Mumbai" in names
    assert "IIM Rohtak" in names  # needs only core CAT fields
    assert "IIM Raipur" in names  # needs only core CAT fields
    assert "IIM Tiruchirappalli" in names  # needs only core CAT fields
    assert "IIM Udaipur" in names  # needs only core CAT fields
    assert "IIM Kashipur" in names  # needs only core CAT fields
    assert "IIM Bodh Gaya" in names  # needs only core CAT fields
    assert "IIM Sirmaur" in names  # gender optional (defaults to Male column)
    assert "IIM Jammu" in names  # gender optional (defaults to Male column)


def test_below_call_threshold_is_low_risky() -> None:
    response = predict_all_colleges(IIMM_ONLY_CANDIDATE)  # NC_OBC 91 < 92.5 midpoint
    iimm_entry = next(c for c in response["data"]["eligible_colleges"] if c["college_name"] == "IIM Mumbai")

    assert iimm_entry["predicted_call_probability"] == "Low"
    assert iimm_entry["recommendation"] == "Risky"


def test_ineligible_candidate_is_excluded_entirely() -> None:
    ineligible = dict(IIMM_ONLY_CANDIDATE, ug_pct=30)  # below even the relaxed 45% minimum
    response = predict_all_colleges(ineligible)
    assert response["data"]["eligible_colleges"] == []


def test_invalid_candidate_input_returns_failure_response() -> None:
    response = predict_all_colleges({"category": "NOT_A_REAL_CATEGORY"})
    assert response["success"] is False
    assert response["data"] is None
    assert "message" in response
