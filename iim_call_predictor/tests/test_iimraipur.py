"""Tests for the IIM Raipur plug-in (eligibility + overall-percentile call prediction)."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from iim_call_predictor.colleges.iimraipur.model import IIMRaipurModel
from iim_call_predictor.core.models import CandidateInput
from iim_call_predictor.core.registry import get_college, list_colleges
from iim_call_predictor.predictor import predict_all_colleges


def base_candidate_kwargs(**overrides: Any) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "ug_pct": 68,
        "category": "GENERAL",
        "pwd": False,
        "cat_overall_percentile": 97,
        "cat_varc_percentile": 40,
        "cat_dilr_percentile": 40,
        "cat_qa_percentile": 40,
    }
    data.update(overrides)
    return data


def cand(**overrides: Any) -> CandidateInput:
    return CandidateInput(**base_candidate_kwargs(**overrides))


@pytest.fixture()
def model() -> IIMRaipurModel:
    return IIMRaipurModel()


def test_registered() -> None:
    assert "iimraipur" in list_colleges()
    assert isinstance(get_college("iimraipur"), IIMRaipurModel)


@pytest.mark.parametrize(
    "category,pwd,minimum",
    [("GENERAL", False, 60), ("EWS", False, 60), ("NC_OBC", False, 60), ("SC", False, 50), ("ST", False, 45), ("GENERAL", True, 45)],
)
def test_table1_eligibility_boundary(model: IIMRaipurModel, category: str, pwd: bool, minimum: float) -> None:
    assert model.check_basic_eligibility(cand(category=category, pwd=pwd, ug_pct=minimum))[0] is True
    assert model.check_basic_eligibility(cand(category=category, pwd=pwd, ug_pct=minimum - 0.01))[0] is False


@pytest.mark.parametrize(
    "category,threshold",
    [("GENERAL", 96.00), ("EWS", 90.02), ("NC_OBC", 86.84), ("SC", 65.05), ("ST", 56.69)],
)
def test_call_threshold_exact_boundary(model: IIMRaipurModel, category: str, threshold: float) -> None:
    at = model.compute_score(cand(category=category, cat_overall_percentile=threshold))
    assert at.call is True
    assert at.call_threshold == threshold
    assert model.compute_score(cand(category=category, cat_overall_percentile=threshold - 0.01)).call is False


def test_pwd_uses_pwd_row_when_lower(model: IIMRaipurModel) -> None:
    result = model.compute_score(cand(pwd=True, ug_pct=50, cat_overall_percentile=50))
    assert result.call is True
    assert result.call_threshold == 48.68


def test_st_pwd_falls_back_to_lower_st_row(model: IIMRaipurModel) -> None:
    # Published ST-PwD (72.68) is higher than ST (56.69); the candidate can still qualify as ST.
    result = model.compute_score(cand(category="ST", pwd=True, ug_pct=50, cat_overall_percentile=60))
    assert result.call is True
    assert result.call_threshold == 56.69


def test_ineligible_means_no_call(model: IIMRaipurModel) -> None:
    result = model.compute_score(cand(ug_pct=55, cat_overall_percentile=99.9))
    assert result.eligible is False
    assert result.call is False
    assert result.call_threshold is None


def test_appears_in_predict_all_colleges() -> None:
    response = predict_all_colleges(base_candidate_kwargs(cat_overall_percentile=99.5))
    entry = next(c for c in response["data"]["eligible_colleges"] if c["college_name"] == "IIM Raipur")
    assert entry["city"] == "Raipur"
    assert entry["predicted_call_probability"] == "High"
