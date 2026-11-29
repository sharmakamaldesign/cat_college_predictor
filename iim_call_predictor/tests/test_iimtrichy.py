"""Tests for the IIM Tiruchirappalli plug-in (eligibility + CAT-cutoff call prediction)."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from iim_call_predictor.colleges.iimtrichy.model import IIMTrichyModel
from iim_call_predictor.core.models import CandidateInput
from iim_call_predictor.core.registry import get_college, list_colleges
from iim_call_predictor.predictor import predict_all_colleges


def base_candidate_kwargs(**overrides: Any) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "ug_pct": 70,
        "category": "GENERAL",
        "pwd": False,
        "cat_overall_percentile": 97,
        "cat_varc_percentile": 85,
        "cat_dilr_percentile": 85,
        "cat_qa_percentile": 85,
    }
    data.update(overrides)
    return data


def cand(**overrides: Any) -> CandidateInput:
    return CandidateInput(**base_candidate_kwargs(**overrides))


@pytest.fixture()
def model() -> IIMTrichyModel:
    return IIMTrichyModel()


def test_registered() -> None:
    assert "iimtrichy" in list_colleges()
    assert isinstance(get_college("iimtrichy"), IIMTrichyModel)


def test_eligibility_thresholds(model: IIMTrichyModel) -> None:
    assert model.check_basic_eligibility(cand(ug_pct=50))[0] is True
    assert model.check_basic_eligibility(cand(ug_pct=49.99))[0] is False
    assert model.check_basic_eligibility(cand(category="SC", ug_pct=45))[0] is True
    assert model.check_basic_eligibility(cand(pwd=True, ug_pct=45))[0] is True


@pytest.mark.parametrize(
    "category,pwd,sectional,overall",
    [
        ("GENERAL", False, 75, 95.25), ("EWS", False, 60, 89), ("NC_OBC", False, 60, 88.5),
        ("SC", False, 45, 75), ("ST", False, 25, 44), ("GENERAL", True, 25, 30),
    ],
)
def test_cutoffs_exact_boundary(model: IIMTrichyModel, category: str, pwd: bool, sectional: float, overall: float) -> None:
    kwargs = dict(category=category, pwd=pwd, cat_overall_percentile=overall,
                  cat_varc_percentile=sectional, cat_dilr_percentile=sectional, cat_qa_percentile=sectional)
    assert model.check_cutoffs(cand(**kwargs))[0] is True
    for field, value in [("cat_overall_percentile", overall), ("cat_varc_percentile", sectional),
                         ("cat_dilr_percentile", sectional), ("cat_qa_percentile", sectional)]:
        assert model.check_cutoffs(cand(**{**kwargs, field: value - 0.01}))[0] is False, field


def test_call_at_published_cutoff(model: IIMTrichyModel) -> None:
    result = model.compute_score(cand(cat_overall_percentile=95.25))
    assert result.call is True
    assert result.call_threshold == 95.25
    assert result.call_metric_value == 95.25


def test_sectional_failure_blocks_call(model: IIMTrichyModel) -> None:
    result = model.compute_score(cand(cat_qa_percentile=74.99))
    assert result.cutoff_passed is False
    assert result.call is False
    assert result.call_threshold is None


def test_pwd_uses_dap_row(model: IIMTrichyModel) -> None:
    result = model.compute_score(cand(pwd=True, category="NC_OBC", cat_overall_percentile=35,
                                      cat_varc_percentile=30, cat_dilr_percentile=30, cat_qa_percentile=30))
    assert result.call is True
    assert result.call_threshold == 30


def test_appears_in_predict_all_colleges() -> None:
    response = predict_all_colleges(base_candidate_kwargs(cat_overall_percentile=99.5))
    entry = next(c for c in response["data"]["eligible_colleges"] if c["college_name"] == "IIM Tiruchirappalli")
    assert entry["city"] == "Tiruchirappalli"
    assert entry["predicted_call_probability"] == "High"
