"""Tests for the IIM Nagpur plug-in (eligibility + Stage 1 CAT-cutoff call prediction)."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from iim_call_predictor.colleges.iimnagpur.model import IIMNagpurModel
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
        "cat_varc_raw_score": 30,
        "cat_dilr_raw_score": 20,
        "cat_qa_raw_score": 25,
    }
    data.update(overrides)
    return data


def cand(**overrides: Any) -> CandidateInput:
    return CandidateInput(**base_candidate_kwargs(**overrides))


@pytest.fixture()
def model() -> IIMNagpurModel:
    return IIMNagpurModel()


def test_registered() -> None:
    assert "iimnagpur" in list_colleges()
    assert isinstance(get_college("iimnagpur"), IIMNagpurModel)


def test_eligibility_thresholds(model: IIMNagpurModel) -> None:
    assert model.check_basic_eligibility(cand(ug_pct=50))[0] is True
    assert model.check_basic_eligibility(cand(ug_pct=49.99))[0] is False
    assert model.check_basic_eligibility(cand(category="SC", ug_pct=45))[0] is True
    assert model.check_basic_eligibility(cand(pwd=True, ug_pct=45))[0] is True


@pytest.mark.parametrize(
    "category,pwd,sectional,overall",
    [
        ("GENERAL", False, 70, 95), ("EWS", False, 55, 85), ("NC_OBC", False, 55, 85),
        ("SC", False, 40, 65), ("ST", False, 30, 40), ("GENERAL", True, 25, 40),
    ],
)
def test_cutoffs_exact_boundary(model: IIMNagpurModel, category: str, pwd: bool, sectional: float, overall: float) -> None:
    kwargs = dict(category=category, pwd=pwd, cat_overall_percentile=overall,
                  cat_varc_percentile=sectional, cat_dilr_percentile=sectional, cat_qa_percentile=sectional)
    assert model.check_cutoffs(cand(**kwargs))[0] is True
    for field, value in [("cat_overall_percentile", overall), ("cat_varc_percentile", sectional),
                         ("cat_dilr_percentile", sectional), ("cat_qa_percentile", sectional)]:
        assert model.check_cutoffs(cand(**{**kwargs, field: value - 0.01}))[0] is False, field


@pytest.mark.parametrize("field", ["cat_varc_raw_score", "cat_dilr_raw_score", "cat_qa_raw_score"])
def test_raw_score_must_be_strictly_positive(model: IIMNagpurModel, field: str) -> None:
    assert model.check_cutoffs(cand(**{field: 0}))[0] is False
    assert model.check_cutoffs(cand(**{field: -1}))[0] is False
    assert model.check_cutoffs(cand(**{field: 0.5}))[0] is True


def test_missing_raw_scores_raises(model: IIMNagpurModel) -> None:
    with pytest.raises(ValueError, match="cat_qa_raw_score"):
        model.compute_score(cand(cat_qa_raw_score=None))


def test_call_at_published_cutoff(model: IIMNagpurModel) -> None:
    result = model.compute_score(cand(cat_overall_percentile=95))
    assert result.call is True
    assert result.call_threshold == 95


def test_sectional_failure_blocks_call(model: IIMNagpurModel) -> None:
    result = model.compute_score(cand(cat_dilr_percentile=69.99))
    assert result.call is False
    assert result.call_threshold is None


def test_pwd_uses_dap_row(model: IIMNagpurModel) -> None:
    result = model.compute_score(cand(pwd=True, category="EWS", cat_overall_percentile=45,
                                      cat_varc_percentile=25, cat_dilr_percentile=25, cat_qa_percentile=25))
    assert result.call is True
    assert result.call_threshold == 40


def test_appears_in_predict_all_colleges() -> None:
    response = predict_all_colleges(base_candidate_kwargs(cat_overall_percentile=99.5))
    entry = next(c for c in response["data"]["eligible_colleges"] if c["college_name"] == "IIM Nagpur")
    assert entry["city"] == "Nagpur"
    assert entry["predicted_call_probability"] == "High"
