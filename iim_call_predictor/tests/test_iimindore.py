"""Tests for the IIM Indore plug-in (Stage-I cut-offs + approximate Composite Score vs official RTI minimums)."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from iim_call_predictor.colleges.iimindore.model import IIMIndoreModel
from iim_call_predictor.core.models import CandidateInput
from iim_call_predictor.core.registry import get_college, list_colleges
from iim_call_predictor.predictor import predict_all_colleges


def base_candidate_kwargs(**overrides: Any) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "ug_pct": 80,
        "category": "GENERAL",
        "pwd": False,
        "cat_overall_percentile": 99,
        "cat_varc_percentile": 95,
        "cat_dilr_percentile": 95,
        "cat_qa_percentile": 95,
        "cat_varc_raw_score": 52,
        "cat_dilr_raw_score": 42,
        "cat_qa_raw_score": 52,
        "tenth_pct": 93,
        "twelfth_pct": 93,
        "work_ex_months": 36,
        "gender": "Male",
    }
    data.update(overrides)
    return data


def cand(**overrides: Any) -> CandidateInput:
    return CandidateInput(**base_candidate_kwargs(**overrides))


@pytest.fixture()
def model() -> IIMIndoreModel:
    return IIMIndoreModel()


def test_registered() -> None:
    assert "iimindore" in list_colleges()
    assert isinstance(get_college("iimindore"), IIMIndoreModel)


def test_eligibility_thresholds(model: IIMIndoreModel) -> None:
    assert model.check_basic_eligibility(cand(ug_pct=50))[0] is True
    assert model.check_basic_eligibility(cand(ug_pct=49.99))[0] is False
    assert model.check_basic_eligibility(cand(category="SC", ug_pct=45))[0] is True
    assert model.check_basic_eligibility(cand(pwd=True, ug_pct=45))[0] is True


@pytest.mark.parametrize(
    "category,pwd,sectional,overall",
    [
        ("GENERAL", False, 80, 90), ("EWS", False, 80, 90), ("NC_OBC", False, 70, 80),
        ("SC", False, 55, 60), ("ST", False, 40, 45), ("GENERAL", True, 40, 45),
    ],
)
def test_stage1_exact_boundary(model: IIMIndoreModel, category: str, pwd: bool, sectional: float, overall: float) -> None:
    kwargs = dict(category=category, pwd=pwd, cat_overall_percentile=overall,
                  cat_varc_percentile=sectional, cat_dilr_percentile=sectional, cat_qa_percentile=sectional)
    assert model.check_cutoffs(cand(**kwargs))[0] is True
    for field in ("cat_overall_percentile", "cat_varc_percentile", "cat_dilr_percentile", "cat_qa_percentile"):
        assert model.check_cutoffs(cand(**{**kwargs, field: kwargs[field] - 0.01}))[0] is False, field


def test_composite_formula(model: IIMIndoreModel) -> None:
    result = model.compute_score(cand())
    board = (93 - 35) / 65
    expected = 10 * board + 25 * board + 16 * 52 / 65 + 16 * 42 / 60 + 23 * 52 / 65 + 0 + 3
    assert result.raw_composite == pytest.approx(expected)
    assert result.rating_scores["DiversityFactor"] == 0


@pytest.mark.parametrize("gender,df", [("Female", 7), ("Other", 7), ("Male", 0)])
def test_diversity_factor(model: IIMIndoreModel, gender: str, df: float) -> None:
    assert model.compute_score(cand(gender=gender)).rating_scores["DiversityFactor"] == df


def test_components_are_capped(model: IIMIndoreModel) -> None:
    result = model.compute_score(cand(tenth_pct=100, twelfth_pct=100, cat_varc_raw_score=80,
                                      cat_dilr_raw_score=80, cat_qa_raw_score=80, gender="Female", work_ex_months=60))
    assert result.raw_composite == pytest.approx(100)


@pytest.mark.parametrize(
    "category,pwd,threshold",
    [("GENERAL", False, 54.40180), ("EWS", False, 48.81657), ("NC_OBC", False, 44.21371),
     ("SC", False, 38.75293), ("ST", False, 32.30441), ("SC", True, 16.63188)],
)
def test_call_threshold_is_official_rti_minimum(model: IIMIndoreModel, category: str, pwd: bool, threshold: float) -> None:
    result = model.compute_score(cand(category=category, pwd=pwd))
    assert result.call_threshold == threshold


def test_calibration_95_percentile_fresher_near_general_minimum(model: IIMIndoreModel) -> None:
    result = model.compute_score(cand(cat_overall_percentile=95, cat_varc_percentile=90, cat_dilr_percentile=88,
                                      cat_qa_percentile=90, cat_varc_raw_score=35, cat_dilr_raw_score=25,
                                      cat_qa_raw_score=30, tenth_pct=90, twelfth_pct=88, work_ex_months=0))
    assert 50 <= result.raw_composite <= 60


def test_strong_candidate_gets_call(model: IIMIndoreModel) -> None:
    result = model.compute_score(cand())
    assert result.call is True


def test_weak_composite_no_call(model: IIMIndoreModel) -> None:
    result = model.compute_score(cand(cat_overall_percentile=91, cat_varc_percentile=82, cat_dilr_percentile=82,
                                      cat_qa_percentile=82, cat_varc_raw_score=28, cat_dilr_raw_score=20,
                                      cat_qa_raw_score=24, tenth_pct=75, twelfth_pct=72, work_ex_months=0))
    assert result.cutoff_passed is True
    assert result.call is False


def test_stage1_failure_blocks_call(model: IIMIndoreModel) -> None:
    result = model.compute_score(cand(cat_varc_percentile=79.99))
    assert result.call is False
    assert result.call_threshold is None


def test_missing_raw_scores_raises(model: IIMIndoreModel) -> None:
    with pytest.raises(ValueError, match="cat_dilr_raw_score"):
        model.compute_score(cand(cat_dilr_raw_score=None))


def test_appears_in_predict_all_colleges() -> None:
    response = predict_all_colleges(base_candidate_kwargs())
    entry = next(c for c in response["data"]["eligible_colleges"] if c["college_name"] == "IIM Indore")
    assert entry["city"] == "Indore"
    assert entry["predicted_call_probability"] == "High"
