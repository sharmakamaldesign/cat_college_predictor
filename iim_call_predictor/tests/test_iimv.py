"""Tests for the IIM Visakhapatnam plug-in (Phase 1 checks + Phase 2 pre-PI composite call)."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from iim_call_predictor.colleges.iimv.model import IIMVModel
from iim_call_predictor.core.models import CandidateInput
from iim_call_predictor.core.registry import get_college, list_colleges
from iim_call_predictor.predictor import predict_all_colleges


def base_candidate_kwargs(**overrides: Any) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "ug_pct": 80,
        "category": "GENERAL",
        "pwd": False,
        "cat_overall_percentile": 96,
        "cat_varc_percentile": 90,
        "cat_dilr_percentile": 90,
        "cat_qa_percentile": 90,
        "cat_varc_raw_score": 30,
        "cat_dilr_raw_score": 20,
        "cat_qa_raw_score": 25,
        "tenth_pct": 90,
        "twelfth_pct": 90,
        "work_ex_months": 30,
        "gender": "Male",
    }
    data.update(overrides)
    return data


def cand(**overrides: Any) -> CandidateInput:
    return CandidateInput(**base_candidate_kwargs(**overrides))


@pytest.fixture()
def model() -> IIMVModel:
    return IIMVModel()


def test_registered() -> None:
    assert "iimv" in list_colleges()
    assert isinstance(get_college("iimv"), IIMVModel)


def test_eligibility_thresholds(model: IIMVModel) -> None:
    assert model.check_basic_eligibility(cand(ug_pct=50))[0] is True
    assert model.check_basic_eligibility(cand(ug_pct=49.99))[0] is False
    assert model.check_basic_eligibility(cand(category="ST", ug_pct=45))[0] is True
    assert model.check_basic_eligibility(cand(pwd=True, ug_pct=45))[0] is True


@pytest.mark.parametrize(
    "category,pwd,sectional,overall",
    [
        ("GENERAL", False, 70, 82), ("EWS", False, 63, 72), ("NC_OBC", False, 63, 72),
        ("SC", False, 40, 50), ("ST", False, 30, 40), ("GENERAL", True, 30, 40),
    ],
)
def test_phase1_exact_boundary(model: IIMVModel, category: str, pwd: bool, sectional: float, overall: float) -> None:
    kwargs = dict(category=category, pwd=pwd, cat_overall_percentile=overall,
                  cat_varc_percentile=sectional, cat_dilr_percentile=sectional, cat_qa_percentile=sectional)
    assert model.check_cutoffs(cand(**kwargs))[0] is True
    for field, value in [("cat_overall_percentile", overall), ("cat_varc_percentile", sectional),
                         ("cat_dilr_percentile", sectional), ("cat_qa_percentile", sectional)]:
        assert model.check_cutoffs(cand(**{**kwargs, field: value - 0.01}))[0] is False, field


@pytest.mark.parametrize("field", ["cat_varc_raw_score", "cat_dilr_raw_score", "cat_qa_raw_score"])
def test_raw_score_must_be_strictly_positive(model: IIMVModel, field: str) -> None:
    assert model.check_cutoffs(cand(**{field: 0}))[0] is False
    assert model.check_cutoffs(cand(**{field: 0.5}))[0] is True


@pytest.mark.parametrize(
    "months,points",
    [(0, 0), (11.99, 0), (12, 2.5), (18, 6.25), (24, 10), (30, 10), (36, 10), (40, 7.5), (48, 2.5), (60, 2.5)],
)
def test_work_experience_formula(model: IIMVModel, months: float, points: float) -> None:
    assert model._work_experience_points(months) == pytest.approx(points)


def test_composite_formula(model: IIMVModel) -> None:
    result = model.compute_score(cand(gender="Female"))
    # CAT 0.9*(18+14+18)=45, boards 0.9*10*2=18, bachelor 0.8*10=8, work-ex 10, gender 10 -> 91
    assert result.raw_composite == pytest.approx(91)
    assert result.rating_scores["Gender"] == 10
    assert result.call is True
    assert result.call_threshold == 65


def test_low_composite_no_call(model: IIMVModel) -> None:
    result = model.compute_score(cand(cat_varc_percentile=72, cat_dilr_percentile=72, cat_qa_percentile=72,
                                      tenth_pct=60, twelfth_pct=60, ug_pct=55, work_ex_months=0))
    # 36 + 12 + 5.5 = 53.5 < 65
    assert result.cutoff_passed is True
    assert result.call is False


def test_phase1_failure_blocks_call(model: IIMVModel) -> None:
    result = model.compute_score(cand(cat_dilr_raw_score=0))
    assert result.call is False
    assert result.call_threshold is None


def test_missing_profile_fields_raise(model: IIMVModel) -> None:
    with pytest.raises(ValueError, match="gender"):
        model.compute_score(cand(gender=None))


def test_appears_in_predict_all_colleges() -> None:
    response = predict_all_colleges(base_candidate_kwargs())
    entry = next(c for c in response["data"]["eligible_colleges"] if c["college_name"] == "IIM Visakhapatnam")
    assert entry["city"] == "Visakhapatnam"
    assert entry["predicted_call_probability"] == "High"
