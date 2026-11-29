"""Tests for the IIM Guwahati plug-in (Stage 0/1 checks + Composite Score offer prediction, no PI)."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from iim_call_predictor.colleges.iimguwahati.model import IIMGuwahatiModel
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
        "tenth_pct": 92,
        "twelfth_pct": 92,
        "work_ex_months": 36,
    }
    data.update(overrides)
    return data


def cand(**overrides: Any) -> CandidateInput:
    return CandidateInput(**base_candidate_kwargs(**overrides))


@pytest.fixture()
def model() -> IIMGuwahatiModel:
    return IIMGuwahatiModel()


def test_registered() -> None:
    assert "iimguwahati" in list_colleges()
    assert isinstance(get_college("iimguwahati"), IIMGuwahatiModel)


def test_eligibility_thresholds(model: IIMGuwahatiModel) -> None:
    assert model.check_basic_eligibility(cand(ug_pct=50))[0] is True
    assert model.check_basic_eligibility(cand(ug_pct=49.99))[0] is False
    assert model.check_basic_eligibility(cand(category="ST", ug_pct=45))[0] is True
    assert model.check_basic_eligibility(cand(pwd=True, ug_pct=45))[0] is True


@pytest.mark.parametrize(
    "category,pwd,overall,sectional",
    [
        ("GENERAL", False, 85, 75), ("EWS", False, 85, 75), ("NC_OBC", False, 80, 70),
        ("SC", False, 75, 65), ("ST", False, 65, 55),
        ("GENERAL", True, 75, 65), ("NC_OBC", True, 70, 60), ("ST", True, 55, 45),
    ],
)
def test_stage1_exact_boundary(model: IIMGuwahatiModel, category: str, pwd: bool, overall: float, sectional: float) -> None:
    kwargs = dict(category=category, pwd=pwd, cat_overall_percentile=overall,
                  cat_varc_percentile=sectional, cat_dilr_percentile=sectional, cat_qa_percentile=sectional)
    assert model.check_cutoffs(cand(**kwargs))[0] is True
    for field in ("cat_overall_percentile", "cat_varc_percentile", "cat_dilr_percentile", "cat_qa_percentile"):
        assert model.check_cutoffs(cand(**{**kwargs, field: kwargs[field] - 0.01}))[0] is False, field


@pytest.mark.parametrize("field", ["cat_varc_raw_score", "cat_dilr_raw_score", "cat_qa_raw_score"])
def test_raw_score_must_be_strictly_positive(model: IIMGuwahatiModel, field: str) -> None:
    assert model.check_cutoffs(cand(**{field: 0}))[0] is False
    assert model.check_cutoffs(cand(**{field: 0.5}))[0] is True


@pytest.mark.parametrize(
    "pct,score", [(50, 1), (55, 1), (55.01, 2), (60, 2), (70, 3), (80, 5), (80.01, 8), (90, 8), (90.01, 10)]
)
def test_class10_and_12_bands(model: IIMGuwahatiModel, pct: float, score: float) -> None:
    result = model.compute_score(cand(tenth_pct=pct, twelfth_pct=pct))
    assert result.rating_scores["A_Class10"] == score
    assert result.rating_scores["B_Class12"] == score


@pytest.mark.parametrize(
    "ug,score", [(55, 1), (60, 1), (60.01, 2), (65, 2), (70, 3), (75, 5), (85, 8), (85.01, 10)]
)
def test_bachelor_bands(model: IIMGuwahatiModel, ug: float, score: float) -> None:
    assert model.compute_score(cand(ug_pct=ug)).rating_scores["C_Bachelor"] == score


@pytest.mark.parametrize(
    "months,points", [(0, 0), (11.99, 0), (12, 0), (24, 2.5), (36, 5), (48, 2.5), (60, 0), (61, 0)]
)
def test_work_experience_formula(model: IIMGuwahatiModel, months: float, points: float) -> None:
    assert model._work_experience_points(months) == pytest.approx(points)


def test_composite_formula(model: IIMGuwahatiModel) -> None:
    result = model.compute_score(cand())
    # A=10, B=10, C=8 (80%), D=5 (36 months) -> NAR = 33/35
    expected = 0.65 * 0.96 + 0.35 * (33 / 35)
    assert result.raw_composite == pytest.approx(expected)
    assert result.call is True
    assert result.call_threshold == 0.80


def test_max_nar_is_one(model: IIMGuwahatiModel) -> None:
    result = model.compute_score(cand(ug_pct=90, work_ex_months=36))
    assert result.rating_scores["NAR"] == pytest.approx(1.0)


def test_low_composite_no_offer(model: IIMGuwahatiModel) -> None:
    result = model.compute_score(cand(cat_overall_percentile=86, tenth_pct=70, twelfth_pct=70, ug_pct=65,
                                      work_ex_months=0))
    # 0.65*0.86 + 0.35*(3+3+2)/35 = 0.639 < 0.80
    assert result.cutoff_passed is True
    assert result.call is False


def test_stage1_failure_blocks_offer(model: IIMGuwahatiModel) -> None:
    result = model.compute_score(cand(cat_qa_raw_score=0))
    assert result.call is False
    assert result.call_threshold is None


def test_appears_in_predict_all_colleges() -> None:
    response = predict_all_colleges(base_candidate_kwargs())
    entry = next(c for c in response["data"]["eligible_colleges"] if c["college_name"] == "IIM Guwahati")
    assert entry["city"] == "Guwahati"
    assert entry["predicted_call_probability"] == "High"
