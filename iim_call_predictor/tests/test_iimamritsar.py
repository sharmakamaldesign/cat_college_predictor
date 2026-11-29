"""Tests for the IIM Amritsar plug-in (Stage 1 checks + pre-PI composite call)."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from iim_call_predictor.colleges.iimamritsar.model import IIMAmritsarModel
from iim_call_predictor.core.models import CandidateInput
from iim_call_predictor.core.registry import get_college, list_colleges
from iim_call_predictor.predictor import predict_all_colleges


def base_candidate_kwargs(**overrides: Any) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "ug_pct": 75,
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
        "work_ex_months": 36,
        "gender": "Male",
    }
    data.update(overrides)
    return data


def cand(**overrides: Any) -> CandidateInput:
    return CandidateInput(**base_candidate_kwargs(**overrides))


@pytest.fixture()
def model() -> IIMAmritsarModel:
    return IIMAmritsarModel()


def test_registered() -> None:
    assert "iimamritsar" in list_colleges()
    assert isinstance(get_college("iimamritsar"), IIMAmritsarModel)


def test_eligibility_thresholds(model: IIMAmritsarModel) -> None:
    assert model.check_basic_eligibility(cand(ug_pct=50))[0] is True
    assert model.check_basic_eligibility(cand(ug_pct=49.99))[0] is False
    assert model.check_basic_eligibility(cand(category="SC", ug_pct=45))[0] is True
    assert model.check_basic_eligibility(cand(pwd=True, ug_pct=45))[0] is True


@pytest.mark.parametrize(
    "category,pwd,qa,dilr,varc,overall",
    [
        ("GENERAL", False, 80, 75, 80, 90), ("EWS", False, 80, 75, 77, 90), ("NC_OBC", False, 65, 60, 65, 80),
        ("SC", False, 55, 50, 52, 55), ("ST", False, 40, 35, 37, 40), ("GENERAL", True, 40, 35, 37, 40),
    ],
)
def test_stage1_exact_boundary(model: IIMAmritsarModel, category: str, pwd: bool,
                               qa: float, dilr: float, varc: float, overall: float) -> None:
    kwargs = dict(category=category, pwd=pwd, cat_overall_percentile=overall,
                  cat_varc_percentile=varc, cat_dilr_percentile=dilr, cat_qa_percentile=qa)
    assert model.check_cutoffs(cand(**kwargs))[0] is True
    for field in ("cat_overall_percentile", "cat_varc_percentile", "cat_dilr_percentile", "cat_qa_percentile"):
        assert model.check_cutoffs(cand(**{**kwargs, field: kwargs[field] - 0.01}))[0] is False, field


@pytest.mark.parametrize("field", ["cat_varc_raw_score", "cat_dilr_raw_score", "cat_qa_raw_score"])
def test_raw_score_must_be_strictly_positive(model: IIMAmritsarModel, field: str) -> None:
    assert model.check_cutoffs(cand(**{field: 0}))[0] is False
    assert model.check_cutoffs(cand(**{field: 0.5}))[0] is True


@pytest.mark.parametrize(
    "ug,points",
    [(40, 0), (55, 0), (55.01, 1), (65, 1), (65.01, 2), (70, 2), (70.01, 3), (80, 3), (80.01, 4), (90, 4), (90.01, 5)],
)
def test_graduation_table2_bands(model: IIMAmritsarModel, ug: float, points: float) -> None:
    assert model._graduation_points(ug) == points


def test_composite_formula(model: IIMAmritsarModel) -> None:
    result = model.compute_score(cand(gender="Female"))
    # CAT 48 + 10th 9 + 12th 9 + grad 3 + gender 10 + work-ex 15 = 94
    assert result.raw_composite == pytest.approx(94)
    assert result.call is True
    assert result.call_threshold == 68


def test_low_composite_no_call(model: IIMAmritsarModel) -> None:
    result = model.compute_score(cand(cat_overall_percentile=90, tenth_pct=60, twelfth_pct=60, ug_pct=60,
                                      work_ex_months=0))
    # 45 + 6 + 6 + 1 = 58 < 68
    assert result.cutoff_passed is True
    assert result.call is False


def test_stage1_failure_blocks_call(model: IIMAmritsarModel) -> None:
    result = model.compute_score(cand(cat_qa_raw_score=-2))
    assert result.call is False
    assert result.call_threshold is None


def test_appears_in_predict_all_colleges() -> None:
    response = predict_all_colleges(base_candidate_kwargs())
    entry = next(c for c in response["data"]["eligible_colleges"] if c["college_name"] == "IIM Amritsar")
    assert entry["city"] == "Amritsar"
    assert entry["predicted_call_probability"] == "High"
