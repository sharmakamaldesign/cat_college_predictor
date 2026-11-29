"""Tests for the IIM Sambalpur plug-in (Stage 1 checks + official Pre-PI Score call)."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from iim_call_predictor.colleges.iimsambalpur.model import IIMSambalpurModel
from iim_call_predictor.core.models import CandidateInput
from iim_call_predictor.core.registry import get_college, list_colleges
from iim_call_predictor.predictor import predict_all_colleges


def base_candidate_kwargs(**overrides: Any) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "ug_pct": 80,
        "category": "GENERAL",
        "pwd": False,
        "cat_overall_percentile": 95,
        "cat_varc_percentile": 90,
        "cat_dilr_percentile": 90,
        "cat_qa_percentile": 90,
        "cat_varc_raw_score": 30,
        "cat_dilr_raw_score": 20,
        "cat_qa_raw_score": 25,
        "tenth_pct": 90,
        "twelfth_pct": 85,
        "work_ex_months": 30,
        "gender": "Male",
    }
    data.update(overrides)
    return data


def cand(**overrides: Any) -> CandidateInput:
    return CandidateInput(**base_candidate_kwargs(**overrides))


@pytest.fixture()
def model() -> IIMSambalpurModel:
    return IIMSambalpurModel()


def test_registered() -> None:
    assert "iimsambalpur" in list_colleges()
    assert isinstance(get_college("iimsambalpur"), IIMSambalpurModel)


def test_eligibility_thresholds(model: IIMSambalpurModel) -> None:
    assert model.check_basic_eligibility(cand(ug_pct=50))[0] is True
    assert model.check_basic_eligibility(cand(ug_pct=49.99))[0] is False
    assert model.check_basic_eligibility(cand(category="ST", ug_pct=45))[0] is True


# --- Stage 1 ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "category,pwd,minimum",
    [("EWS", False, 80), ("NC_OBC", False, 75), ("SC", False, 55), ("ST", False, 40), ("GENERAL", True, 40)],
)
def test_stage1_overall_boundary(model: IIMSambalpurModel, category: str, pwd: bool, minimum: float) -> None:
    assert model.check_cutoffs(cand(category=category, pwd=pwd, cat_overall_percentile=minimum))[0] is True
    assert model.check_cutoffs(cand(category=category, pwd=pwd, cat_overall_percentile=minimum - 0.01))[0] is False


def test_general_male_fresher_needs_90(model: IIMSambalpurModel) -> None:
    assert model.check_cutoffs(cand(work_ex_months=11, cat_overall_percentile=89.99))[0] is False
    assert model.check_cutoffs(cand(work_ex_months=11, cat_overall_percentile=90))[0] is True


def test_general_relaxed_to_85_for_experienced_male(model: IIMSambalpurModel) -> None:
    assert model.check_cutoffs(cand(work_ex_months=12, cat_overall_percentile=85))[0] is True
    assert model.check_cutoffs(cand(work_ex_months=12, cat_overall_percentile=84.99))[0] is False


@pytest.mark.parametrize("gender", ["Female", "Other"])
def test_general_relaxed_to_85_for_female_and_transgender(model: IIMSambalpurModel, gender: str) -> None:
    assert model.check_cutoffs(cand(gender=gender, work_ex_months=0, cat_overall_percentile=85))[0] is True


def test_relaxation_is_general_only(model: IIMSambalpurModel) -> None:
    assert model.check_cutoffs(cand(category="EWS", gender="Female", cat_overall_percentile=79.99))[0] is False


def test_no_sectional_percentile_cutoff(model: IIMSambalpurModel) -> None:
    assert model.check_cutoffs(cand(cat_varc_percentile=5, cat_dilr_percentile=5, cat_qa_percentile=5))[0] is True


@pytest.mark.parametrize("field", ["cat_varc_raw_score", "cat_dilr_raw_score", "cat_qa_raw_score"])
def test_raw_score_must_be_strictly_positive(model: IIMSambalpurModel, field: str) -> None:
    assert model.check_cutoffs(cand(**{field: 0}))[0] is False
    assert model.check_cutoffs(cand(**{field: 0.5}))[0] is True


# --- Pre-PI Score ----------------------------------------------------------------


def test_cat_score_formula(model: IIMSambalpurModel) -> None:
    assert model._cat_score(cand()) == pytest.approx(0.31 * 95 + 0.03 * 270)


def test_cat_score_max_is_40(model: IIMSambalpurModel) -> None:
    c = cand(cat_overall_percentile=100, cat_varc_percentile=100, cat_dilr_percentile=100, cat_qa_percentile=100)
    assert model._cat_score(c) == pytest.approx(40)


@pytest.mark.parametrize(
    "months,points",
    [(0, 0), (11.99, 0), (12, 5), (15, 7.5), (24, 15), (27, 17.5), (30, 20), (33, 17.5),
     (36, 15), (45, 7.5), (48, 5), (48.01, 0), (60, 0)],
)
def test_work_experience_interpolation(model: IIMSambalpurModel, months: float, points: float) -> None:
    assert model._work_experience_points(months) == pytest.approx(points)


@pytest.mark.parametrize(
    "pct,x_or_xii,grad",
    [(74.99, 0, 0), (75, 0.75, 1), (80, 1.5, 2), (85, 2.25, 3), (89.99, 2.25, 3), (90, 3, 4), (100, 3, 4)],
)
def test_academic_bands(model: IIMSambalpurModel, pct: float, x_or_xii: float, grad: float) -> None:
    result = model.compute_score(cand(tenth_pct=pct, twelfth_pct=pct, ug_pct=max(pct, 50)))
    assert result.rating_scores["ClassX"] == x_or_xii
    assert result.rating_scores["ClassXII"] == x_or_xii
    if pct >= 50:
        assert result.rating_scores["Graduation"] == grad


def test_pre_pi_score_total(model: IIMSambalpurModel) -> None:
    result = model.compute_score(cand(gender="Female"))
    # CAT 37.55 + X 3 + XII 2.25 + grad 2 + work-ex 20 + gender 5 = 69.8
    assert result.raw_composite == pytest.approx(69.8)
    assert result.call is True
    assert result.call_threshold == 45


def test_low_score_no_call(model: IIMSambalpurModel) -> None:
    result = model.compute_score(cand(cat_overall_percentile=91, cat_varc_percentile=70, cat_dilr_percentile=70,
                                      cat_qa_percentile=70, tenth_pct=70, twelfth_pct=70, ug_pct=70,
                                      work_ex_months=0))
    # 0.31*91 + 0.03*210 = 34.51 < 45
    assert result.cutoff_passed is True
    assert result.call is False


def test_appears_in_predict_all_colleges() -> None:
    response = predict_all_colleges(base_candidate_kwargs())
    entry = next(c for c in response["data"]["eligible_colleges"] if c["college_name"] == "IIM Sambalpur")
    assert entry["city"] == "Sambalpur"
    assert entry["predicted_call_probability"] == "High"
