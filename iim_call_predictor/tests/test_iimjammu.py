"""Tests for the IIM Jammu plug-in (eligibility + gender-split cut-off call prediction)."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from iim_call_predictor.colleges.iimjammu.model import IIMJammuModel
from iim_call_predictor.core.models import CandidateInput
from iim_call_predictor.core.registry import get_college, list_colleges
from iim_call_predictor.predictor import predict_all_colleges


def base_candidate_kwargs(**overrides: Any) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "ug_pct": 70,
        "category": "GENERAL",
        "pwd": False,
        "cat_overall_percentile": 95,
        "cat_varc_percentile": 80,
        "cat_dilr_percentile": 80,
        "cat_qa_percentile": 80,
        "gender": "Male",
    }
    data.update(overrides)
    return data


def cand(**overrides: Any) -> CandidateInput:
    return CandidateInput(**base_candidate_kwargs(**overrides))


@pytest.fixture()
def model() -> IIMJammuModel:
    return IIMJammuModel()


def test_registered() -> None:
    assert "iimjammu" in list_colleges()
    assert isinstance(get_college("iimjammu"), IIMJammuModel)


def test_eligibility_thresholds(model: IIMJammuModel) -> None:
    assert model.check_basic_eligibility(cand(ug_pct=50))[0] is True
    assert model.check_basic_eligibility(cand(ug_pct=49.99))[0] is False
    assert model.check_basic_eligibility(cand(category="SC", ug_pct=45))[0] is True
    assert model.check_basic_eligibility(cand(pwd=True, ug_pct=45))[0] is True


@pytest.mark.parametrize(
    "gender,category,pwd,varc,dilr,qa,overall",
    [
        ("Male", "GENERAL", False, 72, 72, 72, 91), ("Female", "GENERAL", False, 71, 71, 71, 89),
        ("Male", "EWS", False, 48, 48, 48, 74), ("Female", "NC_OBC", False, 47, 47, 47, 72),
        ("Male", "SC", False, 42, 42, 42, 54), ("Female", "ST", False, 23, 23, 28, 30),
        ("Male", "GENERAL", True, 24, 24, 29, 32),
    ],
)
def test_cutoffs_exact_boundary(model: IIMJammuModel, gender: str, category: str, pwd: bool,
                                    varc: float, dilr: float, qa: float, overall: float) -> None:
    kwargs = dict(gender=gender, category=category, pwd=pwd, cat_overall_percentile=overall,
                  cat_varc_percentile=varc, cat_dilr_percentile=dilr, cat_qa_percentile=qa)
    assert model.check_cutoffs(cand(**kwargs))[0] is True
    for field in ("cat_overall_percentile", "cat_varc_percentile", "cat_dilr_percentile", "cat_qa_percentile"):
        assert model.check_cutoffs(cand(**{**kwargs, field: kwargs[field] - 0.01}))[0] is False, field


def test_transgender_uses_female_column(model: IIMJammuModel) -> None:
    result = model.compute_score(cand(gender="Other", cat_overall_percentile=90))
    assert result.call is True
    assert result.call_threshold == 89


def test_missing_gender_defaults_to_male_with_warning(model: IIMJammuModel) -> None:
    result = model.compute_score(cand(gender=None, cat_overall_percentile=90))
    assert result.call is False
    assert any("gender not supplied" in w for w in result.warnings)


def test_ineligible_means_no_call(model: IIMJammuModel) -> None:
    result = model.compute_score(cand(ug_pct=48))
    assert result.eligible is False
    assert result.call is False


def test_appears_in_predict_all_colleges() -> None:
    response = predict_all_colleges(base_candidate_kwargs(cat_overall_percentile=99.5))
    entry = next(c for c in response["data"]["eligible_colleges"] if c["college_name"] == "IIM Jammu")
    assert entry["city"] == "Jammu"
    assert entry["predicted_call_probability"] == "High"
