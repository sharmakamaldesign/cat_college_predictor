"""Tests for the IIM Sirmaur plug-in (eligibility + gender-split CAP cut-off call prediction)."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from iim_call_predictor.colleges.iimsirmaur.model import IIMSirmaurModel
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
def model() -> IIMSirmaurModel:
    return IIMSirmaurModel()


def test_registered() -> None:
    assert "iimsirmaur" in list_colleges()
    assert isinstance(get_college("iimsirmaur"), IIMSirmaurModel)


@pytest.mark.parametrize(
    "category,pwd,minimum",
    [("GENERAL", False, 60), ("EWS", False, 55), ("NC_OBC", False, 55), ("SC", False, 55),
     ("ST", False, 55), ("GENERAL", True, 55)],
)
def test_eligibility_boundary(model: IIMSirmaurModel, category: str, pwd: bool, minimum: float) -> None:
    assert model.check_basic_eligibility(cand(category=category, pwd=pwd, ug_pct=minimum))[0] is True
    assert model.check_basic_eligibility(cand(category=category, pwd=pwd, ug_pct=minimum - 0.01))[0] is False


@pytest.mark.parametrize(
    "gender,category,pwd,varc,dilr,qa,overall",
    [
        ("Male", "GENERAL", False, 65, 65, 65, 90), ("Female", "GENERAL", False, 65, 65, 65, 85),
        ("Male", "EWS", False, 50, 50, 50, 75), ("Female", "NC_OBC", False, 45, 45, 45, 70),
        ("Male", "SC", False, 40, 40, 40, 60), ("Female", "ST", False, 25, 30, 30, 35),
        ("Male", "GENERAL", True, 25, 30, 30, 38),
    ],
)
def test_cap_cutoffs_exact_boundary(model: IIMSirmaurModel, gender: str, category: str, pwd: bool,
                                    varc: float, dilr: float, qa: float, overall: float) -> None:
    kwargs = dict(gender=gender, category=category, pwd=pwd, cat_overall_percentile=overall,
                  cat_varc_percentile=varc, cat_dilr_percentile=dilr, cat_qa_percentile=qa)
    assert model.check_cutoffs(cand(**kwargs))[0] is True
    for field in ("cat_overall_percentile", "cat_varc_percentile", "cat_dilr_percentile", "cat_qa_percentile"):
        assert model.check_cutoffs(cand(**{**kwargs, field: kwargs[field] - 0.01}))[0] is False, field


def test_transgender_uses_female_column(model: IIMSirmaurModel) -> None:
    result = model.compute_score(cand(gender="Other", cat_overall_percentile=86))
    assert result.call is True
    assert result.call_threshold == 85


def test_missing_gender_defaults_to_male_with_warning(model: IIMSirmaurModel) -> None:
    result = model.compute_score(cand(gender=None, cat_overall_percentile=88))
    assert result.call is False
    assert any("gender not supplied" in w for w in result.warnings)


def test_ineligible_means_no_call(model: IIMSirmaurModel) -> None:
    result = model.compute_score(cand(ug_pct=58))
    assert result.eligible is False
    assert result.call is False


def test_appears_in_predict_all_colleges() -> None:
    response = predict_all_colleges(base_candidate_kwargs(cat_overall_percentile=99.5))
    entry = next(c for c in response["data"]["eligible_colleges"] if c["college_name"] == "IIM Sirmaur")
    assert entry["city"] == "Sirmaur"
    assert entry["predicted_call_probability"] == "High"
