"""Tests for the IIM Bodh Gaya plug-in (eligibility + Step 1 CAT-cutoff call prediction)."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from iim_call_predictor.colleges.iimbodhgaya.model import IIMBodhGayaModel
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
def model() -> IIMBodhGayaModel:
    return IIMBodhGayaModel()


def test_registered() -> None:
    assert "iimbodhgaya" in list_colleges()
    assert isinstance(get_college("iimbodhgaya"), IIMBodhGayaModel)


def test_eligibility_thresholds(model: IIMBodhGayaModel) -> None:
    assert model.check_basic_eligibility(cand(ug_pct=50))[0] is True
    assert model.check_basic_eligibility(cand(ug_pct=49.99))[0] is False
    assert model.check_basic_eligibility(cand(category="SC", ug_pct=45))[0] is True
    assert model.check_basic_eligibility(cand(pwd=True, ug_pct=45))[0] is True


@pytest.mark.parametrize(
    "category,pwd,sectional,overall",
    [
        ("GENERAL", False, 75, 95), ("EWS", False, 55, 81), ("NC_OBC", False, 52, 81),
        ("SC", False, 45, 66),
    ],
)
def test_cutoffs_exact_boundary(model: IIMBodhGayaModel, category: str, pwd: bool, sectional: float, overall: float) -> None:
    kwargs = dict(category=category, pwd=pwd, cat_overall_percentile=overall,
                  cat_varc_percentile=sectional, cat_dilr_percentile=sectional, cat_qa_percentile=sectional)
    assert model.check_cutoffs(cand(**kwargs))[0] is True
    for field, value in [("cat_overall_percentile", overall), ("cat_varc_percentile", sectional),
                         ("cat_dilr_percentile", sectional), ("cat_qa_percentile", sectional)]:
        assert model.check_cutoffs(cand(**{**kwargs, field: value - 0.01}))[0] is False, field


def test_call_at_published_cutoff(model: IIMBodhGayaModel) -> None:
    result = model.compute_score(cand(cat_overall_percentile=95))
    assert result.call is True
    assert result.call_threshold == 95
    assert result.call_metric_value == 95


@pytest.mark.parametrize("pwd,category", [(False, "ST"), (True, "GENERAL")])
def test_st_and_dap_rows_have_higher_qa_minimum(model: IIMBodhGayaModel, pwd: bool, category: str) -> None:
    base = dict(category=category, pwd=pwd, cat_overall_percentile=42,
                cat_varc_percentile=25, cat_dilr_percentile=25, cat_qa_percentile=30)
    assert model.check_cutoffs(cand(**base))[0] is True
    assert model.check_cutoffs(cand(**{**base, "cat_qa_percentile": 29.99}))[0] is False
    assert model.check_cutoffs(cand(**{**base, "cat_varc_percentile": 24.99}))[0] is False


def test_sectional_failure_blocks_call(model: IIMBodhGayaModel) -> None:
    result = model.compute_score(cand(cat_qa_percentile=74.99))
    assert result.cutoff_passed is False
    assert result.call is False
    assert result.call_threshold is None


def test_pwd_uses_dap_row(model: IIMBodhGayaModel) -> None:
    result = model.compute_score(cand(pwd=True, category="NC_OBC", cat_overall_percentile=45,
                                      cat_varc_percentile=30, cat_dilr_percentile=30, cat_qa_percentile=30))
    assert result.call is True
    assert result.call_threshold == 42


def test_appears_in_predict_all_colleges() -> None:
    response = predict_all_colleges(base_candidate_kwargs(cat_overall_percentile=99.5))
    entry = next(c for c in response["data"]["eligible_colleges"] if c["college_name"] == "IIM Bodh Gaya")
    assert entry["city"] == "Bodh Gaya"
    assert entry["predicted_call_probability"] == "High"
