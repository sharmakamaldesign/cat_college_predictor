"""Tests for the IIM Rohtak plug-in (eligibility + overall-percentile call prediction)."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from iim_call_predictor.colleges.iimrohtak.model import IIMRohtakModel
from iim_call_predictor.core.models import CandidateInput
from iim_call_predictor.core.registry import get_college, list_colleges
from iim_call_predictor.predictor import predict_all_colleges


def base_candidate_kwargs(**overrides: Any) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "ug_pct": 72,
        "category": "GENERAL",
        "pwd": False,
        "cat_overall_percentile": 98.5,
        "cat_varc_percentile": 40,  # sectionals deliberately low: Rohtak has no sectional minimum
        "cat_dilr_percentile": 40,
        "cat_qa_percentile": 40,
    }
    data.update(overrides)
    return data


def cand(**overrides: Any) -> CandidateInput:
    return CandidateInput(**base_candidate_kwargs(**overrides))


@pytest.fixture()
def model() -> IIMRohtakModel:
    return IIMRohtakModel()


def test_registered() -> None:
    assert "iimrohtak" in list_colleges()
    assert isinstance(get_college("iimrohtak"), IIMRohtakModel)


def test_eligibility_thresholds(model: IIMRohtakModel) -> None:
    assert model.check_basic_eligibility(cand(ug_pct=50))[0] is True
    assert model.check_basic_eligibility(cand(ug_pct=49.99))[0] is False
    assert model.check_basic_eligibility(cand(category="SC", ug_pct=45))[0] is True
    assert model.check_basic_eligibility(cand(pwd=True, ug_pct=45))[0] is True


@pytest.mark.parametrize(
    "category,pwd,minimum",
    [
        ("GENERAL", False, 97), ("EWS", False, 93), ("NC_OBC", False, 83), ("SC", False, 60), ("ST", False, 50),
        ("GENERAL", True, 87), ("EWS", True, 83), ("NC_OBC", True, 73), ("SC", True, 50), ("ST", True, 40),
    ],
)
def test_table1_exact_boundary(model: IIMRohtakModel, category: str, pwd: bool, minimum: float) -> None:
    assert model.check_cutoffs(cand(category=category, pwd=pwd, cat_overall_percentile=minimum))[0] is True
    assert model.check_cutoffs(cand(category=category, pwd=pwd, cat_overall_percentile=minimum - 0.01))[0] is False


def test_no_sectional_minimum(model: IIMRohtakModel) -> None:
    result = model.compute_score(cand())
    assert result.cutoff_passed is True
    assert result.call is True


def test_call_uses_overall_percentile(model: IIMRohtakModel) -> None:
    result = model.compute_score(cand())
    assert result.call_metric == "CAT Overall Percentile"
    assert result.call_metric_value == 98.5
    assert result.call_threshold == 97


def test_below_minimum_no_call(model: IIMRohtakModel) -> None:
    result = model.compute_score(cand(cat_overall_percentile=96.9))
    assert result.cutoff_passed is False
    assert result.call is False
    assert result.call_threshold is None


def test_dap_uses_category_specific_row(model: IIMRohtakModel) -> None:
    result = model.compute_score(cand(category="NC_OBC", pwd=True, cat_overall_percentile=75))
    assert result.call is True
    assert result.call_threshold == 73


def test_only_core_fields_required(model: IIMRohtakModel) -> None:
    # No tenth/twelfth/work-ex/gender/raw scores needed.
    model.compute_score(cand())


def test_appears_in_predict_all_colleges() -> None:
    response = predict_all_colleges(base_candidate_kwargs(cat_overall_percentile=99.5))
    entry = next(c for c in response["data"]["eligible_colleges"] if c["college_name"] == "IIM Rohtak")
    assert entry["city"] == "Rohtak"
    assert entry["predicted_call_probability"] == "High"
