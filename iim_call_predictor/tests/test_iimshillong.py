"""Tests for the IIM Shillong plug-in (eligibility + Phase 1 call prediction).

Phase 2 (final merit list) is out of scope and not tested.
"""

from __future__ import annotations

from typing import Any, Dict

import pytest

from iim_call_predictor.colleges.iimshillong.model import IIMShillongModel
from iim_call_predictor.core.models import CandidateInput
from iim_call_predictor.core.registry import get_college, list_colleges
from iim_call_predictor.predictor import predict_all_colleges


def base_candidate_kwargs(**overrides: Any) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "ug_pct": 75,
        "category": "GENERAL",
        "pwd": False,
        "cat_overall_percentile": 97,
        "cat_varc_percentile": 90,
        "cat_dilr_percentile": 90,
        "cat_qa_percentile": 90,
        "tenth_pct": 92,
        "twelfth_pct": 88,
        "twelfth_stream": "Science",
        "work_ex_months": 26,
    }
    data.update(overrides)
    return data


def cand(**overrides: Any) -> CandidateInput:
    return CandidateInput(**base_candidate_kwargs(**overrides))


@pytest.fixture()
def model() -> IIMShillongModel:
    return IIMShillongModel()


def test_registered() -> None:
    assert "iimshillong" in list_colleges()
    assert isinstance(get_college("iimshillong"), IIMShillongModel)


# --- Eligibility --------------------------------------------------------------


def test_eligibility_thresholds(model: IIMShillongModel) -> None:
    assert model.check_basic_eligibility(cand(ug_pct=50))[0] is True
    assert model.check_basic_eligibility(cand(ug_pct=49.99))[0] is False
    assert model.check_basic_eligibility(cand(category="ST", ug_pct=45))[0] is True
    assert model.check_basic_eligibility(cand(pwd=True, ug_pct=45))[0] is True


# --- Table 1: sectional minimums only ----------------------------------------


@pytest.mark.parametrize(
    "category,pwd,minimum",
    [("GENERAL", False, 75), ("NC_OBC", False, 75), ("EWS", False, 75), ("SC", False, 60), ("ST", False, 50), ("GENERAL", True, 50)],
)
def test_sectional_cutoffs_exact_boundary(model: IIMShillongModel, category: str, pwd: bool, minimum: float) -> None:
    at = cand(category=category, pwd=pwd, cat_varc_percentile=minimum, cat_dilr_percentile=minimum, cat_qa_percentile=minimum)
    assert model.check_cutoffs(at)[0] is True
    for section in ("cat_varc_percentile", "cat_dilr_percentile", "cat_qa_percentile"):
        below = cand(category=category, pwd=pwd, **{section: minimum - 0.01})
        assert model.check_cutoffs(below)[0] is False, section


def test_no_overall_percentile_minimum(model: IIMShillongModel) -> None:
    # Only sectional minimums apply; a low overall doesn't fail Stage 1 by itself.
    assert model.check_cutoffs(cand(cat_overall_percentile=60))[0] is True


# --- Tables 2-3: ARS bands -----------------------------------------------------


@pytest.mark.parametrize(
    "pct,score",
    [(64.99, 0), (65, 1), (70, 2), (75, 4), (80, 5), (85, 8), (90, 9), (94.99, 9), (95, 10), (100, 10)],
)
def test_class10_bands(model: IIMShillongModel, pct: float, score: float) -> None:
    assert model._class10_score(pct) == score


@pytest.mark.parametrize(
    "pct,score", [(59.99, 0), (60, 1), (65, 2), (70, 4), (75, 5), (80, 7), (85, 9), (89.99, 9), (90, 10)]
)
def test_class12_arts_bands(model: IIMShillongModel, pct: float, score: float) -> None:
    assert model._class12_score(pct, "Arts") == score


def test_class12_science_and_commerce_match_class10(model: IIMShillongModel) -> None:
    for pct in (60, 65, 72, 78, 83, 88, 93, 97):
        expected = model._class10_score(pct)
        assert model._class12_score(pct, "Science") == expected
        assert model._class12_score(pct, "Commerce") == expected


@pytest.mark.parametrize(
    "months,score",
    [(0, 0), (11.99, 0), (12, 8), (18, 12), (24, 14), (29.99, 14), (30, 10), (36, 6), (42, 2), (47.99, 2), (48, 0), (120, 0)],
)
def test_work_ex_bands_are_non_monotonic(model: IIMShillongModel, months: float, score: float) -> None:
    assert model._work_ex_score(months) == score


# --- Composite + call -------------------------------------------------------------


def test_composite_formula(model: IIMShillongModel) -> None:
    result = model.compute_score(cand())
    # A=9 (92), B=8 (88 Science), C=14 (26 months) -> ARS=31, NARS=31/34
    assert result.rating_scores["ARS"] == 31
    expected = 0.65 * 0.97 + 0.35 * (31 / 34)
    assert result.raw_composite == pytest.approx(expected)
    assert result.call_metric_value == pytest.approx(expected)
    assert result.call is True
    assert result.call_threshold == 0.85


def test_below_cutoff_no_call(model: IIMShillongModel) -> None:
    # A=0, B=0, C=0 -> composite = 0.65 * 0.9 = 0.585 < 0.85
    result = model.compute_score(cand(cat_overall_percentile=90, tenth_pct=60, twelfth_pct=60, work_ex_months=0))
    assert result.call is False
    assert result.call_threshold == 0.85


def test_pwd_uses_pwd_cutoff(model: IIMShillongModel) -> None:
    result = model.compute_score(cand(pwd=True))
    assert result.call_threshold == 0.55


def test_missing_stream_defaults_to_science_with_warning(model: IIMShillongModel) -> None:
    arts = model.compute_score(cand(twelfth_stream="Arts", twelfth_pct=86))
    default = model.compute_score(cand(twelfth_stream=None, twelfth_pct=86))
    assert arts.rating_scores["B_Class12"] == 9
    assert default.rating_scores["B_Class12"] == 8
    assert any("twelfth_stream not supplied" in w for w in default.warnings)
    assert not any("twelfth_stream not supplied" in w for w in arts.warnings)


def test_failed_sectional_means_no_call(model: IIMShillongModel) -> None:
    result = model.compute_score(cand(cat_qa_percentile=70))
    assert result.cutoff_passed is False
    assert result.call is False
    assert result.call_threshold is None


def test_missing_required_fields_raises(model: IIMShillongModel) -> None:
    with pytest.raises(ValueError, match="work_ex_months"):
        model.compute_score(cand(work_ex_months=None))


# --- Aggregator -------------------------------------------------------------------


def test_appears_in_predict_all_colleges() -> None:
    response = predict_all_colleges(base_candidate_kwargs())
    entry = next(c for c in response["data"]["eligible_colleges"] if c["college_name"] == "IIM Shillong")
    assert entry["city"] == "Shillong"
    assert entry["predicted_call_probability"] == "High"
