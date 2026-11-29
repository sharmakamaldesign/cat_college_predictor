"""IIM Amritsar call prediction — MBA 2027-29, CAT-2026.

Scope: eligibility + Stage 1 first-shortlist checks (Table 1 percentiles and
positive section raw scores) + an approximate pre-PI composite that ranks
candidates for the PI call. The post-PI score and final aggregate are out of
scope.

All tables/weights are read from ``config.yaml`` / ``reference_params.yaml``
next to this file; nothing here is hardcoded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from ...core.base import CollegeModel
from ...core.models import CandidateInput, ScoreResult
from ...core.registry import register_college
from ...core.utils import band_score

_HERE = Path(__file__).parent


@register_college("iimamritsar")
class IIMAmritsarModel(CollegeModel):
    """Eligibility + call (PI shortlisting) prediction for IIM Amritsar."""

    def __init__(self, config_path: Optional[Path] = None, reference_params_path: Optional[Path] = None) -> None:
        self.config: Dict[str, Any] = _load_yaml(config_path or _HERE / "config.yaml")
        self._reference_params_path = reference_params_path or _HERE / "reference_params.yaml"

    # ------------------------------------------------------------------
    # Eligibility (CAT 2026 criteria)
    # ------------------------------------------------------------------
    def check_basic_eligibility(self, candidate: CandidateInput) -> Tuple[bool, List[str]]:
        elig = self.config["eligibility"]
        min_pct = elig["min_ug_pct"]["default"]
        relaxed_applies = candidate.category in elig["min_ug_pct"]["relaxed_categories"] or (
            elig["min_ug_pct"]["relaxed_for_pwd"] and candidate.pwd
        )
        if relaxed_applies:
            min_pct = elig["min_ug_pct"]["relaxed"]

        if candidate.ug_pct < min_pct:
            return False, [f"UG percentage {candidate.ug_pct} is below the required minimum of {min_pct}."]
        return True, [f"UG percentage check passed: {candidate.ug_pct} >= {min_pct}."]

    # ------------------------------------------------------------------
    # Stage 1: Table 1 percentiles + positive raw score in every section
    # ------------------------------------------------------------------
    @staticmethod
    def _row_label(candidate: CandidateInput) -> str:
        # A PwD candidate uses the PWD row regardless of reservation category.
        return "PWD" if candidate.pwd else candidate.category

    def check_cutoffs(self, candidate: CandidateInput) -> Tuple[bool, List[str]]:
        self._require_present(candidate, "cat_varc_raw_score", "cat_dilr_raw_score", "cat_qa_raw_score")

        row_label = self._row_label(candidate)
        row = self.config["stage1_cutoffs"][row_label]
        reasons: List[str] = []
        passed = True

        for label, actual, required in (
            ("Overall", candidate.cat_overall_percentile, row["overall"]),
            ("VARC", candidate.cat_varc_percentile, row["varc"]),
            ("DILR", candidate.cat_dilr_percentile, row["dilr"]),
            ("QA", candidate.cat_qa_percentile, row["qa"]),
        ):
            if actual < required:
                passed = False
                reasons.append(f"{label} percentile {actual} is below the Stage 1 minimum of {required}.")
            else:
                reasons.append(f"{label} percentile {actual} meets the Stage 1 minimum of {required}.")

        for label, raw_score in (
            ("VARC", candidate.cat_varc_raw_score),
            ("DILR", candidate.cat_dilr_raw_score),
            ("QA", candidate.cat_qa_raw_score),
        ):
            if raw_score <= 0:
                passed = False
                reasons.append(f"{label} raw score {raw_score} is not positive; every section must be > 0.")
            else:
                reasons.append(f"{label} raw score {raw_score} is positive.")

        if passed:
            reasons.append(f"All Stage 1 first-shortlist requirements met (category: {row_label}).")
        else:
            reasons.append("Candidate does not meet the Stage 1 first-shortlist requirements.")
        return passed, reasons

    # ------------------------------------------------------------------
    # Reference parameters (pre-PI composite call cutoff)
    # ------------------------------------------------------------------
    def load_reference_params(self) -> Dict[str, Any]:
        """Load the placeholder pre_pi_call_cutoff table from reference_params.yaml."""
        raw = _load_yaml(self._reference_params_path)
        return {"mode": "reference", "pre_pi_call_cutoff": dict(raw["pre_pi_call_cutoff"])}

    # ------------------------------------------------------------------
    # Pre-PI composite building blocks
    # ------------------------------------------------------------------
    @staticmethod
    def _scaled(val: float, weight: float) -> float:
        """Linear proxy for components whose official scaling isn't published."""
        return (val / 100.0) * weight

    def _graduation_points(self, ug_pct: float) -> float:
        return band_score(ug_pct, self.config["graduation_bands"])

    def _work_experience_points(self, months: float, weight: float) -> float:
        full = self.config["work_experience"]["full_credit_months"]
        return weight * min(max(months, 0.0), full) / full

    @staticmethod
    def _gender_points(gender: str, weight: float) -> float:
        return float(weight) if gender != "Male" else 0.0

    # ------------------------------------------------------------------
    # compute_score: eligibility + Stage 1 + pre-PI composite + call
    # ------------------------------------------------------------------
    def compute_score(
        self,
        candidate: CandidateInput,
        params: Optional[Dict[str, Any]] = None,
        mode: str = "reference",
    ) -> ScoreResult:
        self._require_present(candidate, "tenth_pct", "twelfth_pct", "work_ex_months", "gender")

        if params is None:
            params = self.load_reference_params()
            mode = "reference"

        w = self.config["composite_weights"]
        components = {
            "CAT": self._scaled(candidate.cat_overall_percentile, w["cat_weight"]),
            "Tenth": self._scaled(candidate.tenth_pct, w["tenth_weight"]),
            "Twelfth": self._scaled(candidate.twelfth_pct, w["twelfth_weight"]),
            "Graduation": self._graduation_points(candidate.ug_pct),
            "Gender": self._gender_points(candidate.gender, w["gender_diversity_weight"]),
            "WorkEx": self._work_experience_points(candidate.work_ex_months, w["work_experience_weight"]),
        }
        composite = sum(components.values())

        eligible, eligibility_reasons = self.check_basic_eligibility(candidate)
        cutoff_passed, cutoff_reasons = self.check_cutoffs(candidate)
        call, call_reasons, call_threshold = self._predict_call(eligible, cutoff_passed, composite, candidate, params)

        warnings: List[str] = [
            "IIM Amritsar's post-PI score (PI 70, work-ex 15, gender 10, academic diversity 5) and final "
            "aggregate (0.7 * pre-PI + 0.3 * post-PI) apply only AFTER the PI call — not implemented.",
            "Pre-PI composite approximations: CAT as (overall percentile / 100) * 50 (official CAT-score "
            "conversion not published); 10th/12th as (percentage / 100) * 10 (officially divided by each "
            "board's 90th-percentile score); work-ex as 15 * min(months, 36) / 36 and gender as full points "
            "for female/transgender (scoring rules not published). Graduation uses the exact Table 2 bands.",
            "IIM Amritsar calls 'a reasonable number' of candidates by pre-PI rank and publishes no cut-off. "
            "The threshold used here (reference_params.yaml -> pre_pi_call_cutoff) is a PLACEHOLDER, not "
            "backed by historical data.",
        ]
        if not cutoff_passed:
            warnings.append("Candidate did not meet Stage 1; no call is possible regardless of the composite.")

        return ScoreResult(
            college=self.name,
            eligible=eligible,
            eligibility_reasons=eligibility_reasons,
            cutoff_passed=cutoff_passed,
            cutoff_reasons=cutoff_reasons,
            rating_scores=components,
            raw_composite=composite,
            call=call,
            call_reasons=call_reasons,
            call_metric="Pre-PI Composite Score (approx.)",
            call_metric_value=composite,
            call_threshold=call_threshold,
            params_used=params,
            mode=mode,
            warnings=warnings,
        )

    def _predict_call(
        self,
        eligible: bool,
        cutoff_passed: bool,
        composite: float,
        candidate: CandidateInput,
        params: Dict[str, Any],
    ) -> Tuple[bool, List[str], Optional[float]]:
        if not eligible:
            return False, ["Candidate is not eligible (see eligibility_reasons); no call predicted."], None
        if not cutoff_passed:
            return False, ["Candidate did not meet Stage 1 (see cutoff_reasons); no call predicted."], None

        row_label = self._row_label(candidate)
        threshold = params["pre_pi_call_cutoff"][row_label]
        call = composite >= threshold
        verb = "meets" if call else "is below"
        return call, [
            f"Pre-PI composite score {composite:.4f} {verb} the placeholder call cutoff of {threshold} "
            f"for category {row_label}."
        ], threshold

    def _require_present(self, candidate: CandidateInput, *field_names: str) -> None:
        missing = [name for name in field_names if getattr(candidate, name) is None]
        if missing:
            raise ValueError(
                f"{self.config['college']['name']} scoring requires the following fields: {', '.join(missing)}."
            )

    # ------------------------------------------------------------------
    # Dynamic form description
    # ------------------------------------------------------------------
    def describe_required_inputs(self) -> List[Dict[str, Any]]:
        categories = list(self.config["categories"])
        return [
            {"name": "ug_pct", "type": "float", "required": True, "description": "Graduation aggregate percentage (0-100)."},
            {"name": "category", "type": "enum", "required": True, "options": categories, "description": "Reservation category."},
            {"name": "pwd", "type": "bool", "required": False, "description": "Person with disability status; uses the PWD cut-off row."},
            {"name": "cat_overall_percentile", "type": "float", "required": True, "description": "CAT-2026 overall percentile (0-100)."},
            {"name": "cat_varc_percentile", "type": "float", "required": True, "description": "CAT-2026 VARC sectional percentile (0-100)."},
            {"name": "cat_dilr_percentile", "type": "float", "required": True, "description": "CAT-2026 DILR sectional percentile (0-100)."},
            {"name": "cat_qa_percentile", "type": "float", "required": True, "description": "CAT-2026 QA sectional percentile (0-100)."},
            {"name": "cat_varc_raw_score", "type": "float", "required": True, "description": "CAT-2026 VARC raw score (must be > 0)."},
            {"name": "cat_dilr_raw_score", "type": "float", "required": True, "description": "CAT-2026 DILR raw score (must be > 0)."},
            {"name": "cat_qa_raw_score", "type": "float", "required": True, "description": "CAT-2026 QA raw score (must be > 0)."},
            {"name": "tenth_pct", "type": "float", "required": True, "description": "10th board percentage (0-100)."},
            {"name": "twelfth_pct", "type": "float", "required": True, "description": "12th board percentage (0-100)."},
            {"name": "work_ex_months", "type": "float", "required": True, "description": "Full-time work experience in months."},
            {"name": "gender", "type": "enum", "required": True, "options": ["Male", "Female", "Other"], "description": "Gender; Female/Other earn the diversity points."},
        ]


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
