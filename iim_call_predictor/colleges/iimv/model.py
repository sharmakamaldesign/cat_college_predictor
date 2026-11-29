"""IIM Visakhapatnam call prediction — PGP 2026-28, CAT-2025.

Scope: eligibility + Phase 1 first-shortlist checks (Table 1 percentiles and
positive section raw scores) + an approximate Phase 2 pre-PI composite that
determines the PI call. Phase 3 (final aggregate with PI 48%) and the
PI-sharing rule with other IIMs are post-PI / out of scope.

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

_HERE = Path(__file__).parent


@register_college("iimv")
class IIMVModel(CollegeModel):
    """Eligibility + call (PI shortlisting) prediction for IIM Visakhapatnam."""

    def __init__(self, config_path: Optional[Path] = None, reference_params_path: Optional[Path] = None) -> None:
        self.config: Dict[str, Any] = _load_yaml(config_path or _HERE / "config.yaml")
        self._reference_params_path = reference_params_path or _HERE / "reference_params.yaml"

    # ------------------------------------------------------------------
    # Eligibility: bachelor's (or CA/CS/ICWA/FIAI) with minimum marks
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
    # Phase 1: Table 1 percentiles + positive raw score in every section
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
                reasons.append(f"{label} percentile {actual} is below the Phase 1 minimum of {required}.")
            else:
                reasons.append(f"{label} percentile {actual} meets the Phase 1 minimum of {required}.")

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
            reasons.append(f"All Phase 1 first-shortlist requirements met (category: {row_label}).")
        else:
            reasons.append("Candidate does not meet the Phase 1 first-shortlist requirements.")
        return passed, reasons

    # ------------------------------------------------------------------
    # Reference parameters (pre-PI composite call cutoff)
    # ------------------------------------------------------------------
    def load_reference_params(self) -> Dict[str, Any]:
        """Load the placeholder pre_pi_call_cutoff table from reference_params.yaml."""
        raw = _load_yaml(self._reference_params_path)
        return {"mode": "reference", "pre_pi_call_cutoff": dict(raw["pre_pi_call_cutoff"])}

    # ------------------------------------------------------------------
    # Phase 2 composite building blocks
    # ------------------------------------------------------------------
    @staticmethod
    def _scaled(val: float, weight: float) -> float:
        """Linear proxy for the official pool-standardized score."""
        return (val / 100.0) * weight

    def _work_experience_points(self, months: float) -> float:
        we = self.config["work_experience"]
        if months < we["min_months"]:
            return 0.0
        if months <= we["ramp_up_end_months"]:
            return we["max_score"] - we["slope_per_month"] * (we["ramp_up_end_months"] - months)
        if months <= we["plateau_end_months"]:
            return float(we["max_score"])
        if months <= we["ramp_down_end_months"]:
            return we["max_score"] - we["slope_per_month"] * (months - we["plateau_end_months"])
        return float(we["beyond_ramp_down_score"])

    @staticmethod
    def _gender_points(gender: str, weight: float) -> float:
        return float(weight) if gender != "Male" else 0.0

    # ------------------------------------------------------------------
    # compute_score: eligibility + Phase 1 + Phase 2 composite + call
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
            "VARC": self._scaled(candidate.cat_varc_percentile, w["varc_weight"]),
            "DILR": self._scaled(candidate.cat_dilr_percentile, w["dilr_weight"]),
            "QA": self._scaled(candidate.cat_qa_percentile, w["qa_weight"]),
            "Tenth": self._scaled(candidate.tenth_pct, w["tenth_weight"]),
            "Twelfth": self._scaled(candidate.twelfth_pct, w["twelfth_weight"]),
            "Bachelor": self._scaled(candidate.ug_pct, w["bachelor_weight"]),
            "WorkEx": self._work_experience_points(candidate.work_ex_months),
            "Gender": self._gender_points(candidate.gender, w["gender_diversity_points"]),
        }
        composite = sum(components.values())

        eligible, eligibility_reasons = self.check_basic_eligibility(candidate)
        cutoff_passed, cutoff_reasons = self.check_cutoffs(candidate)
        call, call_reasons, call_threshold = self._predict_call(eligible, cutoff_passed, composite, candidate, params)

        warnings: List[str] = [
            "IIM Visakhapatnam's Phase 3 final aggregate (PI 48, CAT 25, boards/bachelor's 12, diversity 5, "
            "work-ex 10) and its PI-sharing rule with IIM Bangalore/Kozhikode/Lucknow/Indore apply only "
            "AFTER the PI call — not implemented.",
            "The official Phase 2 composite standardizes CAT sections, 10th, 12th and bachelor's scores "
            "against the first-shortlist pool (boards also divided by each board's 90th-percentile score); "
            "those statistics aren't published, so each is approximated as (value / 100) * weight — a rough "
            "proxy. Work experience and gender use the exact published scoring. The professional-course "
            "alternative to work-ex is not modelled.",
            "IIM Visakhapatnam doesn't publish the Phase 2 cut-off. The threshold used here "
            "(reference_params.yaml -> pre_pi_call_cutoff) is a PLACEHOLDER, not backed by historical data.",
        ]
        if not cutoff_passed:
            warnings.append("Candidate did not meet Phase 1; no call is possible regardless of the composite.")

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
            call_metric="Phase 2 Pre-PI Composite Score (approx.)",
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
            return False, ["Candidate did not meet Phase 1 (see cutoff_reasons); no call predicted."], None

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
            {"name": "ug_pct", "type": "float", "required": True, "description": "Bachelor's (or CA/CS/ICWA/FIAI) aggregate percentage (0-100)."},
            {"name": "category", "type": "enum", "required": True, "options": categories, "description": "Reservation category."},
            {"name": "pwd", "type": "bool", "required": False, "description": "Person with disability status; uses the PWD cut-off row."},
            {"name": "cat_overall_percentile", "type": "float", "required": True, "description": "CAT-2025 overall percentile (0-100)."},
            {"name": "cat_varc_percentile", "type": "float", "required": True, "description": "CAT-2025 VARC sectional percentile (0-100)."},
            {"name": "cat_dilr_percentile", "type": "float", "required": True, "description": "CAT-2025 DILR sectional percentile (0-100)."},
            {"name": "cat_qa_percentile", "type": "float", "required": True, "description": "CAT-2025 QA sectional percentile (0-100)."},
            {"name": "cat_varc_raw_score", "type": "float", "required": True, "description": "CAT-2025 VARC raw score (must be > 0)."},
            {"name": "cat_dilr_raw_score", "type": "float", "required": True, "description": "CAT-2025 DILR raw score (must be > 0)."},
            {"name": "cat_qa_raw_score", "type": "float", "required": True, "description": "CAT-2025 QA raw score (must be > 0)."},
            {"name": "tenth_pct", "type": "float", "required": True, "description": "10th board percentage (0-100)."},
            {"name": "twelfth_pct", "type": "float", "required": True, "description": "12th board percentage (0-100)."},
            {"name": "work_ex_months", "type": "float", "required": True, "description": "Post-graduation paid work experience in months as of 31 Dec 2025."},
            {"name": "gender", "type": "enum", "required": True, "options": ["Male", "Female", "Other"], "description": "Gender; Female/Other earn the diversity points."},
        ]


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
