"""IIM Udaipur call prediction — MBA 2026-28, CAT-2025.

Scope: eligibility + PI call prediction from the published Step 1 CAT
percentile cut-off table (overall + sectional). The Step 2 PI shortlist
(CAT + profile, unpublished formula) is approximated by an overall-percentile
threshold, and the Step 3 final merit list (normalised CAT 55%, PI 25%,
profile 20%) is applied only after the PI — out of scope, and not implemented.

All tables/cutoffs are read from ``config.yaml`` / ``reference_params.yaml``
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


@register_college("iimudaipur")
class IIMUdaipurModel(CollegeModel):
    """Eligibility + call (PI shortlisting) prediction for IIM Udaipur."""

    def __init__(self, config_path: Optional[Path] = None, reference_params_path: Optional[Path] = None) -> None:
        self.config: Dict[str, Any] = _load_yaml(config_path or _HERE / "config.yaml")
        self._reference_params_path = reference_params_path or _HERE / "reference_params.yaml"

    # ------------------------------------------------------------------
    # Eligibility: bachelor's degree with minimum marks (CAT baseline)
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
    # Published CAT cut-offs (overall + sectional)
    # ------------------------------------------------------------------
    @staticmethod
    def _row_label(candidate: CandidateInput) -> str:
        # A PwD (DAP) candidate uses the PWD row regardless of reservation category.
        return "PWD" if candidate.pwd else candidate.category

    def check_cutoffs(self, candidate: CandidateInput) -> Tuple[bool, List[str]]:
        row_label = self._row_label(candidate)
        row = self.config["stage1_cutoffs"][row_label]
        reasons: List[str] = []

        checks = [
            ("Overall", candidate.cat_overall_percentile, row["overall"]),
            ("VARC", candidate.cat_varc_percentile, row["varc"]),
            ("DILR", candidate.cat_dilr_percentile, row["dilr"]),
            ("QA", candidate.cat_qa_percentile, row["qa"]),
        ]
        passed = True
        for label, actual, required in checks:
            if actual < required:
                passed = False
                reasons.append(f"{label} percentile {actual} is below the cut-off of {required}.")
            else:
                reasons.append(f"{label} percentile {actual} meets the cut-off of {required}.")

        if passed:
            reasons.append(f"All CAT-2025 Step 1 PI-registration cut-offs met (category: {row_label}).")
        else:
            reasons.append("Candidate does not meet the CAT-2025 Step 1 PI-registration cut-offs.")
        return passed, reasons

    # ------------------------------------------------------------------
    # Reference parameters (call threshold)
    # ------------------------------------------------------------------
    def load_reference_params(self) -> Dict[str, Any]:
        """Load the ASSUMPTION-labelled call thresholds from reference_params.yaml."""
        raw = _load_yaml(self._reference_params_path)
        return {"mode": "reference", "call_overall_percentile": dict(raw["call_overall_percentile"])}

    # ------------------------------------------------------------------
    # compute_score: eligibility + cutoffs + call (no composite score)
    # ------------------------------------------------------------------
    def compute_score(
        self,
        candidate: CandidateInput,
        params: Optional[Dict[str, Any]] = None,
        mode: str = "reference",
    ) -> ScoreResult:
        if params is None:
            params = self.load_reference_params()
            mode = "reference"

        eligible, eligibility_reasons = self.check_basic_eligibility(candidate)
        cutoff_passed, cutoff_reasons = self.check_cutoffs(candidate)
        call, call_reasons, call_threshold = self._predict_call(candidate, eligible, cutoff_passed, params)

        warnings: List[str] = [
            "IIM Udaipur's final merit list (normalised CAT score 55%, PI 25%, profile 20%) applies only "
            "AFTER the PI — not to the call. This predictor only checks eligibility and the published Step 1 "
            "CAT percentile cut-offs.",
            "Meeting the Step 1 cut-offs only earns an invitation to register; the actual PI shortlist uses "
            "CAT score + profile (Class 10/12, graduation, work-ex, gender diversity) with no published "
            "formula or cut-off. The call threshold (reference_params.yaml -> call_overall_percentile) "
            "defaults to the Step 1 overall cut-off, so the real PI-call bar is likely somewhat higher.",
        ]
        if not cutoff_passed:
            warnings.append("Candidate did not meet the published cut-offs; no call is possible.")

        return ScoreResult(
            college=self.name,
            eligible=eligible,
            eligibility_reasons=eligibility_reasons,
            cutoff_passed=cutoff_passed,
            cutoff_reasons=cutoff_reasons,
            call=call,
            call_reasons=call_reasons,
            call_metric="CAT Overall Percentile",
            call_metric_value=candidate.cat_overall_percentile,
            call_threshold=call_threshold,
            params_used=params,
            mode=mode,
            warnings=warnings,
        )

    def _predict_call(
        self, candidate: CandidateInput, eligible: bool, cutoff_passed: bool, params: Dict[str, Any]
    ) -> Tuple[bool, List[str], Optional[float]]:
        if not eligible:
            return False, ["Candidate is not eligible (see eligibility_reasons); no call predicted."], None
        if not cutoff_passed:
            return False, ["Candidate did not meet the published cut-offs (see cutoff_reasons); no call predicted."], None

        row_label = self._row_label(candidate)
        threshold = params["call_overall_percentile"][row_label]
        actual = candidate.cat_overall_percentile
        call = actual >= threshold
        verb = "meets" if call else "is below"
        return call, [f"Overall percentile {actual} {verb} the call threshold of {threshold} (category: {row_label})."], threshold

    # ------------------------------------------------------------------
    # Dynamic form description
    # ------------------------------------------------------------------
    def describe_required_inputs(self) -> List[Dict[str, Any]]:
        categories = list(self.config["categories"])
        return [
            {"name": "ug_pct", "type": "float", "required": True, "description": "UG aggregate percentage (0-100)."},
            {"name": "category", "type": "enum", "required": True, "options": categories, "description": "Reservation category."},
            {"name": "pwd", "type": "bool", "required": False, "description": "Differently abled (DAP) status; uses the DAP cut-off row."},
            {"name": "cat_overall_percentile", "type": "float", "required": True, "description": "CAT-2025 overall percentile (0-100)."},
            {"name": "cat_varc_percentile", "type": "float", "required": True, "description": "CAT-2025 VARC sectional percentile (0-100)."},
            {"name": "cat_dilr_percentile", "type": "float", "required": True, "description": "CAT-2025 DILR sectional percentile (0-100)."},
            {"name": "cat_qa_percentile", "type": "float", "required": True, "description": "CAT-2025 QA sectional percentile (0-100)."},
        ]


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
