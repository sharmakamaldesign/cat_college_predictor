"""IIM Raipur call prediction — MBA Batch 2026-28, CAT-2025.

Scope: eligibility (Table 1 graduation minimums) + a PI-call prediction from
the overall CAT percentile, compared against IIM Raipur's previous-cycle
official GD/PI cut-offs. The 150-mark final score (CAT Index, PI, Class X/XII,
work-ex, diversity, profile) is final selection after the PI — out of scope.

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


@register_college("iimraipur")
class IIMRaipurModel(CollegeModel):
    """Eligibility + call (PI shortlisting) prediction for IIM Raipur."""

    def __init__(self, config_path: Optional[Path] = None, reference_params_path: Optional[Path] = None) -> None:
        self.config: Dict[str, Any] = _load_yaml(config_path or _HERE / "config.yaml")
        self._reference_params_path = reference_params_path or _HERE / "reference_params.yaml"

    # ------------------------------------------------------------------
    # Eligibility: Table 1 minimum graduation percentage per category
    # ------------------------------------------------------------------
    def check_basic_eligibility(self, candidate: CandidateInput) -> Tuple[bool, List[str]]:
        table = self.config["eligibility"]["min_ug_pct"]
        row = "PWD" if candidate.pwd else candidate.category
        min_pct = table[row]
        if candidate.ug_pct < min_pct:
            return False, [f"UG percentage {candidate.ug_pct} is below the required minimum of {min_pct} (category: {row})."]
        return True, [f"UG percentage check passed: {candidate.ug_pct} >= {min_pct} (category: {row})."]

    # ------------------------------------------------------------------
    # No separately published Stage I CAT minimum
    # ------------------------------------------------------------------
    def check_cutoffs(self, candidate: CandidateInput) -> Tuple[bool, List[str]]:
        return True, [
            "IIM Raipur publishes no separate minimum CAT percentile table for 2026-28; the overall-percentile "
            "call threshold is applied in the call prediction instead."
        ]

    # ------------------------------------------------------------------
    # Reference parameters (call threshold)
    # ------------------------------------------------------------------
    def load_reference_params(self) -> Dict[str, Any]:
        """Load the previous-cycle call thresholds from reference_params.yaml."""
        raw = _load_yaml(self._reference_params_path)
        table = raw["call_overall_percentile"]
        return {
            "mode": "reference",
            "call_overall_percentile": {"non_pwd": dict(table["non_pwd"]), "pwd": dict(table["pwd"])},
        }

    @staticmethod
    def _threshold(params: Dict[str, Any], candidate: CandidateInput) -> Tuple[float, str]:
        """Category threshold; for PwD, the lower of the category row and the PwD row
        (PwD is a horizontal reservation, so they can also qualify in their category)."""
        table = params["call_overall_percentile"]
        category_threshold = table["non_pwd"][candidate.category]
        if not candidate.pwd:
            return category_threshold, candidate.category
        pwd_threshold = table["pwd"][candidate.category]
        if pwd_threshold <= category_threshold:
            return pwd_threshold, f"{candidate.category}-PwD"
        return category_threshold, candidate.category

    # ------------------------------------------------------------------
    # compute_score: eligibility + call (no composite score)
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

        call_threshold: Optional[float] = None
        if not eligible:
            call = False
            call_reasons = ["Candidate is not eligible (see eligibility_reasons); no call predicted."]
        else:
            call_threshold, row = self._threshold(params, candidate)
            actual = candidate.cat_overall_percentile
            call = actual >= call_threshold
            verb = "meets" if call else "is below"
            call_reasons = [
                f"Overall percentile {actual} {verb} the estimated call cutoff of {call_threshold} (row: {row}; "
                "IIM Raipur's official previous-cycle GD/PI cutoff)."
            ]

        warnings: List[str] = [
            "IIM Raipur's 150-mark final score (CAT Index 50, PI 40, Class X 15, Class XII 15, work-ex 15, "
            "gender diversity 8, profile 5, academic diversity 2) applies only to FINAL SELECTION after the PI. "
            "PI shortlisting runs through the Joint Admission Process (JAP 2026), whose policy was not "
            "available when this predictor was built.",
            "The call threshold is IIM Raipur's official minimum CAT-2024 total percentile for GD/PI in the "
            "previous (MBA 2025) cycle, used as an estimate for CAT-2025 (reference_params.yaml -> "
            "call_overall_percentile). Actual 2026-28 cut-offs may differ.",
        ]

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

    # ------------------------------------------------------------------
    # Dynamic form description
    # ------------------------------------------------------------------
    def describe_required_inputs(self) -> List[Dict[str, Any]]:
        categories = list(self.config["categories"])
        return [
            {"name": "ug_pct", "type": "float", "required": True, "description": "UG aggregate percentage (0-100); minimum 60 for GENERAL/EWS/NC-OBC."},
            {"name": "category", "type": "enum", "required": True, "options": categories, "description": "Reservation category."},
            {"name": "pwd", "type": "bool", "required": False, "description": "Person with disability status."},
            {"name": "cat_overall_percentile", "type": "float", "required": True, "description": "CAT-2025 overall percentile (0-100)."},
        ]


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
