"""IIM Jammu call prediction — MBA, using the latest published policy
(2026-28, CAT 2025; the 2027-29 policy is not yet released).

Scope: eligibility + PI call prediction from the gender-split cut-off table
(overall + sectional). The final merit list (CAT 42, PI 30, profile 28) is
post-PI — out of scope, and not implemented.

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


@register_college("iimjammu")
class IIMJammuModel(CollegeModel):
    """Eligibility + call (PI shortlisting) prediction for IIM Jammu."""

    def __init__(self, config_path: Optional[Path] = None, reference_params_path: Optional[Path] = None) -> None:
        self.config: Dict[str, Any] = _load_yaml(config_path or _HERE / "config.yaml")
        self._reference_params_path = reference_params_path or _HERE / "reference_params.yaml"

    # ------------------------------------------------------------------
    # Eligibility (CAT baseline)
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
    # PI shortlisting: gender-split cut-off table
    # ------------------------------------------------------------------
    def _gender_column(self, candidate: CandidateInput) -> str:
        if candidate.gender is None:
            return self.config["default_gender_column"]
        return "Male" if candidate.gender == "Male" else "Female"

    @staticmethod
    def _row_label(candidate: CandidateInput) -> str:
        # A PwD candidate uses the PWD row regardless of reservation category.
        return "PWD" if candidate.pwd else candidate.category

    def check_cutoffs(self, candidate: CandidateInput) -> Tuple[bool, List[str]]:
        column = self._gender_column(candidate)
        row_label = self._row_label(candidate)
        row = self.config["stage1_cutoffs"][column][row_label]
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
                reasons.append(f"{label} percentile {actual} is below the PI-shortlisting cut-off of {required}.")
            else:
                reasons.append(f"{label} percentile {actual} meets the PI-shortlisting cut-off of {required}.")

        if passed:
            reasons.append(f"All PI-shortlisting cut-offs met (category: {row_label}, {column} column).")
        else:
            reasons.append("Candidate does not meet the PI-shortlisting cut-offs.")
        return passed, reasons

    # ------------------------------------------------------------------
    # Reference parameters (call threshold)
    # ------------------------------------------------------------------
    def load_reference_params(self) -> Dict[str, Any]:
        """Load the call thresholds from reference_params.yaml."""
        raw = _load_yaml(self._reference_params_path)
        table = raw["call_overall_percentile"]
        return {
            "mode": "reference",
            "call_overall_percentile": {"Male": dict(table["Male"]), "Female": dict(table["Female"])},
        }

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
            "IIM Jammu has not yet published its 2027-29 (CAT 2026) policy; this prediction uses the latest "
            "official policy (MBA 2026-28, CAT 2025). Cut-offs may change.",
            "IIM Jammu's final merit list (0.42 x CAT percentile, PI 30, profile 28) applies only AFTER the PI — "
            "not to the call. The call threshold (reference_params.yaml -> call_overall_percentile) defaults to "
            "the published overall cut-off, which IIM Jammu may raise or lower after the CAT result.",
        ]
        if candidate.gender is None:
            warnings.append(
                f"gender not supplied; the {self.config['default_gender_column']} cut-off column (the stricter "
                "one) was used."
            )
        if not cutoff_passed:
            warnings.append("Candidate did not meet the PI-shortlisting cut-offs; no call is possible.")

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
            return False, ["Candidate did not meet the PI-shortlisting cut-offs (see cutoff_reasons); no call predicted."], None

        column = self._gender_column(candidate)
        row_label = self._row_label(candidate)
        threshold = params["call_overall_percentile"][column][row_label]
        actual = candidate.cat_overall_percentile
        call = actual >= threshold
        verb = "meets" if call else "is below"
        return call, [
            f"Overall percentile {actual} {verb} the call threshold of {threshold} "
            f"(category: {row_label}, {column} column)."
        ], threshold

    # ------------------------------------------------------------------
    # Dynamic form description
    # ------------------------------------------------------------------
    def describe_required_inputs(self) -> List[Dict[str, Any]]:
        categories = list(self.config["categories"])
        return [
            {"name": "ug_pct", "type": "float", "required": True, "description": "Graduation percentage (0-100)."},
            {"name": "category", "type": "enum", "required": True, "options": categories, "description": "Reservation category."},
            {"name": "pwd", "type": "bool", "required": False, "description": "Person with disability status; uses the PwD row."},
            {"name": "gender", "type": "enum", "required": False, "options": ["Male", "Female", "Other"], "description": "Gender; selects the Male or Female cut-off column (defaults to Male)."},
            {"name": "cat_overall_percentile", "type": "float", "required": True, "description": "CAT overall percentile (0-100)."},
            {"name": "cat_varc_percentile", "type": "float", "required": True, "description": "CAT VARC sectional percentile (0-100)."},
            {"name": "cat_dilr_percentile", "type": "float", "required": True, "description": "CAT DILR sectional percentile (0-100)."},
            {"name": "cat_qa_percentile", "type": "float", "required": True, "description": "CAT QA sectional percentile (0-100)."},
        ]


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
