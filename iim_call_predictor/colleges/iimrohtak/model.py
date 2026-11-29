"""IIM Rohtak call prediction — PGP Batch 17 (2026-28), CAT-2025.

Scope: eligibility + Stage I/II call prediction (invitation to the Personal
Interview) ONLY. IIM Rohtak's only published shortlisting rule is a minimum
OVERALL CAT percentile per category (Table 1); there is no sectional
minimum and no pre-PI composite. Stage III (final selection: CAT 60% + PI
20% + diversity 20%) is out of scope, and not implemented.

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


@register_college("iimrohtak")
class IIMRohtakModel(CollegeModel):
    """Eligibility + call (PI shortlisting) prediction for IIM Rohtak."""

    def __init__(self, config_path: Optional[Path] = None, reference_params_path: Optional[Path] = None) -> None:
        self.config: Dict[str, Any] = _load_yaml(config_path or _HERE / "config.yaml")
        self._reference_params_path = reference_params_path or _HERE / "reference_params.yaml"

    # ------------------------------------------------------------------
    # Eligibility: bachelor's degree with minimum marks (CAT baseline)
    # ------------------------------------------------------------------
    def check_basic_eligibility(self, candidate: CandidateInput) -> Tuple[bool, List[str]]:
        elig = self.config["eligibility"]
        reasons: List[str] = []

        min_pct = elig["min_ug_pct"]["default"]
        relaxed_applies = candidate.category in elig["min_ug_pct"]["relaxed_categories"] or (
            elig["min_ug_pct"]["relaxed_for_pwd"] and candidate.pwd
        )
        if relaxed_applies:
            min_pct = elig["min_ug_pct"]["relaxed"]

        if candidate.ug_pct < min_pct:
            reasons.append(f"UG percentage {candidate.ug_pct} is below the required minimum of {min_pct}.")
        else:
            reasons.append(f"UG percentage check passed: {candidate.ug_pct} >= {min_pct}.")

        return candidate.ug_pct >= min_pct, reasons

    # ------------------------------------------------------------------
    # Stage I: Table 1 minimum OVERALL percentile (DAP row per category)
    # ------------------------------------------------------------------
    @staticmethod
    def _lookup(table: Dict[str, Dict[str, float]], candidate: CandidateInput) -> float:
        return table["pwd" if candidate.pwd else "non_pwd"][candidate.category]

    @staticmethod
    def _row_label(candidate: CandidateInput) -> str:
        return f"DAP-{candidate.category}" if candidate.pwd else candidate.category

    def check_cutoffs(self, candidate: CandidateInput) -> Tuple[bool, List[str]]:
        required = self._lookup(self.config["stage1_min_overall_percentile"], candidate)
        actual = candidate.cat_overall_percentile
        label = self._row_label(candidate)

        if actual < required:
            return False, [
                f"Overall percentile {actual} is below the Stage I minimum of {required} (category: {label}).",
                "Candidate does not meet IIM Rohtak's minimum eligibility; not considered for PI shortlisting.",
            ]
        return True, [f"Overall percentile {actual} meets the Stage I minimum of {required} (category: {label})."]

    # ------------------------------------------------------------------
    # Reference parameters (call threshold)
    # ------------------------------------------------------------------
    def load_reference_params(self) -> Dict[str, Any]:
        """Load the ASSUMPTION-labelled call thresholds from reference_params.yaml."""
        raw = _load_yaml(self._reference_params_path)
        table = raw["call_overall_percentile"]
        return {
            "mode": "reference",
            "call_overall_percentile": {"non_pwd": dict(table["non_pwd"]), "pwd": dict(table["pwd"])},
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
            "IIM Rohtak's Stage III (CAT 60% + PI 20% + academic/gender diversity 20%) determines FINAL "
            "SELECTION, after the PI — not the call itself. No pre-PI composite is published, so this "
            "predictor only checks eligibility and the overall CAT percentile.",
            "IIM Rohtak publishes only a minimum overall percentile (Table 1) and states meeting it does not "
            "guarantee a PI call. The call threshold used here (reference_params.yaml -> "
            "call_overall_percentile) defaults to those minimums; candidates must also register and pay the "
            "application fee by IIM Rohtak's deadline to be considered.",
        ]
        if not cutoff_passed:
            warnings.append("Candidate did not meet the Stage I minimum; no call is possible.")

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
            return False, ["Candidate did not meet the Stage I minimum (see cutoff_reasons); no call predicted."], None

        threshold = self._lookup(params["call_overall_percentile"], candidate)
        actual = candidate.cat_overall_percentile
        label = self._row_label(candidate)
        call = actual >= threshold
        verb = "meets" if call else "is below"
        return call, [f"Overall percentile {actual} {verb} the call threshold of {threshold} (category: {label})."], threshold

    # ------------------------------------------------------------------
    # Dynamic form description
    # ------------------------------------------------------------------
    def describe_required_inputs(self) -> List[Dict[str, Any]]:
        categories = list(self.config["categories"])
        return [
            {"name": "ug_pct", "type": "float", "required": True, "description": "UG aggregate percentage (0-100)."},
            {"name": "category", "type": "enum", "required": True, "options": categories, "description": "Reservation category."},
            {"name": "pwd", "type": "bool", "required": False, "description": "Differently abled (DAP) status; uses the DAP row for the candidate's category."},
            {"name": "cat_overall_percentile", "type": "float", "required": True, "description": "CAT-2025 overall percentile (0-100)."},
        ]


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
