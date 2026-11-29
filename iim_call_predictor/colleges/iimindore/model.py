"""IIM Indore call prediction — two-year PGP 2026-28, CAT-2025 (latest published).

Scope: eligibility + Stage-I CAT cut-offs + an approximate Stage-II Composite
Score (CS) compared against the OFFICIAL minimum CS of candidates actually
shortlisted for PI in 2026-28 (IIM Indore RTI disclosure). Stage-III (Final
Composite Score with PI) is post-PI — out of scope.

All tables/weights/constants are read from ``config.yaml`` /
``reference_params.yaml`` next to this file; nothing here is hardcoded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from ...core.base import CollegeModel
from ...core.models import CandidateInput, ScoreResult
from ...core.registry import register_college
from ...core.utils import clamp

_HERE = Path(__file__).parent


@register_college("iimindore")
class IIMIndoreModel(CollegeModel):
    """Eligibility + call (PI shortlisting) prediction for IIM Indore PGP."""

    def __init__(self, config_path: Optional[Path] = None, reference_params_path: Optional[Path] = None) -> None:
        self.config: Dict[str, Any] = _load_yaml(config_path or _HERE / "config.yaml")
        self._reference_params_path = reference_params_path or _HERE / "reference_params.yaml"

    # ------------------------------------------------------------------
    # Eligibility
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
    # Stage-I: Table 1 sectional + overall percentile cut-offs
    # ------------------------------------------------------------------
    @staticmethod
    def _row_label(candidate: CandidateInput) -> str:
        # A PwD candidate uses the PWD row regardless of reservation category.
        return "PWD" if candidate.pwd else candidate.category

    def check_cutoffs(self, candidate: CandidateInput) -> Tuple[bool, List[str]]:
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
                reasons.append(f"{label} percentile {actual} is below the Stage-I cut-off of {required}.")
            else:
                reasons.append(f"{label} percentile {actual} meets the Stage-I cut-off of {required}.")

        if passed:
            reasons.append(f"All Stage-I CAT 2025 cut-offs met (category: {row_label}).")
        else:
            reasons.append("Candidate does not meet the Stage-I CAT 2025 cut-offs.")
        return passed, reasons

    # ------------------------------------------------------------------
    # Reference parameters
    # ------------------------------------------------------------------
    def load_reference_params(self) -> Dict[str, Any]:
        """Load the official PI-shortlist minimum CS and the assumed normalisation constants."""
        raw = _load_yaml(self._reference_params_path)
        return {
            "mode": "reference",
            "pi_shortlist_min_cs": dict(raw["pi_shortlist_min_cs"]),
            "cat_section_highest_score": dict(raw["cat_section_highest_score"]),
            "board_pct_min": raw["board_pct_min"],
            "board_pct_max": raw["board_pct_max"],
            "work_experience_full_credit_months": raw["work_experience_full_credit_months"],
        }

    # ------------------------------------------------------------------
    # Stage-II Composite Score building blocks
    # ------------------------------------------------------------------
    @staticmethod
    def _board_points(pct: float, weight: float, params: Dict[str, Any]) -> float:
        lo, hi = params["board_pct_min"], params["board_pct_max"]
        return weight * clamp((pct - lo) / (hi - lo), 0.0, 1.0)

    @staticmethod
    def _section_points(raw_score: float, highest: float, weight: float) -> float:
        return weight * clamp(raw_score / highest, 0.0, 1.0)

    @staticmethod
    def _work_experience_points(months: float, max_points: float, full_credit_months: float) -> float:
        return max_points * min(max(months, 0.0), full_credit_months) / full_credit_months

    # ------------------------------------------------------------------
    # compute_score: eligibility + Stage-I + Composite Score + call
    # ------------------------------------------------------------------
    def compute_score(
        self,
        candidate: CandidateInput,
        params: Optional[Dict[str, Any]] = None,
        mode: str = "reference",
    ) -> ScoreResult:
        self._require_present(
            candidate,
            "tenth_pct", "twelfth_pct", "work_ex_months", "gender",
            "cat_varc_raw_score", "cat_dilr_raw_score", "cat_qa_raw_score",
        )

        if params is None:
            params = self.load_reference_params()
            mode = "reference"

        w = self.config["composite_weights"]
        top = params["cat_section_highest_score"]
        components = {
            "Tenth": self._board_points(candidate.tenth_pct, w["tenth"], params),
            "Twelfth": self._board_points(candidate.twelfth_pct, w["twelfth"], params),
            "VARC": self._section_points(candidate.cat_varc_raw_score, top["varc"], w["varc"]),
            "DILR": self._section_points(candidate.cat_dilr_raw_score, top["dilr"], w["dilr"]),
            "QA": self._section_points(candidate.cat_qa_raw_score, top["qa"], w["qa"]),
            "DiversityFactor": float(w["diversity_factor"]) if candidate.gender in ("Female", "Other") else 0.0,
            "WorkEx": self._work_experience_points(
                candidate.work_ex_months, w["work_experience_max"], params["work_experience_full_credit_months"]
            ),
        }
        composite = sum(components.values())

        eligible, eligibility_reasons = self.check_basic_eligibility(candidate)
        cutoff_passed, cutoff_reasons = self.check_cutoffs(candidate)
        call, call_reasons, call_threshold = self._predict_call(eligible, cutoff_passed, composite, candidate, params)

        warnings: List[str] = [
            "Uses IIM Indore's latest published procedure (PGP 2026-28, CAT 2025); no 2027-29 procedure was "
            "published yet.",
            "The call threshold is OFFICIAL: the minimum Composite Score among candidates actually shortlisted "
            "for PI in 2026-28 (IIM Indore RTI disclosure). Stage-III (Final Composite Score with PI 45) is "
            "post-PI and not implemented.",
            "The Composite Score itself is approximated: CAT section 'score / highest score' uses the candidate's "
            "raw score over an assumed section-topper score; 10th/12th min-max normalisation uses an assumed "
            "pool range; Diversity Factor (7, given to female/transgender candidates) and Work Experience "
            "(0-3, linear to 36 months) scoring aren't defined in the policy. See reference_params.yaml.",
        ]
        if not cutoff_passed:
            warnings.append("Candidate did not meet Stage-I; no call is possible regardless of the Composite Score.")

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
            call_metric="Stage-II Composite Score (approx.)",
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
            return False, ["Candidate did not meet Stage-I (see cutoff_reasons); no call predicted."], None

        row_label = self._row_label(candidate)
        threshold = params["pi_shortlist_min_cs"][row_label]
        call = composite >= threshold
        verb = "meets" if call else "is below"
        return call, [
            f"Composite Score {composite:.4f} {verb} {threshold}, the lowest Composite Score shortlisted for PI "
            f"in 2026-28 for category {row_label} (official RTI data)."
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
            {"name": "pwd", "type": "bool", "required": False, "description": "Person with disability status; uses the PwD row."},
            {"name": "cat_overall_percentile", "type": "float", "required": True, "description": "CAT overall percentile (0-100)."},
            {"name": "cat_varc_percentile", "type": "float", "required": True, "description": "CAT VARC sectional percentile (0-100)."},
            {"name": "cat_dilr_percentile", "type": "float", "required": True, "description": "CAT DILR sectional percentile (0-100)."},
            {"name": "cat_qa_percentile", "type": "float", "required": True, "description": "CAT QA sectional percentile (0-100)."},
            {"name": "cat_varc_raw_score", "type": "float", "required": True, "description": "CAT VARC section score (feeds the Composite Score)."},
            {"name": "cat_dilr_raw_score", "type": "float", "required": True, "description": "CAT DILR section score (feeds the Composite Score)."},
            {"name": "cat_qa_raw_score", "type": "float", "required": True, "description": "CAT QA section score (feeds the Composite Score)."},
            {"name": "tenth_pct", "type": "float", "required": True, "description": "10th standard percentage (0-100)."},
            {"name": "twelfth_pct", "type": "float", "required": True, "description": "12th standard percentage (0-100)."},
            {"name": "work_ex_months", "type": "float", "required": True, "description": "Work experience in months."},
            {"name": "gender", "type": "enum", "required": True, "options": ["Male", "Female", "Other"], "description": "Gender; Female/Other earn the Diversity Factor."},
        ]


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
