"""IIM Sambalpur call prediction — MBA 2026-28, CAT-2025.

Scope: eligibility + Stage 1 checks (Table 1 overall percentile, with the
GENERAL relaxation, and positive section raw scores) + the officially
published Stage 2 Pre-PI Score (out of 75) that determines the PI call. Stage
3 (PI 25 + minimum PI score, final merit list) is post-PI — out of scope.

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
from ...core.utils import range_band_score

_HERE = Path(__file__).parent


@register_college("iimsambalpur")
class IIMSambalpurModel(CollegeModel):
    """Eligibility + call (PI shortlisting) prediction for IIM Sambalpur."""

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
    # Stage 1: minimum overall percentile + positive raw score per section
    # ------------------------------------------------------------------
    @staticmethod
    def _row_label(candidate: CandidateInput) -> str:
        # A PwD (DAP) candidate uses the PWD row regardless of reservation category.
        return "PWD" if candidate.pwd else candidate.category

    def _stage1_minimum(self, candidate: CandidateInput) -> Tuple[float, str]:
        row_label = self._row_label(candidate)
        minimum = self.config["stage1_min_overall_percentile"][row_label]
        if row_label == "GENERAL":
            relax = self.config["general_relaxation"]
            work_ex = candidate.work_ex_months or 0
            if candidate.gender in ("Female", "Other"):
                return relax["relaxed_overall_percentile"], "GENERAL, relaxed for female/transgender candidates"
            if candidate.gender == "Male" and work_ex >= relax["min_work_ex_months_for_male"]:
                return relax["relaxed_overall_percentile"], "GENERAL, relaxed for male candidates with >= 1 year work-ex"
        return minimum, row_label

    def check_cutoffs(self, candidate: CandidateInput) -> Tuple[bool, List[str]]:
        self._require_present(candidate, "cat_varc_raw_score", "cat_dilr_raw_score", "cat_qa_raw_score")

        minimum, label = self._stage1_minimum(candidate)
        actual = candidate.cat_overall_percentile
        reasons: List[str] = []
        passed = True

        if actual < minimum:
            passed = False
            reasons.append(f"Overall percentile {actual} is below the Stage 1 minimum of {minimum} ({label}).")
        else:
            reasons.append(f"Overall percentile {actual} meets the Stage 1 minimum of {minimum} ({label}).")

        for section, raw_score in (
            ("VARC", candidate.cat_varc_raw_score),
            ("DILR", candidate.cat_dilr_raw_score),
            ("QA", candidate.cat_qa_raw_score),
        ):
            if raw_score <= 0:
                passed = False
                reasons.append(f"{section} raw score {raw_score} is not positive; every section must be > 0.")
            else:
                reasons.append(f"{section} raw score {raw_score} is positive.")

        if passed:
            reasons.append("All Stage 1 requirements met (no sectional percentile cut-off applies).")
        else:
            reasons.append("Candidate does not meet the Stage 1 requirements.")
        return passed, reasons

    # ------------------------------------------------------------------
    # Reference parameters (Pre-PI call cutoff)
    # ------------------------------------------------------------------
    def load_reference_params(self) -> Dict[str, Any]:
        """Load the placeholder pre_pi_call_cutoff table from reference_params.yaml."""
        raw = _load_yaml(self._reference_params_path)
        return {"mode": "reference", "pre_pi_call_cutoff": dict(raw["pre_pi_call_cutoff"])}

    # ------------------------------------------------------------------
    # Stage 2 Pre-PI Score building blocks (all official)
    # ------------------------------------------------------------------
    def _cat_score(self, candidate: CandidateInput) -> float:
        c = self.config["cat_score_coefficients"]
        return (
            c["overall"] * candidate.cat_overall_percentile
            + c["varc"] * candidate.cat_varc_percentile
            + c["qa"] * candidate.cat_qa_percentile
            + c["dilr"] * candidate.cat_dilr_percentile
        )

    def _work_experience_points(self, months: float) -> float:
        """Piecewise-linear interpolation of Table 3; 0 below the first and above the last point."""
        points = self.config["work_experience_points"]
        if months < points[0]["months"] or months > points[-1]["months"]:
            return 0.0
        for lo, hi in zip(points, points[1:]):
            if lo["months"] <= months <= hi["months"]:
                span = hi["months"] - lo["months"]
                return lo["score"] + (hi["score"] - lo["score"]) * (months - lo["months"]) / span
        return float(points[-1]["score"])

    def _gender_points(self, gender: str) -> float:
        return float(self.config["gender_diversity_points"]) if gender in ("Female", "Other") else 0.0

    # ------------------------------------------------------------------
    # compute_score: eligibility + Stage 1 + Pre-PI Score + call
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

        components = {
            "CAT": self._cat_score(candidate),
            "ClassX": range_band_score(candidate.tenth_pct, self.config["class10_bands"]),
            "ClassXII": range_band_score(candidate.twelfth_pct, self.config["class12_bands"]),
            "Graduation": range_band_score(candidate.ug_pct, self.config["graduation_bands"]),
            "WorkEx": self._work_experience_points(candidate.work_ex_months),
            "Gender": self._gender_points(candidate.gender),
        }
        pre_pi_score = sum(components.values())

        eligible, eligibility_reasons = self.check_basic_eligibility(candidate)
        cutoff_passed, cutoff_reasons = self.check_cutoffs(candidate)
        call, call_reasons, call_threshold = self._predict_call(eligible, cutoff_passed, pre_pi_score, candidate, params)

        warnings: List[str] = [
            "IIM Sambalpur's final merit score (Pre-PI components + PI 25, with a minimum PI score) applies "
            "only AFTER the PI — not implemented.",
            "The Pre-PI Score (out of 75) uses IIM Sambalpur's exact published formula. Its call cut-off is "
            "not published ('a certain number of candidates ... in each category'); the threshold used here "
            "(reference_params.yaml -> pre_pi_call_cutoff) is a PLACEHOLDER, not backed by historical data.",
        ]
        if not cutoff_passed:
            warnings.append("Candidate did not meet Stage 1; no call is possible regardless of the Pre-PI Score.")

        return ScoreResult(
            college=self.name,
            eligible=eligible,
            eligibility_reasons=eligibility_reasons,
            cutoff_passed=cutoff_passed,
            cutoff_reasons=cutoff_reasons,
            rating_scores=components,
            raw_composite=pre_pi_score,
            call=call,
            call_reasons=call_reasons,
            call_metric="Pre-PI Score (out of 75)",
            call_metric_value=pre_pi_score,
            call_threshold=call_threshold,
            params_used=params,
            mode=mode,
            warnings=warnings,
        )

    def _predict_call(
        self,
        eligible: bool,
        cutoff_passed: bool,
        score: float,
        candidate: CandidateInput,
        params: Dict[str, Any],
    ) -> Tuple[bool, List[str], Optional[float]]:
        if not eligible:
            return False, ["Candidate is not eligible (see eligibility_reasons); no call predicted."], None
        if not cutoff_passed:
            return False, ["Candidate did not meet Stage 1 (see cutoff_reasons); no call predicted."], None

        row_label = self._row_label(candidate)
        threshold = params["pre_pi_call_cutoff"][row_label]
        call = score >= threshold
        verb = "meets" if call else "is below"
        return call, [
            f"Pre-PI Score {score:.4f} {verb} the placeholder call cutoff of {threshold} for category {row_label}."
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
            {"name": "pwd", "type": "bool", "required": False, "description": "Differently abled (DAP) status; uses the DAP row."},
            {"name": "cat_overall_percentile", "type": "float", "required": True, "description": "CAT-2025 overall percentile (0-100)."},
            {"name": "cat_varc_percentile", "type": "float", "required": True, "description": "CAT-2025 VARC sectional percentile (0-100)."},
            {"name": "cat_dilr_percentile", "type": "float", "required": True, "description": "CAT-2025 DILR sectional percentile (0-100)."},
            {"name": "cat_qa_percentile", "type": "float", "required": True, "description": "CAT-2025 QA sectional percentile (0-100)."},
            {"name": "cat_varc_raw_score", "type": "float", "required": True, "description": "CAT-2025 VARC raw score (must be > 0)."},
            {"name": "cat_dilr_raw_score", "type": "float", "required": True, "description": "CAT-2025 DILR raw score (must be > 0)."},
            {"name": "cat_qa_raw_score", "type": "float", "required": True, "description": "CAT-2025 QA raw score (must be > 0)."},
            {"name": "tenth_pct", "type": "float", "required": True, "description": "Class X percentage (0-100)."},
            {"name": "twelfth_pct", "type": "float", "required": True, "description": "Class XII percentage (0-100)."},
            {"name": "work_ex_months", "type": "float", "required": True, "description": "Relevant post-graduation work experience in completed months as of 31 Dec 2025."},
            {"name": "gender", "type": "enum", "required": True, "options": ["Male", "Female", "Other"], "description": "Gender; Female/Other earn diversity marks and the GENERAL relaxation."},
        ]


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
