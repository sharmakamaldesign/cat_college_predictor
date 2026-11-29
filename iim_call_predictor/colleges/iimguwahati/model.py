"""IIM Guwahati admission prediction — MBA, using the latest published process
(2026-28, CAT-2025; the 2027-29 process is not yet released).

IIM Guwahati's 2026-28 process has NO personal interview: candidates meeting
Stage 0 (academic eligibility) and Stage 1 (CAT cut-offs + positive raw
scores) are ranked per category on the Stage 2 Composite Score
(0.65 * NCAT + 0.35 * NAR) and offered admission in rank order. So ``call``
here predicts an admission OFFER.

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


@register_college("iimguwahati")
class IIMGuwahatiModel(CollegeModel):
    """Eligibility + admission-offer prediction for IIM Guwahati (no PI)."""

    def __init__(self, config_path: Optional[Path] = None, reference_params_path: Optional[Path] = None) -> None:
        self.config: Dict[str, Any] = _load_yaml(config_path or _HERE / "config.yaml")
        self._reference_params_path = reference_params_path or _HERE / "reference_params.yaml"

    # ------------------------------------------------------------------
    # Stage 0: basic academic eligibility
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
    # Stage 1: Table I percentile ranks + positive raw score per section
    # ------------------------------------------------------------------
    def check_cutoffs(self, candidate: CandidateInput) -> Tuple[bool, List[str]]:
        self._require_present(candidate, "cat_varc_raw_score", "cat_dilr_raw_score", "cat_qa_raw_score")

        table = self.config["stage1_cutoffs"]["pwd" if candidate.pwd else "non_pwd"]
        row = table[candidate.category]
        label = f"{candidate.category}{' (PwD)' if candidate.pwd else ''}"
        reasons: List[str] = []
        passed = True

        for section, actual, required in (
            ("Overall", candidate.cat_overall_percentile, row["overall"]),
            ("VARC", candidate.cat_varc_percentile, row["sectional"]),
            ("DILR", candidate.cat_dilr_percentile, row["sectional"]),
            ("QA", candidate.cat_qa_percentile, row["sectional"]),
        ):
            if actual < required:
                passed = False
                reasons.append(f"{section} percentile {actual} is below the Stage 1 minimum of {required}.")
            else:
                reasons.append(f"{section} percentile {actual} meets the Stage 1 minimum of {required}.")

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
            reasons.append(f"All Stage 1 CAT requirements met (category: {label}).")
        else:
            reasons.append("Candidate does not meet the Stage 1 CAT requirements.")
        return passed, reasons

    # ------------------------------------------------------------------
    # Reference parameters (composite offer cutoff)
    # ------------------------------------------------------------------
    def load_reference_params(self) -> Dict[str, Any]:
        """Load the placeholder composite_offer_cutoff table from reference_params.yaml."""
        raw = _load_yaml(self._reference_params_path)
        return {"mode": "reference", "composite_offer_cutoff": dict(raw["composite_offer_cutoff"])}

    # ------------------------------------------------------------------
    # Stage 2 Composite Score building blocks
    # ------------------------------------------------------------------
    def _work_experience_points(self, months: float) -> float:
        we = self.config["work_experience"]
        if months < we["min_months"] or months > we["max_months"]:
            return 0.0
        if months <= we["peak_months"]:
            span = we["peak_months"] - we["min_months"]
            return we["max_score"] * (months - we["min_months"]) / span
        span = we["max_months"] - we["peak_months"]
        return we["max_score"] * (we["max_months"] - months) / span

    # ------------------------------------------------------------------
    # compute_score: eligibility + Stage 1 + Composite Score + offer
    # ------------------------------------------------------------------
    def compute_score(
        self,
        candidate: CandidateInput,
        params: Optional[Dict[str, Any]] = None,
        mode: str = "reference",
    ) -> ScoreResult:
        self._require_present(candidate, "tenth_pct", "twelfth_pct", "work_ex_months")

        if params is None:
            params = self.load_reference_params()
            mode = "reference"

        A = band_score(candidate.tenth_pct, self.config["class10_bands"])
        B = band_score(candidate.twelfth_pct, self.config["class12_bands"])
        C = band_score(candidate.ug_pct, self.config["bachelor_bands"])
        D = self._work_experience_points(candidate.work_ex_months)
        nar = (A + B + C + D) / self.config["nar_denominator"]
        ncat = candidate.cat_overall_percentile / 100.0
        w = self.config["composite_weights"]
        composite = w["ncat_weight"] * ncat + w["nar_weight"] * nar

        eligible, eligibility_reasons = self.check_basic_eligibility(candidate)
        cutoff_passed, cutoff_reasons = self.check_cutoffs(candidate)
        call, call_reasons, call_threshold = self._predict_offer(eligible, cutoff_passed, composite, candidate, params)

        warnings: List[str] = [
            "IIM Guwahati has not yet published its 2027-29 (CAT 2026) admission process; this prediction uses "
            "the latest official process (MBA 2026-28, CAT-2025).",
            "IIM Guwahati's 2026-28 process has NO personal interview — admission offers go by Composite Score "
            "rank within each category. 'call' here predicts an admission OFFER, not a PI call.",
            "NCAT is officially the CAT overall scaled score divided by the maximum possible CAT score; this tool "
            "doesn't collect the scaled score, so NCAT is approximated as overall percentile / 100. NAR uses the "
            "exact published Tables 2A-2D.",
            "IIM Guwahati publishes no Composite Score cut-off. The threshold used here (reference_params.yaml -> "
            "composite_offer_cutoff) is a PLACEHOLDER, not backed by historical data.",
        ]
        if not cutoff_passed:
            warnings.append("Candidate did not meet Stage 1; no offer is possible regardless of the Composite Score.")

        return ScoreResult(
            college=self.name,
            eligible=eligible,
            eligibility_reasons=eligibility_reasons,
            cutoff_passed=cutoff_passed,
            cutoff_reasons=cutoff_reasons,
            rating_scores={"A_Class10": A, "B_Class12": B, "C_Bachelor": C, "D_WorkEx": D, "NAR": nar, "NCAT": ncat},
            raw_composite=composite,
            call=call,
            call_reasons=call_reasons,
            call_metric="Composite Score (0.65 NCAT + 0.35 NAR, approx.)",
            call_metric_value=composite,
            call_threshold=call_threshold,
            params_used=params,
            mode=mode,
            warnings=warnings,
        )

    def _predict_offer(
        self,
        eligible: bool,
        cutoff_passed: bool,
        composite: float,
        candidate: CandidateInput,
        params: Dict[str, Any],
    ) -> Tuple[bool, List[str], Optional[float]]:
        if not eligible:
            return False, ["Candidate is not eligible (see eligibility_reasons); no offer predicted."], None
        if not cutoff_passed:
            return False, ["Candidate did not meet Stage 1 (see cutoff_reasons); no offer predicted."], None

        row_label = "PWD" if candidate.pwd else candidate.category
        threshold = params["composite_offer_cutoff"][row_label]
        call = composite >= threshold
        verb = "meets" if call else "is below"
        return call, [
            f"Composite Score {composite:.4f} {verb} the placeholder offer cutoff of {threshold} "
            f"for category {row_label} (no PI in IIM Guwahati's process)."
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
            {"name": "ug_pct", "type": "float", "required": True, "description": "Bachelor's aggregate percentage (0-100)."},
            {"name": "category", "type": "enum", "required": True, "options": categories, "description": "Reservation category."},
            {"name": "pwd", "type": "bool", "required": False, "description": "Person with disability status; uses the PwD columns for the candidate's category."},
            {"name": "cat_overall_percentile", "type": "float", "required": True, "description": "CAT overall percentile (0-100)."},
            {"name": "cat_varc_percentile", "type": "float", "required": True, "description": "CAT VARC sectional percentile (0-100)."},
            {"name": "cat_dilr_percentile", "type": "float", "required": True, "description": "CAT DILR sectional percentile (0-100)."},
            {"name": "cat_qa_percentile", "type": "float", "required": True, "description": "CAT QA sectional percentile (0-100)."},
            {"name": "cat_varc_raw_score", "type": "float", "required": True, "description": "CAT VARC raw score (must be > 0)."},
            {"name": "cat_dilr_raw_score", "type": "float", "required": True, "description": "CAT DILR raw score (must be > 0)."},
            {"name": "cat_qa_raw_score", "type": "float", "required": True, "description": "CAT QA raw score (must be > 0)."},
            {"name": "tenth_pct", "type": "float", "required": True, "description": "Class 10 percentage (0-100)."},
            {"name": "twelfth_pct", "type": "float", "required": True, "description": "Class 12 percentage (0-100)."},
            {"name": "work_ex_months", "type": "float", "required": True, "description": "Work experience in months."},
        ]


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
