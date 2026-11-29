"""IIM Shillong call prediction — PGP 2025-27, CAT-2024.

Scope: eligibility + Phase 1 call prediction (shortlisting for the Personal
Interview) ONLY, via the official composite score (65% CAT percentile + 35%
NARS). Phase 2 (final merit list: ARS/Gender/PI/CAT) determines FINAL
SELECTION, after the PI — out of scope, and not implemented.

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


@register_college("iimshillong")
class IIMShillongModel(CollegeModel):
    """Eligibility + call (PI shortlisting) prediction for IIM Shillong."""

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
    # Preliminary screening: Table 1 minimum SECTIONAL percentiles
    # ------------------------------------------------------------------
    def _row_label(self, candidate: CandidateInput) -> str:
        # A PwD (DA) candidate uses the PWD row regardless of reservation category.
        return "PWD" if candidate.pwd else candidate.category

    def check_cutoffs(self, candidate: CandidateInput) -> Tuple[bool, List[str]]:
        row_label = self._row_label(candidate)
        row = self.config["stage1_cutoffs"][row_label]
        reasons: List[str] = []

        checks = [
            ("VARC", candidate.cat_varc_percentile, row["varc"]),
            ("DILR", candidate.cat_dilr_percentile, row["dilr"]),
            ("QA", candidate.cat_qa_percentile, row["qa"]),
        ]
        passed = True
        for label, actual, required in checks:
            if actual < required:
                passed = False
                reasons.append(f"{label} percentile {actual} is below the minimum of {required}.")
            else:
                reasons.append(f"{label} percentile {actual} meets the minimum of {required}.")

        if passed:
            reasons.append(f"All minimum sectional CAT-2024 percentiles met (category: {row_label}).")
        else:
            reasons.append(
                "Candidate does not meet the minimum sectional CAT-2024 percentiles; not considered for "
                "PI shortlisting."
            )
        return passed, reasons

    # ------------------------------------------------------------------
    # Reference parameters
    # ------------------------------------------------------------------
    def load_reference_params(self) -> Dict[str, Any]:
        """Load the ASSUMPTION-labelled parameters from reference_params.yaml."""
        raw = _load_yaml(self._reference_params_path)
        return {
            "mode": "reference",
            "avg_top50_ARS": raw["avg_top50_ARS"],
            "composite_call_cutoff": dict(raw["composite_call_cutoff"]),
        }

    # ------------------------------------------------------------------
    # ARS building blocks (Tables 2-3)
    # ------------------------------------------------------------------
    def _class10_score(self, pct: float) -> float:
        return range_band_score(pct, self.config["class10_bands"])

    def _class12_score(self, pct: float, stream: str) -> float:
        return range_band_score(pct, self.config["class12_bands"][stream])

    def _work_ex_score(self, months: float) -> float:
        return range_band_score(months, self.config["work_experience_bands"])

    # ------------------------------------------------------------------
    # compute_score: eligibility + cutoffs + composite + call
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

        weights = self.config["composite_weights"]
        stream_assumed = candidate.twelfth_stream is None
        stream = candidate.twelfth_stream or self.config["default_twelfth_stream"]

        A = self._class10_score(candidate.tenth_pct)
        B = self._class12_score(candidate.twelfth_pct, stream)
        C = self._work_ex_score(candidate.work_ex_months)
        ars = A + B + C
        nars = ars / params["avg_top50_ARS"]
        composite = (
            weights["cat_percentile_weight"] * (candidate.cat_overall_percentile / 100.0)
            + weights["nars_weight"] * nars
        )

        eligible, eligibility_reasons = self.check_basic_eligibility(candidate)
        cutoff_passed, cutoff_reasons = self.check_cutoffs(candidate)
        call, call_reasons, call_threshold = self._predict_call(eligible, cutoff_passed, composite, candidate, params)

        warnings: List[str] = [
            "IIM Shillong's Phase 2 (final merit list: ARS 10%, Gender 10%, PI 40%, CAT 40%) determines "
            "FINAL SELECTION, after the PI — not the call itself. This predictor only checks eligibility, "
            "the minimum sectional CAT percentiles, and the Phase 1 composite score.",
            f"NARS divides ARS by the average top-50 ARS in the applicant pool, which IIM Shillong does not "
            f"publish; an assumed value of {params['avg_top50_ARS']} (reference_params.yaml -> avg_top50_ARS) "
            "is used.",
            "IIM Shillong shortlists a fixed number of candidates split by category, then proportionally by "
            "academic discipline and gender, ranking by composite within each group — this needs whole-pool "
            "data. The call here instead compares the composite to a PLACEHOLDER per-category threshold "
            "(reference_params.yaml -> composite_call_cutoff), not published by IIM Shillong.",
        ]
        if stream_assumed:
            warnings.append(
                f"twelfth_stream not supplied; Class XII marks were banded using the '{stream}' stream table. "
                "Arts-stream candidates should supply twelfth_stream='Arts' (more lenient bands)."
            )
        if not cutoff_passed:
            warnings.append(
                "Candidate did not meet the minimum sectional percentiles; no call is possible regardless of "
                "the composite score."
            )

        return ScoreResult(
            college=self.name,
            eligible=eligible,
            eligibility_reasons=eligibility_reasons,
            cutoff_passed=cutoff_passed,
            cutoff_reasons=cutoff_reasons,
            rating_scores={"A_Class10": A, "B_Class12": B, "C_WorkEx": C, "ARS": ars, "NARS": nars},
            raw_composite=composite,
            call=call,
            call_reasons=call_reasons,
            call_metric="Composite Score (65% CAT + 35% NARS)",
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
        reasons: List[str] = []

        if not eligible:
            reasons.append("Candidate is not eligible (see eligibility_reasons); no call predicted.")
            return False, reasons, None
        if not cutoff_passed:
            reasons.append(
                "Candidate did not meet the minimum sectional CAT-2024 percentiles (see cutoff_reasons); "
                "no call predicted."
            )
            return False, reasons, None

        row_label = self._row_label(candidate)
        threshold = params["composite_call_cutoff"][row_label]
        call = composite >= threshold
        if call:
            reasons.append(
                f"Composite score {composite:.4f} meets the placeholder call cutoff of {threshold} for "
                f"category {row_label}."
            )
        else:
            reasons.append(
                f"Composite score {composite:.4f} is below the placeholder call cutoff of {threshold} for "
                f"category {row_label}."
            )
        return call, reasons, threshold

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
        streams = list(self.config["class12_bands"].keys())
        return [
            {"name": "ug_pct", "type": "float", "required": True, "description": "UG aggregate percentage (0-100)."},
            {"name": "category", "type": "enum", "required": True, "options": categories, "description": "Reservation category (GENERAL and NC_OBC both map to IIM Shillong's 'OTHERS')."},
            {"name": "pwd", "type": "bool", "required": False, "description": "Differently abled (DA) status; overrides the category row with the DA row."},
            {"name": "cat_overall_percentile", "type": "float", "required": True, "description": "CAT overall percentile (0-100); 65% of the composite."},
            {"name": "cat_varc_percentile", "type": "float", "required": True, "description": "CAT VARC sectional percentile (0-100)."},
            {"name": "cat_dilr_percentile", "type": "float", "required": True, "description": "CAT DILR sectional percentile (0-100)."},
            {"name": "cat_qa_percentile", "type": "float", "required": True, "description": "CAT QA sectional percentile (0-100)."},
            {"name": "tenth_pct", "type": "float", "required": True, "description": "Class X percentage (0-100)."},
            {"name": "twelfth_pct", "type": "float", "required": True, "description": "Class XII percentage (0-100)."},
            {"name": "twelfth_stream", "type": "enum", "required": False, "options": streams, "description": "Class XII stream; Arts uses more lenient bands. Defaults to Science."},
            {"name": "work_ex_months", "type": "float", "required": True, "description": "Full-time work experience in months (score peaks at 24-30 months)."},
        ]


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
