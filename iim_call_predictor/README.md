# iim_call_predictor

Predicts IIM shortlisting calls from a candidate's academics and CAT
percentiles. Currently implements twenty colleges:

- **IIM Ahmedabad** (PGP 2027-29, CAT-2026) — full score calculation (AR /
  NCS) + CAT cutoff check + call prediction.
- **IIM Mumbai** (MBA 2026-2028, CAT-2025) — eligibility + CAT percentile
  cutoff check + call prediction only (no AR/APWE score — see below).
- **IIM Calcutta** (MBA 2026-28, CAT-2025) — eligibility + CAT percentile
  cutoff check (incl. non-negative section raw scores) + a composite-score
  call prediction (CAT term + Class 10/12 + gender diversity — see below).
- **IIM Bangalore** (PGP 2026-28, CAT-2025) — eligibility + CAT percentile
  cutoff check (incl. strictly positive section raw scores) + a pre-PI
  composite-score call prediction (CAT + board scores + work-ex + gender
  diversity — see below).
- **IIM Lucknow** (MBA Entrepreneurship & Innovation 2024-26, CAT-2023) —
  eligibility + CAT percentile cutoff check + a Stage 1b composite-score
  call prediction (CAT + Class 12 + graduation + work-ex + gender
  diversity — see below). CAT track only (GMAT not supported).
- **IIM Shillong** (PGP 2025-27, CAT-2024) — eligibility + minimum
  sectional percentile check + a Phase 1 composite-score call prediction
  (65% CAT percentile + 35% NARS from Class X/XII/work-ex — see below).
- **IIM Rohtak** (PGP 2026-28, CAT-2025) — eligibility + minimum overall
  CAT percentile check; call is overall-percentile only (see below).
- **IIM Raipur** (MBA 2026-28, CAT-2025) — graduation eligibility (60% for
  GEN/EWS/NC-OBC) + overall-percentile call vs. last cycle's official
  GD/PI cutoffs (see below).
- **IIM Tiruchirappalli** (PGPM 2026-28, CAT-2025) — eligibility + published
  overall & sectional CAT cut-off table for PI/WAT shortlisting (see below).
- **IIM Udaipur** (MBA 2026-28, CAT-2025) — eligibility + published Step 1
  overall & sectional CAT cut-offs; call is overall-percentile (see below).
- **IIM Kashipur** (MBA 2026-28, CAT-2025) — eligibility + Stage 1 overall &
  sectional CAT cut-off table for PI shortlisting (see below).
- **IIM Nagpur** (MBA 2026-28, CAT-2025) — eligibility + Stage 1 overall &
  sectional CAT cut-offs + positive raw score in every section (see below).
- **IIM Visakhapatnam** (PGP 2026-28, CAT-2025) — eligibility + Phase 1
  first-shortlist cut-offs + an approximate Phase 2 pre-PI composite
  (CAT sections + boards + bachelor's + work-ex + gender — see below).
- **IIM Bodh Gaya** (MBA 2026-28, CAT-2025, CAP 2026) — eligibility + CAP
  overall & sectional CAT cut-off table for PI shortlisting (see below).
- **IIM Amritsar** (MBA 2027-29, CAT-2026) — eligibility + Stage 1 cut-offs
  + an approximate pre-PI composite (CAT + boards + graduation + gender +
  work-ex — see below).
- **IIM Sambalpur** (MBA 2026-28, CAT-2025) — eligibility + Stage 1 overall
  percentile (with GENERAL relaxation) + the fully published Pre-PI Score
  out of 75 (see below).
- **IIM Sirmaur** (latest published: MBA 2026-28, CAT-2025, CAP 2026 —
  2027-29 not yet released) — eligibility + gender-split CAP overall &
  sectional cut-off table (see below).
- **IIM Jammu** (latest published: MBA 2026-28, CAT-2025 — 2027-29 not yet
  released) — eligibility + gender-split overall & sectional cut-off table
  (see below).
- **IIM Guwahati** (latest published: MBA 2026-28, CAT-2025 — 2027-29 not yet
  released) — **no PI**: eligibility + Stage 1 cut-offs + Composite Score
  (0.65 NCAT + 0.35 NAR) predicting an admission offer (see below).
- **IIM Indore** (latest published: PGP 2026-28, CAT-2025) — eligibility +
  Stage-I cut-offs + approximate Stage-II Composite Score vs the **official**
  minimum CS shortlisted for PI in 2026-28 (RTI data — see below).

Every college's output includes a `call` (`true`/`false`) field, but this is
always a **fixed-threshold rule**, never a probability/ML prediction. The
architecture is plug-in based so more IIMs can be added later without
touching shared code.

## Checking every college at once

`iim_call_predictor.predictor.predict_all_colleges(candidate_data: dict) -> dict`
runs every registered college's own eligibility/cutoff/call check for one
candidate and returns a single aggregated response:

```python
from iim_call_predictor.predictor import predict_all_colleges

predict_all_colleges({
    "tenth_pct": 92, "twelfth_pct": 88, "ug_pct": 75, "work_ex_months": 24,
    "gender": "Female", "category": "GENERAL", "cat_overall_percentile": 99.5,
    "cat_varc_percentile": 96, "cat_dilr_percentile": 96, "cat_qa_percentile": 96,
    "ug_discipline": "Engineering & Technology",
    "cat_varc_raw_score": 30, "cat_dilr_raw_score": 25, "cat_qa_raw_score": 28,
})
```

```json
{
  "success": true,
  "message": "Prediction generated successfully.",
  "data": {
    "eligible_colleges": [
      {"college_name": "IIM Ahmedabad", "city": "Ahmedabad", "predicted_call_probability": "High", "recommendation": "Safe"},
      {"college_name": "IIM Bangalore", "city": "Bangalore", "predicted_call_probability": "High", "recommendation": "Safe"},
      {"college_name": "IIM Calcutta", "city": "Kolkata", "predicted_call_probability": "High", "recommendation": "Safe"},
      {"college_name": "IIM Lucknow", "city": "Lucknow", "predicted_call_probability": "High", "recommendation": "Safe"},
      {"college_name": "IIM Mumbai", "city": "Mumbai", "predicted_call_probability": "High", "recommendation": "Safe"}
    ]
  }
}
```

Notes on this aggregated view:
- A college is **left out of `eligible_colleges`** if the candidate doesn't meet its basic eligibility (e.g. UG% too low) — there's no point predicting a call for a college they can't apply to. A college whose model needs fields the payload doesn't supply (e.g. calling IIMM-only fields against IIMA, or omitting IIMC/IIMB's CAT raw scores) is **skipped and noted under a top-level `warnings` list**, rather than erroring out.
- `predicted_call_probability` / `recommendation` (`High`/`Medium`/`Low` and `Safe`/`Moderate`/`Risky`) are a **deterministic bucketing** of each college's own call decision and how comfortably the candidate clears its threshold internally (≥2% margin → High/Safe, positive but <2% → Medium/Moderate, below threshold → Low/Risky; the raw threshold itself isn't exposed in the response, since it's on a different scale per college — IIMA: NCS ~0-1, IIMM: CAT overall percentile, IIMC/IIMB/IIML: composite score ~0-85/~0-100 — and so isn't meaningful to compare across colleges). A call of `true` against a threshold that hasn't been tuned yet also reads `Medium`/`Moderate`, since no real margin can be assessed — never a probability/ML model, just a labeled version of the same fixed-threshold logic.
- On invalid candidate input, the response is `{"success": false, "message": "...", "data": null}` instead.

Via the CLI (drop `--college` to check every college at once):

```bash
python -m iim_call_predictor.cli --input candidate.example.json
```

## IIM Ahmedabad

IIMA does not publish two numbers its formula needs to normalize scores:

- `avg_top50_AR` — the average raw Academic Rating of the top 50 applicants.
- `top1pct_avg_raw_composite` — the average raw composite score of the top 1%
  of applicants, per UG discipline.

By default the tool runs in **`reference` mode**, using placeholder values for
these from [`colleges/iima/reference_params.yaml`](colleges/iima/reference_params.yaml),
clearly labelled `ASSUMPTION - not official`. The resulting **Normalized
Composite Score (NCS) is therefore an estimate**, not an official score.

If you have a real candidate-pool CSV, run in **`pool` mode** instead: the
tool derives both numbers from that data. No synthetic or fabricated
candidate data ships with this project — pool mode only ever uses data you
supply.

`ScoreResult.call` predicts whether the candidate gets an AWT/PI call: they
must be **eligible**, meet the **CAT-2026 cutoffs**, and have an **NCS at or
above an approximate, per-category cutoff**:

| Category      | NCS call cutoff |
|---------------|-----------------|
| GENERAL / EWS | 0.92            |
| NC-OBC        | 0.88            |
| SC            | 0.80            |
| ST            | 0.80            |

These thresholds are rough working figures, **not officially published by
IIMA**, and live in [`colleges/iima/reference_params.yaml`](colleges/iima/reference_params.yaml)
(`ncs_call_cutoff`) — edit that file to tune them.

### Candidate input (IIMA)

See [`candidate.example.json`](../candidate.example.json). Required:
`tenth_pct`, `twelfth_pct`, `ug_pct`, `work_ex_months`, `gender`, `category`,
`cat_overall_percentile`, `cat_varc_percentile`, `cat_dilr_percentile`,
`cat_qa_percentile`, `ug_discipline`. Optional: `pwd` (defaults to `false`).

## IIM Mumbai

IIM Mumbai's own admission policy states that the Academic Performance &
Work Experience (APWE) score and the Personal Interview (PI) score are used
only in **Stage III, for final selection after the PI** — the PI *call*
itself (Stage II) is based on CAT-2025 percentiles only. Since this project
only predicts the call, **no AR/APWE score is computed for IIM Mumbai** —
`raw_ar`, `normalized_ar`, `raw_composite`, `ncs` and `discipline_used` are
all `null` in its `ScoreResult`.

IIMM's own policy publishes only a Stage I **minimum** CAT percentile table
(overall + VARC/DILR/QA per category, with a separate row for PwD candidates
that overrides their reservation-category row) — see
[`colleges/iimm/config.yaml`](colleges/iimm/config.yaml). It explicitly
states the actual Stage II (PI-shortlisting) cutoffs are usually **higher**
and vary by year depending on how many candidates are called, which it does
not publish in advance.

The `call` prediction itself uses an **externally estimated overall
CAT-2025 percentile range per category** — not published by IIM Mumbai —
from [`colleges/iimm/reference_params.yaml`](colleges/iimm/reference_params.yaml)
(`call_overall_percentile_range`). The midpoint of each range is the
go/no-go threshold:

| Category | Estimated overall percentile range | Midpoint used |
|----------|-------------------------------------|---------------|
| GENERAL  | 97-98                               | 97.5          |
| EWS      | 90-91                               | 90.5          |
| NC-OBC   | 92-93                               | 92.5          |
| SC       | 80-81                               | 80.5          |
| ST       | 68-69                               | 68.5          |

PwD candidates have no updated estimate yet, so they fall back to a
sectional check against the Stage I PWD minimums (`call_cutoff.PWD` in the
same file). Edit `reference_params.yaml` to tune any of these once better
figures are available; only `reference` mode is supported (no `pool` mode)
since there's no meaningful way to derive the undisclosed Stage II bar from
a plain candidate CSV.

### Candidate input (IIMM)

See [`candidate.iimm.example.json`](../candidate.iimm.example.json).
Required: `ug_pct`, `category`, `cat_overall_percentile`,
`cat_varc_percentile`, `cat_dilr_percentile`, `cat_qa_percentile`. Optional:
`pwd` (defaults to `false`) — when `true`, the PWD cutoff row is used
regardless of `category`. `category: "GENERAL"` represents IIMM's own
"OPEN" category label.

## IIM Calcutta

Unlike IIMM, IIM Calcutta's own policy states its Stage II PI/WAT call
**is** based on a published composite formula (Table 2): a CAT-score term
(56%) + Class 10 marks (10 pts, banded) + Class 12 marks (15 pts, banded) +
a gender-diversity bonus (+4 for female/transgender candidates) — so `call`
here uses that composite, not just CAT percentiles. IIMC's Table 4 (final
selection: PI, WAT, academic diversity, work experience) and Table 5
(academic diversity categories) apply only to Stage III, after the PI/WAT —
out of scope, and not implemented.

**Stage I** adds one thing beyond the usual percentile table: the policy
requires **non-negative raw scores in all three CAT sections** (not just
minimum percentiles) to be considered further — enforced via three new
required fields, `cat_varc_raw_score`, `cat_dilr_raw_score`,
`cat_qa_raw_score`.

**Stage II's CAT term** is officially `(candidate's CAT scaled score / max
possible scaled score) * 56`. IIM Calcutta doesn't publish either number,
and this tool doesn't collect a raw scaled score, so the CAT term is
approximated as `(cat_overall_percentile / 100) * 56` — flagged as a rough
proxy (a percentile isn't the same statistic as a scaled-score ratio), not
the official calculation.

**The Stage II composite cutoff** is explicitly "decided... at the sole
discretion of the Institute" and not published. `call` uses the midpoint of
an **externally estimated composite-score range per category** (2026-28,
not published by IIM Calcutta) from
[`colleges/iimc/reference_params.yaml`](colleges/iimc/reference_params.yaml)
(`composite_call_range`):

| Category | Estimated composite range | Midpoint used |
|----------|----------------------------|---------------|
| GENERAL  | 50-56                      | 53.0          |
| EWS      | 47-50                      | 48.5          |
| NC-OBC   | 43-49                      | 46.0          |
| SC       | 38-43                      | 40.5          |
| ST       | 33-36                      | 34.5          |

PwD candidates have no updated estimate yet, so they fall back to a cutoff
of 0 (no additional bar beyond Stage I) — `composite_call_cutoff_pwd_fallback`
in the same file. Edit `reference_params.yaml` to tune any of these once
better figures are available; only `reference` mode is supported (no `pool`
mode).

### Candidate input (IIMC)

Required: `ug_pct`, `category`, `cat_overall_percentile`,
`cat_varc_percentile`, `cat_dilr_percentile`, `cat_qa_percentile`,
`cat_varc_raw_score`, `cat_dilr_raw_score`, `cat_qa_raw_score`, `tenth_pct`,
`twelfth_pct`, `gender`. Optional: `pwd` (defaults to `false`) — when
`true`, the PWD cutoff row is used regardless of `category`. `category:
"GENERAL"` represents IIMC's own "OPEN" category label.

## IIM Bangalore

Like IIMC, IIM Bangalore's own Admission Procedure states the Stage II
PI/WAT call **is** determined by a published composite — the "pre-PI
score" — out of 100: CAT (55, split VARC 19/DILR 21/QA 15) + 10th board
(10) + 12th board (10) + Bachelor's degree (10) + work experience (10,
capped at full credit for ≥36 months) + gender-diversity bonus (5). The
post-PI composite (PI=40, WAT=10, CAT=25, re-weighted board/work-ex) that
determines **final selection**, after the PI/WAT, is out of scope — as are
the COVID-era missing-10th/12th-score re-weighting rule and the
"automatic top-10 qualifier" rule (by total CAT score / adjusted bachelor's
score / professional-course score), both of which need whole-applicant-pool
ranking data this single-candidate tool doesn't have.

**Stage I** requires a **strictly positive** (`> 0`, not merely
non-negative like IIMC) raw score in every CAT section, alongside the
usual percentile table — IIM Bangalore's own numbers, distinct from
IIMM/IIMC's (including its own PwD row: 50/50/50/60).

**The pre-PI composite's official formula** standardizes every component
via a population z-score — `max(0, min(wt, wt/2 + ((val-mean)/sd)*wt/6))` —
against a mean/SD IIM Bangalore doesn't publish. Since this tool doesn't
collect a candidate pool by default, each z-scored component (CAT
sections, 10th, 12th, Bachelor's) is approximated as `(value / 100) *
weight` instead — a rough linear proxy, not the official calculation. Work
experience is **not** approximated — it uses the exact published formula
(`weight * months/36` for `0 < months < 36`, full weight for `months >=
36`).

**The pre-PI composite cutoff** used to call candidates for Stage II is
not published ("a certain number of candidates from each category are
selected"), so `call` uses an **externally estimated, user-supplied
per-category cutoff** from
[`colleges/iimb/reference_params.yaml`](colleges/iimb/reference_params.yaml)
(`pre_pi_call_cutoff`): GENERAL 52.5, EWS 42.0, NC-OBC 43.5, SC 37.5,
ST 28.5, PWD 30.0 — not published by IIM Bangalore. Edit that file to tune
these as better figures become available; only `reference` mode is
supported (no `pool` mode).

This document (2026-28 cycle) is explicitly used as-is for the 2027 (CAT-2026)
cycle too, per your instruction — IIM Bangalore's own disclaimer notes it
may change its process for future cycles without notice.

### Candidate input (IIMB)

Required: `ug_pct`, `category`, `cat_overall_percentile`,
`cat_varc_percentile`, `cat_dilr_percentile`, `cat_qa_percentile`,
`cat_varc_raw_score`, `cat_dilr_raw_score`, `cat_qa_raw_score`, `tenth_pct`,
`twelfth_pct`, `work_ex_months`, `gender`. Optional: `pwd` (defaults to
`false`) — when `true`, the PWD cutoff row is used regardless of
`category`. Candidates whose only qualification is a completed
CA/CS/ICWA/FIAI professional degree (no bachelor's) should supply their
professional-course aggregate percentage as `ug_pct`.

## IIM Lucknow

IIM Lucknow's MBA (Entrepreneurship & Innovation) programme also accepts a
valid **GMAT** score as an alternative to CAT — **only the CAT track is
implemented**; this tool has no GMAT input fields. Like IIMC/IIMB, the
Stage 1b composite **is** what determines the PI/Business-Plan call: CAT
(45) + Class 12 (20) + Graduation (25) + work experience (5, exact
published formula: `min{(months-6)*0.5, 5}` for `months > 6`) +
gender-diversity bonus (5, **Female only** — this policy's own wording is
narrower than the other colleges here, which also credit "Other"). Stage 2
(Business Plan 40% + Interview 60%, 18/60 interview pass mark) determines
**final selection**, after the PI, and is out of scope.

**Two Stage 1b components rely on unpublished applicant-pool statistics**
and are approximated:
- CAT term: officially `(candidate's score / highest CAT score in the
  pool) * 45`, approximated as `(cat_overall_percentile / 100) * 45`.
- Class 12 (12M): officially based on the candidate's Class 12 *percentile
  within the applicant pool* (by board and discipline) — not their raw
  percentage — via `[{max(P,80)-80}/20] * 20`. Approximated by treating
  the raw `twelfth_pct` as if it were already that pool percentile:
  `clamp(twelfth_pct - 80, 0, 20)`.
- Graduation (GM): officially a population z-score by academic discipline;
  approximated as `(ug_pct / 100) * 25`, ignoring the discipline split.

**The Stage 1b composite cutoff** is not published, so `call` uses an
**externally estimated, user-supplied per-category cutoff** from
[`colleges/iiml/reference_params.yaml`](colleges/iiml/reference_params.yaml)
(`pre_pi_call_cutoff`): GENERAL 52, EWS 39, NC-OBC 37.5, SC 30, ST 21.5,
PWD 12 (the source explicitly flags the PWD figure as low-confidence) —
not published by IIM Lucknow. Edit that file to tune these; only
`reference` mode is supported (no `pool` mode).

### Candidate input (IIML)

Required: `ug_pct`, `category`, `cat_overall_percentile`,
`cat_varc_percentile`, `cat_dilr_percentile`, `cat_qa_percentile`,
`twelfth_pct`, `work_ex_months`, `gender`. Note: `tenth_pct` is **not**
needed — unlike every other college here, IIML's composite has no 10th-board
component. Optional: `pwd` (defaults to `false`) — when `true`, the PWD
cutoff row is used regardless of `category`.

## IIM Shillong

IIM Shillong's Phase 1 (PI shortlisting) is driven by an official
composite: `0.65 * (cat_overall_percentile / 100) + 0.35 * NARS`, where
`NARS = ARS / avg_top50_ARS` and `ARS = A + B + C`:

- **A** — Class X bands (Table 2): <65 → 0, 65 → 1, 70 → 2, 75 → 4, 80 → 5, 85 → 8, 90 → 9, 95+ → 10.
- **B** — Class XII bands, per stream. Science/Commerce use the Class X
  bands; Arts is more lenient (<60 → 0 … 90+ → 10). Supply the new optional
  `twelfth_stream` field (`Science`/`Commerce`/`Arts`); when omitted,
  Science is assumed and a warning is added.
- **C** — Work experience (Table 3), **non-monotonic**: <12 → 0, 12 → 8,
  18 → 12, 24-30 → 14 (peak), 30 → 10, 36 → 6, 42 → 2, 48+ → 0.

**Preliminary screening** (Table 1) has **sectional minimums only** (no
overall minimum): OTHERS/EWS 75, SC 60, ST 50, DA 50. The policy has no
NC-OBC row (it groups candidates as EWS/ST/SC/OTHERS), so GENERAL and
NC_OBC both use the OTHERS row. Gender and UG discipline are not used in the
Phase 1 composite (only for quota sub-grouping), so they're not required.

**Two gaps are filled with assumptions** in
[`colleges/iimshillong/reference_params.yaml`](colleges/iimshillong/reference_params.yaml):
- `avg_top50_ARS` = 34 (the maximum possible ARS; the top 50 of a large pool
  are almost certainly at or near it).
- `composite_call_cutoff` — IIM Shillong doesn't use a single cutoff; it
  shortlists a fixed count split by category (EWS 10% / ST 7.5% / SC 15% /
  OT 67.5%, 5% DA), then proportionally by academic discipline and gender.
  That needs whole-pool data, so `call` compares the composite (0-1 scale)
  to **placeholder** per-category thresholds: GENERAL 0.85, NC_OBC 0.85,
  EWS 0.77, SC 0.65, ST 0.55, PWD 0.55. Replace these with real estimates.

Phase 2 (final merit list: ARS 10% + Gender 10% + PI 40% + CAT 40%, with
Table 7 minimum PI scores) is out of scope.

### Candidate input (IIM Shillong)

See [`candidate.iimshillong.example.json`](../candidate.iimshillong.example.json).
Required: `ug_pct`, `category`, `cat_overall_percentile`,
`cat_varc_percentile`, `cat_dilr_percentile`, `cat_qa_percentile`,
`tenth_pct`, `twelfth_pct`, `work_ex_months`. Optional: `twelfth_stream`
(defaults to `Science`), `pwd` (defaults to `false`).

## IIM Rohtak

IIM Rohtak's only published PI-shortlisting rule is a **minimum overall
CAT-2025 percentile** (Table 1) — no sectional minimums and no pre-PI
composite. DAP (PwD) candidates have their own row **per category**:

| Category | Minimum | DAP minimum |
|----------|---------|-------------|
| GENERAL  | 97      | 87          |
| EWS      | 93      | 83          |
| NC-OBC   | 83      | 73          |
| SC       | 60      | 50          |
| ST       | 50      | 40          |

The policy says meeting the minimum "does not ensure" a PI call, but
publishes no higher bar, so the call threshold
([`colleges/iimrohtak/reference_params.yaml`](colleges/iimrohtak/reference_params.yaml),
`call_overall_percentile`) **defaults to the same Table 1 values** — raise
them if better estimates become available. Stage III (CAT 60% + PI 20% +
academic/gender diversity 20%) is final selection after the PI and is out
of scope.

### Candidate input (IIM Rohtak)

See [`candidate.iimrohtak.example.json`](../candidate.iimrohtak.example.json).
Required: `ug_pct`, `category`, `cat_overall_percentile` (plus the
sectional percentiles the shared schema always requires). Optional: `pwd`.

## IIM Raipur

Built from IIM Raipur's public policy page
(https://iimraipur.ac.in/admission-policy-4/) and its official MBA 2025
cutoff notice. The policy page only describes the 150-mark **final** score
(post-PI, out of scope); PI shortlisting runs through the Joint Admission
Process (JAP 2026), whose policy page was unavailable when this was built.

- **Eligibility** (Table 1, official): graduation ≥ 60% for
  GENERAL/EWS/NC-OBC, 50% SC, 45% ST, 45% PwD — stricter than other colleges.
- **Call**: overall CAT percentile vs. IIM Raipur's **official CAT-2024 GD/PI
  cutoffs** from the previous cycle, used as the CAT-2025 estimate
  ([`colleges/iimraipur/reference_params.yaml`](colleges/iimraipur/reference_params.yaml)):

  | Category | Cutoff | PwD cutoff |
  |----------|--------|------------|
  | GENERAL  | 96.00  | 48.68      |
  | EWS      | 90.02  | 54.96      |
  | NC-OBC   | 86.84  | 47.19      |
  | SC       | 65.05  | 57.01      |
  | ST       | 56.69  | 72.68      |

  A PwD candidate is compared against the **lower** of their category and
  PwD rows (PwD is a horizontal reservation; ST-PwD is published higher
  than ST).

### Candidate input (IIM Raipur)

See [`candidate.iimraipur.example.json`](../candidate.iimraipur.example.json).
Required: `ug_pct`, `category`, `cat_overall_percentile` (plus the
sectional percentiles the shared schema always requires). Optional: `pwd`.

## IIM Tiruchirappalli

Built from IIM Tiruchirappalli's public PGPM criteria page
(https://www.iimtrichy.ac.in/en/pgpm-admin-criteria, PGPM 2026-28, JAP 2026).
PI/WAT shortlisting uses a published CAT-2025 cut-off table — overall
**and** every section must be met; DAP (PwD) uses its own row:

| Category | VARC / DILR / QA | Overall |
|----------|------------------|---------|
| GENERAL  | 75               | 95.25   |
| EWS      | 60               | 89      |
| NC-OBC   | 60               | 88.5    |
| SC       | 45               | 75      |
| ST       | 25               | 44      |
| DAP      | 25               | 30      |

The page calls this "necessary but not sufficient", but IIM
Tiruchirappalli's own 2026-28 merit-offer report shows the lowest offered
CAT percentile per category sitting at these cut-offs (GEN 95.25, EWS 89.21,
NC-OBC 88.53, SC 75.15), so the call threshold
([`colleges/iimtrichy/reference_params.yaml`](colleges/iimtrichy/reference_params.yaml))
defaults to the published overall cut-off. Eligibility uses the CAT
baseline (50%, 45% SC/ST/PwD) since the page doesn't restate one. The
final-admission composite (CAT 52%, PI 20%, work-ex 10%, 10th 2%, 12th 3%,
UG 5%, gender 6%, academic diversity 2%) is post-PI and out of scope.

### Candidate input (IIM Tiruchirappalli)

See [`candidate.iimtrichy.example.json`](../candidate.iimtrichy.example.json).
Required: `ug_pct`, `category`, `cat_overall_percentile`,
`cat_varc_percentile`, `cat_dilr_percentile`, `cat_qa_percentile`.
Optional: `pwd`.

## IIM Udaipur

Built from IIM Udaipur's public MBA admission policy
(https://mba.iimu.ac.in/admissions/, 16th batch 2026-28). Three steps:

1. **Step 1** — CAT-2025 cut-offs (overall **and** every section) to be
   invited to register; DAP (PwD) uses its own row:

   | Category | VARC | DILR | QA | Overall |
   |----------|------|------|----|---------|
   | GENERAL  | 75   | 75   | 75 | 94      |
   | EWS      | 55   | 55   | 55 | 81      |
   | NC-OBC   | 52   | 52   | 52 | 81      |
   | SC       | 45   | 45   | 45 | 66      |
   | ST       | 25   | 25   | 30 | 42      |
   | DAP      | 25   | 25   | 30 | 42      |

2. **Step 2** — PI shortlist from CAT score + profile (Class 10/12,
   graduation, work-ex, gender diversity). **No formula or cut-off is
   published**, so the call threshold
   ([`colleges/iimudaipur/reference_params.yaml`](colleges/iimudaipur/reference_params.yaml))
   defaults to the Step 1 overall percentile — the real bar is likely higher.
3. **Step 3** — final merit list (normalised CAT score 55%, PI 25%, profile
   20%) — post-PI, out of scope.

Eligibility uses the CAT baseline (50%, 45% SC/ST/PwD) since the page
doesn't restate one.

### Candidate input (IIM Udaipur)

See [`candidate.iimudaipur.example.json`](../candidate.iimudaipur.example.json).
Required: `ug_pct`, `category`, `cat_overall_percentile`,
`cat_varc_percentile`, `cat_dilr_percentile`, `cat_qa_percentile`.
Optional: `pwd`.

## IIM Kashipur

Built from IIM Kashipur's MBA admission page
(https://www.iimkashipur.ac.in/academics/mba/mba-admission) and its
2026-28 domestic admission policy PDF. **Stage 1** (PI shortlisting) is the
Table 1 cut-off check — overall **and** every section (`>=`); PwD uses its
own row:

| Category | VARC | DILR | QA | Overall |
|----------|------|------|----|---------|
| GENERAL  | 75   | 75   | 75 | 95      |
| EWS      | 55   | 55   | 55 | 81      |
| NC-OBC   | 52   | 52   | 52 | 81      |
| SC       | 45   | 45   | 45 | 66      |
| ST       | 25   | 25   | 30 | 42      |
| PwD      | 25   | 25   | 30 | 42      |

These are the **CAT-2024** figures; the policy says 2026-28 cut-offs will be
updated per JAP 2026 guidelines — update
[`colleges/iimkashipur/config.yaml`](colleges/iimkashipur/config.yaml) (and
`reference_params.yaml`, whose call threshold defaults to the overall
cut-off) when they're out. Eligibility is "the same as CAT" (50%, 45%
SC/ST/PwD). Stage 2/3 (PI 25 + a 75-mark shortlist total: CAT 41, Class X 2,
Class XII 2, graduation 5, CA/CS/ICWA 2, work-ex 15, academic diversity 2,
female/transgender 6) is the post-PI merit list and out of scope.

### Candidate input (IIM Kashipur)

See [`candidate.iimkashipur.example.json`](../candidate.iimkashipur.example.json).
Required: `ug_pct`, `category`, `cat_overall_percentile`,
`cat_varc_percentile`, `cat_dilr_percentile`, `cat_qa_percentile`.
Optional: `pwd`.

## IIM Nagpur

Built from IIM Nagpur's public admission policy
(https://www.iimnagpur.ac.in/admissions/mba/admissions-policy/, MBA 2026-28).

- **Stage 1** — Table 2 CAT-2025 cut-offs (overall **and** every section),
  plus **a positive (> 0) raw score in every CAT section** (so
  `cat_*_raw_score` are required, as for IIMB); DAP (PwD) uses its own row:

  | Category | VARC | DILR | QA | Overall |
  |----------|------|------|----|---------|
  | GENERAL  | 70   | 70   | 70 | 95      |
  | EWS      | 55   | 55   | 55 | 85      |
  | NC-OBC   | 55   | 55   | 55 | 85      |
  | SC       | 40   | 40   | 40 | 65      |
  | ST       | 30   | 30   | 30 | 40      |
  | DAP      | 25   | 25   | 25 | 40      |

  (The admissions FAQ page lists DAP QA as 30; the policy page's 25 is used.)
- **Stage 2** — PI shortlist from CAT score + profile; **no formula or
  cut-off published**, so the call threshold
  ([`colleges/iimnagpur/reference_params.yaml`](colleges/iimnagpur/reference_params.yaml))
  defaults to the Stage 1 overall percentile — the real bar is likely higher.
- **Stage 3** — Final Score (CAT 45%, PI 25%, academics 6%, work-ex 9%,
  academic diversity 5%, gender diversity 10%) — post-PI, out of scope.

Eligibility uses the CAT baseline (50%, 45% SC/ST/PwD) since the page
doesn't restate one.

### Candidate input (IIM Nagpur)

See [`candidate.iimnagpur.example.json`](../candidate.iimnagpur.example.json).
Required: `ug_pct`, `category`, `cat_overall_percentile`,
`cat_varc_percentile`, `cat_dilr_percentile`, `cat_qa_percentile`,
`cat_varc_raw_score`, `cat_dilr_raw_score`, `cat_qa_raw_score`.
Optional: `pwd`.

## IIM Visakhapatnam

Built from IIM Visakhapatnam's public admission process page
(https://www.iimv.ac.in/programs/pgp/admissions/pgp-adms-adm-prcs-crtra,
PGP 2026-28). Similar in shape to IIMB:

- **Eligibility** (official): bachelor's (or CA/CS/ICWA/FIAI) ≥ 50%, 45% for
  SC/ST/PwD.
- **Phase 1** — first shortlist: Table 1 minimum percentiles (overall **and**
  every section) plus **a positive (> 0) raw score in every section**:

  | Category | VARC | DILR | QA | Overall |
  |----------|------|------|----|---------|
  | GENERAL  | 70   | 70   | 70 | 82      |
  | EWS      | 63   | 63   | 63 | 72      |
  | NC-OBC   | 63   | 63   | 63 | 72      |
  | SC       | 40   | 40   | 40 | 50      |
  | ST       | 30   | 30   | 30 | 40      |
  | PwD      | 30   | 30   | 30 | 40      |

- **Phase 2** — the PI call comes from a pre-PI composite out of 100: VARC 18
  + DILR 14 + QA 18 + 10th 10 + 12th 10 + bachelor's 10 + work-ex 10 +
  gender (female/transgender) 10. The official formula standardizes CAT,
  boards and bachelor's against the first-shortlist pool (boards also
  divided by each board's 90th-percentile score); those statistics aren't
  published, so each is approximated as `(value / 100) * weight`. Work-ex
  uses the exact published formula (0 below 12 months, ramps 2.5→10 to 24
  months, 10 up to 36, ramps down to 2.5 at 48, 2.5 beyond).
- **Call cutoff** — not published. `pre_pi_call_cutoff` in
  [`colleges/iimv/reference_params.yaml`](colleges/iimv/reference_params.yaml)
  holds **placeholders** (GENERAL 65, EWS 58, NC-OBC 58, SC 48, ST 40,
  PwD 40) — replace with real estimates.
- **Phase 3** (PI 48 + CAT 25 + academics/diversity/work-ex) and the
  PI-sharing rule with IIMB/IIMK/IIML/IIMI are post-call and out of scope.

### Candidate input (IIM Visakhapatnam)

See [`candidate.iimv.example.json`](../candidate.iimv.example.json).
Required: `ug_pct`, `category`, CAT overall + sectional percentiles,
`cat_varc_raw_score`, `cat_dilr_raw_score`, `cat_qa_raw_score`, `tenth_pct`,
`twelfth_pct`, `work_ex_months`, `gender`. Optional: `pwd`.

## IIM Bodh Gaya

Built from IIM Bodh Gaya's "MBA Admission Policy 2026-28 Batch" PDF. PI
shortlisting runs through **CAP 2026** (common PI with IIM Jammu and IIM
Sirmaur) on a cut-off table — overall **and** every section; PwD uses its
own row:

| Category | VARC | DILR | QA | Overall |
|----------|------|------|----|---------|
| GENERAL  | 75   | 75   | 75 | 95      |
| EWS      | 55   | 55   | 55 | 81      |
| NC-OBC   | 52   | 52   | 52 | 81      |
| SC       | 45   | 45   | 45 | 66      |
| ST       | 25   | 25   | 30 | 42      |
| PwD      | 25   | 25   | 30 | 42      |

The table is published "for reference only" and will be finalized after the
CAT 2025 result — update
[`colleges/iimbodhgaya/config.yaml`](colleges/iimbodhgaya/config.yaml) and
`reference_params.yaml` (call threshold, defaulting to the overall cut-off)
then. Eligibility (official): UG ≥ 50%, 45% SC/ST/PwD. The merit list (CAT
scaled score 50%, PI 25%, profile 25%), PI minimum performance requirement
and supernumerary girls' seats are post-PI and out of scope.

### Candidate input (IIM Bodh Gaya)

See [`candidate.iimbodhgaya.example.json`](../candidate.iimbodhgaya.example.json).
Required: `ug_pct`, `category`, `cat_overall_percentile`,
`cat_varc_percentile`, `cat_dilr_percentile`, `cat_qa_percentile`.
Optional: `pwd`.

## IIM Amritsar

Built from IIM Amritsar's public admission policy
(https://iimamritsar.ac.in/academics/mba/admission) — **MBA 2027-29, valid
specifically for CAT 2026**.

- **Stage 1** — Table 1 minimums (overall **and** every section) plus **a
  positive (> 0) raw score in every section**; PwD uses its own row:

  | Category | QA | DILR | VARC | Overall |
  |----------|----|------|------|---------|
  | GENERAL  | 80 | 75   | 80   | 90      |
  | EWS      | 80 | 75   | 77   | 90      |
  | NC-OBC   | 65 | 60   | 65   | 80      |
  | SC       | 55 | 50   | 52   | 55      |
  | ST       | 40 | 35   | 37   | 40      |
  | PwD      | 40 | 35   | 37   | 40      |

- **Pre-PI composite** (out of 100; ranks the first shortlist for PI calls):
  CAT 50, 10th 10, 12th 10, graduation 5 (exact Table 2 bands: ≤55 → 0,
  ≤65 → 1, ≤70 → 2, ≤80 → 3, ≤90 → 4, >90 → 5), gender diversity 10,
  work-ex 15. **Not published, so approximated:** CAT as overall
  percentile/100 × 50; 10th/12th as percentage/100 × 10 (officially ÷ each
  board's 90th-percentile score); work-ex as 15 × min(months, 36)/36; gender
  as full points for female/transgender.
- **Call cutoff** — not published ("a reasonable number" called by rank).
  `pre_pi_call_cutoff` in
  [`colleges/iimamritsar/reference_params.yaml`](colleges/iimamritsar/reference_params.yaml)
  holds **placeholders** (GENERAL 68, EWS 65, NC-OBC 60, SC 50, ST 40,
  PwD 40) — replace with real estimates.
- Eligibility: per CAT 2026 criteria (50%, 45% SC/ST/PwD). Post-PI score
  (PI 70 + work-ex 15 + gender 10 + academic diversity 5) and the final
  aggregate (0.7 pre-PI + 0.3 post-PI) are out of scope.

### Candidate input (IIM Amritsar)

See [`candidate.iimamritsar.example.json`](../candidate.iimamritsar.example.json).
Required: `ug_pct`, `category`, CAT overall + sectional percentiles,
`cat_varc_raw_score`, `cat_dilr_raw_score`, `cat_qa_raw_score`, `tenth_pct`,
`twelfth_pct`, `work_ex_months`, `gender`. Optional: `pwd`.

## IIM Sambalpur

Built from IIM Sambalpur's "Admission Policy for 12th Batch of MBA
(2026-28)" PDF.

- **Stage 1** — minimum **overall** percentile only (no sectional cut-off),
  plus **a positive (> 0) raw score in every section**: GENERAL 90, EWS 80,
  NC-OBC 75, SC 55, ST 40, DAP 40. The GENERAL minimum drops to **85** for
  all female (and here, transgender) candidates and for male candidates
  with ≥ 12 months of work experience.
- **Stage 2 — Pre-PI Score out of 75, fully published (no approximation):**
  - CAT (40) = 0.31 × overall + 0.03 × (VARC + QA + DILR) percentiles
  - Class X / XII (3 each): <75 → 0, 75 → 0.75, 80 → 1.5, 85 → 2.25, 90+ → 3
  - Graduation (4): <75 → 0, 75 → 1, 80 → 2, 85 → 3, 90+ → 4
  - Work-ex (20): interpolated — 12 mo → 5, 18 → 10, 24 → 15, **30 → 20**,
    36 → 15, 42 → 10, 48 → 5; 0 below 12 or above 48
  - Gender (5): female and transgender
- **Call cutoff** — not published ("a certain number ... in each
  category"). `pre_pi_call_cutoff` in
  [`colleges/iimsambalpur/reference_params.yaml`](colleges/iimsambalpur/reference_params.yaml)
  holds **placeholders** on the 0–75 scale (GENERAL 45, EWS 40, NC-OBC 38,
  SC 30, ST 25, DAP 25) — replace with real estimates.
- Eligibility uses the CAT baseline (50%, 45% SC/ST/PwD). Stage 3 (PI 25,
  minimum PI score) is post-PI and out of scope.

### Candidate input (IIM Sambalpur)

See [`candidate.iimsambalpur.example.json`](../candidate.iimsambalpur.example.json).
Required: `ug_pct`, `category`, CAT overall + sectional percentiles,
`cat_varc_raw_score`, `cat_dilr_raw_score`, `cat_qa_raw_score`, `tenth_pct`,
`twelfth_pct`, `work_ex_months`, `gender`. Optional: `pwd`.

## IIM Sirmaur

**No 2027-29 (CAT 2026 / CAP 2027) policy has been published yet** (checked
29 Nov 2026; expected after the CAT 2026 result). This plug-in uses the
latest official policy, MBA 2026-28 (CAT 2025, CAP 2026):
https://admissions.iimsirmaur.ac.in/mba-admissions-policy-2026 — update
[`colleges/iimsirmaur/config.yaml`](colleges/iimsirmaur/config.yaml) and
`reference_params.yaml` when the new one is out.

- **Eligibility** — graduation ≥ 60%, 55% for reserved categories (EWS,
  NC-OBC, SC, ST) and PwD (from the policy's "<60 (ineligible)" / "<55 for
  reserved category" graduation band).
- **Phase 1 (PI call)** — cut-off-only shortlist via CAP; overall **and**
  every section; **separate Male / Female columns**:

  | Category | VARC / DILR / QA | Overall (Male) | Overall (Female) |
  |----------|------------------|----------------|------------------|
  | GENERAL  | 65 / 65 / 65     | 90             | 85               |
  | EWS      | 50 / 50 / 50     | 75             | 70               |
  | NC-OBC   | 45 / 45 / 45     | 75             | 70               |
  | SC       | 40 / 40 / 40     | 60             | 55               |
  | ST       | 25 / 30 / 30     | 38             | 35               |
  | PwD      | 25 / 30 / 30     | 38             | 35               |

  Transgender (`Other`) candidates use the Female column; if `gender` is
  omitted the (stricter) Male column is used, with a warning. The call
  threshold defaults to the overall cut-off; the final shortlisting cut-off
  is decided at the CAP Directors' meeting.
- Final merit list (scaled CAT 35, PI 20, academics 15, work-ex 20, gender
  5, trailblazer 5) is post-PI and out of scope.

### Candidate input (IIM Sirmaur)

See [`candidate.iimsirmaur.example.json`](../candidate.iimsirmaur.example.json).
Required: `ug_pct`, `category`, CAT overall + sectional percentiles.
Optional: `gender` (defaults to the Male column), `pwd`.

## IIM Jammu

**No 2027-29 (CAT 2026 / CAP 2027) policy has been published yet** (checked
29 Nov 2026). This plug-in uses the latest official policy, MBA 2026-28
(CAT 2025):
https://www.iimj.ac.in/programs/post-graduate-program-pgp/admission-policy.php
— update [`colleges/iimjammu/config.yaml`](colleges/iimjammu/config.yaml)
and `reference_params.yaml` when the new one is out.

- **PI shortlisting** — cut-off table only (no pre-PI composite); overall
  **and** every section; **separate Male / Female (= Transgender) rows**:

  | Category | Male VARC/DILR/QA, Overall | Female & Transgender VARC/DILR/QA, Overall |
  |----------|----------------------------|--------------------------------------------|
  | GENERAL  | 72/72/72, 91               | 71/71/71, 89                               |
  | EWS      | 48/48/48, 74               | 47/47/47, 72                               |
  | NC-OBC   | 48/48/48, 74               | 47/47/47, 72                               |
  | SC       | 42/42/42, 54               | 41/41/41, 52                               |
  | ST       | 24/24/29, 32               | 23/23/28, 30                               |
  | PwD      | 24/24/29, 32               | 23/23/28, 30                               |

  If `gender` is omitted the (stricter) Male column is used, with a warning.
  The call threshold defaults to the overall cut-off; IIM Jammu may raise or
  lower the cut-offs after the CAT result.
- Eligibility isn't stated on the page; the CAT baseline (50%, 45%
  SC/ST/PwD) is used. Final merit list (0.42 × CAT percentile = 42, PI 30,
  profile 28) is post-PI and out of scope.

### Candidate input (IIM Jammu)

See [`candidate.iimjammu.example.json`](../candidate.iimjammu.example.json).
Required: `ug_pct`, `category`, CAT overall + sectional percentiles.
Optional: `gender` (defaults to the Male column), `pwd`.

## IIM Guwahati

**No 2027-29 (CAT 2026) admission process has been published yet** (checked
29 Nov 2026). This plug-in uses the latest official page, MBA 2026-28
(CAT-2025): https://www.iimg.ac.in/admission-process/ — update
[`colleges/iimguwahati/config.yaml`](colleges/iimguwahati/config.yaml) and
`reference_params.yaml` when the new one is out.

**The 2026-28 process has no personal interview** — candidates are ranked
per category on the Composite Score and offered admission in rank order. So
for IIM Guwahati, `call` (and the High/Medium/Low label) predicts an
**admission offer**, not a PI call.

- **Stage 0** — bachelor's ≥ 50% (45% SC/ST/PwD), ≥ 3 years after 10+2.
- **Stage 1** — Table I: overall **and** each section, plus a positive
  (> 0) raw score in every section; PwD has its own, lower values per
  category:

  | Category     | Overall | Each section | PwD overall | PwD each section |
  |--------------|---------|--------------|-------------|------------------|
  | GENERAL, EWS | 85      | 75           | 75          | 65               |
  | NC-OBC       | 80      | 70           | 70          | 60               |
  | SC           | 75      | 65           | 65          | 55               |
  | ST           | 65      | 55           | 55          | 45               |

- **Stage 2** — `CS = 0.65 × NCAT + 0.35 × NAR`, `NAR = (A + B + C + D)/35`:
  - A (10th) / B (12th): ≤55 → 1, ≤60 → 2, ≤70 → 3, ≤80 → 5, ≤90 → 8, >90 → 10
  - C (bachelor's): ≤60 → 1, ≤65 → 2, ≤70 → 3, ≤75 → 5, ≤85 → 8, >85 → 10
  - D (work-ex, max 5): 0 below 12 months, rises linearly to 5 at 36, falls
    to 0 at 60, 0 beyond
  - NCAT is officially the CAT **scaled** score ÷ max possible score;
    approximated here as overall percentile / 100.
- **Offer cutoff** — not published. `composite_offer_cutoff` in
  [`colleges/iimguwahati/reference_params.yaml`](colleges/iimguwahati/reference_params.yaml)
  holds **placeholders** on the 0–1 scale (GENERAL 0.80, EWS 0.75, NC-OBC
  0.72, SC 0.65, ST 0.55, PwD 0.55) — replace with real estimates.

### Candidate input (IIM Guwahati)

See [`candidate.iimguwahati.example.json`](../candidate.iimguwahati.example.json).
Required: `ug_pct`, `category`, CAT overall + sectional percentiles,
`cat_varc_raw_score`, `cat_dilr_raw_score`, `cat_qa_raw_score`, `tenth_pct`,
`twelfth_pct`, `work_ex_months`. Optional: `pwd`. (`gender` isn't used.)

## IIM Indore

Built from IIM Indore's "PGP 2026-28 Batch Admission Procedure for CAT 2025
Applicants" (PDF); no PGP 2027-29 procedure was published as of 29 Nov 2026.

- **Eligibility** (official): bachelor's / CA/CS/ICWA/FIAI ≥ 50%, 45%
  SC/ST/PwD.
- **Stage-I** — Table 1, overall **and** every section:

  | Category     | QA / DILR / VARC | Overall |
  |--------------|------------------|---------|
  | GENERAL, EWS | 80               | 90      |
  | NC-OBC       | 70               | 80      |
  | SC           | 55               | 60      |
  | ST, PwD      | 40               | 45      |

- **Stage-II (PI call)** — Composite Score out of 100: 10th 10 + 12th 25
  (min-max normalised) + VARC 16 + DILR 16 + QA 23 (score ÷ highest score)
  + Diversity Factor 7 + Work-ex 0–3.
- **Call threshold — official, not a placeholder:** the minimum CS among
  candidates actually shortlisted for PI in 2026-28, from IIM Indore's
  [RTI disclosure](https://iimidr.ac.in/wp-content/uploads/2026/01/RTI-Information_PGP-PGPHRM_2026.pdf):
  GENERAL 54.40, EWS 48.82, NC-OBC 44.21, SC 38.75, ST 32.30, PwD 16.63.
- **Approximations** (in
  [`colleges/iimindore/reference_params.yaml`](colleges/iimindore/reference_params.yaml)):
  the CS needs pool statistics IIM Indore doesn't publish, so CAT sections
  use raw score ÷ an assumed topper score (VARC 65, DILR 60, QA 65) and
  10th/12th use `(pct − 35) / (100 − 35)`. These were chosen so the
  approximate CS lands on the RTI scale (a ~95-percentile GENERAL fresher
  ≈ 55; a ~99.5-percentile candidate ≈ 70, vs the GENERAL shortlist range
  54.4–72.2). DF (7) and WE (0–3) scoring aren't defined: DF goes to
  female/transgender candidates (the RTI shows women at 46% of the GENERAL
  PI shortlist vs 24% of Stage-I qualifiers); WE = 3 × min(months, 36)/36.
- Stage-III (Final Composite Score with PI 45) is post-PI and out of scope.

### Candidate input (IIM Indore)

See [`candidate.iimindore.example.json`](../candidate.iimindore.example.json).
Required: `ug_pct`, `category`, CAT overall + sectional percentiles,
`cat_varc_raw_score`, `cat_dilr_raw_score`, `cat_qa_raw_score` (they feed
the CS), `tenth_pct`, `twelfth_pct`, `work_ex_months`, `gender`. Optional:
`pwd`.

## Install

```bash
cd cat_college_predictor
pip install -r requirements.txt
```

## Run

Reference mode (default), human-readable output:

```bash
python -m iim_call_predictor.cli --college iima --input candidate.example.json
python -m iim_call_predictor.cli --college iimm --input candidate.iimm.example.json
python -m iim_call_predictor.cli --college iimc --input candidate.iimc.example.json
python -m iim_call_predictor.cli --college iimb --input candidate.iimb.example.json
python -m iim_call_predictor.cli --college iiml --input candidate.iiml.example.json
python -m iim_call_predictor.cli --college iimshillong --input candidate.iimshillong.example.json
python -m iim_call_predictor.cli --college iimrohtak --input candidate.iimrohtak.example.json
python -m iim_call_predictor.cli --college iimraipur --input candidate.iimraipur.example.json
python -m iim_call_predictor.cli --college iimtrichy --input candidate.iimtrichy.example.json
python -m iim_call_predictor.cli --college iimudaipur --input candidate.iimudaipur.example.json
python -m iim_call_predictor.cli --college iimkashipur --input candidate.iimkashipur.example.json
python -m iim_call_predictor.cli --college iimnagpur --input candidate.iimnagpur.example.json
python -m iim_call_predictor.cli --college iimv --input candidate.iimv.example.json
python -m iim_call_predictor.cli --college iimbodhgaya --input candidate.iimbodhgaya.example.json
python -m iim_call_predictor.cli --college iimamritsar --input candidate.iimamritsar.example.json
python -m iim_call_predictor.cli --college iimsambalpur --input candidate.iimsambalpur.example.json
python -m iim_call_predictor.cli --college iimsirmaur --input candidate.iimsirmaur.example.json
python -m iim_call_predictor.cli --college iimjammu --input candidate.iimjammu.example.json
python -m iim_call_predictor.cli --college iimguwahati --input candidate.iimguwahati.example.json
python -m iim_call_predictor.cli --college iimindore --input candidate.iimindore.example.json
```

JSON output:

```bash
python -m iim_call_predictor.cli --college iima --input candidate.example.json --json
```

Pool mode (IIMA only), deriving `avg_top50_AR` / per-discipline top-1%
averages from your own candidate-pool CSV (columns: `tenth_pct,
twelfth_pct, ug_pct, work_ex_months, gender, cat_overall_percentile,
ug_discipline`):

```bash
python -m iim_call_predictor.cli --college iima --input candidate.json \
    --mode pool --pool-csv my_pool.csv
```

(You can also run `python iim_call_predictor/cli.py ...` directly, from the
repo root, instead of the `-m` form.)

## Run the tests

```bash
pytest iim_call_predictor/tests/ -v
```

## Architecture

```
iim_call_predictor/
  core/
    base.py       # abstract CollegeModel interface
    registry.py    # @register_college("code") + get_college(code)
    models.py      # shared CandidateInput / ScoreResult pydantic models
    utils.py       # banding, clamping, top-N average helpers
  colleges/
    iima/
      config.yaml            # all IIMA tables/weights/cutoffs — no magic numbers in code
      reference_params.yaml  # ASSUMPTION pool-dependent parameters
      model.py                # IIMAModel(CollegeModel)
    iimm/
      config.yaml            # official IIMM eligibility + Stage I cutoff table
      reference_params.yaml  # ASSUMPTION Stage II call-cutoff parameters
      model.py                # IIMMModel(CollegeModel)
    iimc/
      config.yaml            # official IIMC eligibility + Stage I/II tables (Tables 1-3)
      reference_params.yaml  # ASSUMPTION Stage II composite call-cutoff parameters
      model.py                # IIMCModel(CollegeModel)
    iimb/
      config.yaml            # official IIMB eligibility + Stage I table + pre-PI weights
      reference_params.yaml  # ASSUMPTION pre-PI composite call-cutoff parameters
      model.py                # IIMBModel(CollegeModel)
    iiml/
      config.yaml            # official IIML eligibility + Stage 1a table + Stage 1b weights
      reference_params.yaml  # ASSUMPTION Stage 1b composite call-cutoff parameters
      model.py                # IIMLModel(CollegeModel)
    iimshillong/
      config.yaml            # official IIM Shillong Table 1 sectional minimums + Tables 2-3 ARS bands
      reference_params.yaml  # ASSUMPTION avg_top50_ARS + placeholder composite call cutoffs
      model.py                # IIMShillongModel(CollegeModel)
    iimrohtak/
      config.yaml            # official IIM Rohtak Table 1 minimum overall percentiles
      reference_params.yaml  # ASSUMPTION call thresholds (default = Table 1)
      model.py                # IIMRohtakModel(CollegeModel)
    iimraipur/
      config.yaml            # official IIM Raipur Table 1 graduation eligibility
      reference_params.yaml  # previous-cycle official GD/PI percentile cutoffs
      model.py                # IIMRaipurModel(CollegeModel)
    iimtrichy/
      config.yaml            # official IIM Tiruchirappalli overall + sectional PI/WAT cut-offs
      reference_params.yaml  # call threshold (default = published overall cut-off)
      model.py                # IIMTrichyModel(CollegeModel)
    iimudaipur/
      config.yaml            # official IIM Udaipur Step 1 overall + sectional cut-offs
      reference_params.yaml  # ASSUMPTION call threshold (default = Step 1 overall cut-off)
      model.py                # IIMUdaipurModel(CollegeModel)
    iimkashipur/
      config.yaml            # official IIM Kashipur Stage 1 overall + sectional cut-offs (CAT-2024 figures)
      reference_params.yaml  # call threshold (default = Stage 1 overall cut-off)
      model.py                # IIMKashipurModel(CollegeModel)
    iimnagpur/
      config.yaml            # official IIM Nagpur Stage 1 overall + sectional cut-offs, raw score > 0 rule
      reference_params.yaml  # ASSUMPTION call threshold (default = Stage 1 overall cut-off)
      model.py                # IIMNagpurModel(CollegeModel)
    iimv/
      config.yaml            # official IIM Visakhapatnam Phase 1 cut-offs + Phase 2 composite weights
      reference_params.yaml  # PLACEHOLDER pre-PI composite call cut-offs
      model.py                # IIMVModel(CollegeModel)
    iimbodhgaya/
      config.yaml            # official IIM Bodh Gaya CAP 2026 overall + sectional cut-offs
      reference_params.yaml  # call threshold (default = overall cut-off)
      model.py                # IIMBodhGayaModel(CollegeModel)
    iimamritsar/
      config.yaml            # official IIM Amritsar Stage 1 cut-offs, pre-PI weights, graduation bands
      reference_params.yaml  # PLACEHOLDER pre-PI composite call cut-offs
      model.py                # IIMAmritsarModel(CollegeModel)
    iimsambalpur/
      config.yaml            # official IIM Sambalpur Stage 1 minimums + full Pre-PI Score formula
      reference_params.yaml  # PLACEHOLDER Pre-PI call cut-offs
      model.py                # IIMSambalpurModel(CollegeModel)
    iimsirmaur/
      config.yaml            # official IIM Sirmaur 2026-28 gender-split CAP cut-offs (2027-29 pending)
      reference_params.yaml  # call threshold (default = overall cut-off, per gender)
      model.py                # IIMSirmaurModel(CollegeModel)
    iimjammu/
      config.yaml            # official IIM Jammu 2026-28 gender-split cut-offs (2027-29 pending)
      reference_params.yaml  # call threshold (default = overall cut-off, per gender)
      model.py                # IIMJammuModel(CollegeModel)
    iimguwahati/
      config.yaml            # official IIM Guwahati 2026-28 Stage 0/1 rules + Composite Score tables (no PI)
      reference_params.yaml  # PLACEHOLDER composite offer cut-offs
      model.py                # IIMGuwahatiModel(CollegeModel)
    iimindore/
      config.yaml            # official IIM Indore Stage-I cut-offs + Stage-II CS weights
      reference_params.yaml  # OFFICIAL RTI min CS for PI shortlist + ASSUMED normalisation constants
      model.py                # IIMIndoreModel(CollegeModel)
  predictor.py    # predict_all_colleges(candidate_data) — checks every registered college at once
  lambda_handler.py  # AWS Lambda entry point (auth + delegates to predictor)
  cli.py
  tests/
    test_iima.py
    test_iimm.py
    test_iimc.py
    test_iimb.py
    test_iiml.py
    test_iimshillong.py
    test_iimrohtak.py
    test_iimraipur.py
    test_iimtrichy.py
    test_iimudaipur.py
    test_iimkashipur.py
    test_iimnagpur.py
    test_iimv.py
    test_iimbodhgaya.py
    test_iimamritsar.py
    test_iimsambalpur.py
    test_iimsirmaur.py
    test_iimjammu.py
    test_iimguwahati.py
    test_iimindore.py
    test_predictor.py
    test_lambda_handler.py
```

`core` never imports from a specific college, and no college-specific number
lives in Python code — everything is in that college's `config.yaml`. Not
every college uses every `CandidateInput` field (e.g. IIMM never reads
`tenth_pct`/`twelfth_pct`/`work_ex_months`/`gender`/`ug_discipline`), so
those fields are optional at the shared-schema level; each college's model
raises a clear error if a field *it* actually needs is missing.

## Adding a new IIM

1. Create `colleges/<code>/` (e.g. `colleges/iimb/`).
2. Add that college's `config.yaml` (and a `reference_params.yaml` if it also
   needs unpublished/assumption-based parameters).
3. Write `colleges/<code>/model.py` with a class subclassing
   `core.base.CollegeModel`, decorated with `@register_college("<code>")`,
   implementing:
   - `check_basic_eligibility(candidate)`
   - `check_cutoffs(candidate)`
   - `compute_score(candidate, params, mode)`
   - `describe_required_inputs()`
4. Import the new subpackage from `colleges/__init__.py` so the decorator
   runs and the college self-registers.
5. Nothing in `core/` needs to change.

A college that needs fields beyond the shared `CandidateInput` schema can
define its own small pydantic model for those extra, college-specific
inputs, without affecting other colleges.

# All college test script
python3 -m iim_call_predictor.cli --input candidate.example.json
python3 -m iim_call_predictor.cli --input candidate.iimc.example.json