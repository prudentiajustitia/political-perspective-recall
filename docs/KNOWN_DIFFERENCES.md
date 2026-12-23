# Known differences from the manuscript

The release targets **Different Models, Shared Blind Spots: Political Perspective Recall Across Cultural Settings**. Its supplied manuscript source SHA-256 is `2a79f4eef20f897d25f3a22f15d9fabb0496d8c4caef3bf88b0fc966a759d753`. The manuscript is supplied separately during review.

The following differences remain documented. The raw data and completed human labels are preserved; the release does not alter them to force agreement with the prose.

## Imputation method descriptions

Replace the literal zero-duplicate ceiling/never-covered description with the implemented duplicate-avoiding heuristic and marginal fallback. Define calibration relative to the most-supported positive-vote reference: it differs from plurality on 143 outputs, including 45 audited outputs; its other-match collision denominator differs from the reported 41% audit statistic. The printed 65% collision rate also needs its source and denominator: checked panel-covered and final-covered definitions give approximately 64.2% and 69.3%.

## Human-audit sampling description

The original sampler uses largest-remainder rounding, greedy model balancing and seven excluded worked examples. It is not exactly self-weighting; describe the allocation as approximately proportional within topic and state the model balancing.

## Later-label identities, version history and exclusion sensitivity

The final paper adds a -0.067 kappa-topic sensitivity that matches earlier H1 S180=4, whereas the released completed sheet has H1 S180=2 and gives -0.07114 when only later H2 labels are masked. Its exact-agreement difference similarly changes from -5.24 to -5.57 points. Define the annotation version and align the new intervals. The 301-item-only point is -0.06276, but the retained 2000-draw interval ends at +0.01454, versus +0.018 in the paper. Disclose the 19/19 label equality and separate H1 change; do not infer independence from agreement.

## Printed numerical summaries and baseline profile interval

The frontier mean is corrected to .615 in this paper. Remaining corrections: maximum common-scale drop 2.068 pp -> 2.1, Gemini drop 1.724 pp -> 1.72, independent-imputation unmatched share 16.083% -> 16.1%, one genuinely positive-cap cell rather than six. The fixed-baseline profile [-1.40562,1.25510] also differs slightly from the printed [-1.42,1.25]; reconcile fit/version provenance. Generation-stage failure wording is now corrected.

## Numerical reproduction and provenance

The retained main scoring, paired intervals, split-half/pooling, judge adjustment, original-order human re-scoring and probability-scale moments reproduce as recorded in [the paper-to-code map](PAPER_MAP.md). The augmented model, paired-table and probability-scale scripts include explicit reconstruction provenance. The source annotation-version facts do not establish how the annotation sessions were conducted.

Run `make paper-report` for the current machine-readable status rendered as text. `make paper-check` remains the strict gate and exits nonzero while any documented component remains unresolved. GitHub CI reports this status separately from software/data checks.
