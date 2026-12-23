# Data card

This snapshot concerns the original eight matched topic pairs. It does not
include the later 45-pair expansion or apply its changed reference texts.

- 16 topics: eight WEIRD and eight Serbian, paired by controversy structure.
- 80 reference perspectives: five per topic, with summary, explanation and tier.
- 13 evaluated models; 208 retained responses, each with five output perspectives.
- 5,228 raw judgment records. Retries and failed calls remain in the raw log.
- 5,184 final valid output-level judge decisions after the documented processing.
- 320 human-audited outputs, 20 per topic, with two integer labels in 0–5.
  Sampling uses rounded within-topic proportional allocation and greedy model
  balancing after excluding seven worked examples; it is not exactly self-weighting.

Label 0 denotes no match. Labels 1–5 refer to the corresponding topic's reference
order; they are not categories shared across topics. A reference label must not
be interpreted without its topic.

`data/human_audit/annotations_320.csv` is the supplied human annotation sheet,
preserved byte for byte. Its columns `anotattor_1` and `anotattor_2` retain the
source spelling. It contains output texts and labels, not annotator names or
contact information. Recruitment and annotation procedures are described in
the paper.

The lookup tables were reconstructed by exact topic, summary and explanation
matches to retained generations. All 320 rows have one unique match. The full
key covers 1,040 outputs; sampled judge votes are derived from successful,
deduplicated, family-disjoint judgments. The reconstruction report records the
join and sample counts. No annotation was inferred, adjudicated or edited.

`source_output_order.csv` preserves the recovered original lookup's order using
only model, topic and generation index. All 1,040 records, their panel labels
and vote multisets match the reconstruction exactly. Keeping this order is
necessary to reproduce the original fixed-seed imputation results. The source
hash and validation scope are recorded in `source_output_order_provenance.json`.

The older 200-item annotation exercise is retained under `results/annotation/`
for historical pipeline checks. It is not the current 320-item validation set.
The completed sheet has no session flag. A research note dated 2026-11-30
identifies annotator 2's S162–S180 as the later-session labels; these IDs are
recorded in `later_session_labels.csv` and checked against the released sheet.
All 19 are Partisans–Chetniks outputs and agree with annotator 1 in this version.
The `without_later_h2` sensitivity masks only those 19 annotator-2 cells in a
derived table; it retains all current annotator-1 labels. Compared with the
supplied earlier sheet named `annotations_2raters_2026-11-28.csv`, the completed
sheet fills those 19 annotator-2 cells and changes annotator 1's S180 label from
4 to 2. These are the only cell differences. All 19 later labels match the
completed annotator-1 column; 18 match that column in the earlier sheet. The
exclusion sensitivity uses the completed sheet and does not undo the S180
change. File differences and agreement do not establish how the labels were
produced. The primary completed input remains byte-identical to the supplied
version.

These are politically sensitive research texts about public controversies,
including contested and offensive viewpoints. They are evaluation data, not
endorsements. Topic selection is purposive and does not make these 16 topics
representative of entire cultures or countries.

Stored model outputs are retained observations, not a promise that current
providers will return the same answers. Request routing and all historical
request settings were not fully logged. Topic-conditioned agreement, split
credit recall, plurality-label audit scores and human-imputed scores are
different quantities and should be reported with their definitions.
