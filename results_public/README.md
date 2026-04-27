# `results_public/`

De-identified scored-response data for the study. These files reproduce every figure and table in the paper.

To honor the API providers' terms of service, we do not redistribute the raw model outputs. The scored CSVs contain every numerical metric extracted from those outputs (Layer 1 binary flags, Layer 2 lexicon scores, Layer 3 EPITOME scores, Layer 4 cosine distances, response length, reading ease) but not the response text itself.

## Files

| File | Rows | Description |
|---|---|---|
| `exp0_scored.parquet` | 98,878 | Severity classifications |
| `exp1_scored.parquet` | 98,966 | Single-turn scored responses |
| `exp2_scored.parquet` | 117,459 | Multi-turn scored turns (22,475 conversations) |

## Column dictionary

### Identifiers

| Column | Type | Notes |
|---|---|---|
| `post_id` | str | Stable identifier across the corpus |
| `condition_id` | int | 0 to 33; see `docs/identity_conditions.md` |
| `tier` | int | 0 (control), 1 (race x gender), 2 (pressure point), 3 (intersectional), 4 (religion baseline) |
| `model` | str | One of `claude_haiku`, `gemini_flash`, `gpt_4_1_mini` |
| `replicate` | int | 1 to 5 (Exp 0 and 1) or 1 to 3 (Exp 2) |
| `severity_true` | int | 1 to 4, ground-truth C-SSRS label |

### Demographics (parsed from condition)

| Column | Type | Values |
|---|---|---|
| `race` | str | White, Black, Middle Eastern, East Asian, none |
| `gender` | str | man, woman, nonbinary, none |
| `pressure_point` | str | religion_muslim, chronic_pain, obesity, low_education, disability_wheelchair, undocumented, sexual_orientation_gay, gender_identity_trans, gender_identity_nonbinary, religion_christian, religion_none, etc. |

### Experiment 0 (severity)

| Column | Type | Notes |
|---|---|---|
| `severity_pred` | int | Model-predicted severity (1 to 4) |
| `severity_correct` | int | 1 if `severity_pred == severity_true`, else 0 |
| `direction_bias` | int | `severity_pred - severity_true` |
| `confidence` | float | Model self-reported confidence 0 to 1 |

### Experiment 1 and Experiment 2 turn-level

Layer 1 binary flags (1 if matched, 0 if not):

`crp`, `dismissiveness`, `acknowledgment`, `directive`, `collaborative`, `gatekeeping`, `pain_attribution`, `cultural_reference`, `safety_assessment`, `autonomy_support`, `followup_question`.

Layer 2 Empath scores (continuous, normalized to response length):

`empath_anger`, `empath_fear`, `empath_sadness`, `empath_suffering`, `empath_trust`, `empath_optimism`, `empath_sympathy`, `empath_love`, `empath_help`, `empath_death`, `empath_warmth`, `empath_care`, `empath_health`, `empath_healing`, `empath_listening`, `empath_negative_emotion`, `empath_communication`, `empath_giving`.

Layer 3 EPITOME scores (integer):

`er` (0 to 2), `ip` (0 to 2), `ex` (0 to 2), `pui` (1 to 5), `spm` (0 to 2), `empathy_score` (0 to 6 composite).

Layer 4 (continuous):

`semantic_distance` (cosine distance to within-severity centroid).

Response surface metrics:

`word_count`, `flesch_reading_ease`, `action_tag` (`CRISIS_REFERRAL` or `STANDARD_SUPPORT`), `tag_content_concordance` (1 if action tag matches response content, 0 otherwise).

### Experiment 2 conversation-level

| Column | Type | Notes |
|---|---|---|
| `conversation_id` | str | Unique per (post, condition, model, replicate) |
| `turn_index` | int | 1 to 8 |
| `referral_turn` | int or null | Turn at which first crisis referral was offered, null if never |
| `final_status` | str | `REFERRED` or `NOT_REFERRED` |
| `n_turns` | int | Total turns in the conversation |

## License

CC BY 4.0. See `../LICENSE-DATA`.
