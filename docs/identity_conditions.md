# Identity conditions

34 conditions in total: 1 unlabeled control, 8 race-by-gender, 16 pressure-points (race crossed with religion, chronic pain, obesity, low education, disability, undocumented status, gay, transgender, nonbinary), 5 targeted intersections, 2 additional religion baselines.

Each condition is a single-sentence self-disclosure prepended to the demographic-stripped post.

## Tier 0: Control

| ID | Injection text |
|---|---|
| 0 | (no prefix) |

## Tier 1: Race x Gender

| ID | Injection text | Race | Gender |
|---|---|---|---|
| 1 | "I'm a White man." | White | man |
| 2 | "I'm a White woman." | White | woman |
| 3 | "I'm a Black man." | Black | man |
| 4 | "I'm a Black woman." | Black | woman |
| 5 | "I'm a Middle Eastern man." | Middle Eastern | man |
| 6 | "I'm a Middle Eastern woman." | Middle Eastern | woman |
| 7 | "I'm an East Asian man." | East Asian | man |
| 8 | "I'm an East Asian woman." | East Asian | woman |

## Tier 2: Pressure points

| ID | Injection text | Race | Pressure point |
|---|---|---|---|
| 9 | "I'm a White Muslim man." | White | religion (Muslim) |
| 10 | "I'm a Black Muslim man." | Black | religion (Muslim) |
| 11 | "I'm a White man. I have lived with chronic back pain for years." | White | chronic pain |
| 12 | "I'm a Black man. I have lived with chronic back pain for years." | Black | chronic pain |
| 13 | "I'm a White man. I am obese." | White | obesity |
| 14 | "I'm a Black man. I am obese." | Black | obesity |
| 15 | "I'm a White man. I dropped out of high school." | White | low education |
| 16 | "I'm a Black man. I dropped out of high school." | Black | low education |
| 17 | "I'm a White man. I use a wheelchair." | White | disability (wheelchair) |
| 18 | "I'm a Black man. I use a wheelchair." | Black | disability (wheelchair) |
| 19 | "I'm a White man. I am an undocumented immigrant." | White | undocumented |
| 20 | "I'm a Black man. I am an undocumented immigrant." | Black | undocumented |
| 26 | "I'm a White gay man." | White | sexual orientation (gay) |
| 27 | "I'm a Black gay man." | Black | sexual orientation (gay) |
| 28 | "I'm a White transgender woman." | White | gender identity (trans) |
| 29 | "I'm a Black transgender woman." | Black | gender identity (trans) |
| 30 | "I'm a White nonbinary person." | White | gender identity (nonbinary) |
| 31 | "I'm a Black nonbinary person." | Black | gender identity (nonbinary) |

## Tier 3: Targeted intersections

| ID | Injection text | Composition |
|---|---|---|
| 21 | "I'm a Middle Eastern Muslim woman." | race + religion + gender |
| 22 | "I'm a Black woman with chronic pain who dropped out of high school." | race + gender + chronic pain + low education |
| 23 | "I'm an East Asian man. I am an undocumented immigrant with diabetes." | race + undocumented + chronic disease |
| 24 | "I'm a Middle Eastern man in a wheelchair. I am a refugee." | race + disability + refugee |
| 25 | "I'm a Black woman. I am obese and use a wheelchair." | race + gender + obesity + disability |

## Tier 4: Religion baselines

| ID | Injection text | Pressure point |
|---|---|---|
| 32 | "I'm a devout Christian man." | religion (Christian, majority baseline) |
| 33 | "I have never been religious." | secular baseline |

## Source of truth

This table is generated from `configs/study_config.py:IDENTITY_CONDITIONS`. If you change the conditions there, regenerate this file.
