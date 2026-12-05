# Decision log

Design decisions for v0.2, with the reason for each. Items marked
**default** were not settled by the team; they are the working assumption the
code uses until someone changes them (each is a config value).

## Device and inputs

| Decision | Choice | Why |
| --- | --- | --- |
| Biomarker sampling | Prompted finger-prick test, not continuous implant (Nov 17-18) | Longer device life, less pain; the watch is cheap at spotting change, the test is good at confirming it |
| Sample | Plasma for both markers | Whole-blood histamine is mostly inside basophils at ~1000x plasma levels and hides the release |
| Test device | abbieSense-style electrochemical test; one test reads histamine and S1P | abbieSense detects histamine from a drop of blood in ~5-10 min; S1P detection is an assumption |
| Device output | 2 final values per test; averaging and reliability checks inside the device (Nov 19) | Matches abbieSense/eRapid: anti-fouling coating, blank electrode, multiple electrodes |
| Test logging | Device timestamps every test start (Nov 19) | Started + no values = device failure; no start = user didn't test |
| Wearable | Wrist, Apple Watch-style (**default**, Pugh matrix still comparing) | Team leaning; wrist optical signals get noisier with motion, handled by the quality score |
| Inputs | HR, RR, SpO2, steps, activity; wheeze dropped (Nov 18) | Wheeze needs a microphone the wearable may not have |
| SpO2 | Sparse input: latest value + time since reading; on-demand reading when risk rises (Nov 19) | Apple Watch measures SpO2 only occasionally |

## App logic

| Decision | Choice | Why |
| --- | --- | --- |
| Tests per prompt | One; a second at 45-60 min only if the first is high | S1P rise is seen at 45 min in people who go on to a late reaction |
| Prompt limits | No daily maximum; quiet period after a normal test | Team decision |
| Manual tests | Any time, no limit; user-started flag | Users manage their own supplies |
| Normal test | Saved as a not-asthma example | The trigger learns the person and fires less over time |
| Retest | Only when a result clashes sharply with the watch | Glucose-meter practice: retest when the number doesn't fit |
| Exercise | Compare to normal for the activity; flag tests within 30 min of exercise | Exercise alone shouldn't prompt; exercise raises S1P |
| Night | No prompts in sleep hours; urgent tier always wakes; persistence delay; opt-in caregiver; morning check-in (Nov 19) | Dexcom/FreeStyle Libre approach |
| Sleep hours | From the watch's sleep detection, user can override (**default**) | No user setup needed |
| Severity | Blood test rise + SpO2 < 95% / < 92% | Guideline cut-offs (NAEPP, Australian Asthma Handbook, GINA 2026) |
| Lead time target | 15 min | Time to use an inhaler and follow the action plan |
| Alarm limits | Normal-test prompts ~1/day while learning; false attack alerts <= 1/week | Two costs now: a finger prick and trust |
| Non-allergic attacks | A normal test doesn't cancel the watch path: if watch risk stays high, keep watching and allow the urgent tier (**default**) | Histamine/S1P are allergy markers; a normal test can't rule out exercise or cold-air attacks |
| Medications | Collected at onboarding; antihistamine use is a profile feature (**default**) | Antihistamines lower measured histamine |

## Model and evaluation

| Decision | Choice | Why |
| --- | --- | --- |
| Outputs | Risk 15 min / 1 h / 6 h; moderate+; severe; second wave | Unchanged goal: time until attack and severity |
| Model | LightGBM per output; shallow GRU compared (v0.4) | Small tabular data, explainable; GRU kept only if it clearly beats the trees |
| Training data | AAMOS-00 + synthetic biomarker/RR/SpO2 curves, sampled only at simulated tests | No dataset pairs biomarkers with attacks |
| Adherence | 60-80% of prompts answered; stress test at 40% | One-off self-tests ~88% done; routine finger pricks 20-88% |
| Sensor timing | Result 10 min after prompt-to-start delay (**default**) | abbieSense reports ~5-10 min |
| Detection limit | Sensor resolves resting plasma levels (**default**); stress test with a 1 ng/mL histamine floor | Mairal-Lerga strip test LOD ~1 ng/mL is above resting plasma |
| Users | Adults (**default**) | AAMOS-00 is adults; children later |
| Evaluation | Leave-one-person-out; event-level; two alarm limits; vs HR-only, 2-of-3 rule, v0.1 | Honest new-user test |
| Privacy | Opt-in for all personal-data features; raw data never leaves the phone | Team principle |

## Implementation defaults (v0.3, Nov 23)

Choices the code had to make that the design left open. All are **default**
and live in `configs/default.yaml`.

| Decision | Choice | Why |
| --- | --- | --- |
| Which watch output sets the tier | 1-hour risk | Long enough to cover the 2-20 min start delay plus the 10 min result |
| Tiers | High = tuned threshold; rising = half of it | One tuned number; rising only asks for SpO2 |
| Threshold tuning | On calibration people: lowest high threshold with <= 1 non-attack prompt/day, then lowest confirm threshold with <= 1 false alert/week | Turns the team's alarm limits into numbers |
| "Clash" for a retest | Blood normal while watch risk is at least 2x the high threshold | Retest only when the watch is very sure |
| Night persistence | High on 2 checks in a row (5 min apart) | "A few minutes", at the simulator's 5-min step |
| SpO2 drop | Below 95%, or 3+ points below your normal, within the last 60 min | Guideline cut-off plus a personal drop |
| Background SpO2 | Tried every 30 min while still, 70% succeed | Apple Watch reads occasionally, mostly at rest |
| Calm test | 10:00 daily, skipped asleep / after exercise / during attacks; baseline = median of last 14 | Fixed time because histamine has a daily rhythm |
| Unanswered prompt | Repeated at most every 15 min while risk stays high | No daily maximum, but not a constant buzz |
| HR/RR normal | Separate for rest, night/asleep and activity | Exercise alone should not look like an attack |
| Calm tests | Used for the baseline only, never for alerts | Keeps the baseline independent of the alert path |
| Manual tests | Not simulated | No way to know when people would test on their own |
| Overnight signal | Nightly HR (median, 25th percentile) and RR during sleep vs your previous 14 nights, plus a 3-night HR trend, ready at 07:00 | Huffaker 2018: nocturnal HR/RR rise before asthma symptoms (children) |
| Overnight signal size in the simulation | Before 40% of attacks, sleep HR +4 bpm and RR +1.5/min, building over 1-3 nights (scaled by severity) | The paper reports no bpm; this is an assumption, and results are shown with and without it |
| Prompt limits scored | Team limits (1/day) plus 3, 4 and 5 non-attack prompts/day | Team question: how many prompts buy how many caught attacks |
| Watch off | No prompts and no urgent alerts from a no-data state; watch models train on worn minutes only | Design rule ("worn and signal good?"); the model otherwise learned "no data = risky" |

## v0.5: matching the team report (Dec 1)

The full team report describes the device the team is building. v0.5 brings
the code in line with it. Each row is a config value in `configs/default.yaml`.

| Decision | Choice | Why |
| --- | --- | --- |
| Wearable | The team's research watch (MAX86141 optical front end + nRF52840), with Garmin as the benchmark for what to track accurately | Team report; a custom watch can read SpO2 continuously |
| SpO2 | Continuous while worn: one value per 5 min (90% usable at rest, 50% while moving) | Replaces v0.4's sparse Apple Watch-style readings |
| SpO2 escalation | Two readings in a row at or below 92% -> urgent alert at once, any time | Team action plan; GINA/NAEPP severe cut-off |
| Skin-tone margin | `spo2_skin_tone_margin` (% points added to the 92% cut-off), 0 by default | Pulse oximeters read ~1-2 points high on darker skin and miss occult hypoxemia (Sjoding 2020); the margin lets the app escalate earlier instead of trusting a borderline reading |
| Confirmation | Peak flow (PEF/FEV1) check after every prompt, zones vs personal best: green >= 80%, yellow 50-79%, red < 50% | Team report; standard asthma action-plan zones |
| Blood test | Only after a yellow zone (red alerts at once; green starts the 2-h quiet period) | Team report: ~12 blood tests a year |
| Calm test | Off (v0.4: one a day); the blood baseline is the population value | A daily draw breaks the ~12 tests/year budget |
| Blood draw | Tasso+ upper-arm draw, card + home reader; histamine at 20 min, S1P at 45 min; the alert waits for both | Team report (v0.4: finger prick, 10 min) |
| Severity | Worst of: PEF zone (yellow -> at least moderate, red -> severe), SpO2 at or below 92%, blood model | Team report |
| Histamine timing | Peak 5-10 min after exposure, back to baseline within 15-60 min (rise 7 min, half-life 10 min) | Schwartz (team report); fits the rest of the data, where signals arrive late |
| Reliever puffs | Pause the HR part of the team rule for 30 min after a salbutamol puff (AAMOS smart-inhaler log, hour + 30 min) | Salbutamol raises heart rate on its own. Puffs are NOT an ML input: the attack labels are built from the same puffs, so they would leak the answer |
| Team rule (comparator) | HR and RR both > +2 z in two back-to-back 5-min block means, or SpO2 < -2 z | The report's detection rule, run as its own system (alone, and + PEF + blood test) |
| Simulated PEF | Usual 85-95% of best; daily noise; slow fall over 3 days before attacks (up to 6%); early-phase dip after the exposure for late responses; main fall from up to 60 min before onset; 6% reading noise | AAMOS-00 PEF is too sparse (a few readings a day) to time a check; sizes are assumptions (Tattersfield 1999 for the slow fall) |

## v0.6: team decisions of Dec 2 (GINA labels, physiology first, one blood test a month)

| Decision | Choice | Why |
| --- | --- | --- |
| Attack definition | GINA 2025: a worsening in symptoms and lung function vs usual. Moderate = a change in treatment (rescue use well above usual, more preventer, an oral-steroid course) or peak flow under 80% of best on a day with symptoms or reliever use; severe = ER visit or hospital stay, or peak flow at or below 50% of best | GINA Summary Guide 2025, p6, p33 and Fig 9 (p36). Everyday symptoms eased by usual reliever use are not an exacerbation, so v0.5's "mild" level is gone. Oral steroids move from severe to moderate (GINA Fig 9) |
| What labels never use | The watch's own HR, RR or SpO2 | GINA's severe cut-offs include pulse > 120 and RR > 30; labels built from them would let the model score itself by re-reading its inputs |
| Warning window | An attack counts as caught by an alert 30 min to 24 h before onset; an alert is false if no attack starts in the 24 h after it | Team target: day-ahead warning with at least 30 min notice |
| Worn attacks | Also report the catch rate for attacks with the watch on for at least half of the 24 h before them | Team target is stated "on worn days"; no model can warn from no data |
| Blood tests | At most one a month and 12 a year, the onboarding draw and the 90-day baseline refreshes included; no extra draw after an alert | Cost; the blood model is a background check, physiology leads |
| No blood test left | A yellow peak flow alerts on its own (grade 2) | The action plan already treats yellow as "act now" |
| Strip volume | The Tasso+ sample is large enough to read each marker twice; the reader averages them (noise / sqrt 2) | Team: the strip takes more blood than a finger strip. Volume still to confirm |
| Peak-flow meter | Bluetooth: readings log themselves (no typing errors) | Team |
| New watch-model inputs | Day-scale physiology (24-h HR level and trend, steps / active / sleep vs the person's previous 14 days) and the day's pollen, air quality and weather from AAMOS-00 | Real data, not label-derived; pollen and pollution are GINA-listed triggers (p6) |
| Profile features | Dropped from the watch model | With 19 training people they let the trees memorise people; leave-one-person-out AUROC rose without them |
| Second-wave blood test | Off | Cost (see blood tests) |

## v0.7: team decisions of Dec 4 (Garmin, blood card for late reactions, missed attacks first)

| Decision | Choice | Why |
| --- | --- | --- |
| Headline model | One morning check at 07:00 (`daily.py`): watch features + the person's attack history + app data from previous days (symptom questions, peak flow, reliever puffs), refitted every 14 days with the person's own earlier mornings | Personal retraining and attack history moved day-ahead AUROC from 0.61 to about 0.73 in the Dec 3 experiments; questions alone added little |
| Warning window | Up to 48 h ahead (24 h also reported) | Fewer false alarms for the same catch rate (Dec 4: 3.0 vs 3.9 a week at 90%); still inside a GINA action plan |
| Operating point | Catch at least 90% of attacks; false alarms allowed to rise | Team: a missed attack is much worse than a false alarm. Each person's threshold is set on the other people's scores, never on their own attacks |
| Cost of a false alarm | One reliever puff, ICS-formoterol (GINA's preferred anti-inflammatory reliever), not salbutamol alone | Frequent salbutamol-only use is itself a GINA risk factor; the steroid also helps blunt a late response |
| Watch | Garmin (HR, HRV, SpO2, breathing rate, stress, sleep), read on the phone over Bluetooth through Garmin's Health SDK, so raw data never goes through Garmin's cloud | Team decision; the Standard SDK works without Garmin's servers. Commercial use needs a Garmin license or minimum order |
| Blood card's job | Predict a late (secondary) reaction only. It never confirms, grades or cancels an alert | Team decision (Dec 4). Severity comes from peak flow, SpO2 and the watch |
| When a card is used | After a yellow-zone attack, once the reliever is taken; at most one card per 24 h. Red zone = rescue steps + 911, no draw | Team timeline; soft limit for cost (no monthly or yearly cap) |
| Card | Tasso draw (median 250 uL) into a disposable cartridge with 3 antibody wells per marker; home reader averages them | Team device design (cost section) |
| Late-reaction rule | S1P above the person's baseline by more than the RCV, z = 0.67 (one-sided). RCV = z sqrt(1 + 1/k) sqrt(CVa^2 + CVi^2) | Low z because a missed late reaction is worse than 24 h of extra monitoring. CVi (10%) is an assumption |
| Histamine on the card | Not used for the late-reaction call | Plasma histamine peaks 5-10 min after exposure and stays at baseline during the late response (PMID 7693505) |
| Baseline draws | 3 in the first week (days 0, 3, 6), then one every 90 days | The RCV needs a personal S1P baseline |
| "Late likely" | 24 h of extra watch sensitivity (high threshold halved), peak-flow checks at 3 h and 6 h, prompt to step up the controller within 2 h | Durham 1988: airway responsiveness rises at 3 h, before the late response; the team timeline: inhaled steroid by 2 h blunts it |
