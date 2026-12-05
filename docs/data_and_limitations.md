# Data, labels and known limitations

## How attacks are labelled

Severity follows the ATS/ERS 2009 task force definitions (Reddel et al.,
*AJRCCM* 2009), applied to each person-day in AAMOS-00:

| Severity | Evidence that day |
| --- | --- |
| Severe | Oral steroids, ER visit or hospital admission (weekly questionnaire) |
| Moderate | Peak flow below 80% of personal best, or reliever puffs above $\max(2\times\text{usual}, \text{usual}+2)$, where usual is the median of the previous 14 days |
| Mild | Symptoms plus reliever use, without moderate evidence |

Neighbouring attack days (gap of 1 day or less) merge into one episode. Onset is the
earliest inhaler puff or low peak flow that day, otherwise noon. Severity is
the worst day in the episode.

On the real data this gives **200 episodes** (70 mild, 102 moderate, 28
severe). 106 have an hour-level onset time and 94 only a day.

## Known limitations

1. **Biomarkers are synthetic.** No public dataset pairs histamine or S1P with attack labels. The generator follows published allergen-challenge shapes (early histamine spike that clears in 15-30 min; S1P rise in dual responders, late responses 3-8 h before onset), but the results test the pipeline and do not show clinical accuracy.
2. **Breathing rate and SpO2 are synthetic.** The Mi Band 3 in AAMOS-00 records heart rate, steps and activity only. SpO2 falls more for more severe attacks by construction, which makes severity easier to grade than it may be in reality.
3. **People are simulated.** Whether a prompt is answered (60-80%), how long people take to start a check (2-20 min), peak-flow effort (6% reading noise) and device failures (5%) are drawn at random; real behaviour will differ, and the answer rate may depend on how often the app prompts.
4. **The overnight signal is assumed.** The nightly HR/RR rise before attacks comes from a pediatric bed-sensor study that reports no effect size; its size and share (40% of attacks, +4 bpm, +1.5 breaths/min) are our assumptions, added on top of the real AAMOS heart rate. Results are reported with and without it.
5. **Exercise is a coarse label.** AAMOS-00 activity codes (walking, running) stand in for exercise; the watch's own workout detection will be better.
6. **Small cohort.** 22 adults; 20 have watch data, so the model uses 20.
7. **Onset times are coarse.** About half the episodes only have a day, which limits how much the 15-minute window can be trusted.
8. **Chronic symptoms.** One participant reports symptoms nearly every day, which the labelling rule turns into one 101-day mild episode. A real deployment would need a separate rule for chronic poor control.
9. **Weekly questionnaire timing.** Oral steroids and hospital visits are reported weekly, so their day is estimated (steroids placed 3 days before the report).
10. **The GRU may be learning the simulation.** Breathing rate and SpO2 follow smooth curves designed by the team, including the assumed overnight rise, and a sequence model may be especially good at picking up these built-in pre-attack ramps. Leave-one-person-out testing keeps each test person out of training but cannot catch this, because every person's synthetic signals come from the same rules. Its settings (4 h window, 32 units) were chosen, not tuned, and 20 people is little data for a neural network.
11. **Peak flow is synthetic.** AAMOS-00 has a few PEF readings a day, too sparse to time a check after a prompt, so the PEF a check reads comes from the generator (slow fall over 3 days, early-phase dip after the exposure for late responses, main fall from up to an hour before onset). These sizes are assumptions; the real AAMOS PEF is still used for the attack labels.
12. **No personal blood baseline in v0.5.** Without daily calm tests, histamine and S1P are compared to population values, and the blood model's severity outputs fall to chance. Calm values from green-zone checks, or a few onboarding draws, could restore a personal baseline within the ~12 tests/year budget.
13. **Reliever puffs only pause the team rule.** Puffs are not given to the ML models, because the attack labels are built from the same puffs and would leak the answer. The smart-inhaler log gives only the hour, so the pause covers that hour plus 30 min.
14. **GINA labels from diary data.** AAMOS-00 has no clinician-confirmed exacerbations. GINA's "change in treatment" is read from the smart inhaler (rescue use well above usual), the preventer and oral-steroid questions and ER / hospital answers; oral-steroid courses only give the week. Only 8 of 136 attacks are severe, so severity cannot be learned yet.
15. **The 85% target is not met.** Day-ahead signal in this data is weak (AUROC about 0.6 with heart rate, activity, sleep and pollen). Reaching 85% would need data this study does not have: the research watch's real breathing rate and SpO2 before attacks, longer wear, and many more people and attacks.
16. **Thresholds do not always transfer between people.** At about 3 check prompts a day, thresholds tuned on calibration people for 1 false alert a week gave the test people about 4.6 a week. Per-person calibration after a few weeks of use is the next step.
17. **The Mi Band 3.** AAMOS-00 used a budget fitness band (heart rate, activity, sleep; no breathing rate or SpO2). Results on it do not show how the research watch would do.
18. **The headline catch rate uses app data that sits close to the label.** The morning model reads previous days' reliever puffs and symptom answers (v0.7.1: no peak flow; the device has no meter), and GINA moderate attacks are partly defined by a rise in puffs or a low peak flow. Only past days are used (tested), but a puff count that is climbing towards the label's cut-off is a genuine early sign and a partly built-in one. The catch rate on attacks with non-peak-flow evidence is reported separately for this reason.
19. **Thresholds set on pooled other people.** Each person's morning threshold is the score that catches 90% of the other people's attacks; their scores come from models that included the test person in training, which may flatter the threshold slightly.
20. **Late reactions are simulated.** AAMOS-00 records neither blood values nor which attacks had a late response. The card's sensitivity and specificity come from S1P rises calibrated to Kowal 2019 (+28% in late responders, 168 to 215 nM; a fifth of that otherwise, although Kowal saw a fall in early-only responders), an assumed within-person S1P variation of 10% and a 57% late-response share (Durham 1988). Kowal 2019 is the only human study we found showing plasma S1P rising early in people who go on to a late response (22 patients); the card must confirm it.
21. **Cards per year are high.** One card per yellow-zone attack gives about 25 cards per person-year on the AAMOS-00 attacks (GINA moderate includes days of rescue use well above usual), plus baseline draws. The cost section should use this number, or a stricter rule (e.g. only after a confirmed early response).
22. **Attack labels still use the study's peak flow.** The device has no peak-flow meter (v0.7.1), but the AAMOS-00 attack labels (GINA moderate: peak flow under 80% of best with symptoms) come from the study's own meter. That is the answer key, not a device input.

