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
3. **People are simulated.** Whether a prompt is answered (60-80%), how long people take to start a test (2-20 min), device failures (5%) and daily calm tests are drawn at random; real behaviour will differ, and the answer rate may depend on how often the app prompts.
4. **The overnight signal is assumed.** The nightly HR/RR rise before attacks comes from a pediatric bed-sensor study that reports no effect size; its size and share (40% of attacks, +4 bpm, +1.5 breaths/min) are our assumptions, added on top of the real AAMOS heart rate. Results are reported with and without it.
5. **Exercise is a coarse label.** AAMOS-00 activity codes (walking, running) stand in for exercise; the watch's own workout detection will be better.
6. **Small cohort.** 22 adults; 20 have watch data, so the model uses 20.
7. **Onset times are coarse.** About half the episodes only have a day, which limits how much the 15-minute window can be trusted.
8. **Chronic symptoms.** One participant reports symptoms nearly every day, which the labelling rule turns into one 101-day mild episode. A real deployment would need a separate rule for chronic poor control.
9. **Weekly questionnaire timing.** Oral steroids and hospital visits are reported weekly, so their day is estimated (steroids placed 3 days before the report).
10. **The GRU may be learning the simulation.** Breathing rate and SpO2 follow smooth curves designed by the team, including the assumed overnight rise, and a sequence model may be especially good at picking up these built-in pre-attack ramps. Leave-one-person-out testing keeps each test person out of training but cannot catch this, because every person's synthetic signals come from the same rules. Its settings (4 h window, 32 units) were chosen, not tuned, and 20 people is little data for a neural network.
