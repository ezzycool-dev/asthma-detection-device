# Sources

Every number used in the v0.2 design, grouped by what it supports. Sources
marked **low quality** are context only and are not cited in reports.

## Histamine timing and sample type

- Bhat KN et al. Plasma histamine changes during provoked bronchospasm in asthmatic patients. *J Allergy Clin Immunol* 1976;58:647-56. Plasma histamine rose within 5 min of inhaled allergen (1.4 to 3.5 ng/mL), 1.9 by 30 min; no rise with methacholine.
- Busse WW, Swenson CA. The relationship between plasma histamine concentrations and bronchial obstruction to antigen challenge in allergic rhinitis. *J Allergy Clin Immunol* 1989;84:658-66. Plasma histamine 73 to 1071 pg/mL, peak ~5 min after allergen, baseline by 30 min.
- Heavey DJ et al. Histamine released locally after intradermal antigen challenge in man. *Br J Clin Pharmacol* 1984;18:915-9. Local peak 2-15 min.
- Ohtsuka T et al. *Ann Allergy* 1993;71:139-46. After food challenge, histamine raised at 2 and 4 h, tryptase at 4 h.
- Miliani A et al. Twenty-four-hour rhythmic variations of histamine in human female blood. *Biol Rhythm Res* 2000;31:136-45. 24 h rhythm (acrophase ~01:20 in women); whole-blood histamine ~0.15 ug/mL, several hundred times plasma.
- Bugalho de Almeida AA, Zimmermann I, Ulmer WT. Histamingehalt des arteriellen und venösen Vollblutes, Plasmas und der basophilen Granulozyten bei Patienten mit chronisch obstruktiver Bronchitis und gesunden Versuchspersonen. *Klin Wochenschr* 1982;60:673-80. >=80% of whole-blood histamine in basophils.
- Christ P et al. The circadian clock drives mast cell functions in allergic reactions. *Front Immunol* 2018;9:1526. Histamine and tryptase peak at night.
- Wagner A et al. *Adv Dermatol Allergol* 2019;36:538-43. Lower DAO, higher blood histamine in allergic patients.
- Lamkin Clinic, Whole blood histamine reference page. **Low quality** (functional medicine clinic).

## S1P

- Kowal K et al. Altered sphingolipid metabolism is associated with asthma phenotype in house dust mite-allergic patients. *Allergy Asthma Immunol Res* 2019;11:330-42. S1P 168 to 215 pmol/mL at 45 min in dual responders; tracks late-response severity (r = 0.60).
- Ammit AJ et al. Sphingosine 1-phosphate modulates human airway smooth muscle cell functions that promote inflammation and airway remodeling in asthma. *FASEB J* 2001;15:1212-4.
- Roviezzo F et al. S1P-induced airway smooth muscle hyperresponsiveness and lung inflammation in vivo. *Br J Pharmacol* 2015;172:1882-93.
- Baranowski M et al. Exercise increases plasma levels of sphingoid base-1 phosphates in humans. *Acta Physiol* 2011;203:373-80 (cited via Kowal 2019).
- Grasso et al. *Anal Bioanal Chem* 2023;415:6573-82 and Seidita et al. *iScience* 2024;27:111168. Lab S1P methods; no point-of-care test.

## Sensor platform

- Wyss Institute. abbieSense anaphylaxis diagnostic; Overhauling diagnostics for better patient care (2019). Histamine from a drop of blood in ~5-10 min; coating keeps >80% sensitivity after a month in plasma.
- Timilsina SS et al. Enabling multiplexed electrochemical detection of biomarkers with high sensitivity in complex biological samples. *Acc Chem Res* 2021;54:3529-39. Control electrode, no cross-signal between electrodes, single-digit pg/mL from 15 uL.
- Wyss Institute. eRapid: developing a multiplexed electrochemical diagnostic platform from the ground up (2021).
- Mairal-Lerga et al. *J Hazard Mater* 2025;494:138540. Aptamer strip test for histamine, 2 uL finger prick, <10 min, LOD ~1 ng/mL.

## Wearables

- Huffaker MF et al. Passive nocturnal physiologic monitoring enables early detection of exacerbations in children with asthma. *AJRCCM* 2018;198:320-8. 47% sensitivity, 96% specificity; nocturnal HR the strongest predictor, RR also important; symptoms flagged on 35% of nights the day before (20-36% across the 14 days before). Basis for the overnight signal (v0.3.1); gives no effect size in bpm.
- Apple Support. How to use the Blood Oxygen app on Apple Watch; Apple Newsroom, An update on Blood Oxygen for Apple Watch in the US (Aug 2025).
- Predictor Solutions blog, Wearables and remote monitoring (2026). **Low quality** (vendor blog).

## Adherence and self-testing

- Brummer LE et al. *eClinicalMedicine* 2026;94:103838. COVID self-test uptake 57%, schedule adherence 76% (88% one-off, 53% twice weekly).
- Herbert C et al. *JMIR Form Res* 2022;6:e38113. 35.9% highly adherent over 12 weeks.
- Fisher KA et al. *JAMA Netw Open* 2025 (via MedPage Today). 30% of US adults would not or might not self-test.
- Bien-Gund C et al. *JAMA Netw Open* 2021;4:e2034001. 86% motivated to self-test.
- Borek AJ et al. *BMC Public Health* 2025;25:695. 71-100% find self-testing acceptable; blood sampling harder.
- Smith IP et al. *BMJ Open Diabetes Res Care* 2023;11:e003025. Finger-prick adherence 20-88%; cost 5x more important than other device features.
- Adherence to self-monitoring of blood glucose, Al-Ahsa primary care study (Saudi Arabia). 14% highly adherent; finger pain a barrier.

## Alerts

- Newton N et al. Experiences of alert fatigue and its contributing factors in hospitals. *J Med Internet Res* 2026.
- Gani I et al. Understanding alert fatigue in primary care. *J Med Internet Res* 2025;27:e62763.
- Clej E et al. Why nurses intend to override AI alerts. *Healthcare* 2026;14:2063.
- Dexcom G7 alert profiles and FreeStyle Libre 3 alarm documentation (manufacturer pages). Night profiles and a mandatory urgent-low alarm.

## Clinical definitions

- Reddel HK et al. An official ATS/ERS statement: asthma control and exacerbations. *AJRCCM* 2009;180:59-99.
- GINA 2026 Strategy Report; Australian Asthma Handbook; NAEPP criteria. SpO2 cut-offs (92%, 95%).
- Tsang KCH et al. *Scientific Data* 2023;10:370. AAMOS-00 dataset.
- Ke G et al. LightGBM. *NeurIPS* 2017.

## App design (UI references)

- Baráth S. Glucose monitoring app (FreeStyle Libre 3 redesign). Figma Community design file. https://www.figma.com/community/file/1280633137808422785/glucose-monitoring-app. Layout reference for the app prototype; check the file's license before reusing assets.

## Added in v0.5

- Schwartz LB. Diagnostic value of tryptase in anaphylaxis and mastocytosis. Immunol Allergy Clin North Am. 2006;26(3):451-63. (Plasma histamine peaks 5-10 min after mast-cell activation and returns to baseline within 15-60 min.)
- Tattersfield AE, Postma DS, Barnes PJ, et al. Exacerbations of asthma: a descriptive study of 425 severe exacerbations. Am J Respir Crit Care Med. 1999;160(2):594-9. (PEF and symptoms worsen over several days before severe exacerbations.)
- Sjoding MW, Dickson RP, Iwashyna TJ, Gay SE, Valley TS. Racial bias in pulse oximetry measurement. N Engl J Med. 2020;383(25):2477-8. (Occult hypoxemia missed ~3x more often in Black patients.)
- Global Initiative for Asthma. Global Strategy for Asthma Management and Prevention. 2026. (Action-plan PEF zones; SpO2 < 92% as a severe sign.)

## Added in v0.7

- Durham SR, Craddock CF, Cookson WO, Benson MK. Increases in airway responsiveness to histamine precede allergen-induced late asthmatic responses. J Allergy Clin Immunol. 1988;82(5 Pt 1):764-70. (8 of 14 allergic adults had a definite late response; airway responsiveness 3 h after allergen predicted its size, r = 0.86. Measures inhaled-histamine responsiveness, not blood histamine.)
- Plasma histamine during early and late asthmatic responses: PubMed 7693505. (Plasma histamine rose from 0.22 to 0.64 ng/mL 10 min after allergen and did not differ from baseline during the late response.)
- Weitoft M, et al. Plasma proteome changes linked to late phase response after inhaled allergen challenge in asthmatics. Respir Res. 2022;23:50. doi:10.1186/s12931-022-01968-0. (Serial plasma from 18 single and 14 dual responders; supports blood changes tracking the late response; proteins, not histamine or S1P; data PRIDE PXD027091.)
- de Hond AAH, et al. Machine learning did not beat logistic regression in time series prediction for severe asthma exacerbations. Sci Rep. 2022;12:20363. (Benchmark: AUC 0.88, sensitivity 0.84, specificity 0.82 from home PEF, night waking and reliever use.)
- Garmin Health SDK overview, developer.garmin.com/health-sdk. (Standard SDK reads all health data on the phone without Garmin's servers; Companion SDK streams HR, Pulse Ox, respiration and stress.)
- Kowal K, et al. Altered sphingolipid metabolism is associated with asthma phenotype in house dust mite-allergic patients. Allergy Asthma Immunol Res. 2019;11(3):330-42. doi:10.4168/aair.2019.11.3.330. (Plasma S1P rose during the early response only in patients who also had a late response; the rise correlated with late-response severity.)

