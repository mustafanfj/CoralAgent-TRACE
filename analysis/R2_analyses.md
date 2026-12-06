# Reviewer 2 analyses (post hoc, no API calls)

## R2.3 Reference answers on the held-out set
- n = 2400; yes/no 843 (35.1%); numeric 78 (3.2%); three words or fewer 2349 (97.9%)
- by type: {'color_visual': 347, 'presence_count': 400, 'genus_taxonomy': 349, 'bleaching_health': 555, 'morphology_visual': 349, 'other': 400}

## R2.3 Scoring robustness
Accuracy and paired difference (CoralAgent-TRACE minus comparator, pp, 95% image-cluster CI) under each scorer.

| Comparator | Set | Scorer | TRACE acc | Comparator acc | Difference (95% CI) | McNemar p |
|---|---|---|---|---|---|---|
| Strict GPT-5 | H | S0 reported | 0.520 | 0.500 | +2.0 (+0.4 to +3.6) | 0.011 |
| Strict GPT-5 | H | S1 full match | 0.520 | 0.500 | +2.0 (+0.4 to +3.6) | 0.011 |
| Strict GPT-5 | H | S2 exact only | 0.480 | 0.458 | +2.2 (+0.7 to +3.8) | 0.004 |
| GPT-4.1 | H | S0 reported | 0.520 | 0.527 | -0.7 (-2.8 to +1.3) | 0.529 |
| GPT-4.1 | H | S1 full match | 0.520 | 0.527 | -0.7 (-2.8 to +1.3) | 0.529 |
| GPT-4.1 | H | S2 exact only | 0.480 | 0.403 | +7.8 (+5.8 to +9.6) | 0.000 |
| Grok-4.3 | H | S0 reported | 0.520 | 0.482 | +3.8 (+1.5 to +6.0) | 0.000 |
| Grok-4.3 | H | S1 full match | 0.520 | 0.482 | +3.8 (+1.5 to +6.0) | 0.000 |
| Grok-4.3 | H | S2 exact only | 0.480 | 0.369 | +11.2 (+9.2 to +13.2) | 0.000 |
| Generic GPT-5 agent | H100 | S0 reported | 0.545 | 0.503 | +4.2 (+1.3 to +7.0) | 0.006 |
| Generic GPT-5 agent | H100 | S1 full match | 0.545 | 0.503 | +4.2 (+1.3 to +7.0) | 0.006 |
| Generic GPT-5 agent | H100 | S2 exact only | 0.508 | 0.457 | +5.2 (+2.5 to +7.8) | 0.000 |
| Single GPT-5 call | H100 | S0 reported | 0.545 | 0.495 | +5.0 (+2.2 to +7.8) | 0.002 |
| Single GPT-5 call | H100 | S1 full match | 0.545 | 0.495 | +5.0 (+2.2 to +7.8) | 0.002 |
| Single GPT-5 call | H100 | S2 exact only | 0.508 | 0.450 | +5.8 (+3.0 to +8.5) | 0.000 |
| GPT-5 self-consistency | H100 | S0 reported | 0.545 | 0.522 | +2.3 (-0.5 to +5.3) | 0.170 |
| GPT-5 self-consistency | H100 | S1 full match | 0.545 | 0.522 | +2.3 (-0.5 to +5.3) | 0.170 |
| GPT-5 self-consistency | H100 | S2 exact only | 0.508 | 0.488 | +2.0 (-0.8 to +5.0) | 0.241 |
| Strict GPT-5 (subset) | H100 | S0 reported | 0.545 | 0.520 | +2.5 (-0.2 to +5.2) | 0.115 |
| Strict GPT-5 (subset) | H100 | S1 full match | 0.545 | 0.520 | +2.5 (-0.2 to +5.2) | 0.115 |
| Strict GPT-5 (subset) | H100 | S2 exact only | 0.508 | 0.483 | +2.5 (-0.2 to +5.2) | 0.115 |

- CoralAgent-TRACE: answers credited by S0 1249, of which credited by exact match 1153 (92.3%)
- Strict GPT-5: answers credited by S0 1201, of which credited by exact match 1099 (91.5%)
- GPT-4.1: answers credited by S0 1265, of which credited by exact match 967 (76.4%)
- Grok-4.3: answers credited by S0 1158, of which credited by exact match 885 (76.4%)

## R2.5 Visible-bleaching operating points (held-out, post hoc)
- task questions 338: visible 51, none 287

| Operating point | Sensitivity | Specificity | Precision | TP | FP |
|---|---|---|---|---|---|
| Default (final answer) | 0.333 | 0.864 | 0.304 | 17 | 39 |
| Flag if final or focused VQA says visible | 0.333 | 0.861 | 0.298 | 17 | 40 |
| Flag if any evidence source says visible | 0.647 | 0.540 | 0.200 | 33 | 132 |
| Strict GPT-5 (reference) | 0.647 | 0.544 | 0.201 | 33 | 131 |
| GPT-4.1 (reference) | 0.627 | 0.477 | 0.176 | 32 | 150 |
| Grok-4.3 (reference) | 0.941 | 0.334 | 0.201 | 48 | 191 |

### Evidence-based referral (screening workflow)
A case is referred when the evidence sources disagree (prior, focused VQA and final answer not all equal) or GUARD did not mark the answer as supported. A bleached case counts as caught if flagged as bleached or referred.
- bleached cases caught (flagged or referred): 33/51 = 0.647
- referral workload: 141/338 = 0.417 of task questions
- accuracy of the answers accepted without referral: 163/197 = 0.827
- missed cases where prior and focused VQA both did not see bleaching: 18/34
