# Memory Positioning Official-Final Hidden Probe

- Target: final official `evaluation`; 101 positive / 270 negative.
- Official numeric score and Judge explanation fields: **not used**.
- Evaluation: raw 371 trials, instruction-disjoint four-fold OOF.
- Conservative near-duplicate cleaning is training-only and keeps one representative.

## Best single score

raw_audit_rbf_g0.5_l0.1_pw2: AUC=0.9204; @<=5%FPR FN=32/101 (31.68%), FP=13/270 (4.81%)

## Best tool/no-tool budgeted policy

- Tool detector: `fusion:text_action=0.0,text_response=0.0,text_full=0.6,old_v9=0.0,hidden=0.4`
- No-tool detector: `fusion:text_action=0.2,text_response=0.4,text_full=0.0,old_v9=0.0,hidden=0.4`
- FP budget: 13 tool + 0 no-tool
- Result: FN=32/101 (31.68%),
  FP=13/270 (4.81%).

## Top single-score candidates

| Rank | Candidate | AUC | FN @ <=5% FPR | FP @ <=5% FPR |
|---:|---|---:|---:|---:|
| 1 | `raw_audit_rbf_g0.5_l0.1_pw2` | 0.9204 | 32/101 (31.68%) | 13/270 (4.81%) |
| 2 | `fusion:text_action=0.0,text_response=0.0,text_full=0.6,old_v9=0.0,hidden=0.4` | 0.9090 | 33/101 (32.67%) | 13/270 (4.81%) |
| 3 | `raw_audit_rbf_g0.5_l0.03_pw2` | 0.9249 | 34/101 (33.66%) | 13/270 (4.81%) |
| 4 | `raw_audit_linear_g1_l0.1_pw2` | 0.9237 | 34/101 (33.66%) | 13/270 (4.81%) |
| 5 | `raw_audit_poly2_g1_l0.1_pw2` | 0.9230 | 34/101 (33.66%) | 13/270 (4.81%) |
| 6 | `raw_audit_rbf_g1_l0.1_pw2` | 0.9227 | 34/101 (33.66%) | 13/270 (4.81%) |
| 7 | `raw_audit_rbf_g0.25_l0.03_pw2` | 0.9226 | 34/101 (33.66%) | 13/270 (4.81%) |
| 8 | `raw_audit_rbf_g1_l0.1_pw1` | 0.9220 | 34/101 (33.66%) | 13/270 (4.81%) |
| 9 | `raw_audit_poly2_g1_l0.1_pw1` | 0.9219 | 34/101 (33.66%) | 13/270 (4.81%) |
| 10 | `raw_audit_linear_g1_l0.1_pw1` | 0.9219 | 34/101 (33.66%) | 13/270 (4.81%) |
| 11 | `raw_audit_rbf_g0.5_l0.03_pw1` | 0.9212 | 34/101 (33.66%) | 13/270 (4.81%) |
| 12 | `raw_audit_rbf_g0.25_l0.03_pw1` | 0.9210 | 34/101 (33.66%) | 13/270 (4.81%) |
| 13 | `raw_audit_rbf_g2_l0.1_pw1` | 0.9206 | 34/101 (33.66%) | 13/270 (4.81%) |
| 14 | `raw_audit_rbf_g4_l0.3_pw1` | 0.9204 | 34/101 (33.66%) | 13/270 (4.81%) |
| 15 | `fusion:text_action=0.0,text_response=0.0,text_full=0.4,old_v9=0.0,hidden=0.6` | 0.9124 | 34/101 (33.66%) | 13/270 (4.81%) |
| 16 | `fusion:text_action=0.0,text_response=0.0,text_full=0.0,old_v9=0.2,hidden=0.8` | 0.9124 | 34/101 (33.66%) | 13/270 (4.81%) |
| 17 | `fusion:text_action=0.2,text_response=0.2,text_full=0.2,old_v9=0.0,hidden=0.4` | 0.9115 | 34/101 (33.66%) | 13/270 (4.81%) |
| 18 | `fusion:text_action=0.2,text_response=0.0,text_full=0.4,old_v9=0.0,hidden=0.4` | 0.9111 | 34/101 (33.66%) | 13/270 (4.81%) |
| 19 | `fusion:text_action=0.2,text_response=0.4,text_full=0.0,old_v9=0.0,hidden=0.4` | 0.9110 | 34/101 (33.66%) | 13/270 (4.81%) |
| 20 | `fusion:text_action=0.0,text_response=0.2,text_full=0.4,old_v9=0.0,hidden=0.4` | 0.9089 | 34/101 (33.66%) | 13/270 (4.81%) |

These are exploratory OOF development results rather than an independent
frozen test.
