# synthetic_ehr

Research code and manuscripts for two papers on synthetic diagnosis-code records.

| Paper | Directory | PyHealth branch (`chufangao/PyHealth`) |
|---|---|---|
| How Many Decoding Steps Do Diagnosis Codes Need? | `paper1/` | `anyorder-step-budget` |
| Training-free prevalence calibration for EHR generators | `paper2/` | `prevalence-control` |

Reproduce paper2: `conda activate longehr && bash paper2/reproduce.sh` (`--smoke` for a
wiring check). paper1 entry point: `paper1/code/run_anyorder.py`.

`plan_pyhealth_contributions.md` describes the move of the library code into PyHealth.
`data/` and `results/` are local only.
