# GoPIM (HPCA 2025) – reduced-scale reproduction and two additions

Deliverables (project root = parent of this folder):

| What | Where |
|---|---|
| LaTeX report (IEEEtran) + compiled PDF | `../report/report.tex`, `../report/report.pdf` |
| Presentation (PowerPoint, 18 slides, speaker notes) | `../presentation/GoPIM_reproduction.pptx` |
| **Baseline results** (graphs + tables) | `baseline_results/figures`, `baseline_results/tables` |
| **Contribution results** (graphs + tables) | `contribution_results/figures`, `contribution_results/tables` |
| Longer technical notes | `REPORT.md` |
| Raw results | `results/` (`accuracy.jsonl` = every training run, `pipeline.json`, `ext_budget.json`, `ddi_real_vs_stat.json`) |

## Code
| File | Purpose |
|---|---|
| `gcn_sel.py` | GCN with selective vertex updating (full / degree / random / drift / drift×degree), interleaved mapping, adaptive-θ rule |
| `pim_model.py` | analytical pipeline model, energy, allocators (Serial, ReGraphX, SlimGNN-like, GoPIM greedy, our write/energy-aware one) |
| `predictor.py` | ML stage-time predictor |
| `ogb_loader.py` | loads real OGB graphs (ddi, collab, ppa, arxiv, …) for the hardware model |
| `run_accuracy.py`, `analyze_accuracy.py` | accuracy sweep (396 runs) and its tables |
| `run_pipeline.py`, `run_ext_budget.py`, `run_real_ddi.py` | hardware-model experiments |
| `make_figures.py` | every figure / table in the two result folders |
| `cli.py` | `python cli.py accuracy|pipeline|isu ...` |
| `tests/` | 28 unit tests: `PYTHONPATH=. python -m pytest -q tests` |

## Reproduce
```
pip install torch torch_geometric ogb scikit-learn matplotlib pytest
export PYTHONPATH=$PWD
python run_accuracy.py && python analyze_accuracy.py   # ~2.5 h on 15 cores, resumable
python run_pipeline.py && python run_ext_budget.py && python run_real_ddi.py
python make_figures.py
python -m pytest -q tests
```
