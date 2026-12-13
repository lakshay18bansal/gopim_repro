# GoPIM: Processing-in-Memory Pipeline Modelling and Optimization

A reduced-scale Python reproduction of **GoPIM (HPCA 2025)**, exploring pipeline scheduling, crossbar resource allocation and selective memory updates for graph convolutional network (GCN) training. The project extends the reproduced methodology with write/energy-aware allocation and drift-based vertex selection.

## Motivation

Processing-in-memory (PIM) reduces data movement by performing matrix-vector operations within memory arrays. For graph training, irregular neighbourhood sizes, costly memory writes and unequal pipeline stage times can nevertheless limit efficiency. This project studies these trade-offs through an analytical hardware model and separate software training experiments.

## Architecture and workflow

```mermaid
flowchart TD
    A[Graph workloads] --> B[GCN training model]
    A --> C[Analytical PIM model]
    B --> D[Selective vertex updates]
    C --> E[Crossbar mapping and stage cost estimation]
    E --> F[Pipeline scheduling and replica allocation]
    E --> G[Stage-time predictor]
    G --> F
    D --> H[Accuracy and write fraction]
    F --> I[Estimated latency, energy and utilization]
    H --> J[Experimental comparisons]
    I --> J
```

The two branches are complementary experiments, not a single end-to-end hardware execution engine. The analytical model uses 64 × 64 crossbars, 64-vertex micro-batches, a 29.31 ns read primitive and a 50.88 ns row-write primitive. These are model parameters, not measured timings from a physical device.

### Reproduced methodology

- **Pipeline scheduling:** models forward combination (CO), aggregation (AG) and backward local/global gradient stages (LC/GC). For L layers, the pipeline contains 4L stages. Completion times follow `F[j,i] = max(F[j-1,i], F[j,i-1]) + t[j,i]`.
- **Replica allocation:** uses a heap to repeatedly replicate the stage with the largest estimated execution time per replica, subject to a crossbar budget.
- **Interleaved mapping:** sorts vertices by degree and distributes them across crossbars to balance workloads.
- **Selective updating:** refreshes a degree-selected subset of vertex representations during training, retaining stale values for other rows until a periodic full refresh (every 20 epochs by default).
- **Stage-time prediction:** trains an MLP on analytical timing labels using workload features and a stage-type encoding. The model is evaluated against analytical labels, not hardware measurements.

## Extensions

### 1. Write- and energy-aware resource allocation

The baseline greedy heuristic uses an idealized time-per-replica estimate. In practice, replicating computation also requires refreshing replicated memory, and unequal micro-batches can leave replicas imbalanced.

The extended allocator estimates stage makespan with explicit computation and row-write costs, accounts for replicated write energy and static crossbar power, and explores a bottleneck-first allocation sequence. It retains the prefix with the lowest estimated energy-delay product (EDP = energy × time) rather than necessarily exhausting the budget. This is a heuristic, not a proof of globally optimal allocation.

### 2. Drift-based selective vertex updating

Instead of selecting vertices solely by degree, the software model scores how much their current representation differs from the stored representation:

`drift = norm(current - cached) / (norm(cached) + epsilon)`

Two policies are evaluated: drift alone and drift multiplied by `(1 + degree)`. Each crossbar has a local update quota. Unselected rows retain their previous values and are treated as constants during the forward pass. Periodic full refreshes limit staleness. The experiments compare these policies with full, random and degree-based updating.

## Experiments and selected results

The accuracy sweep covers Cora and Amazon Photo, four selective-update modes, eight thresholds (0.2–0.9), six seeds and full-update controls: 396 configured training runs. Hardware experiments compare serial, pipeline-only, ReGraphX-style, SlimGNN-like and GoPIM configurations. Larger graph workloads can be represented by synthetic statistics; the real DDI experiment checks sensitivity to that approximation.

Example from `results/ext_budget.json`, at a budget of 65,536 crossbars on Cora:

| Metric | Reproduced greedy allocator | Write/energy-aware allocator |
|---|---:|---:|
| Modelled epoch latency | 44.90 µs | 46.46 µs |
| Modelled energy | 4.24 mJ | 3.19 mJ |
| Allocated crossbars | 65,536 | 36,988 |

This corresponds to approximately 1.28× improvement in estimated EDP, with about 3.5% higher latency. The objective explicitly trades latency against energy and does not guarantee a speedup. Results vary with workload and budget.

## Repository structure

| File / directory | Role |
|---|---|
| `pim_model.py` | Crossbar cost model, pipeline timing, energy estimates and allocation heuristics |
| `gcn_sel.py` | GCN training, cached vertex representations and update selection policies |
| `predictor.py` | Learned stage-time estimator |
| `ogb_loader.py` | Loading real OGB graph workloads |
| `cli.py` | Small command-line interface for individual experiments |
| `run_accuracy.py`, `analyze_accuracy.py` | Resumable accuracy sweep and aggregation |
| `run_pipeline.py` | Baseline hardware-model and predictor experiments |
| `run_ext_budget.py` | Allocation comparison across crossbar budgets |
| `run_real_ddi.py` | Real versus statistics-matched DDI comparison |
| `make_figures.py` | Result visualization and table generation |
| `baseline_results/`, `contribution_results/` | Figures and tables |
| `results/` | Raw experiment outputs |
| `tests/` | Unit tests (28 documented in the original README) |

## Getting started

```bash
git clone https://github.com/lakshay18bansal/gopim_repro.git
cd gopim_repro
python -m pip install numpy torch torch_geometric ogb scikit-learn matplotlib pytest
export PYTHONPATH="$PWD"
```

Run individual experiments:

```bash
python cli.py accuracy --graph Cora --mode drift --theta 0.8 --seeds 3
python cli.py pipeline --graph Photo --budget 1048576 --aware
python cli.py isu --graph ddi
```

Reproduce the full experiment workflow:

```bash
python run_accuracy.py
python analyze_accuracy.py
python run_pipeline.py
python run_ext_budget.py
python run_real_ddi.py
python make_figures.py
python -m pytest -q tests
```

The accuracy sweep uses a 15-process pool and resumes from `results/accuracy.jsonl`. Dataset downloads may be required. For a shorter initial check, use the CLI with fewer seeds and epochs.

## Scope and limitations

- Reduced-scale reproduction using an analytical model in place of the original modified NeuroSim environment; not a cycle-accurate simulator or a hardware implementation.
- Hardware latency and energy are estimates under the stated cost and replication assumptions.
- Some larger workloads are statistics-matched approximations rather than full graph training runs.
- The learned predictor uses model-generated labels; agreement with the analytical model does not validate physical hardware timing.
- The drift policies are evaluated in software; the cost of calculating and selecting drift scores on real hardware is not established by these experiments.

## Reference

GoPIM, HPCA 2025 — original architecture and methodology reproduced in this project. The write/energy-aware allocator and drift-based selection policies are project extensions.
