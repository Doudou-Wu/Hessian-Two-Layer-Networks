# Hessian of Two-Layer Networks

Group project for **Foundations of Deep Learning** (Prof. Aurelien Lucchi, University of Basel, HS26).

We study the Hessian of the training loss of two-layer neural networks
$f(x) = a^\top \sigma(Wx)$: its structure, eigenvalue spectrum, and how it evolves during training.

## Repository layout

```
src/hessian2l/   reusable code: models, data, Hessian computation, spectrum tools
experiments/     runnable experiment scripts (one file per experiment)
notebooks/       exploration and plotting
results/         saved numbers and figures (large files are git-ignored)
report/          write-up
notes/           reading notes, meeting notes, task split
tests/           sanity checks (e.g. autograd Hessian vs. finite differences)
```

## Setup

```bash
conda create -n hessian2l python=3.11 -y
conda activate hessian2l
pip install -r requirements.txt
pip install -e .
pytest -q
```

## Team

| Member | Main responsibility |
|---|---|
| Doudou Wu | Code & experiments |
| TBD | TBD |
| TBD | TBD |
