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
python -m ipykernel install --user --name hessian2l --display-name "Python (hessian2l)"
pytest -q
```

- `pip install -e .` is required: it makes `from hessian2l import ...` work everywhere (notebooks, scripts).
- The notebooks use the Jupyter kernel **Python (hessian2l)** registered by the line above.
- MNIST / Fashion-MNIST are downloaded automatically into `data/` on first use (git-ignored).
- After changing code in `src/hessian2l/`, restart the notebook kernel to pick up the changes.

