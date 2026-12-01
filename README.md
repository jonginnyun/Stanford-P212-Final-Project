# Classical and Quantum Chaos of a Bosonic Single-impurity Anderson Model

The [analysis notebook](Numerics/paper_analysis.ipynb) reproduces the figures in Jonginn Yun's Physics 212 paper. It generates the disorder realizations from fixed random seeds and requires no external data.

## Dependencies

The notebook was run with Python 3.13.7. Run the following command in a Python 3.13 environment to install the numerical libraries, JupyterLab, and the test runner.

```sh
python -m pip install numpy==2.3.3 scipy==1.16.2 matplotlib==3.10.6 numba==0.62.1 tqdm==4.67.1 jupyterlab==4.4.7 pytest
```

## Reproduce the figures

From the repository root, open the notebook with the same Python environment.

```sh
python -m jupyterlab Numerics/paper_analysis.ipynb
```

Select that environment's Python kernel and choose **Run → Run All Cells**. The first code cell contains the paper's parameters, random seeds, and output settings. Use the defaults for the paper figures. The classical Lyapunov scan takes the longest and shows progress as trajectories finish. With `save_figures = True` (the default), the final export cell writes the PDFs to [LaTex docs/figures](LaTex%20docs/figures/), replacing files with the same names.

## Run the tests

Run the test suite from the repository root.

```sh
python -m pytest Numerics/tests
```

The suite checks the numerical routines and runs the notebook on a small parameter grid, including PDF export to a temporary directory. One test for the zeroth power of the number operator is marked as an expected failure (`xfail`).

## Authorship

Jonginn Yun developed the physics, wrote the core numerical backend and the original analysis notebook, and wrote the paper. OpenAI Codex generated this README and performed the final code refactoring. Codex also helped debug and test the implementation, accelerated Yun's existing Lyapunov integrator with Numba, and helped prepare the figures.
