# DAE Analysis Suite

**Live app:** https://gautierbureau.github.io/dae-analysis/

An interactive analysis platform for Differential-Algebraic Equation (DAE) systems, covering the full pipeline from DAE derivation to frequency analysis, controllability, observer design, optimal control, and bifurcation theory.

## Modules

| Module | Description |
|--------|-------------|
| **Static Reference** | 25 analytical sections — state-space derivation, eigenvalues, transfer functions, controllability, residues, LQR, Kalman (MathJax rendered) |
| **Interactive Linear Analysis** | Full interactive analysis of Model3Diff2Alg: Bode, Nyquist, Time Domain, Pole-Zero, System analysis, Control (LQR, Luenberger, Kalman, LQG) |
| **Interactive Nonlinear Analysis** | Van der Pol / Stuart-Landau model with phase portrait, bifurcation diagram, and all control design tabs |
| **Power Systems Tutorial** | SMIB classical model: power-angle curve, electromechanical mode, fault-clearing simulation |

## Stack

- **Frontend:** React 18 + Vite (deployed to GitHub Pages)
- **Python scripts:** NumPy / SciPy numerical computations + optional Streamlit app

## Development

```bash
# JavaScript
npm ci
npm test
npm run dev

# Python
cd python_scripts
pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

See [AGENTS.md](AGENTS.md) for a full developer reference.
