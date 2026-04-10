# Python Scripts — Model3NL Computations

Each script demonstrates the computations behind one tab or sub-tab of the
nonlinear web page.  Scripts are intentionally short and self-contained.
No type hints.  Run from this folder.

## Setup

```bash
pip install -r requirements.txt
```

## Scripts

| File | Web Tab | What it demonstrates |
|------|---------|----------------------|
| `model.py` | — | Model definition, `ode()`, `rk4_step()`, `simulate()`, `linearise()` — shared by all scripts |
| `02_phase_portrait.py` | Phase Portrait | RK4 trajectories from 8 ICs, vector field, analytical limit cycle |
| `03_time_domain.py` | Time Domain | Free/step/impulse response, nonlinear vs μ=0 linear overlay |
| `04_linearisation.py` | Theory: DAE→SS | All 6 Jacobians step-by-step, A=M⁻¹(Fs−Gs), B, C derivation |
| `05_eigenvalues.py` | Eigenvalues | Char. poly, σ, ωd, ωn, ζ, eigenvectors, why residues are imaginary |
| `06_transfer_functions_residues.py` | TF & Residues | H_y, H_x, residue formula, Parseval H2 norm |
| `07_bode.py` | Bode | |H(jω)| and ∠H(jω), frequency table, margins |
| `08_nyquist.py` | Nyquist | Locus, GM, PM, critical point, conjugate branch |
| `09_controllability_observability.py` | System | Mc, Oc, PBH test, z observability change with μ |
| `10_gramians_h2_norm.py` | System | Lyapunov equations, Wc, Wo, H2 three ways, min energy |
| `11_bifurcation.py` | Bifurcation | Analytical vs numerical r_∞(μ), Hopf point, radial eigenvalue |
| `12_pole_placement.py` | Control: PP | Ackermann formula, desired char. poly, N pre-compensator |
| `13_lqr.py` | Control: LQR | CARE via scipy, K=R⁻¹BᵀP, cost interpretation, margins |
| `14_luenberger.py` | Control: Luenberger | Ackermann on dual, L_y vs L_x, z-observer, separation |
| `15_kalman_filter.py` | Control: Kalman | Filter CARE, L=SCᵀRn⁻¹, duality, error covariance |
| `16_lqg.py` | Control: LQG | Combined 4-state system, separation principle, speed ratio |
| `17_stability_root_locus.py` | Control: Stability | Root locus, GM, PM, CL poles vs K |

## Key model parameters

```python
P = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
```

- **a** = x,y damping  · **b** = x↔y coupling  · **c** = z damping
- **d** = y inertia    · **e** = z inertia      · **f** = x inertia
- **μ** = nonlinearity: 0 → linear · 1 → Hopf bifurcation · >1 → limit cycle

## Key formulas

| Formula | Location |
|---------|----------|
| `A = M⁻¹(Fs − Gs)` | `04_linearisation.py` |
| `λ = −a₁/2 ± j·√(4a₀−a₁²)/2` | `05_eigenvalues.py` |
| `R₁ = j·n₀/(2ωd)` (purely imaginary) | `06_transfer_functions_residues.py` |
| `‖H‖₂² = n₀²/(2a₁a₀)` | `06_transfer_functions_residues.py` |
| `r_LC = √((μ−1)/μ)` | `11_bifurcation.py` |
| `K = R⁻¹BᵀP`  (CARE) | `13_lqr.py` |
| `L = SCᵀRn⁻¹` (filter CARE) | `15_kalman_filter.py` |

## Running all scripts

```bash
# Run them sequentially (generates .png plots)
for f in 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17; do
    python ${f}_*.py
done
```

## Streamlit App

Interactive dual-mode visualisation app.

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Two modes

| Mode | Description |
|------|-------------|
| 🔄 Run Live | Adjust sliders → compute immediately → optional save to JSON |
| 📂 Load File | Pick a previously saved JSON from `outputs/` → visualise |

### Generating saved results

Run any script with `--save` to create a JSON in `outputs/`:

```bash
python 07_bode.py --save           # saves outputs/07_bode_default.json
python 11_bifurcation.py --save    # saves outputs/11_bifurcat_default.json
```

Or generate all defaults at once:

```bash
for f in 0?.py 1?.py; do python $f --save; done
```

Then switch the app to **Load File** mode and select any saved result.

### Adding a new test case

1. Set your custom parameters in the script or pass them to the `compute_*()` function from `analyses.py`
2. Save to a uniquely-named JSON in `outputs/`
3. The app will automatically detect and offer to load any JSON whose filename starts with the analysis number prefix (e.g. `07_*` for Bode)

```python
from analyses import compute_bode, save_result
p = dict(a=2, b=1, c=3, d=0.5, e=0.5, f=1, mu=1.5)
save_result(compute_bode(p), "outputs/07_bode_custom_mu1.5.json")
```
