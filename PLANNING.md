# Power Systems Tutorial — Development Plan

## Overview

This project extends the DAE analysis platform with an interactive
tutorial on power systems dynamics. Users (new team members) will
progress through increasingly complex synchronous machine models and
controls, gaining hands-on intuition for small-signal stability,
modal analysis, forced oscillations, and inter-area phenomena.

Each phase delivers:
- **Python scripts** — stand-alone numerical models + analyses
- **React chapters** — interactive, guided lessons modelled on the
  `NonlinearSystem.jsx` page (not `LinearSystem.jsx`)

---

## Tracking Legend

- `[ ]` Not started
- `[~]` In progress
- `[x]` Done

---

## Appendix A — DAE Formulation & BDF1-Newton Solver (Didactic)

**Goal:** Show, on the simplest possible model, how a power system ODE
can be reformulated as a semi-explicit index-1 DAE and solved with the
Backward Differentiation Formula of order 1 (BDF1 = implicit Euler)
combined with Newton iteration at each step.

**Why this matters:**
In higher-order models (3rd order and above) and multi-machine networks,
the algebraic constraints (stator equations, network equations, controller
outputs) cannot be substituted analytically.  The system is then a true
DAE that requires an implicit integrator.  BDF is the industry standard
(used by PSS/E, DIgSILENT PowerFactory, and scipy's `solve_ivp(method='BDF')`).
This appendix builds the foundations from scratch, then Phases 3–8 apply
the lessons by switching to `scipy.integrate.solve_ivp(method='Radau')`.

**Note on BDF1 vs higher-order BDF:**
BDF1 (implicit Euler, first-order accurate) is used here **for teaching**,
not for production accuracy.  For Phases 3–8, `scipy.solve_ivp` with
`method='Radau'` (implicit RK, variable-order) or `method='BDF'`
(variable-order BDF up to order 5) is recommended; see the "Integrator
choice" analysis in the repo discussion.

### DAE Formulation (SMIB Classical, Pe as algebraic variable)

```
Differential:  dδ/dt  = Δω                                   (1)
Differential:  dΔω/dt = (ωs/2H)·(Pm − Pe − D·Δω/ωs)         (2)
Algebraic:     0      = Pe − (E′·V/Xs)·sin(δ)                 (3)
```

State vector: **x = [δ, Δω, Pe]ᵀ** — 2 differential + 1 algebraic

Mass matrix:  **M_dae = diag(1, 1, 0)**  (zeros mark algebraic rows)

### BDF1 discretisation (one step n → n+1)

Solve **F(x_{n+1}) = 0** for unknown x_{n+1}:

```
F₁ = (δ − δₙ)/h − Δω                                       = 0
F₂ = (Δω − Δωₙ)/h − (ωs/2H)·(Pm − Pe − D·Δω/ωs)           = 0
F₃ = Pe − (E′V/Xs_eff)·sin(δ)                               = 0
```

Analytical Jacobian **J = ∂F/∂x_{n+1}**:

```
J = [ 1/h,                         −1,               0      ]
    [ 0,          1/h + D/(2H),     ωs/(2H)                  ]
    [ −(E′V/Xs_eff)·cos(δ),          0,               1      ]
```

Newton iteration (solves F = 0 at each step):

```
x⁽⁰⁾ = xₙ                    (initial guess = previous step)
x⁽ᵏ⁺¹⁾ = x⁽ᵏ⁾ − J(x⁽ᵏ⁾)⁻¹ · F(x⁽ᵏ⁾)
Stop when ‖F‖₂ < 10⁻¹⁰
```

Convergence: typically **2–3 Newton iterations** per step for this
well-conditioned index-1 problem.

### A-stability: why BDF1 can use larger step sizes than RK4

With default SMIB parameters the A matrix eigenvalues are
**λ ≈ −0.52** and **λ ≈ −62.3 rad/s** (both real, overdamped).
RK4 stability limit for the fast mode: **h ≤ 2.785/62.3 ≈ 0.045 s**.
BDF1 is **A-stable** — stable for all h > 0 at the cost of first-order
accuracy.  The script demonstrates this with h = 0.8·h_max (both stable)
and h = 1.2·h_max (RK4 diverges, BDF1 remains bounded).

### Tasks

#### Python
- [x] `ps_smib_dae_bdf1.py` — standalone didactic script:
      - Self-contained (no imports from other ps_*.py scripts)
      - DAE residual F and analytical Jacobian J
      - Newton iteration from scratch (no scipy.optimize)
      - BDF1 simulator returning [δ, Δω, Pe] including the algebraic Pe
      - Four comparison figures:
          1. DAE-BDF1 vs ODE-RK4 vs Linearised (perturbation + fault)
          2. Algebraic Pe(t): explicit from DAE vs post-computed from ODE
          3. Newton convergence: iterations/step + residual decay
          4. Stability demo: BDF1 stable vs RK4 diverging at h > h_max

#### React
- [x] Theory tab of Chapter 1 — "DAE vs ODE Formulation" subsection added:
      - ODE vs DAE comparison table (2-state substituted vs 3-state explicit)
      - Mass matrix M_dae = diag(1,1,0) explanation
      - BDF1 F₁, F₂, F₃ equations with live Jacobian (h=0.01 s, current δ₀)
      - A-stability card: λ_fast, λ_slow, stiffness ratio, h_max_RK4 (all live)

---

## Appendix B — Control Theory Applied to Power Systems

The `NonlinearSystem.jsx` Control tab (⚙) implements four sub-panels:
**Pole Placement**, **LQR**, **Luenberger Observer**, and **Kalman Filter**,
plus an **LQG** combined view in the Theory tab.
All of these map directly onto power systems engineering.
This appendix records the precise correspondence so each React chapter
knows what to wire up, and why.

---

### B.1  State Feedback — Pole Placement (Ackermann)

**In NonlinearSystem:** places the 2×2 oscillator eigenvalues at user-chosen
complex locations via K = e₂ᵀ·Mc⁻¹·p_cl(A), where p_cl is the desired
characteristic polynomial.

**In Power Systems:**

| Chapter | Plant input u | States (A order) | Placement goal |
|---------|--------------|------------------|----------------|
| Ch.4 Governor | ΔPm correction | 3 (δ, Δω, Pm) | Move governor mode to target ζ |
| Ch.5 AVR | ΔEfd (via VPSS) | 4+ (add Efd) | Keep electromechanical mode in LHP as Ka increases |
| Ch.6 PSS | VPSS added to Vref | 6+ (add PSS states) | Restore ζ ≥ 0.05 eroded by AVR |
| Ch.8 Multi-machine | VPSS on machine 1 or 2 | 4 (two machines) | Damp inter-area mode |

Ackermann's formula applies unchanged; the only change is the dimension
of Mc = [B | AB | … | Aⁿ⁻¹B] and the number of desired pole locations.

**Key power-system insight:** the PSS is fundamentally a state-feedback
controller that adds damping torque to the electromechanical mode.
The classic lead-lag tuning method is an approximate pole-placement.

---

### B.2  Linear Quadratic Regulator (LQR) — CARE

**In NonlinearSystem:** minimises J=∫₀^∞(Q‖x‖²+Ru²)dt by solving the
Continuous Algebraic Riccati Equation (CARE):

```
AᵀP + PA − P·B·R⁻¹·Bᵀ·P + Q = 0    →   K = R⁻¹·Bᵀ·P
```

**In Power Systems:**

| Chapter | State weights Q | Control weight R | Physical interpretation |
|---------|----------------|-----------------|------------------------|
| Ch.4 Governor | Q = diag(0, 1/Δωmax²) | 1/ΔPmmax² | Penalise frequency deviation vs governor effort |
| Ch.6 PSS | Q = diag(1/δmax², 1/Δωmax²) | 1/VPSSmax² | Penalise rotor excursion vs stabiliser effort |
| Ch.8 Multi | Q = diag(1/(δ1−δ2)max², …) | as above | Penalise relative angle vs each PSS effort |

**Design rule:** set Q = diag(1/x²ₘₐₓ), R = 1/u²ₘₐₓ (Bryson's rule).
Increasing Q/R tightens damping at the cost of higher VPSS excursion.

**Nonlinear caveat (Phases 5–6):** LQR guarantees apply to the
linearisation around (δ0, 0). For large-signal faults, the closed-loop
basin of attraction must still be verified via the Phase Portrait tab.

---

### B.3  Luenberger Observer — State Estimator

**In NonlinearSystem:** constructs L so that (A − L·C) has eigenvalues at
chosen locations (typically 3–5× faster than the plant); uses Ackermann
on the dual system (Aᵀ, Cᵀ).

**In Power Systems:**

| Chapter | Output y (measured) | Unmeasured states | Observer role |
|---------|--------------------|--------------------|---------------|
| Ch.2 3rd order | ΔVt, ΔP (terminal) | E'q | Estimate field flux from electrical outputs |
| Ch.3 6th order | ΔVt, ΔP, ΔQ | E'd, ψ1d, ψ2q | Reconstruct sub-transient states |
| Ch.5 AVR | ΔVt | δ, Δω (speed not on PMU) | Estimate angle/speed from voltage |
| Ch.8 Multi | Local ΔP, ΔQ | Remote machine δ₂, Δω₂ | Wide-area state estimation |

**PMU context:** modern Phasor Measurement Units (PMUs) measure Vt and I
at 50 Hz sampling. They give accurate Δω from frequency tracking, but
E'q and sub-transient fluxes are never directly measured — the observer
is mandatory for full-state feedback.

**Placement rule (same as NL page):** observer poles = 3–5× faster than
the slowest closed-loop plant pole, to keep estimation lag negligible.

**Dual to pole placement:** designing L on (A, C) is identical in
algebra to designing K on (Aᵀ, Cᵀ) — the same Ackermann code is reused.

---

### B.4  Kalman Filter — Optimal State Estimator

**In NonlinearSystem:** solves the Filter CARE:

```
A·S + S·Aᵀ − S·Cᵀ·Rn⁻¹·C·S + Qn = 0    →   L = S·Cᵀ·Rn⁻¹
```

where Qn = process noise covariance, Rn = measurement noise variance.

**In Power Systems:**

| Noise source | Qn entry | Physical origin |
|-------------|----------|-----------------|
| Load fluctuations | Q_Pm | Stochastic load changes (≈ σ² of active power variations) |
| Renewable injection | Q_δ | Wind / solar intermittency driving angle noise |
| Vt measurement noise | Rn | PMU resolution ≈ 0.01–0.1% of rated voltage |
| Δω measurement noise | Rn | GPS timing jitter → frequency error ≈ 1–5 mHz |

**Key property (same as NL page):** Kalman filter is the **LQR dual** —
the filter CARE is the LQR CARE for the transposed system (Aᵀ, Cᵀ, Qn, Rn).
Designing KF after LQR costs zero additional effort.

**WAMS application (Ch.8):** Wide-Area Measurement Systems use a
centralized Kalman filter aggregating PMU feeds from all machines.
This gives the global state estimate needed for wide-area PSS.

---

### B.5  LQG — Combined Optimal Controller + Observer

**In NonlinearSystem:** combines LQR gain K with Kalman gain L.
Certainty Equivalence Principle: replace true x by estimated x̂ in
the LQR law u = −K·x̂. Closed-loop poles = {plant poles under K} ∪
{observer poles under L} (Separation Principle).

**In Power Systems:**

```
ẋ̂ = A·x̂ + B·u + L·(y − C·x̂)     [Kalman filter / observer]
u  = −K·x̂                           [LQR state feedback on estimate]
```

*Closed-loop eigenvalues* = controller poles ∪ observer poles.
This is the theoretical foundation of modern PSS design in practice
(e.g., H₂-optimal PSS, used in some grid codes as performance baseline).

**Chapter mapping:**
- Ch.6: LQG PSS = LQR VPSS + Kalman Δω estimator (if Δω noisy)
- Ch.8: LQG with wide-area KF + LQR on relative angles

---

### B.6  Controllability, Observability, and PBH Test

**In NonlinearSystem:** Mc = [B|AB|A²B], Oc = [C; CA; CA²], PBH rank test
reveal that the z-state is uncontrollable and unobservable from (u,y).

**In Power Systems:**

| System | Controllability from | Uncontrollable mode(s) | Physical meaning |
|--------|---------------------|------------------------|-----------------|
| SMIB Ch.1 | Pm, VPSS | None (fully ctrl.) | Governor and PSS can reach all modes |
| SMIB 6th order | Efd (AVR) | Sub-transient ψ1d, ψ2q (nearly) | Fast flux modes barely excited by slow AVR |
| Two-machine Ch.8 | Local PSS machine 1 | Inter-area mode (if symmetric) | Symmetric system → local PSS cannot control inter-area swing |

**Observability mapping:**

| System | Measured output | Unobservable mode(s) |
|--------|---------------|----------------------|
| SMIB Ch.1 | ω only | None (ω sees both δ and Δω) |
| SMIB 3rd order | Vt | E'q nearly unobservable if X'd ≈ Xd |
| Two-machine Ch.8 | P₁₂ only | Local modes (if symmetric, tie power is blind to in-phase swing) |

**PBH test in React (Ch.6+):** display rank[λᵢI−A | B] and rank[λᵢI−A; C]
for each eigenvalue to show which modes the PSS can and cannot control.

---

### B.7  Gramians, H₂ Norm, and Model Reduction

**In NonlinearSystem:** Wc (controllability Gramian), Wo (observability Gramian)
and H₂ norm via Parseval: ‖Hy‖₂² = n₀²/(2·a₁·a₀).

**In Power Systems:**

| Metric | Formula | Power systems interpretation |
|--------|---------|------------------------------|
| ‖TΔω/ΔPm‖₂ | √(n₀²/2a₁a₀) | RMS speed deviation per unit white-noise load disturbance → frequency quality index |
| ‖TΔω/ΔPm‖∞ | max over ω | Peak frequency deviation → worst-case for load event sizing |
| Wc for mode i | Gramian component | How much Pm/VPSS energy excites mode i — guides PSS input selection |
| Wo for mode i | Gramian component | How well mode i appears in ω/Vt measurement — guides PSS output selection |
| Balanced truncation | Wc·Wo eigenvalues | Drop modes with small Hankel singular values → reduced model for real-time control |

**Chapter applications:**
- Ch.4 Governor: compute H₂ norm vs R (droop) to optimise frequency response quality
- Ch.7 Forced osc.: H₂ vs resonance frequency shows sensitivity peak at ωn
- Ch.8 Multi: Gramian heat-map (machines × modes) identifies best PSS location

---

### B.8  Kalman Decomposition and Minimal Realization

**In NonlinearSystem:** at μ=0 the system decomposes into
(Ctrl+Obs: x,y) and (Unctrl+Unobs: z). Minimal realization is 2nd order.

**In Power Systems:**

| Scenario | Decomposition | Consequence |
|---------|--------------|-------------|
| SMIB 6th order, PSS on ω | Ctrl+Obs: δ,Δω,E'q; Unctrl/Unobs: fast flux states | PSS only controls the electromechanical + electrical mode pair; sub-transient modes invisible |
| Symmetric two-machine | Ctrl+Obs: in-phase (freq) mode; Unctrl+Obs (from local PSS): inter-area mode | Local PSS useless for inter-area; need wide-area or coordinated PSS |
| 6th order with only ΔP measured | Ctrl+Obs: varies; Unctrl+Unobs: modes with zero residue in ΔP TF | Model reduction to minimal realization gives tractable controller |

**Residue method for PSS (B.8a):**
The residue of the electromechanical mode in the open-loop transfer
function H_ΔP/VPSS(s) determines the phase compensation needed:

```
Residue R₁ = C·adj(λ₁I−A)·B / det'(λ₁I−A)
Phase compensation = 180° − ∠R₁
Lead-lag T1/T2 must provide this phase shift at ω = Im(λ₁)
```

This is the standard IEEE PSS2B/PSS4B tuning procedure, and is the
**power-system-specific application of the residue panel** already
visible in NonlinearSystem.jsx's System tab.

---

### B.9  Eigenvalue Sensitivity

**In NonlinearSystem:** sens(a) = |∂Re(λ)/∂a|, bar chart for all 6 parameters.

**In Power Systems:**

| Parameter | ∂Re(λEM)/∂π | ∂Im(λEM)/∂π | Design implication |
|-----------|------------|------------|-------------------|
| H (inertia) | +D/(4H²√(Ks·M)) | −ωn/(2H) | Larger H → slower mode, less sensitive |
| D (damping) | −1/(2M) | 0 | D directly sets damping rate |
| Xs (reactance) | +cos(δ0)·E'V/(2M·Xs²·ωn) | via Ks | Tighter connection → faster, harder mode |
| Pm (loading) | +(Pm/Pmax)/(2M·Ks·ωn) | — | Higher loading → weaker mode |
| Ka (AVR gain) | ∂Re(λ)/∂Ka via characteristic poly | — | Hopf boundary → max safe Ka |
| Ks (PSS gain) | −|R₁|·cos(∠R₁) | ±|R₁|·sin(∠R₁) | Residue magnitude sets gain sensitivity |

**React implementation:** the System tab (Σ) should display this
bar chart (identical widget to NonlinearSystem) from Ch.1 onward,
replacing generic parameter names with H, D, Xs, Pm, E', Ka, Ks.

---

### B.10  Bode and Nyquist — Frequency Domain Tools

**In NonlinearSystem:** Bode tab shows |H_y(jω)| and ∠H_y(jω) vs
log-frequency for current μ and for μ=0; Nyquist shows the image of
the imaginary axis in the complex plane.

**In Power Systems:**

| Transfer function | Bode meaning | Nyquist meaning |
|------------------|-------------|-----------------|
| H_Δω/Pm(jω) | Governor bandwidth; resonance peak at ωn shows weak damping | Encirclement of −1/Ka gives AVR stability margin |
| H_Vt/Efd(jω) | AVR bandwidth; DC gain = 1/(Xd−X'd)·cos(δ0) | Gain/phase margins for AVR loop |
| H_Δω/VPSS(jω) | PSS plant; notch at ωn before lead-lag compensation | Post-compensation Nyquist stays away from −1 |
| Loop gain L(jω)=Ka·G(jω) | Gain margin = distance to −1; phase margin at 0 dB crossing | Standard stability certification per IEEE Std 421.5 |

**Waterbed (Bode sensitivity) integral:**
For any stable loop, ∫log|S(jω)|dω = 0, where S = 1/(1+L).
In power systems: improving damping at ωn inevitably worsens
response at another frequency — visible as the Bode plot "bump"
shifting when PSS gain is increased beyond optimal.

---

## UI Framework — NonlinearSystem-inspired tab structure

Every React chapter follows the same tab architecture as
`NonlinearSystem.jsx`. The standard tab set (adapt per chapter):

| Tab | Glyph | Description |
|-----|-------|-------------|
| Phase Portrait | ◐ | Nonlinear state-space on (δ, Δω) plane: trajectories from multiple ICs, vector field, stable/unstable equilibria, separatrix |
| Time Domain    | ∿ | Nonlinear RK4 simulation, overlaid with linearized response for comparison |
| Bode           | 〜 | Frequency response from the linearized A matrix |
| Nyquist        | ○ | Nyquist diagram of the linearized loop [where applicable] |
| Pole Map       | × | Eigenvalues on the complex plane with ωn circle and ζ lines |
| Bifurcation    | ⊕ | Key parameter as bifurcation parameter (Pm → saddle-node for Ch.1; Ka → Hopf for Ch.5+) |
| System         | Σ | Modal analysis: A matrix, Ks/M, participation factors, power-angle curve |
| Control        | ⚙ | Pole placement / PSS design (from Ch.5 onward) |
| Theory         | ∂ | Model equations, linearisation path, parameter influence |

Chapters that don't yet need all tabs start with a subset and grow
as the model complexity increases.

The nonlinear emphasis means:
- Phase portrait always comes **first** (it is the natural view of a nonlinear system)
- Linearisation is presented as an **approximation** derived from the nonlinear equations
- Bifurcation is shown wherever a parameter causes qualitative change (stability boundary, mode merging, Hopf)
- Control tabs mirror `NonlinearSystem.jsx` patterns (pole placement, LQR, observer)

---

## Phase 1 — SMIB Classical Model (2nd order)

**Goal:** Establish the simplest power-angle model, introduce the
electromechanical oscillation mode, and show how H, D, Xs, Pe0 each
shape it.

**Model equations:**
```
dδ/dt  = Δω
dΔω/dt = (1/M)·(Pm − Pe − D·Δω)

Pe = (E'·V / Xs)·sin(δ)   [non-linear]
M  = 2H / ωs              [inertia coefficient]
```

Linearised around (δ0, ω0 = ωs):
```
A = [ 0,      1   ]
    [-Ks/M,  -D/M ]

Ks = (E'·V / Xs)·cos(δ0)   [synchronising coefficient]
ωn = sqrt(Ks/M)             [natural frequency]
ζ  = D / (2·sqrt(Ks·M))    [damping ratio]
```

**Nonlinear specifics for phase portrait:**
- Stable equilibrium (δ0, 0) is a stable focus (or node for high D)
- Unstable equilibrium (δu, 0) = (π−δ0, 0) is a saddle point
- Separatrix = stable manifold of the saddle → defines Region of Attraction
- Saddle-node bifurcation as Pm → Pmax: the two equilibria merge at δ=90°

### Tasks

#### Python
- [x] `ps_smib_classical.py` — 2nd order model, equilibrium solver,
      linearisation, eigenvalue analysis, time-domain (fault clearing
      + step response), parameter sweep (H, D, Xs, Pe0)

#### React (Chapter 1) — current tab set: 4 tabs
- [x] Swing equation sliders — H, D, Xs, E′, Pm
- [x] Pole Map tab — eigenvalues, ωn circle, ζ lines, A matrix display
- [x] Power-Angle Curve tab — Pe(δ) curve with operating points
- [x] Time Domain tab — nonlinear RK4 fault simulation, adjustable clear time
- [x] Theory tab — equations, A matrix derivation, parameter influence table
- [x] **Phase Portrait tab** (◐) — (δ, Δω) plane with:
      - Vector field (arrow grid 15×11)
      - 6 trajectories from spread ICs (blue=stable, amber=escaped)
      - Stable equilibrium: filled green dot; saddle: open red circle
      - Separatrix: backward-integrated stable manifold (2 branches, red dashed)
      - Fault trajectory overlay (orange, tcl=0.1 s)
- [x] **Bifurcation tab** (⊕) — Pm as bifurcation parameter:
      - Top panel: δ0(Pm) blue + δu(Pm) red dashed, saddle-node point at Pmax
      - Bottom panel: ωn(Pm) amber + ζ(Pm) green dashed (dual Y-axes)
      - Vertical orange marker at current Pm value
- [x] **System tab** (Σ) — structured 4-card layout:
      - State-Space card: A (2×2), B (Pm input) with numeric entries
      - Modal Analysis card: ωn, fn, ζ, σ, ωd, τ, Ks, M, H₂ norm, Pmax, security margin
      - Controllability &amp; Observability card: Mc=[B|AB], Oc=[C;CA], det+rank
      - Eigenvalue Sensitivity card: numerical ±1% bar chart for H, D, Xs, Pm, E′

---

## Phase 2 — 3rd Order Model (+ field winding dynamics)

**Goal:** Add the transient EMF state E'q, observe the electrical
mode and how AVR pre-cursors emerge.

**Additional state:** E'q (d-axis transient voltage)
```
dE'q/dt = (Efd − E'q + (Xd − X'd)·Id) / T'd0

Id = (E'q − V·cos(δ)) / X'd   [assuming lossless]
Pe = E'q·Iq + (Xd − X'd)·Id·Iq  [or simplified Pe = (E'q·V/X'd)·sin(δ)]
```

### Tasks

#### Python
- [x] `ps_smib_3rd_order.py` — 3rd order DAE, linearisation,
      comparison of eigenvalue spectrum vs 2nd order, time-domain
      showing E'q dynamics

#### React (Chapter 2) — target: 6 tabs
- [x] **Phase Portrait tab** (◐) — project onto (δ, Δω) plane;
      colour-code by E'q magnitude
- [x] **Time Domain tab** (∿) — show δ, Δω, E'q simultaneously;
      compare with 2nd order (dashed) to reveal field time constant T'd0
- [x] **Pole Map tab** (×) — 3 eigenvalues: electromechanical pair +
      new electrical (real) pole; slider to compare vs 2nd order
- [x] **Bifurcation tab** (⊕) — T'd0 and Xd−X'd as parameters;
      Efd as quasi-bifurcation parameter (constant Efd vs regulated)
- [x] **System tab** (Σ) — 3×3 A matrix display, mode participation;
      controllability from Efd input (can AVR control all 3 modes?);
      observability from ΔVt output; eigenvalue sensitivity vs T'd0 (§B.9)
- [x] **Theory tab** (∂) — state-space derivation for 3rd order,
      comparison table with 2nd order, residue of electrical mode in H_Vt/Efd

---

## Phase 3 — 6th Order Model (full salient-pole machine)

**Goal:** Full flux dynamics, sub-transient effects, demonstrate why
simplified models miss fast modes.

**States:** δ, ω, E'q, E'd, ψ1d (or Ed''), ψ2q (or Eq'')
Typical formulation (Anderson-Fouad):
```
dψ1d/dt = (−ψ1d + E'q − (X'd − X''d)·Id) / T''d0
dψ2q/dt = (−ψ2q − E'd − (X'q − X''q)·Iq) / T''q0
dE'd/dt  = (−E'd + (Xq − X'q)·Iq) / T'q0
```

### Tasks

#### Python
- [x] `ps_smib_6th_order.py` — full 6-state model, eigenvalue
      spectrum comparison (2nd vs 3rd vs 6th order), sub-transient
      time-domain

#### React (Chapter 3) — target: 6 tabs
- [x] **Phase Portrait tab** (◐) — projected onto (δ, Δω); sub-transient
      "kink" visible in trajectory shortly after fault
- [x] **Time Domain tab** (∿) — all 6 states; toggle 2nd/3rd/6th order
      overlays to show which modes are missed by simpler models
- [x] **Pole Map tab** (×) — all 6 eigenvalues colour-coded by mode type
      (electromechanical=blue, field=amber, sub-transient=red)
- [x] **Bifurcation tab** (⊕) — T''d0 and T''q0 as parameters;
      show sub-transient poles moving
- [x] **System tab** (Σ) — 6×6 A matrix (collapsed view), participation
      factor heat-map (states × modes); Gramians Wc, Wo for the
      2-input (Pm, Efd), 2-output (Δω, ΔVt) system; Kalman decomposition
      showing which modes are nearly uncontrollable from Efd (sub-transient) (§B.7–B.8);
      minimal realization order: which modes survive model reduction?
- [x] **Theory tab** (∂) — full 6th order A matrix structure,
      comparison table across model orders, Gramian-based model reduction rationale

---

## Phase 4 — Governor Control (TGOV1 simplified)

**Goal:** Show how governor adds a mechanical mode, couples
frequency regulation to rotor dynamics.

**Model (simplified TGOV1):**
```
Pm_ref = Pm0 − (1/R)·Δω          [speed droop]
dPm/dt = (Pm_ref − Pm) / Tg       [governor lag]

New state: Pm (mechanical power)
R  = droop constant
Tg = governor time constant
```

### Tasks

#### Python
- [x] `ps_governor.py` — SMIB + governor, 3-state system,
      eigenvalue shift vs Tg and R, time-domain frequency response

#### React (Chapter 4) — target: 7 tabs
- [x] **Phase Portrait tab** (◐) — project onto (δ, Δω); show how
      governor changes the equilibrium manifold
- [x] **Time Domain tab** (∿) — load step scenario; Pm, δ, Δω
      simultaneously; compare with/without governor
- [x] **Pole Map tab** (×) — 3 eigenvalues; slow mechanical mode
      from governor visible
- [x] **Bifurcation tab** (⊕) — R and Tg as parameters; show
      governor mode moving, droop effect on frequency deviation
- [x] **System tab** (Σ) — 3×3 A matrix, governor block diagram
      as static SVG; Bode of H_Δω/Pm(jω); eigenvalue sensitivity bar chart
      (H, D, Xs, R, Tg); H₂ norm vs droop R (frequency quality index)
- [x] **Control tab** (⚙) — two sub-panels (see Appendix B):
      - **Pole Placement** (⊕): Ackermann on 3×3 system; place 3
        eigenvalues; show resulting damping ζ vs desired poles
      - **LQR** (◎): sliders for Q_δ, Q_Δω, Q_Pm, R_ΔPm; CARE solution
        displayed; show ζ improvement vs uncontrolled; Bryson's rule hint
- [x] **Theory tab** (∂) — governor state-space, TGOV1 equations,
      droop interpretation, interactive block diagram with block-to-ODE mapping

---

## Phase 5 — Exciter / Automatic Voltage Regulator (SEXS model)

**Goal:** Voltage regulation, interaction with electrical mode,
risk of AVR destabilising the electromechanical mode without PSS.

**Model (SEXS simplified exciter):**
```
dEfd/dt = (Ka·(Vref − Vt) − Efd) / Te

Vt = |V_terminal| computed from machine equations
Ka = AVR gain
Te = exciter time constant
```

### Tasks

#### Python
- [x] `ps_exciter_avr.py` — SMIB + exciter on 3rd or 6th order
      model, effect of Ka on eigenvalues (root locus vs Ka),
      interaction with electromechanical mode

#### React (Chapter 5) — target: 8 tabs
- [ ] **Phase Portrait tab** (◐) — show how high Ka distorts basin of attraction
- [ ] **Time Domain tab** (∿) — voltage recovery after fault;
      compare no-AVR / low-Ka / high-Ka
- [ ] **Bode tab** (〜) — H_Vt/Efd(jω): gain/phase margins vs Ka;
      waterbed effect as Ka pushes system toward instability
- [ ] **Pole Map tab** (×) — root locus vs Ka; electromechanical mode
      moving toward RHP; Hopf boundary marked
- [ ] **Bifurcation tab** (⊕) — Ka as bifurcation parameter →
      **Hopf bifurcation**: mode crosses imaginary axis
      (analogous to μ in NonlinearSystem.jsx); ωn(Ka) and ζ(Ka) curves
- [ ] **System tab** (Σ) — A matrix with Efd state; residue of
      electromechanical mode in H_ΔP/VPSS TF → phase compensation
      needed for PSS (preview of Ch.6); eigenvalue sensitivity vs Ka
- [ ] **Control tab** (⚙) — three sub-panels (see Appendix B §B.1–B.3):
      - **Pole Placement** (⊕): choose Ka to place electromechanical
        mode at target ζ; Ackermann on full A matrix with Efd column
      - **LQR** (◎): Q_δ, Q_Δω, R_Efd sliders; CARE solution;
        closed-loop ζ vs uncontrolled; Bryson's rule
      - **Luenberger** (◈): estimate [δ̂, Δω̂] from ΔVt measurement
        (ω not always available on older units); observer pole
        placement 3× faster than plant; show estimation error decay
- [ ] **Theory tab** (∂) — exciter state-space, Vt derivation,
      why AVR can destabilise, LQR–Kalman duality preview

---

## Phase 6 — Power System Stabilizer (PSS)

**Goal:** PSS restores damping that AVR erodes; show lead-lag
tuning and its effect on electromechanical mode.

**Model (simple lead-lag PSS):**
```
Input: Δω (speed deviation)
Washout: s·Tw / (1 + s·Tw)
Lead-lag: (1 + s·T1) / (1 + s·T2)
Output: VPSS → added to AVR Vref

States: (washout state, lead-lag state)
```

### Tasks

#### Python
- [x] `ps_pss.py` — SMIB + AVR + PSS, eigenvalue vs PSS gain
      and lead-lag ratio, root locus, time-domain comparison
      (no PSS / with PSS / over-gain PSS)

#### React (Chapter 6) — target: 9 tabs (full control suite)
- [ ] **Phase Portrait tab** (◐) — show basin of attraction restoration with PSS
- [ ] **Time Domain tab** (∿) — three overlays: no-PSS / tuned-PSS / over-gain-PSS
- [ ] **Bode tab** (〜) — H_Δω/VPSS(jω) open-loop plant; phase-lead effect
      of T1/T2 compensation; post-compensation Bode; waterbed bump
- [ ] **Nyquist tab** (○) — loop gain L(jω) = Ks·H(jω); encirclement count;
      gain and phase margins per IEEE Std 421.5
- [ ] **Pole Map tab** (×) — show damping recovery as Ks increases;
      over-gain instability boundary; all PSS + AVR + EM poles
- [ ] **Bifurcation tab** (⊕) — Ks (PSS gain) as parameter;
      show optimal Ks that maximises ζ before over-gain destabilises
- [ ] **System tab** (Σ) — full A matrix with AVR + PSS states;
      residue of EM mode in H_ΔP/VPSS(s) → required phase lead (§B.8a);
      PBH test: rank[λᵢI−A | B_PSS] for each eigenvalue;
      eigenvalue sensitivity vs Ks (§B.9)
- [ ] **Control tab** (⚙) — five sub-panels mirroring NonlinearSystem.jsx
      (see Appendix B §B.1–B.5):
      - **Pole Placement** (⊕): full-order Ackermann; set desired ζ_target;
        display K gains and resulting pole map
      - **LQR** (◎): Q_δ, Q_Δω, R_VPSS sliders (Bryson's rule hint);
        CARE solution P displayed; ζ before/after; nonlinear caveat for large faults
      - **Luenberger** (◈): observe [δ̂, Δω̂, Ê'q] from ΔVt and ΔP;
        pole placement on dual (Aᵀ, Cᵀ); show estimation error time domain;
        rule-of-thumb: obs poles ×3 faster than plant
      - **Kalman Filter** (◇): Qn (load noise), Rn (PMU noise) sliders;
        filter CARE solution S; Kalman gain L; estimation quality vs noise ratio;
        LQR–Kalman duality table (same CARE, transposed system)
      - **LQG** (◎+◇): certainty equivalence: u=−K·x̂; separation principle;
        closed-loop poles = {LQR poles} ∪ {KF poles}; compare to pure LQR
- [ ] **Theory tab** (∂) — full A matrix with all control states,
      residue-based PSS tuning (classic IEEE method vs LQR vs LQG),
      waterbed / Bode sensitivity integral, phase-lead design rationale

---

## Phase 7 — Forced Oscillations

**Goal:** Distinguish natural (free) oscillations from forced
(driven) oscillations; show resonance when forcing frequency
matches electromechanical mode.

**Model extension:**
```
dΔω/dt = (1/M)·(Pm + Af·sin(Ωf·t) − Pe − D·Δω)

Af = forcing amplitude
Ωf = forcing angular frequency (sweep around ωn)
```

**Analyses:**
- Frequency sweep → amplitude response (resonance peak)
- Phase shift at resonance
- Participation factor identification under forcing
- Contrast with spontaneous oscillation (free response)

### Tasks

#### Python
- [ ] `ps_forced_oscillations.py` — add sinusoidal forcing to SMIB
      (2nd and 6th order), frequency sweep, amplitude spectrum,
      resonance identification, forced vs free response comparison

#### React (Chapter 7) — target: 7 tabs
- [ ] **Phase Portrait tab** (◐) — show limit-cycle-like closed orbit
      at resonance (forced, not autonomous); contrast with free decay
- [ ] **Time Domain tab** (∿) — sinusoidal steady-state; toggle
      forced vs free; Ωf slider updates in real time
- [ ] **Bode tab** (〜) — |δ(jΩ)| and |Δω(jΩ)| frequency response;
      resonance peak at ωn; Q-factor and 3 dB bandwidth annotation;
      H₂ norm bar shows total RMS disturbance amplification (§B.7)
- [ ] **Nyquist tab** (○) — Nyquist diagram of linearized SMIB TF;
      H∞ norm = distance from −1 to curve (disturbance rejection margin)
- [ ] **Bifurcation tab** (⊕) — Ωf as "bifurcation" parameter →
      amplitude vs Ωf (resonance curve); sweep Af and D;
      show waterbed: damping one frequency range amplifies another (§B.10)
- [ ] **System tab** (Σ) — H₂ norm ‖TΔω/Pm‖₂ vs D and H;
      Gramian Wc and Wo for the undamped resonance case
- [ ] **Theory tab** (∂) — steady-state amplitude formula, Q-factor,
      forced vs free response distinction, H₂/H∞ disturbance norms,
      Bode sensitivity integral (waterbed) applied to power systems

---

## Phase 8 — Multi-Machine System & Inter-Area Modes

**Goal:** Two-machine system to demonstrate local vs inter-area
modes, participation factors, PSS placement.

**Two-machine classical model:**
```
Machine 1: dδ1/dt = Δω1
           dΔω1/dt = (1/M1)·(Pm1 − Pe1 − D1·Δω1)

Machine 2: dδ2/dt = Δω2
           dΔω2/dt = (1/M2)·(Pm2 − Pe2 − D2·Δω2)

Tie-line power:
Pe12 = (E1·E2 / Xtie)·sin(δ1 − δ2)

States: [δ1, Δω1, δ2, Δω2] — 4th order
```

**Modes:**
- **Local mode 1**: machines in area 1 oscillate locally
- **Local mode 2**: machines in area 2 oscillate locally
- **Inter-area mode**: area 1 swings against area 2 (low freq ~0.1–0.5 Hz)

### Tasks

#### Python
- [ ] `ps_two_machine.py` — 4th order two-machine model,
      linearisation, eigenvalue identification of local vs inter-area
      modes, participation factors, PSS placement effectiveness,
      time-domain inter-area oscillation

#### React (Chapter 8) — target: 7 tabs
- [ ] **Phase Portrait tab** (◐) — projected onto (δ1−δ2, Δω1−Δω2)
      relative angle plane; show inter-area vs local mode trajectories
- [ ] **Time Domain tab** (∿) — δ1, δ2, Δω1, Δω2 simultaneously;
      inter-area oscillation visible as slow beat between machines
- [ ] **Pole Map tab** (×) — 4 eigenvalues; inter-area pair (low freq)
      + local pair (higher freq)
- [ ] **Bifurcation tab** (⊕) — Xtie as bifurcation parameter;
      inter-area mode frequency vs tie-line strength
- [ ] **System tab** (Σ) — 4×4 A matrix; participation factor
      heat-map (states × modes); mode-shape phasors per machine;
      Gramian heat-map (machines × modes) for PSS placement (§B.7);
      PBH rank test for each machine × each mode (§B.6);
      Kalman decomposition: which modes are uncontrollable from local PSS (§B.8)
- [ ] **Control tab** (⚙) — three sub-panels (see Appendix B §B.1–B.8):
      - **Pole Placement** (⊕): 4×4 Ackermann for two machines; choose
        inter-area ζ_target; show which machine's input is more effective
      - **LQR** (◎): Q = diag(1/(Δδ12)max², 0, 0, 0) + Δω terms;
        R = diag(R1, R2); show optimal PSS gains K1, K2; asymmetric R
        reveals which machine should carry more damping effort
      - **LQG** (◎+◇): wide-area KF — each machine only measures local ω
        but global state is estimated; show how KF enables inter-area damping
        with local sensors alone; Kalman gain L for distributed estimation
- [ ] **Theory tab** (∂) — participation factors formula, mode shapes,
      tie-line power equation, residue method for PSS placement (§B.8a),
      Gramian-based placement vs participation-factor placement comparison,
      LQR–Kalman duality in multi-machine context

---

## Phase 9 — Tutorial App Shell & Navigation

**Goal:** Wrap all chapters in a guided, progressive learning
experience with progress tracking.

### Tasks

#### React
- [x] `PowerSystems.jsx` — page routing wired into App.jsx
- [x] App.jsx: "Power Systems" nav entry + route + home card
- [x] Chapter selector — sidebar or top breadcrumb with chapter list
- [ ] "Next" / "Previous" buttons between chapters
- [ ] Chapter prerequisite locking (Ch.2 unlocks after Ch.1 is visited)
- [ ] Equation rendering (MathJax or KaTeX) for theory panels
- [ ] Hopf / saddle-node stability indicator in header (like NonlinearSystem's Hopf badge)

---

## Dependency Map

```
Phase 1 (SMIB 2nd)
  └─> Phase 2 (3rd order)
        └─> Phase 3 (6th order)
              └─> Phase 5 (AVR)
                    └─> Phase 6 (PSS)
  └─> Phase 4 (Governor)
  └─> Phase 7 (Forced Oscillations)
  └─> Phase 8 (Multi-machine) ← also builds on Phase 6
```

---

## Future Ideas (Backlog)

- Extended 3-machine 9-bus (IEEE benchmark) multi-machine system
- Voltage stability (PV curves, nose point, saddle-node bifurcation)
- Sub-synchronous resonance (SSR) with series compensation
- HVDC controls and their interaction with AC dynamics
- Renewable integration: inverter-based resources, virtual inertia
- Unit commitment & economic dispatch as steady-state context
- Export: download simulation results as CSV
- Quiz / self-assessment panels at end of each chapter

---

## File Map

```
python_scripts/
  ps_smib_classical.py        Phase 1  [x]
  ps_smib_3rd_order.py        Phase 2  [x]
  ps_smib_6th_order.py        Phase 3  [x]
  ps_governor.py              Phase 4  [x]
  ps_exciter_avr.py           Phase 5  [x]
  ps_pss.py                   Phase 6  [x]
  ps_forced_oscillations.py   Phase 7  [ ]
  ps_two_machine.py           Phase 8  [ ]

src/pages/
  PowerSystems.jsx             Phase 1 shell [x] · Phases 2–4 [x] · Phases 5–8 [ ]
  ps/Ch2.jsx                   Phase 2 (3rd order) [x]
  ps/Ch3.jsx                   Phase 3 (6th order) [x]
  ps/Ch4.jsx                   Phase 4 (TGOV1 Governor) [x]
```
