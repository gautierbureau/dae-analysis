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
- [ ] Theory tab of Chapter 1 — add a "DAE vs ODE formulation" subsection
      explaining why Pe is kept explicit in the DAE form and what the
      mass matrix looks like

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
- [ ] **Phase Portrait tab** (◐) — (δ, Δω) plane with:
      - Vector field (arrow grid)
      - 6–8 trajectories from different initial conditions (RK4)
      - Stable equilibrium: filled dot; saddle point: open circle
      - Separatrix: highlighted trajectory through saddle manifold
      - Fault trajectory overlay (same RK4 as Time Domain tab)
- [ ] **Bifurcation tab** (⊕) — Pm as bifurcation parameter:
      - δ0(Pm) and δu(Pm) curves on same axes → they meet at Pm=Pmax (saddle-node)
      - ωn(Pm) and ζ(Pm) curves showing mode weakening as loading increases
      - Vertical marker at current Pm value
- [ ] **System tab** (Σ) — move power-angle curve here + add:
      - A matrix entries table with current numerical values
      - Modal summary: ωn, ζ, σ, τ, fd
      - Synchronising and damping torque decomposition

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
- [ ] **Phase Portrait tab** (◐) — project onto (δ, Δω) plane;
      colour-code by E'q magnitude
- [ ] **Time Domain tab** (∿) — show δ, Δω, E'q simultaneously;
      compare with 2nd order (dashed) to reveal field time constant T'd0
- [ ] **Pole Map tab** (×) — 3 eigenvalues: electromechanical pair +
      new electrical (real) pole; slider to compare vs 2nd order
- [ ] **Bifurcation tab** (⊕) — T'd0 and Xd−X'd as parameters;
      Efd as quasi-bifurcation parameter (constant Efd vs regulated)
- [ ] **System tab** (Σ) — 3×3 A matrix display, mode participation
- [ ] **Theory tab** (∂) — state-space derivation for 3rd order,
      comparison table with 2nd order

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
- [ ] **Phase Portrait tab** (◐) — projected onto (δ, Δω); sub-transient
      "kink" visible in trajectory shortly after fault
- [ ] **Time Domain tab** (∿) — all 6 states; toggle 2nd/3rd/6th order
      overlays to show which modes are missed by simpler models
- [ ] **Pole Map tab** (×) — all 6 eigenvalues colour-coded by mode type
      (electromechanical=blue, field=amber, sub-transient=red)
- [ ] **Bifurcation tab** (⊕) — T''d0 and T''q0 as parameters;
      show sub-transient poles moving
- [ ] **System tab** (Σ) — 6×6 A matrix (collapsed view), participation
      factor heat-map (states × modes)
- [ ] **Theory tab** (∂) — full 6th order A matrix structure,
      comparison table across model orders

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

#### React (Chapter 4) — target: 6 tabs
- [ ] **Phase Portrait tab** (◐) — project onto (δ, Δω); show how
      governor changes the equilibrium manifold
- [ ] **Time Domain tab** (∿) — load step scenario; Pm, δ, Δω
      simultaneously; compare with/without governor
- [ ] **Pole Map tab** (×) — 3 eigenvalues; slow mechanical mode
      from governor visible
- [ ] **Bifurcation tab** (⊕) — R and Tg as parameters; show
      governor mode moving, droop effect on frequency deviation
- [ ] **System tab** (Σ) — 3×3 A matrix, governor block diagram
      as a static SVG schematic
- [ ] **Theory tab** (∂) — governor state-space, TGOV1 equations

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

#### React (Chapter 5) — target: 7 tabs (first with Control tab)
- [ ] **Phase Portrait tab** (◐) — show how high Ka distorts basin of attraction
- [ ] **Time Domain tab** (∿) — voltage recovery after fault;
      compare no-AVR / low-Ka / high-Ka
- [ ] **Pole Map tab** (×) — show electromechanical mode moving
      toward RHP as Ka increases
- [ ] **Bifurcation tab** (⊕) — Ka as bifurcation parameter →
      **Hopf bifurcation**: mode crosses imaginary axis
      (analogous to μ in NonlinearSystem.jsx)
- [ ] **System tab** (Σ) — expanded A matrix, Vt computation
- [ ] **Control tab** (⚙) — Ka slider as root-locus control; target ζ≥0.05
- [ ] **Theory tab** (∂) — exciter state-space, Vt derivation,
      why AVR can destabilise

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

#### React (Chapter 6) — target: 7 tabs
- [ ] **Phase Portrait tab** (◐) — show basin of attraction restoration with PSS
- [ ] **Time Domain tab** (∿) — three overlays: no-PSS / tuned-PSS / over-gain-PSS
- [ ] **Pole Map tab** (×) — show damping recovery as Ks increases;
      over-gain instability boundary
- [ ] **Bifurcation tab** (⊕) — Ks (PSS gain) as parameter;
      show optimal Ks that maximises ζ before over-gain destabilises
- [ ] **System tab** (Σ) — full A matrix with AVR + PSS states
- [ ] **Control tab** (⚙) — T1, T2, Ks interactive; phase-lead design widget
- [ ] **Theory tab** (∂) — full A matrix with all control states,
      phase-lead design rationale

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

#### React (Chapter 7) — target: 6 tabs
- [ ] **Phase Portrait tab** (◐) — show limit-cycle-like closed orbit
      at resonance (forced, not autonomous); contrast with free decay
- [ ] **Time Domain tab** (∿) — sinusoidal steady-state; toggle
      forced vs free; Ωf slider updates in real time
- [ ] **Bode tab** (〜) — |δ(jΩ)| frequency response; resonance peak
      at ωn; Q-factor annotation
- [ ] **Nyquist tab** (○) — Nyquist diagram of linearized SMIB TF
- [ ] **Bifurcation tab** (⊕) — Ωf as "bifurcation" parameter →
      amplitude vs Ωf (resonance curve); sweep Af and D
- [ ] **Theory tab** (∂) — steady-state amplitude formula, Q-factor,
      forced vs free response distinction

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
      heat-map (states × modes); mode-shape phasors per machine
- [ ] **Control tab** (⚙) — PSS placement: which machine maximises
      damping? Show participation factors driving the choice
- [ ] **Theory tab** (∂) — participation factors formula, mode shapes,
      tie-line power equation

---

## Phase 9 — Tutorial App Shell & Navigation

**Goal:** Wrap all chapters in a guided, progressive learning
experience with progress tracking.

### Tasks

#### React
- [x] `PowerSystems.jsx` — page routing wired into App.jsx
- [x] App.jsx: "Power Systems" nav entry + route + home card
- [ ] Chapter selector — sidebar or top breadcrumb with chapter list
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
  PowerSystems.jsx             Phase 1 shell [x] · Phases 2–8 [ ]
```
