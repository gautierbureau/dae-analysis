# Power Systems Tutorial — Development Plan

## Overview

This project extends the DAE analysis platform with an interactive
tutorial on power systems dynamics. Users (new team members) will
progress through increasingly complex synchronous machine models and
controls, gaining hands-on intuition for small-signal stability,
modal analysis, forced oscillations, and inter-area phenomena.

Each phase delivers:
- **Python scripts** — stand-alone numerical models + analyses
- **React chapters** — interactive, guided lessons with sliders,
  eigenvalue maps, time-domain plots, and theory panels

---

## Tracking Legend

- `[ ]` Not started
- `[~]` In progress
- `[x]` Done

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

### Tasks

#### Python
- [x] `ps_smib_classical.py` — 2nd order model, equilibrium solver,
      linearisation, eigenvalue analysis, time-domain (fault clearing
      + step response), parameter sweep (H, D, Xs, Pe0)

#### React (Chapter 1)
- [ ] SMIB introduction — what is a SMIB, power-angle curve
- [ ] Swing equation interactive panel — sliders for H, D, Xs, Pe0
- [ ] Electromechanical mode visualisation — pole on complex plane
- [ ] Parameter influence panels:
  - Inertia H → ωn, ζ
  - Damping D → ζ only
  - Reactance Xs → Ks → both ωn and ζ
  - Loading Pe0 → δ0 → Ks
- [ ] Time-domain: fault clearing simulation with CCT (critical
      clearing time) concept
- [ ] Theory panel: derivation of A matrix, ωn and ζ formulas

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

#### React (Chapter 2)
- [ ] Introduction to flux dynamics — field circuit
- [ ] 3-state pole map — compare with 2nd order (electrical mode
      appears)
- [ ] Effect of T'd0 and Xd − X'd on electrical eigenvalue
- [ ] Efd as a bifurcation parameter (constant vs regulated)
- [ ] Theory panel: state-space derivation for 3rd order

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

#### React (Chapter 3)
- [ ] Sub-transient dynamics introduction
- [ ] Full eigenvalue spectrum — colour-coded by mode type
      (electromechanical, electrical/field, sub-transient)
- [ ] Mode shape visualisation (participation factors per state)
- [ ] Time-domain: subtransient current spike on fault
- [ ] Theory panel: full 6th order A matrix structure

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

#### React (Chapter 4)
- [ ] Frequency regulation introduction
- [ ] Governor block diagram interactive
- [ ] Effect on eigenvalues — how Tg adds a slow mechanical mode
- [ ] Droop R vs frequency deviation at steady state
- [ ] Combined SMIB+Governor time-domain (load step scenario)
- [ ] Theory panel: governor state-space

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

#### React (Chapter 5)
- [ ] Voltage regulation introduction
- [ ] AVR block diagram
- [ ] Root locus vs AVR gain Ka
- [ ] Unstable region demonstration — high Ka without PSS
- [ ] Time-domain: voltage recovery after fault with/without AVR
- [ ] Theory panel: exciter state-space, Vt computation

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

#### React (Chapter 6)
- [ ] PSS introduction — why it is needed
- [ ] Lead-lag design interactive (T1, T2, Ks sliders)
- [ ] Root locus vs PSS gain Ks
- [ ] Optimal vs over-gain demonstration
- [ ] Combined system eigenvalue dashboard
- [ ] Theory panel: full A matrix with AVR + PSS states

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

#### React (Chapter 7)
- [ ] Forced vs free oscillation introduction
- [ ] Interactive frequency sweep (Ωf slider, watch resonance)
- [ ] Amplitude vs frequency plot with resonance peak marker
- [ ] Phase response at resonance
- [ ] Practical context: subsynchronous oscillations, cyber-attacks
      on power systems
- [ ] Theory panel: steady-state amplitude formula, Q-factor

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

#### React (Chapter 8)
- [ ] Two-machine diagram interactive
- [ ] Mode shape visualisation (phasors per machine per mode)
- [ ] Participation factor heat-map
- [ ] Effect of Xtie (tie-line strength) on inter-area mode frequency
- [ ] PSS placement — which machine to put it on?
- [ ] Theory panel: participation factors formula, mode shapes

---

## Phase 9 — Tutorial App Shell & Navigation

**Goal:** Wrap all chapters in a guided, progressive learning
experience with progress tracking.

### Tasks

#### React
- [~] `PowerSystems.jsx` — top-level page with chapter list and
       chapter viewer
- [ ] Chapter progress indicator (breadcrumbs + % complete)
- [ ] "Next" / "Previous" buttons between chapters
- [ ] Chapter prerequisite locking (Ch.2 unlocks after Ch.1)
- [ ] Theory panel drawer (collapsible, per chapter)
- [ ] Equation rendering (MathJax or KaTeX)
- [ ] App.jsx: add "Power Systems" nav entry + route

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
  PowerSystems.jsx             Phase 9  [~]
```
