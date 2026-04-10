# AGENTS.md

> Progressive disclosure: each section reveals more detail than the last.
> Read only as far as your task requires.

---

## 1 — Quick orientation

**What this is:** An interactive analysis platform for Differential-Algebraic Equation (DAE) systems — a React web app for visualization coupled with Python scripts for numerical control-theory computations.

**Verify the environment in two commands:**

```bash
# JavaScript (runs Vitest, ~seconds)
npm ci && npm test

# Python (runs pytest, ~seconds)
cd python_scripts && pip install -r requirements-dev.txt && python -m pytest tests/ -v
```

Both must pass before you commit anything.

---

## 2 — Project map

```
dae-analysis/
├── src/                        # React frontend (Vite + React 18)
│   ├── App.jsx                 # Router root
│   ├── pages/
│   │   ├── LinearSystem.jsx    # Interactive linear DAE analysis
│   │   └── NonlinearSystem.jsx # Interactive nonlinear DAE analysis
│   └── test/                  # Vitest component tests
├── python_scripts/             # Numerical computation engine (Python 3.11)
│   ├── model.py                # Core DAE model definition
│   ├── analyses.py             # Analysis functions used by all scripts
│   ├── 02_phase_portrait.py … 17_stability_root_locus.py
│   ├── streamlit_app.py        # Interactive Streamlit visualization
│   ├── outputs/                # Generated JSON result files (gitignored)
│   └── tests/                  # Pytest suite (126 tests)
├── public/                     # Static MathJax reference HTML documents
├── .github/workflows/ci.yml    # CI: runs both JS and Python test jobs
├── package.json                # JS deps & scripts
└── python_scripts/
    ├── requirements.txt        # Runtime: numpy, scipy, matplotlib, streamlit
    └── requirements-dev.txt    # Dev: pytest
```

**The two stacks are independent.** The React app hard-codes the math in JSX; the Python scripts do the same computations headlessly and optionally export JSON (`--save` flag) for the Streamlit app to load.

---

## 3 — Common development tasks

### JavaScript

| Task | Command |
|------|---------|
| Install deps | `npm ci` |
| Run tests (once) | `npm test` |
| Watch tests | `npm run test:watch` |
| Coverage report | `npm run test:coverage` |
| Dev server | `npm run dev` |
| Production build | `npm run build` |
| Preview build | `npm run preview` |

Tests live in `src/test/` and mirror `src/` filenames (`App.test.jsx`, `LinearSystem.test.jsx`, `NonlinearSystem.test.jsx`).

### Python

```bash
cd python_scripts

# Run all tests
python -m pytest tests/ -v

# Run a single analysis script
python 07_bode.py

# Run and save result to outputs/
python 07_bode.py --save

# Launch interactive Streamlit app
streamlit run streamlit_app.py
```

Analysis scripts are numbered `02`–`17`; each is self-contained and imports from `model.py` and `analyses.py`.

---

## 4 — Conventions & constraints

### Testing rules
- **Never skip tests.** Both `npm test` and `python -m pytest tests/ -v` must be green before committing.
- JS tests use `@testing-library/react` + Vitest; do not introduce Jest.
- Python tests use plain `pytest`; `conftest.py` lives in `python_scripts/`.

### Code style
- React components are large single-file modules (`App.jsx` ~3 500 lines, `LinearSystem.jsx` ~2 750 lines). Prefer editing in place rather than splitting unless explicitly asked.
- Python scripts follow a sequential, imperative style — no classes, just module-level functions imported from `analyses.py`.

### Output files
- `python_scripts/outputs/*.json` are **generated artefacts** — never commit them. They are already gitignored.

### Math correctness
- All numerical results derive from `model.py` (DAE definition) and `analyses.py` (SciPy-backed computations). Touch these files with care; any change should be covered by `tests/test_analyses.py`.
- The React pages independently reimplement the same math in JavaScript. If you change a formula in one stack, check whether it needs to be mirrored in the other.

### Branches
- Default development branch: `main`
- Agent feature branches follow `claude/<task>-<id>` convention.

---

## 5 — CI reference

CI runs on every push and PR via `.github/workflows/ci.yml` with two parallel jobs:

| Job | Runner | Steps |
|-----|--------|-------|
| `js-tests` | ubuntu-latest / Node 20 | `npm ci` → `npm test` → `npm run build` |
| `python-tests` | ubuntu-latest / Python 3.11 | `pip install requirements-dev.txt` → `pytest tests/ -v` |

Both jobs use dependency caching (npm cache, pip cache). A build failure in either job blocks merge.
