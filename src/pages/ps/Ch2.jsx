import { useState, useMemo } from "react";

// ═══════════════════════════════════════════════════════════════════
//  PALETTE  (shared)
// ═══════════════════════════════════════════════════════════════════
const K = {
  bg:     "#090b10", surf:   "#0f1219", card:   "#141720",
  border: "#1c2030", grid:   "#161b28", dim:    "#1e243a",
  blue:   "#5b9cf6", amber:  "#f0c040", green:  "#4dde90",
  red:    "#f0606e", purple: "#b87cf8", orange: "#f5894e",
  teal:   "#3dd6c8", muted:  "#5a6580", white:  "#e8eaf0",
  text:   "#c8ccd8",
};

// ═══════════════════════════════════════════════════════════════════
//  PARAMETERS
// ═══════════════════════════════════════════════════════════════════
const PARAMS3 = [
  { k:"H",    label:"H",     desc:"Inertia constant [s]",         min:1,   max:15,  step:0.5,  col:K.amber  },
  { k:"D",    label:"D",     desc:"Damping coefficient [p.u.]",   min:0,   max:10,  step:0.5,  col:K.green  },
  { k:"Xd",   label:"Xd",   desc:"d-axis reactance [p.u.]",      min:0.5, max:3.0, step:0.05, col:K.blue   },
  { k:"Xdp",  label:"X'd",  desc:"Transient d-axis react. [p.u.]",min:0.1, max:1.0, step:0.05, col:K.orange },
  { k:"Td0p", label:"T'd0", desc:"d-axis open-circuit TC [s]",   min:1,   max:15,  step:0.5,  col:K.teal   },
  { k:"Efd",  label:"Efd",  desc:"Field voltage [p.u.]",         min:0.5, max:4.0, step:0.1,  col:K.purple },
  { k:"Pm",   label:"Pm",   desc:"Mechanical power [p.u.]",      min:0.1, max:1.3, step:0.05, col:K.red    },
];

const DEFAULTS3 = {
  H: 5, D: 2,
  Xd: 1.8, Xdp: 0.3, Td0p: 8.0,
  Xs: 0.1,  // external reactance (fixed for Ch2)
  Efd: 2.0, V: 1.0, Pm: 0.8, f0: 50,
};

// ═══════════════════════════════════════════════════════════════════
//  TABS
// ═══════════════════════════════════════════════════════════════════
const TABS3 = [
  { id:"phase-portrait3", label:"Phase Portrait", glyph:"◐" },
  { id:"time-domain3",    label:"Time Domain",    glyph:"∿" },
  { id:"pole-map3",       label:"Pole Map",       glyph:"×" },
  { id:"bifurcation3",    label:"Bifurcation",    glyph:"⊕" },
  { id:"system3",         label:"System",         glyph:"Σ" },
  { id:"theory3",         label:"Theory",         glyph:"§" },
];

// ═══════════════════════════════════════════════════════════════════
//  MATH: 3rd-order SMIB (flux-decay model)
// ═══════════════════════════════════════════════════════════════════
// States: x = [δ, Δω, E'q]
// dδ/dt   = Δω
// dΔω/dt  = (ωs/(2H)) · (Pm − Pe − D·Δω/ωs)
// dE'q/dt = (Efd − E'q − (Xd−X'd)·Id) / T'd0
// Pe = (E'q·V / Xt) · sin(δ)   where Xt = X'd + Xs
// Id = (E'q − V·cos(δ)) / Xt
export function computeSmib3({ H, D, Xd, Xdp, Td0p, Xs, Efd, V, Pm, f0 }) {
  const omega_s = 2 * Math.PI * f0;
  const M       = 2 * H / omega_s;
  const Xt      = Xdp + Xs;           // total transient reactance

  // Equilibrium: solve Pe=Pm, dE'q/dt=0 simultaneously
  // From dE'q/dt=0: E'q* = Efd + (Xd-X'd)·Id
  // Pe = E'q·V/Xt·sin(δ)  and  Id = (E'q - V·cos(δ))/Xt
  // Nonlinear system — iterate:  start guess from 2nd order sin(δ0)=Pm·Xt/V/E'q_init
  let Eq = Efd; // initial guess
  let delta = 0.3;
  let converged = false;
  for (let i = 0; i < 60; i++) {
    const Id   = (Eq - V * Math.cos(delta)) / Xt;
    const EqNew = Efd + (Xd - Xdp) * Id;
    const Peq  = EqNew * V / Xt;
    if (Peq < Pm + 1e-9) {
      // Pm exceeds Pmax — no equilibrium
      break;
    }
    const dNew = Math.asin(Math.min(1 - 1e-9, Pm / Peq));
    if (Math.abs(EqNew - Eq) + Math.abs(dNew - delta) < 1e-10) {
      Eq = EqNew; delta = dNew; converged = true; break;
    }
    Eq = 0.7 * Eq + 0.3 * EqNew;
    delta = 0.7 * delta + 0.3 * dNew;
  }
  if (!converged) return null;

  const delta0 = delta;
  const Eq0    = Eq;
  const Xt_val = Xt;
  const Id0    = (Eq0 - V * Math.cos(delta0)) / Xt_val;
  const Pmax   = Eq0 * V / Xt_val;
  const delta_u = Math.PI - delta0;

  // Linearise A matrix at (δ0, 0, E'q0)
  // A = [  0         1          0           ]
  //     [  a21       a22        a23          ]
  //     [  a31       0          a33          ]
  const a21 = -(omega_s / (2 * H)) * Eq0 * V / Xt_val * Math.cos(delta0);
  const a22 = -D / (2 * H);
  const a23 =  (omega_s / (2 * H)) * V / Xt_val * Math.sin(delta0);
  const a31 = -(Xd - Xdp) / Td0p * V / Xt_val * Math.sin(delta0);
  const a33 = -(1 + (Xd - Xdp) / Xt_val) / Td0p;

  // Characteristic polynomial: λ³ + c2·λ² + c1·λ + c0
  // det(λI − A) for this structure:
  const c2 = -(a22 + a33);
  const c1 = a22 * a33 - a23 * a31 - a21;
  const c0 = a21 * a33 - a23 * a31 * 0 + a31 * a23; // simplify below
  // λ³ + c2λ² + c1λ + c0 = 0
  // Expanding det:
  // = λ³ - (a22+a33)λ² + (a22·a33 - a23·a31 - a21·1 wait no...
  //
  // A = [[0,1,0],[a21,a22,a23],[a31,0,a33]]
  // char poly = -λ³ + (a22+a33)λ² + ...  let me compute directly
  // det(λI-A) = λ·(λ-a22)·(λ-a33) - 1·(a21·(λ-a33) - a23·a31) -- cofactor expansion on col 2
  // Actually let me expand properly:
  // = λ[(λ-a22)(λ-a33) - 0] - 1[a21(λ-a33) - a23·a31] + 0[...]
  // = λ[(λ-a22)(λ-a33)] - a21(λ-a33) + a23·a31
  // = λ³ - (a22+a33)λ² + a22·a33·λ - a21·λ + a21·a33 + a23·a31
  // = λ³ - (a22+a33)λ² + (a22·a33 - a21)λ + (a21·a33 + a23·a31)
  const p2 = -(a22 + a33);
  const p1 =  a22 * a33 - a21;
  const p0 =  a21 * a33 + a23 * a31;

  // Solve cubic numerically (companion-matrix eigenvalues via iterative method)
  // Use depressed cubic / Newton's method to find roots
  const roots = solveCubic(1, p2, p1, p0);

  return {
    omega_s, M, Xt: Xt_val, Pmax, delta0, Eq0, Id0, delta_u,
    a21, a22, a23, a31, a33,
    p2, p1, p0, roots,
    stable: roots.every(r => r.re < 0),
  };
}

// Solve monic cubic: λ³ + p2·λ² + p1·λ + p0 = 0
// Returns array of {re, im} objects (3 roots, complex-conjugate pairs)
function solveCubic(a, b, c, d) {
  // Depress: t = λ + b/(3a)
  const p = (3 * a * c - b * b) / (3 * a * a);
  const q = (2 * b * b * b - 9 * a * b * c + 27 * a * a * d) / (27 * a * a * a);
  const shift = -b / (3 * a);
  const D0 = -(4 * p * p * p + 27 * q * q);

  if (D0 > 0) {
    // 3 distinct real roots — trigonometric method
    const m = 2 * Math.sqrt(-p / 3);
    const theta0 = Math.acos((3 * q) / (p * m)) / 3;
    return [0, 1, 2].map(k => ({
      re: shift + m * Math.cos(theta0 - (2 * Math.PI * k) / 3),
      im: 0,
    }));
  } else {
    // 1 real + 2 complex conjugate roots
    const sqrtD = Math.sqrt(Math.max(0, -(D0)));
    const C1 = Math.cbrt(-q / 2 + sqrtD / (6 * Math.sqrt(3)));
    const C2 = Math.cbrt(-q / 2 - sqrtD / (6 * Math.sqrt(3)));
    const realRoot = { re: shift + C1 + C2, im: 0 };
    const re2 = shift - (C1 + C2) / 2;
    const im2 = (Math.sqrt(3) / 2) * Math.abs(C1 - C2);
    return [realRoot, { re: re2, im: im2 }, { re: re2, im: -im2 }];
  }
}

// ═══════════════════════════════════════════════════════════════════
//  HELPERS
// ═══════════════════════════════════════════════════════════════════
const f3 = v => (typeof v === "number" && isFinite(v)) ? v.toFixed(3) : "—";
const f2 = v => (typeof v === "number" && isFinite(v)) ? v.toFixed(2) : "—";
const f1 = v => (typeof v === "number" && isFinite(v)) ? v.toFixed(1) : "—";

// ═══════════════════════════════════════════════════════════════════
//  PLACEHOLDER TAB PANELS
// ═══════════════════════════════════════════════════════════════════
function PlaceholderPanel({ tabId }) {
  return (
    <div style={{
      display: "flex", alignItems: "center", justifyContent: "center",
      height: "100%", color: K.muted, fontSize: 13,
    }}>
      {tabId} — coming soon
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  ROOT CHAPTER 2 COMPONENT
// ═══════════════════════════════════════════════════════════════════
export default function Ch2() {
  const [params, setParams] = useState(DEFAULTS3);
  const [activeTab, setTab] = useState("phase-portrait3");

  const setP = (k, v) => setParams(p => ({ ...p, [k]: +v }));

  const sys = useMemo(() => computeSmib3(params), [params]);

  const headerBadges = sys ? [
    { l: `λ1 = ${f3(sys.roots[0].re)}${sys.roots[0].im !== 0 ? `±${f3(Math.abs(sys.roots[0].im))}j` : ""}`, c: K.blue   },
    { l: `δ₀ = ${f1(sys.delta0 * 180 / Math.PI)}°`,  c: K.orange },
    { l: `E'q = ${f3(sys.Eq0)}`,                      c: K.teal   },
    { l: sys.stable ? "STABLE" : "UNSTABLE",          c: sys.stable ? K.green : K.red },
  ] : [
    { l: "NO EQUILIBRIUM", c: K.red },
  ];

  return (
    <>
      {/* HEADER */}
      <div style={{
        background: K.surf, borderBottom: `1px solid ${K.border}`,
        padding: "10px 20px", display: "flex", alignItems: "center",
        gap: 12, flexWrap: "wrap", flexShrink: 0,
      }}>
        <div>
          <div style={{ fontSize: 9, letterSpacing: "0.2em",
            textTransform: "uppercase", color: K.orange, marginBottom: 2 }}>
            Power Systems · Chapter 2
          </div>
          <div style={{ fontSize: "1.05rem", color: K.white, fontWeight: 700,
            fontFamily: "Georgia,'Times New Roman',serif" }}>
            SMIB Flux-Decay Model — 3rd Order
          </div>
        </div>
        <div style={{ marginLeft: "auto", display: "flex", gap: 6, flexWrap: "wrap" }}>
          {headerBadges.map(({ l, c }, i) => (
            <span key={i} style={{
              background: K.card, border: `1px solid ${c}33`, color: c,
              padding: "3px 9px", borderRadius: 4, fontSize: 10.5, whiteSpace: "nowrap",
            }}>{l}</span>
          ))}
        </div>
      </div>

      {/* SLIDERS */}
      <div style={{
        background: K.surf, borderBottom: `1px solid ${K.border}`,
        padding: "8px 20px", display: "grid",
        gridTemplateColumns: `repeat(${PARAMS3.length},1fr)`, gap: 8, flexShrink: 0,
      }}>
        {PARAMS3.map(({ k, label, desc, min, max, step, col }) => (
          <div key={k} style={{
            background: K.card, border: `1px solid ${K.border}`,
            borderRadius: 6, padding: "7px 10px",
          }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
              <span style={{ color: col, fontWeight: 700, fontSize: 15 }}>{label}</span>
              <span style={{ color: K.white, fontSize: 13 }}>{params[k].toFixed(2)}</span>
            </div>
            <div style={{ fontSize: 8, color: K.muted, marginBottom: 4,
              letterSpacing: "0.12em", textTransform: "uppercase" }}>{desc}</div>
            <input type="range" min={min} max={max} step={step} value={params[k]}
              onChange={e => setP(k, e.target.value)}
              style={{ width: "100%", accentColor: col, cursor: "pointer" }} />
            <div style={{ display: "flex", justifyContent: "space-between",
              fontSize: 8, color: K.muted, marginTop: 1 }}>
              <span>{min}</span><span>{max}</span>
            </div>
          </div>
        ))}
      </div>

      {/* TAB BAR */}
      <div style={{
        background: K.surf, borderBottom: `1px solid ${K.border}`,
        display: "flex", flexShrink: 0, paddingLeft: 4,
      }}>
        {TABS3.map(({ id, label, glyph }) => {
          const active = activeTab === id;
          return (
            <button key={id} onClick={() => setTab(id)} style={{
              position: "relative", padding: "10px 24px",
              background: active ? K.bg : "transparent",
              border: "none", borderRight: `1px solid ${K.border}`,
              color: active ? K.white : K.muted,
              cursor: "pointer", fontFamily: "inherit", fontSize: 12,
              display: "flex", alignItems: "center", gap: 8,
              transition: "color 0.15s",
            }}>
              <span style={{ fontSize: 14, opacity: active ? 1 : 0.45 }}>{glyph}</span>
              {label}
              {active && (
                <span style={{
                  position: "absolute", bottom: 0, left: 0, right: 0,
                  height: 2, background: K.orange, borderRadius: "1px 1px 0 0",
                }} />
              )}
            </button>
          );
        })}
      </div>

      {/* CONTENT */}
      <div style={{ flex: 1, overflow: "hidden", position: "relative" }}>
        <PlaceholderPanel tabId={activeTab} />
      </div>
    </>
  );
}
