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
//  PARAMETERS  (7 interactive sliders, rest fixed in DEFAULTS6)
// ═══════════════════════════════════════════════════════════════════
export const PARAMS6 = [
  { k:"H",     label:"H",     desc:"Inertia constant [s]",              min:1,    max:15,  step:0.5,  col:K.amber  },
  { k:"D",     label:"D",     desc:"Damping coefficient [p.u.]",        min:0,    max:10,  step:0.5,  col:K.green  },
  { k:"Xdpp",  label:"X''d",  desc:"d-axis sub-transient react. [p.u.]",min:0.10, max:0.5, step:0.02, col:K.blue   },
  { k:"Xqpp",  label:"X''q",  desc:"q-axis sub-transient react. [p.u.]",min:0.10, max:0.5, step:0.02, col:K.purple },
  { k:"Td0pp", label:"T''d0", desc:"d sub-transient open-circuit TC [s]",min:0.01, max:0.12,step:0.005,col:K.orange },
  { k:"Tq0pp", label:"T''q0", desc:"q sub-transient open-circuit TC [s]",min:0.02, max:0.20,step:0.01, col:K.teal   },
  { k:"Pm",    label:"Pm",    desc:"Mechanical power [p.u.]",            min:0.1,  max:1.3, step:0.05, col:K.red    },
];

export const DEFAULTS6 = {
  H:5.0, D:2.0,
  Xd:1.81,  Xdp:0.30,  Xdpp:0.23,
  Xq:1.76,  Xqp:0.65,  Xqpp:0.25,
  Xline:0.40,
  Td0p:8.0,  Tq0p:1.0,  Td0pp:0.03,  Tq0pp:0.07,
  V:1.0, Efd:1.5, Pm:0.8, f0:50.0,
};

const TABS6 = [
  { id:"phase-portrait6", label:"Phase Portrait", glyph:"◐" },
  { id:"time-domain6",    label:"Time Domain",    glyph:"∿" },
  { id:"pole-map6",       label:"Pole Map",       glyph:"×" },
  { id:"bifurcation6",    label:"Bifurcation",    glyph:"⊕" },
  { id:"system6",         label:"System",         glyph:"Σ" },
  { id:"theory6",         label:"Theory",         glyph:"§" },
];

// ═══════════════════════════════════════════════════════════════════
//  MATH: 6th-order SMIB (Anderson-Fouad salient-pole)
// ═══════════════════════════════════════════════════════════════════
// States: x = [δ, Δω, E'q, E'd, ψ1d, ψ2q]

// Sub-transient currents from flux linkages:
//   Id = (ψ1d − V·cos δ) / X''d_tot
//   Iq = (ψ2q + V·sin δ) / X''q_tot
function currents6(delta, psi1d, psi2q, V, Xdpp_tot, Xqpp_tot) {
  const Id = (psi1d - V * Math.cos(delta)) / Xdpp_tot;
  const Iq = (psi2q + V * Math.sin(delta)) / Xqpp_tot;
  return [Id, Iq];
}

// Electrical power: Pe = ψ1d·Iq − ψ2q·Id
function electricalPower6(psi1d, psi2q, Id, Iq) {
  return psi1d * Iq - psi2q * Id;
}

// 6th order ODE right-hand side
function ode6(t, x, p, faultClearTime) {
  const [delta, domega, Eq_p, Ed_p, psi1d, psi2q] = x;
  const { H, D, Xd, Xdp, Xdpp, Xq, Xqp, Xqpp, Xline,
          Td0p, Tq0p, Td0pp, Tq0pp, V, Efd, Pm, f0 } = p;
  const omega_s = 2 * Math.PI * f0;
  const Xdpp_tot = Xdpp + Xline, Xqpp_tot = Xqpp + Xline;
  const Xdp_tot  = Xdp  + Xline, Xqp_tot  = Xqp  + Xline;

  let Id, Iq, Pe;
  if (faultClearTime !== undefined && t < faultClearTime) {
    // 3-phase bolted fault: Pe = 0; use transient reactances for current
    Pe = 0;
    Id = (Eq_p - V * Math.cos(delta)) / Xdp_tot;
    Iq = V * Math.sin(delta) / Xqp_tot;
  } else {
    [Id, Iq] = currents6(delta, psi1d, psi2q, V, Xdpp_tot, Xqpp_tot);
    Pe = electricalPower6(psi1d, psi2q, Id, Iq);
  }

  return [
    domega,
    (omega_s / (2 * H)) * (Pm - Pe - D * domega / omega_s),
    (-Eq_p - (Xd  - Xdp_tot)  * Id + Efd) / Td0p,
    (-Ed_p + (Xq  - Xqp_tot)  * Iq)       / Tq0p,
    (-psi1d + Eq_p - (Xdp_tot - Xdpp_tot) * Id) / Td0pp,
    (-psi2q - Ed_p - (Xqp_tot - Xqpp_tot) * Iq) / Tq0pp,
  ];
}

// 6th order equilibrium solver (port of Python's equilibrium_6th)
export function equilibrium6(p) {
  const { Xdpp, Xqpp, Xdp, Xqp, Xd, Xq, Xline, V, Pm, Efd } = p;
  const Xdpp_tot = Xdpp + Xline, Xqpp_tot = Xqpp + Xline;
  const Xdp_tot  = Xdp  + Xline, Xqp_tot  = Xqp  + Xline;

  let Eq_p = Efd, delta = 0.3;
  let Ed_p_eq = 0, psi1d_eq = Eq_p, psi2q_eq = 0;
  let Id_eq = 0, Iq_eq = 0;

  for (let i = 0; i < 300; i++) {
    // Step 1: transient current estimate (using transient reactances, Ed_p~0 initial)
    const Id_t = (Eq_p - V * Math.cos(delta)) / Xdp_tot;
    const Iq_t =         V * Math.sin(delta)  / Xqp_tot;

    // Step 2: transient voltages from differential eq. equilibria
    Ed_p_eq = (Xq - Xqp_tot) * Iq_t;
    psi1d_eq = Eq_p - (Xdp_tot - Xdpp_tot) * Id_t;
    psi2q_eq = -Ed_p_eq - (Xqp_tot - Xqpp_tot) * Iq_t;

    // Step 3: sub-transient currents
    [Id_eq, Iq_eq] = currents6(delta, psi1d_eq, psi2q_eq, V, Xdpp_tot, Xqpp_tot);

    // Step 4: update E'q from d-axis equilibrium
    const Eq_p_new = Efd - (Xd - Xdp_tot) * Id_eq;

    // Step 5: update δ from power balance
    const Pmax_approx = Math.max(Eq_p_new * V / Xdp_tot, Pm * 1.01);
    const delta_new = Math.asin(Math.min(0.999, Pm / Pmax_approx));

    if (Math.abs(Eq_p_new - Eq_p) + Math.abs(delta_new - delta) < 1e-8) {
      Eq_p = Eq_p_new; delta = delta_new; break;
    }
    Eq_p  = 0.5 * Eq_p  + 0.5 * Eq_p_new;
    delta = 0.5 * delta + 0.5 * delta_new;
  }

  return [delta, 0, Eq_p, Ed_p_eq, psi1d_eq, psi2q_eq];
}

// ── Eigenvalue computation ──────────────────────────────────────────
// Step 1: numerical Jacobian via finite differences
function numJacobian6(x0, p) {
  const n = 6, eps = 1e-6;
  const f0 = ode6(0, x0, p, undefined);
  const A = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let j = 0; j < n; j++) {
    const xp = [...x0]; xp[j] += eps;
    const fp = ode6(0, xp, p, undefined);
    for (let i = 0; i < n; i++) A[i][j] = (fp[i] - f0[i]) / eps;
  }
  return A;
}

// Step 2: Faddeev-LeVerrier — characteristic polynomial coefficients
// Returns [c5, c4, c3, c2, c1, c0] for p(λ) = λ^6 + c5·λ^5 + ... + c0
function charPoly6(A) {
  const n = 6;
  const mm = (M1, M2) => {
    const R = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let i = 0; i < n; i++)
      for (let k = 0; k < n; k++)
        if (M1[i][k] !== 0)
          for (let j = 0; j < n; j++) R[i][j] += M1[i][k] * M2[k][j];
    return R;
  };
  const tr = M => M.reduce((s, row, i) => s + row[i], 0);
  const eye = () => Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => i === j ? 1 : 0)
  );
  const add = (M1, M2, s) => M1.map((row, i) => row.map((v, j) => v + s * M2[i][j]));

  const coeffs = new Array(n);
  let M = eye();
  let c = 1;
  for (let k = 1; k <= n; k++) {
    M = mm(A, M);
    const ck = -tr(M) / k;
    coeffs[n - k] = ck;
    M = add(M, eye(), ck);
  }
  return coeffs; // [c5, c4, c3, c2, c1, c0]
}

// Step 3: Durand-Kerner root-finding for monic degree-6 polynomial
// coeffs = [c5, c4, c3, c2, c1, c0] → p(λ) = λ^6 + c5*λ^5 + ... + c0
function polyRoots6(coeffs) {
  const n = 6;
  // Evaluate monic polynomial at complex z = {re, im}
  const evalPoly = (z) => {
    let re = 1, im = 0; // accumulator
    for (let i = 0; i < n; i++) {
      // multiply by z
      const newRe = re * z.re - im * z.im;
      const newIm = re * z.im + im * z.re;
      re = newRe + coeffs[i]; im = newIm;
    }
    return { re, im };
  };

  // Initial guesses on a circle scaled by rough magnitude of roots
  const scale = Math.pow(Math.max(1, Math.abs(coeffs[n - 1])), 1 / n);
  let roots = Array.from({ length: n }, (_, k) => ({
    re: scale * Math.cos(2 * Math.PI * k / n + 0.1),
    im: scale * Math.sin(2 * Math.PI * k / n + 0.1),
  }));

  for (let iter = 0; iter < 60; iter++) {
    for (let i = 0; i < n; i++) {
      const pz = evalPoly(roots[i]);
      // Product ∏_{j≠i} (z_i - z_j)
      let prodRe = 1, prodIm = 0;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const dRe = roots[i].re - roots[j].re;
        const dIm = roots[i].im - roots[j].im;
        const newRe = prodRe * dRe - prodIm * dIm;
        const newIm = prodRe * dIm + prodIm * dRe;
        prodRe = newRe; prodIm = newIm;
      }
      // correction = pz / prod
      const denom = prodRe * prodRe + prodIm * prodIm;
      if (denom < 1e-30) continue;
      const corrRe = (pz.re * prodRe + pz.im * prodIm) / denom;
      const corrIm = (pz.im * prodRe - pz.re * prodIm) / denom;
      roots[i] = { re: roots[i].re - corrRe, im: roots[i].im - corrIm };
    }
  }

  // Clean up near-zero imaginary parts for real roots
  return roots.map(r => ({
    re: r.re,
    im: Math.abs(r.im) < 0.01 * Math.max(1, Math.abs(r.re)) ? 0 : r.im,
  }));
}

// Main 6th-order computation function
export function computeSmib6(params) {
  try {
    const x0 = equilibrium6(params);
    if (!x0 || x0.some(isNaN)) return null;
    const A = numJacobian6(x0, params);
    const coeffs = charPoly6(A);
    const roots = polyRoots6(coeffs);
    // Sort by |im| descending so EM pair comes first
    roots.sort((a, b) => Math.abs(b.im) - Math.abs(a.im));
    const stable = roots.every(r => r.re < 0);
    const [delta0, , Eq_p, Ed_p, psi1d, psi2q] = x0;
    const { Xdpp, Xqpp, Xline, V } = params;
    const Xdpp_tot = Xdpp + Xline, Xqpp_tot = Xqpp + Xline;
    const [Id0, Iq0] = currents6(delta0, psi1d, psi2q, V, Xdpp_tot, Xqpp_tot);
    const Pe0 = electricalPower6(psi1d, psi2q, Id0, Iq0);
    return { x0, A, roots, stable, delta0, Eq_p, Ed_p, psi1d, psi2q, Id0, Iq0, Pe0 };
  } catch {
    return null;
  }
}

// ═══════════════════════════════════════════════════════════════════
//  HELPERS
// ═══════════════════════════════════════════════════════════════════
export const f3 = v => (typeof v === "number" && isFinite(v)) ? v.toFixed(3) : "—";
export const f2 = v => (typeof v === "number" && isFinite(v)) ? v.toFixed(2) : "—";
export const f1 = v => (typeof v === "number" && isFinite(v)) ? v.toFixed(1) : "—";
const lin = (v, d0, d1, r0, r1) => r0 + (v - d0) / (d1 - d0) * (r1 - r0);

// ═══════════════════════════════════════════════════════════════════
//  PLACEHOLDER PANEL
// ═══════════════════════════════════════════════════════════════════
function PlaceholderPanel({ tabId }) {
  return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:"100%", color:K.muted, fontSize:13 }}>
      {tabId} — coming soon
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  ROOT CHAPTER 3 COMPONENT
// ═══════════════════════════════════════════════════════════════════
export default function Ch3() {
  const [params, setParams] = useState(DEFAULTS6);
  const [activeTab, setTab] = useState("pole-map6");

  const setP = (k, v) => setParams(p => ({ ...p, [k]: +v }));
  const sys = useMemo(() => computeSmib6(params), [params]);

  // Mode label helpers for header
  const emRoot = sys ? sys.roots.find(r => r.im !== 0) : null;
  const omega_em = emRoot ? Math.sqrt(emRoot.re ** 2 + emRoot.im ** 2) : 0;
  const zeta_em  = omega_em > 0 ? -emRoot.re / omega_em : 0;

  const headerBadges = sys ? [
    { l:`6 modes`, c:K.blue },
    { l:`δ₀ = ${f1(sys.delta0 * 180 / Math.PI)}°`, c:K.orange },
    { l:`ζ_EM = ${f3(zeta_em)}`, c: zeta_em >= 0.05 ? K.green : K.amber },
    { l: sys.stable ? "STABLE" : "UNSTABLE", c: sys.stable ? K.green : K.red },
  ] : [
    { l:"NO EQUILIBRIUM", c:K.red },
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
            Power Systems · Chapter 3
          </div>
          <div style={{ fontSize: "1.05rem", color: K.white, fontWeight: 700,
            fontFamily: "Georgia,'Times New Roman',serif" }}>
            SMIB Full Model — 6th Order (Salient Pole)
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
        gridTemplateColumns: `repeat(${PARAMS6.length},1fr)`, gap: 8, flexShrink: 0,
      }}>
        {PARAMS6.map(({ k, label, desc, min, max, step, col }) => (
          <div key={k} style={{
            background: K.card, border: `1px solid ${K.border}`,
            borderRadius: 6, padding: "7px 10px",
          }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
              <span style={{ color: col, fontWeight: 700, fontSize: 15 }}>{label}</span>
              <span style={{ color: K.white, fontSize: 13 }}>{params[k].toFixed(3)}</span>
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
        {TABS6.map(({ id, label, glyph }) => {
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
