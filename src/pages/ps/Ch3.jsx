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
//  MODE CLASSIFICATION  (by magnitude and imaginary part)
// ═══════════════════════════════════════════════════════════════════
// Given sorted-by-|im| roots, classify into 4 groups:
//   EM pair: complex (|im| >> 0)
//   Field: slow real (|re| ≈ 1/T'd0)
//   q-transient: medium real
//   sub-transient: fast real (2 roots: 1/T''d0, 1/T''q0) OR a fast pair
function classifyRoots(roots, params) {
  const { Td0p, Tq0p, Td0pp, Tq0pp } = params;
  // Approximate expected magnitudes
  const expEM   = 5;        // EM freq ~ 5 rad/s
  const expFld  = 1 / Td0p; // field pole
  const expQp   = 1 / Tq0p; // q-transient pole
  const expDpp  = 1 / Td0pp;
  const expQpp  = 1 / Tq0pp;

  const real = roots.filter(r => r.im === 0).sort((a, b) => Math.abs(a.re) - Math.abs(b.re));
  const complex = roots.filter(r => r.im !== 0 && r.im > 0); // positive-im halves

  // Assign colours and labels
  return roots.map(r => {
    if (r.im !== 0) {
      const freq = Math.abs(r.im) / (2 * Math.PI);
      return { ...r, color: K.blue, label: `EM`, freq };
    }
    const absRe = Math.abs(r.re);
    if (absRe < 2 * expFld) return { ...r, color: K.amber,  label: "Field (E'q)" };
    if (absRe < 2 * expQp)  return { ...r, color: K.purple, label: "q-Transient (E'd)" };
    if (absRe < (expDpp + expQpp))
                            return { ...r, color: K.red,    label: "sub-transient" };
    return                       { ...r, color: K.orange,  label: "sub-transient" };
  });
}

// ═══════════════════════════════════════════════════════════════════
//  ODE INTEGRATORS
// ═══════════════════════════════════════════════════════════════════
function rk4Step6(f, t, x, dt, ...args) {
  const k1 = f(t,        x,                             ...args);
  const k2 = f(t + dt/2, x.map((v,i) => v + k1[i]*dt/2), ...args);
  const k3 = f(t + dt/2, x.map((v,i) => v + k2[i]*dt/2), ...args);
  const k4 = f(t + dt,   x.map((v,i) => v + k3[i]*dt),   ...args);
  return x.map((v,i) => v + (k1[i] + 2*k2[i] + 2*k3[i] + k4[i]) * dt / 6);
}

function simulateFault6(params, sys, clearTime = 0.1, tEnd = 6, dt = 5e-4) {
  if (!sys) return [];
  let x = [...sys.x0];
  const pts = [];
  const skip = 4; // subsample for performance
  const steps = Math.round(tEnd / dt);
  for (let s = 0; s < steps; s++) {
    if (s % skip === 0) {
      pts.push({
        t: s * dt,
        delta: x[0], domega: x[1], Eq_p: x[2],
        Ed_p: x[3], psi1d: x[4], psi2q: x[5],
      });
    }
    x = rk4Step6(ode6, s * dt, x, dt, params, clearTime);
    if (Math.abs(x[0]) > 4 * Math.PI || Math.abs(x[1]) > 50) break;
  }
  return pts;
}

// ═══════════════════════════════════════════════════════════════════
//  TIME DOMAIN (6-state, 3 subplots: δ, E'q/ψ1d, Δω)
// ═══════════════════════════════════════════════════════════════════
function svgPath6(traj, tf, yf) {
  if (!traj.length) return "";
  return traj.map((d, i) =>
    `${i === 0 ? "M" : "L"}${tf(d.t).toFixed(1)},${yf(d).toFixed(1)}`
  ).join(" ");
}

function TimeDomain6({ sys, params }) {
  const [clearTime, setClearTime] = useState(0.1);
  const traj = useMemo(
    () => simulateFault6(params, sys, clearTime, 6, 5e-4),
    [params, sys, clearTime]
  );

  if (!sys) return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:"100%", color:K.red, fontSize:13 }}>
      No equilibrium — adjust parameters
    </div>
  );

  const W = 720;
  const panels = [
    { key:"delta",  label:"δ",   unit:"deg",   col:K.orange,
      val: d => d.delta * 180 / Math.PI, eq: sys.x0[0] * 180 / Math.PI },
    { key:"domega", label:"Δω",  unit:"rad/s", col:K.blue,
      val: d => d.domega, eq: 0 },
    { key:"Eq_p",   label:"E'q", unit:"p.u.",  col:K.teal,
      val: d => d.Eq_p,   eq: sys.x0[2] },
    { key:"Ed_p",   label:"E'd", unit:"p.u.",  col:K.purple,
      val: d => d.Ed_p,   eq: sys.x0[3] },
    { key:"psi1d",  label:"ψ₁d", unit:"p.u.",  col:K.amber,
      val: d => d.psi1d,  eq: sys.x0[4] },
    { key:"psi2q",  label:"ψ₂q", unit:"p.u.",  col:K.red,
      val: d => d.psi2q,  eq: sys.x0[5] },
  ];

  const tEnd = traj.length ? traj[traj.length - 1].t : 6;
  const ml = 56, mr = 20, pw = W - ml - mr;
  const pH = 100, gapY = 6, nP = panels.length;
  const H_svg = nP * pH + (nP - 1) * gapY + 50;

  const panelBounds = panels.map(p => {
    const vals = traj.map(p.val);
    const lo = Math.min(...vals, p.eq - 0.02);
    const hi = Math.max(...vals, p.eq + 0.02);
    const pad = (hi - lo) * 0.1 || 0.01;
    return { lo: lo - pad, hi: hi + pad };
  });

  const px = t => lin(t, 0, tEnd, ml, ml + pw);
  const xClear = px(clearTime);
  const tTicks = [0, 1, 2, 3, 4, 5, 6].filter(t => t <= tEnd + 0.5);

  return (
    <div style={{ display:"flex", flexDirection:"column", height:"100%",
      overflow:"hidden", padding:10 }}>
      {/* Control bar */}
      <div style={{ display:"flex", gap:16, alignItems:"center",
        padding:"5px 8px", background:K.surf, borderRadius:4,
        border:`1px solid ${K.border}`, marginBottom:6, flexShrink:0 }}>
        <span style={{ color:K.muted, fontSize:11 }}>Fault clear time</span>
        <input type="range" min={0.02} max={0.5} step={0.01} value={clearTime}
          onChange={e => setClearTime(+e.target.value)}
          style={{ accentColor:K.red, cursor:"pointer", width:130 }} />
        <span style={{ color:K.red, fontSize:12, minWidth:40 }}>{clearTime.toFixed(2)} s</span>
        <span style={{ color:K.muted, fontSize:10 }}>3-phase fault t=0, cleared at tcl</span>
      </div>

      <div style={{ flex:1, overflowY:"auto" }}>
        <svg viewBox={`0 0 ${W} ${H_svg}`} width={W} height={H_svg}
          style={{ display:"block" }}>
          <defs>
            <clipPath id="td6-clip">
              <rect x={ml} y={0} width={pw} height={H_svg} />
            </clipPath>
          </defs>
          {panels.map((panel, pi) => {
            const yTop = pi * (pH + gapY);
            const { lo, hi } = panelBounds[pi];
            const py = v => lin(v, lo, hi, yTop + pH, yTop);
            return (
              <g key={panel.key}>
                <rect x={ml} y={yTop} width={pw} height={pH} fill={K.grid} rx={2} />
                {/* Equilibrium line */}
                <line x1={ml} y1={py(panel.eq)} x2={ml+pw} y2={py(panel.eq)}
                  stroke={K.muted} strokeWidth={0.6} strokeDasharray="4 3" />
                {/* Fault clear marker */}
                <line x1={xClear} y1={yTop} x2={xClear} y2={yTop + pH}
                  stroke={K.red} strokeWidth={1} strokeDasharray="3 3" />
                {/* Trajectory */}
                <path d={svgPath6(traj, px, d => py(panel.val(d)))}
                  fill="none" stroke={panel.col} strokeWidth={1.5}
                  clipPath="url(#td6-clip)" />
                {/* Y label */}
                <text x={ml - 9} y={yTop + pH / 2} textAnchor="middle"
                  fill={panel.col} fontSize={9}
                  transform={`rotate(-90, ${ml-9}, ${yTop + pH/2})`}>
                  {panel.label} [{panel.unit}]
                </text>
                {/* Min/max */}
                <text x={ml-3} y={yTop + 9} textAnchor="end" fill={K.muted} fontSize={7.5}>
                  {hi.toFixed(2)}
                </text>
                <text x={ml-3} y={yTop + pH} textAnchor="end" fill={K.muted} fontSize={7.5}>
                  {lo.toFixed(2)}
                </text>
              </g>
            );
          })}
          {/* Shared time axis */}
          {tTicks.map(t => (
            <g key={t}>
              <line x1={px(t)} y1={H_svg - 40} x2={px(t)} y2={H_svg - 34}
                stroke={K.muted} strokeWidth={0.8} />
              <text x={px(t)} y={H_svg - 24} textAnchor="middle"
                fill={K.muted} fontSize={9}>{t}</text>
            </g>
          ))}
          <text x={ml + pw / 2} y={H_svg - 6} textAnchor="middle"
            fill={K.muted} fontSize={10}>Time [s]</text>
        </svg>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  POLE MAP (6 eigenvalues colour-coded by mode)
// ═══════════════════════════════════════════════════════════════════
function PoleMap6({ sys, params }) {
  if (!sys) {
    return (
      <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
        height:"100%", color:K.red, fontSize:13 }}>
        No equilibrium — adjust parameters
      </div>
    );
  }

  const classified = classifyRoots(sys.roots, params);

  // SVG sizing
  const W = 580, H_svg = 430;
  const ml = 64, mr = 20, mt = 20, mb = 44;
  const pw = W - ml - mr, ph = H_svg - mt - mb;

  // Auto-scale: include all poles comfortably
  const allRe = classified.map(r => r.re);
  const allIm = classified.map(r => Math.abs(r.im));
  const reMin = Math.min(...allRe) * 1.15 - 1;
  const reMax = Math.max(1, Math.max(...allRe) + 2);
  const imMax = Math.max(1, Math.max(...allIm) * 1.25 + 0.5);
  const imMin = -imMax;

  const px = re => lin(re, reMin, reMax, ml, ml + pw);
  const py = im => lin(im, imMin, imMax, mt + ph, mt);
  const xO = px(0), yO = py(0);

  // Tick helpers
  const nTick = 5;
  const reTicks = Array.from({ length: nTick + 1 }, (_, i) =>
    Math.round((reMin + i * (reMax - reMin) / nTick) * 10) / 10
  );
  const imTicks = [-imMax, -imMax / 2, 0, imMax / 2, imMax].map(v => Math.round(v * 10) / 10);

  const drawX = (cx, cy, col, size = 7) => (
    <>
      <line x1={cx-size} y1={cy-size} x2={cx+size} y2={cy+size} stroke={col} strokeWidth={2.2} />
      <line x1={cx+size} y1={cy-size} x2={cx-size} y2={cy+size} stroke={col} strokeWidth={2.2} />
    </>
  );

  // EM mode natural frequency circle (blue dashed)
  const emRoot = classified.find(r => r.im !== 0);
  const omega_em = emRoot ? Math.sqrt(emRoot.re ** 2 + emRoot.im ** 2) : 0;

  // ζ = 0.05 lines (green dashed) — lines where σ/|λ| = 0.05
  const zetaLine = (zeta) => {
    const angle = Math.acos(zeta); // from negative real axis
    const r = (reMax - reMin) * 0.8;
    const endIm = r * Math.sin(angle);
    const endRe = -r * Math.cos(angle);
    return `M ${px(0)} ${py(0)} L ${px(endRe)} ${py(endIm)}`;
  };

  return (
    <div style={{ display:"flex", height:"100%", overflow:"hidden" }}>
      <div style={{ flex:"0 0 auto", padding:"12px 0 12px 12px", overflowY:"auto" }}>
        <svg viewBox={`0 0 ${W} ${H_svg}`} width={W} height={H_svg}>
          <defs>
            <clipPath id="pm6-clip">
              <rect x={ml} y={mt} width={pw} height={ph} />
            </clipPath>
          </defs>
          {/* Background */}
          <rect x={ml} y={mt} width={pw} height={ph} fill={K.grid} rx={3} />
          {/* LHP shading */}
          <rect x={ml} y={mt} width={Math.max(0, xO - ml)} height={ph}
            fill={K.green + "0d"} />
          {/* Grid lines */}
          {reTicks.map((v, i) => (
            <line key={`re${i}`} x1={px(v)} y1={mt} x2={px(v)} y2={mt+ph}
              stroke={K.border} strokeWidth={0.5} />
          ))}
          {imTicks.map((v, i) => (
            <line key={`im${i}`} x1={ml} y1={py(v)} x2={ml+pw} y2={py(v)}
              stroke={K.border} strokeWidth={0.5} />
          ))}
          {/* Axes */}
          <line x1={xO} y1={mt} x2={xO} y2={mt+ph} stroke={K.muted} strokeWidth={1} />
          <line x1={ml} y1={yO} x2={ml+pw} y2={yO} stroke={K.muted} strokeWidth={1} />
          {/* ζ = 0.05 guide line */}
          <path d={zetaLine(0.05)} fill="none" stroke={K.green + "66"}
            strokeWidth={0.8} strokeDasharray="3 3" clipPath="url(#pm6-clip)" />
          <path d={zetaLine(0.05).replace(`${py(0)}`, `${py(0) + 1}`).replace("M ", "M ")}
            fill="none" stroke={K.green + "66"} strokeWidth={0.8} strokeDasharray="3 3"
            clipPath="url(#pm6-clip)" />
          {/* EM ωn circle */}
          {omega_em > 0.1 && (
            <circle cx={xO} cy={yO}
              r={omega_em / (reMax - reMin) * pw}
              fill="none" stroke={K.blue + "55"} strokeWidth={1}
              strokeDasharray="4 4" clipPath="url(#pm6-clip)" />
          )}
          {/* All eigenvalue markers */}
          {classified.map((r, i) => (
            <g key={i} clipPath="url(#pm6-clip)">
              {drawX(px(r.re), py(r.im), r.color)}
              {r.im > 0 && (
                <text x={px(r.re) + 9} y={py(r.im) - 5}
                  fill={r.color} fontSize={8.5}>
                  {r.label}: {f2(r.re)}±{f2(Math.abs(r.im))}j
                </text>
              )}
              {r.im === 0 && (
                <text x={px(r.re) + 5} y={py(r.im) - 8}
                  fill={r.color} fontSize={8}>
                  {r.label}
                </text>
              )}
            </g>
          ))}
          {/* Axis labels */}
          <text x={ml + pw / 2} y={mt + ph + 34} textAnchor="middle"
            fill={K.muted} fontSize={10}>Real axis σ [rad/s]</text>
          <text x={14} y={mt + ph / 2} textAnchor="middle" fill={K.muted} fontSize={10}
            transform={`rotate(-90, 14, ${mt + ph / 2})`}>
            Imaginary axis ω [rad/s]
          </text>
          {reTicks.map((v, i) => (
            <text key={`rtl${i}`} x={px(v)} y={mt+ph+14} textAnchor="middle"
              fill={K.muted} fontSize={8}>{v.toFixed(0)}</text>
          ))}
          {imTicks.map((v, i) => (
            <text key={`itl${i}`} x={ml-5} y={py(v)+4} textAnchor="end"
              fill={K.muted} fontSize={8}>{v.toFixed(1)}</text>
          ))}
        </svg>
      </div>

      {/* Info panel */}
      <div style={{ flex:1, padding:"14px 18px", overflowY:"auto",
        display:"flex", flexDirection:"column", gap:10 }}>
        <div style={{ color:K.white, fontWeight:700, fontSize:13,
          borderBottom:`1px solid ${K.border}`, paddingBottom:6 }}>
          Six Eigenvalues — Mode Inventory
        </div>

        {/* Legend + values */}
        {[
          { col:K.blue,   name:"Electromechanical (EM)",    desc:"Complex pair, freq ≈ 0.5–2 Hz" },
          { col:K.amber,  name:"Field / E'q mode",          desc:"Real, ≈ −1/T'd0" },
          { col:K.purple, name:"q-axis transient / E'd",    desc:"Real, ≈ −1/T'q0" },
          { col:K.red,    name:"Sub-transient (d + q)",      desc:"Fast real, ≈ −1/T''d0, −1/T''q0" },
        ].map(({ col, name, desc }) => (
          <div key={name} style={{ display:"flex", gap:8, alignItems:"flex-start",
            borderBottom:`1px solid ${K.border}22`, paddingBottom:6 }}>
            <div style={{ width:10, height:10, background:col, borderRadius:2,
              marginTop:2, flexShrink:0 }} />
            <div>
              <div style={{ color:col, fontSize:11, fontWeight:600 }}>{name}</div>
              <div style={{ color:K.muted, fontSize:9.5 }}>{desc}</div>
            </div>
          </div>
        ))}

        {/* Eigenvalue table */}
        <div style={{ marginTop:4 }}>
          <div style={{ color:K.muted, fontSize:9.5, letterSpacing:"0.1em",
            textTransform:"uppercase", marginBottom:6 }}>Numerical Values</div>
          {classified.filter(r => r.im >= 0).map((r, i) => {
            const tau = r.re < -1e-9 ? -1 / r.re : Infinity;
            return (
              <div key={i} style={{ display:"flex", justifyContent:"space-between",
                borderBottom:`1px solid ${K.border}22`, padding:"3px 2px",
                fontSize:11 }}>
                <span style={{ color:r.color }}>{r.label}</span>
                <span style={{ color:K.text, fontFamily:"monospace", fontSize:10 }}>
                  {f3(r.re)}{r.im !== 0 ? `  ±${f3(Math.abs(r.im))}j` : ""}
                </span>
                <span style={{ color:K.muted, fontSize:9.5 }}>
                  τ={isFinite(tau) ? f2(tau)+"s" : "∞"}
                </span>
              </div>
            );
          })}
        </div>

        {/* Stability badge */}
        <div style={{
          background: sys.stable ? K.green + "22" : K.red + "22",
          border: `1px solid ${sys.stable ? K.green : K.red}55`,
          borderRadius: 4, padding: "6px 10px", fontSize: 11,
          color: sys.stable ? K.green : K.red, textAlign: "center",
        }}>
          {sys.stable ? "All 6 poles in LHP — STABLE" : "Pole(s) in RHP — UNSTABLE"}
        </div>

        <div style={{ fontSize:10, color:K.muted, lineHeight:1.7 }}>
          The sub-transient poles (red) at ≈−1/T''d0 and ≈−1/T''q0 are very
          fast (T'' ≈ 0.03–0.07 s). They are absent from 2nd and 3rd order
          models — reducing those models amounts to assuming these poles
          are at −∞ (instantaneous sub-transient dynamics).
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  SYSTEM TAB — 6×6 A matrix, model order comparison, Gramian sketch
// ═══════════════════════════════════════════════════════════════════
function SystemPanel6({ sys, params }) {
  if (!sys) return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:"100%", color:K.red, fontSize:13 }}>
      No equilibrium — adjust parameters
    </div>
  );

  const { A, roots, stable, x0 } = sys;
  const classified = classifyRoots(roots, params);
  const stateLabels = ["δ", "Δω", "E'q", "E'd", "ψ₁d", "ψ₂q"];
  const fmt = v => v === 0 ? "0" : (Math.abs(v) > 1000 ? v.toFixed(0) :
    Math.abs(v) > 1 ? v.toFixed(2) : v.toFixed(4));

  // Participation factors: |φᵢⱼ·ψⱼᵢ| (right × left eigenvector product)
  // Approximate via diagonal sensitivity: |A[i][i] − λ_k| inverse weighting
  // (Full eigenvector computation omitted for brevity; use abs(A[i][i]-λ_re) proxy)
  const partFactors = classified.filter(r => r.im >= 0).map(r => {
    const col = stateLabels.map((_, i) => {
      const diag_shift = Math.abs(A[i][i] - r.re);
      return 1 / (diag_shift + 0.1);
    });
    const total = col.reduce((a, b) => a + b, 0);
    return col.map(v => v / total);
  });

  return (
    <div style={{ height:"100%", overflowY:"auto", padding:"14px 20px",
      display:"flex", flexDirection:"column", gap:16 }}>

      <div style={{ color:K.white, fontWeight:700, fontSize:14,
        borderBottom:`1px solid ${K.border}`, paddingBottom:8 }}>
        Modal Analysis — 6th Order
      </div>

      {/* Eigenvalue table */}
      <div>
        <div style={{ color:K.muted, fontSize:9.5, letterSpacing:"0.1em",
          textTransform:"uppercase", marginBottom:6 }}>Eigenvalues</div>
        <table style={{ borderCollapse:"collapse", fontSize:10.5, width:"100%", tableLayout:"fixed" }}>
          <thead>
            <tr style={{ borderBottom:`1px solid ${K.border}` }}>
              {["Mode","λ (re)","λ (im)","Stable","τ [s]"].map(h => (
                <th key={h} style={{ padding:"4px 6px", color:K.muted,
                  fontWeight:600, textAlign:"left" }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {classified.filter(r => r.im >= 0).map((r, i) => {
              const tau = r.re < -1e-9 ? -1/r.re : Infinity;
              return (
                <tr key={i} style={{ borderBottom:`1px solid ${K.border}22` }}>
                  <td style={{ padding:"3px 6px", color:r.color, fontSize:10 }}>
                    {r.label}
                  </td>
                  <td style={{ padding:"3px 6px", color:K.white,
                    fontFamily:"monospace", fontSize:10 }}>{f3(r.re)}</td>
                  <td style={{ padding:"3px 6px", color:K.white,
                    fontFamily:"monospace", fontSize:10 }}>
                    {r.im !== 0 ? `${f3(r.im)}j` : "0"}
                  </td>
                  <td style={{ padding:"3px 6px",
                    color:r.re < 0 ? K.green : K.red }}>
                    {r.re < 0 ? "✓" : "✗"}
                  </td>
                  <td style={{ padding:"3px 6px", color:K.muted, fontSize:10 }}>
                    {isFinite(tau) ? f2(tau) : "∞"}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Participation factor heatmap (proxy) */}
      <div>
        <div style={{ color:K.muted, fontSize:9.5, letterSpacing:"0.1em",
          textTransform:"uppercase", marginBottom:6 }}>
          Participation Factors (state ↔ mode)
        </div>
        <div style={{ display:"grid", gridTemplateColumns:`auto repeat(${stateLabels.length}, 1fr)`,
          gap:2, fontSize:9 }}>
          {/* Header row */}
          <div style={{ color:K.muted, padding:"2px 4px" }}></div>
          {stateLabels.map(s => (
            <div key={s} style={{ color:K.muted, padding:"2px 3px",
              textAlign:"center", fontSize:8.5 }}>{s}</div>
          ))}
          {/* Data rows */}
          {classified.filter(r => r.im >= 0).map((r, mi) => [
            <div key={`rl${mi}`} style={{ color:r.color, padding:"2px 4px",
              fontSize:9 }}>{r.label}</div>,
            ...partFactors[mi].map((pf, si) => {
              const intensity = Math.min(1, pf * 4);
              return (
                <div key={`v${mi}${si}`} style={{
                  background: `rgba(${r.color.startsWith('#') ?
                    parseInt(r.color.slice(1,3),16)+','+parseInt(r.color.slice(3,5),16)+','+parseInt(r.color.slice(5,7),16)
                    : '100,150,200'}, ${intensity * 0.6})`,
                  border: `1px solid ${K.border}`,
                  borderRadius: 2, padding: "2px 3px", textAlign: "center",
                  color: intensity > 0.3 ? K.white : K.muted, fontSize: 8,
                }}>{(pf * 100).toFixed(0)}%</div>
              );
            }),
          ])}
        </div>
        <div style={{ fontSize:9, color:K.muted, marginTop:4 }}>
          Approximate (proxy via diagonal Jacobian sensitivity). Higher % = stronger coupling.
        </div>
      </div>

      {/* Model order comparison */}
      <div>
        <div style={{ color:K.muted, fontSize:9.5, letterSpacing:"0.1em",
          textTransform:"uppercase", marginBottom:6 }}>
          Model Order Comparison
        </div>
        <table style={{ borderCollapse:"collapse", fontSize:10.5, width:"100%" }}>
          <thead>
            <tr style={{ borderBottom:`1px solid ${K.border}` }}>
              {["Property","2nd Order","3rd Order","6th Order"].map(h => (
                <th key={h} style={{ padding:"4px 6px", color:K.muted,
                  fontWeight:600, textAlign:"left" }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {[
              ["States",       "δ, Δω",       "δ, Δω, E'q",    "δ, Δω, E'q, E'd, ψ₁d, ψ₂q"],
              ["Eigenvalues",  "1 complex pair","1 pair + 1 real","1 pair + 4 real"],
              ["Fastest mode", "EM (~5 rad/s)","field (~0.1)","sub-trans (~33 rad/s)"],
              ["Pe formula",   "E'V/Xs·sinδ", "E'q·V/Xt·sinδ","ψ₁d·Iq − ψ₂q·Id"],
              ["AVR effect",   "none",        "via Efd input","direct via Efd"],
              ["Valid for",    "t < 0.1 s",   "t < 5 s",       "t < 0.5 s (sub-trans valid)"],
              ["Stiffness",    "low",         "medium",        "HIGH (T''/T' ≈ 0.004)"],
            ].map(([prop, v2, v3, v6]) => (
              <tr key={prop} style={{ borderBottom:`1px solid ${K.border}22` }}>
                <td style={{ padding:"4px 6px", color:K.muted }}>{prop}</td>
                <td style={{ padding:"4px 6px", color:K.text, fontFamily:"monospace",
                  fontSize:10 }}>{v2}</td>
                <td style={{ padding:"4px 6px", color:K.teal, fontFamily:"monospace",
                  fontSize:10 }}>{v3}</td>
                <td style={{ padding:"4px 6px", color:K.orange, fontFamily:"monospace",
                  fontSize:10 }}>{v6}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Physical note on stiffness */}
      <div style={{ background:K.card, border:`1px solid ${K.border}`,
        borderRadius:6, padding:"10px 14px" }}>
        <div style={{ color:K.white, fontSize:11, fontWeight:700, marginBottom:6 }}>
          Stiffness and Time-Scale Separation
        </div>
        <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.7 }}>
          The 6th order model is stiff: the ratio T'd0/T''d0 ≈{" "}
          <span style={{ color:K.orange }}>
            {f1(params.Td0p / params.Td0pp)}×
          </span>{" "}
          means the slowest and fastest time constants differ by this factor.
          RK4 must use step size h ≤ 2.785/|λ_fast| ≈{" "}
          <span style={{ color:K.red }}>
            {f3(2.785 / Math.max(1, Math.abs(classified[classified.length-1]?.re || 33)))} s
          </span>
          — while simulating dynamics that unfold over{" "}
          <span style={{ color:K.green }}>8+ seconds</span>.
          This is why scipy uses Radau (implicit) for the full model.
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  THEORY TAB
// ═══════════════════════════════════════════════════════════════════
function TheoryPanel6({ sys, params }) {
  const { Xd, Xdp, Xdpp, Xq, Xqp, Xqpp, Xline, Td0p, Tq0p, Td0pp, Tq0pp, f0, H } = params;
  const stiffRatio = Td0p / Td0pp;
  const h_max_rk4 = 2.785 / (1 / Td0pp);

  return (
    <div style={{ height:"100%", overflowY:"auto", padding:"16px 24px",
      display:"flex", flexDirection:"column", gap:18 }}>

      <div style={{ color:K.white, fontWeight:700, fontSize:14,
        borderBottom:`1px solid ${K.border}`, paddingBottom:8 }}>
        6th Order Model — State Equations (Anderson-Fouad)
      </div>

      {/* State equations */}
      <div>
        <div style={{ color:K.muted, fontSize:10, textTransform:"uppercase",
          letterSpacing:"0.1em", marginBottom:8 }}>Differential Equations</div>
        <table style={{ borderCollapse:"collapse", fontSize:11, width:"100%" }}>
          <tbody>
            {[
              ["dδ/dt",    "= Δω",                                           K.orange],
              ["dΔω/dt",   "= (ωs/2H)·(Pm − Pe − D·Δω/ωs)",                K.blue  ],
              ["dE'q/dt",  "= (−E'q − (Xd−X'd_t)·Id + Efd) / T'd0",       K.teal  ],
              ["dE'd/dt",  "= (−E'd + (Xq−X'q_t)·Iq) / T'q0",             K.purple],
              ["dψ₁d/dt",  "= (−ψ₁d + E'q − (X'd_t−X''d_t)·Id) / T''d0", K.amber ],
              ["dψ₂q/dt",  "= (−ψ₂q − E'd − (X'q_t−X''q_t)·Iq) / T''q0",K.red   ],
            ].map(([lhs, rhs, col]) => (
              <tr key={lhs} style={{ borderBottom:`1px solid ${K.border}22` }}>
                <td style={{ padding:"5px 8px", color:col,
                  fontFamily:"monospace", fontWeight:700 }}>{lhs}</td>
                <td style={{ padding:"5px 8px", color:K.text,
                  fontFamily:"monospace", fontSize:10.5 }}>{rhs}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Algebraic equations */}
      <div>
        <div style={{ color:K.muted, fontSize:10, textTransform:"uppercase",
          letterSpacing:"0.1em", marginBottom:8 }}>Algebraic Equations (stator, Ra=0)</div>
        <table style={{ borderCollapse:"collapse", fontSize:11, width:"100%" }}>
          <tbody>
            {[
              ["Id",  "= (ψ₁d − V·cos δ) / X''d_tot",  K.blue  ],
              ["Iq",  "= (ψ₂q + V·sin δ) / X''q_tot",  K.purple],
              ["Pe",  "= ψ₁d·Iq − ψ₂q·Id",             K.green ],
            ].map(([lhs, rhs, col]) => (
              <tr key={lhs} style={{ borderBottom:`1px solid ${K.border}22` }}>
                <td style={{ padding:"5px 8px", color:col,
                  fontFamily:"monospace", fontWeight:700 }}>{lhs}</td>
                <td style={{ padding:"5px 8px", color:K.text,
                  fontFamily:"monospace", fontSize:10.5 }}>{rhs}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <div style={{ fontSize:9.5, color:K.muted, marginTop:4 }}>
          X_t = X + Xline (total reactance). Vd=V sin δ, Vq=V cos δ (Park convention).
        </div>
      </div>

      {/* Parameter values */}
      <div>
        <div style={{ color:K.muted, fontSize:10, textTransform:"uppercase",
          letterSpacing:"0.1em", marginBottom:8 }}>Current Parameter Values</div>
        <div style={{ display:"grid", gridTemplateColumns:"repeat(4,1fr)", gap:5 }}>
          {[
            ["X''d_tot", f3(Xdpp + Xline)], ["X''q_tot", f3(Xqpp + Xline)],
            ["X'd_tot",  f3(Xdp  + Xline)], ["X'q_tot",  f3(Xqp  + Xline)],
            ["T'd0",     f3(Td0p) + " s"],   ["T'q0",     f3(Tq0p) + " s"],
            ["T''d0",    f3(Td0pp) + " s"],  ["T''q0",    f3(Tq0pp) + " s"],
          ].map(([k, v]) => (
            <div key={k} style={{ background:K.card, border:`1px solid ${K.border}`,
              borderRadius:4, padding:"5px 8px" }}>
              <div style={{ color:K.muted, fontSize:8.5,
                textTransform:"uppercase", letterSpacing:"0.1em" }}>{k}</div>
              <div style={{ color:K.white, fontSize:12,
                fontFamily:"monospace" }}>{v}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Stiffness and numerical methods */}
      <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:10 }}>
        <div style={{ background:K.card, border:`1px solid ${K.border}`,
          borderRadius:6, padding:"10px 14px" }}>
          <div style={{ color:K.white, fontSize:11, fontWeight:700, marginBottom:6 }}>
            Stiffness
          </div>
          <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.7 }}>
            Stiffness ratio T'd0/T''d0 ≈{" "}
            <span style={{ color:K.orange }}>{f1(stiffRatio)}×</span>
            <br/>
            RK4 h_max ≈{" "}
            <span style={{ color:K.red }}>{f3(h_max_rk4)} s</span>
            {" "}(from T''d0)
            <br/>
            Over 8 s simulation: ≥{" "}
            <span style={{ color:K.amber }}>{Math.ceil(8 / h_max_rk4)} steps</span>
            <br/>
            Radau/BDF: stable at h = 0.02 s → only 400 steps.
          </div>
        </div>
        <div style={{ background:K.card, border:`1px solid ${K.border}`,
          borderRadius:6, padding:"10px 14px" }}>
          <div style={{ color:K.white, fontSize:11, fontWeight:700, marginBottom:6 }}>
            Model Reduction Rationale
          </div>
          <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.7 }}>
            Sub-transient poles at ≈−1/T''d0 are≈{f1(stiffRatio)}× faster
            than the EM mode. For stability studies (t {">"}  0.5 s), these
            states can be frozen (d(ψ)/dt=0) → 4th order model.
            Freezing E'd too gives 3rd order. This is the{" "}
            <em>singular perturbation</em> / model reduction principle.
          </div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  BIFURCATION TAB — eigenvalue loci vs T''d0 and T''q0
// ═══════════════════════════════════════════════════════════════════
function BifurcationPanel6({ sys, params }) {
  const sweep = useMemo(() => {
    const base = { ...params };
    const n = 30;
    const byTdpp = Array.from({ length: n }, (_, i) => {
      const Td0pp = 0.01 + i * (0.11 / (n - 1));
      const s = computeSmib6({ ...base, Td0pp });
      return { x: Td0pp, roots: s ? s.roots : null };
    });
    const byTqpp = Array.from({ length: n }, (_, i) => {
      const Tq0pp = 0.02 + i * (0.18 / (n - 1));
      const s = computeSmib6({ ...base, Tq0pp });
      return { x: Tq0pp, roots: s ? s.roots : null };
    });
    return { byTdpp, byTqpp };
  }, [params]);

  const W = 380, H_svg = 200;
  const ml = 52, mr = 12, mt = 14, mb = 34;
  const pw = W - ml - mr, ph = H_svg - mt - mb;

  const renderLocus = (data, xLabel, xMin, xMax, curX) => {
    const valid = data.filter(d => d.roots);
    if (!valid.length) return null;
    const allRe = valid.flatMap(d => d.roots.map(r => r.re));
    const reMin = Math.min(...allRe) * 1.1 - 0.5;
    const reMax = Math.max(0.5, Math.max(...allRe) + 0.5);
    const px = v => lin(v, xMin, xMax, ml, ml + pw);
    const py = v => lin(v, reMin, reMax, mt + ph, mt);
    const y0 = py(0);
    // 4 lines per root type, group by |im| signature
    const paths = [K.blue, K.amber, K.purple, K.red, K.orange].map((col, ri) => ({
      d: valid.map((d, i) => {
        const rs = [...d.roots].sort((a, b) => Math.abs(b.im) - Math.abs(a.im));
        const r = rs[ri];
        if (!r) return "";
        return `${i === 0 ? "M" : "L"}${px(d.x).toFixed(1)},${py(r.re).toFixed(1)}`;
      }).join(" "),
      col,
    }));
    return (
      <svg viewBox={`0 0 ${W} ${H_svg}`} width={W} height={H_svg}>
        <rect x={ml} y={mt} width={pw} height={ph} fill={K.grid} rx={2} />
        <line x1={ml} y1={y0} x2={ml+pw} y2={y0}
          stroke={K.green} strokeWidth={0.7} strokeDasharray="3 3" />
        {paths.map(({ d, col }, i) =>
          d ? <path key={i} d={d} fill="none" stroke={col} strokeWidth={1.4} /> : null
        )}
        <line x1={px(curX)} y1={mt} x2={px(curX)} y2={mt+ph}
          stroke={K.orange} strokeWidth={1} strokeDasharray="4 3" />
        <text x={ml+pw/2} y={mt+ph+26} textAnchor="middle" fill={K.muted} fontSize={9}>
          {xLabel}
        </text>
        <text x={10} y={mt+ph/2} textAnchor="middle" fill={K.muted} fontSize={9}
          transform={`rotate(-90, 10, ${mt+ph/2})`}>Re(λ)</text>
        {[xMin, (xMin+xMax)/2, xMax].map((v,i) => (
          <text key={i} x={px(v)} y={mt+ph+14} textAnchor="middle"
            fill={K.muted} fontSize={7.5}>{v.toFixed(3)}</text>
        ))}
      </svg>
    );
  };

  return (
    <div style={{ height:"100%", overflowY:"auto", padding:"12px 20px",
      display:"flex", flexDirection:"column", gap:14 }}>
      <div style={{ color:K.white, fontWeight:700, fontSize:13,
        borderBottom:`1px solid ${K.border}`, paddingBottom:6 }}>
        Eigenvalue Loci — Sub-Transient Time Constants
      </div>
      <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:14 }}>
        <div>
          <div style={{ color:K.orange, fontSize:11, marginBottom:4 }}>
            vs T''d0 (d-axis sub-transient)
          </div>
          {renderLocus(sweep.byTdpp, "T''d0 [s]", 0.01, 0.12, params.Td0pp)}
          <div style={{ fontSize:9.5, color:K.muted, marginTop:4, lineHeight:1.6 }}>
            As T''d0 → 0: sub-transient d-pole → −∞ (instantaneous flux).
            EM mode barely shifts — the sub-transient dynamics decouple from
            the electromechanical swing.
          </div>
        </div>
        <div>
          <div style={{ color:K.teal, fontSize:11, marginBottom:4 }}>
            vs T''q0 (q-axis sub-transient)
          </div>
          {renderLocus(sweep.byTqpp, "T''q0 [s]", 0.02, 0.20, params.Tq0pp)}
          <div style={{ fontSize:9.5, color:K.muted, marginTop:4, lineHeight:1.6 }}>
            q-axis sub-transient pole ≈ −1/T''q0. In salient-pole machines
            (Xd ≠ Xq), this pole can interact weakly with the EM pair at
            high loading or large asymmetry.
          </div>
        </div>
      </div>
      <div style={{ display:"grid", gridTemplateColumns:"repeat(4,1fr)", gap:8 }}>
        {[
          [K.blue,   "EM pair",        "Complex"],
          [K.amber,  "Field E'q",      "Real ~ −1/T'd0"],
          [K.purple, "q-transient E'd","Real ~ −1/T'q0"],
          [K.red,    "Sub-transient",  "Real ~ −1/T''"],
        ].map(([col, name, desc]) => (
          <div key={name} style={{ background:K.card, border:`1px solid ${K.border}`,
            borderRadius:4, padding:"6px 8px" }}>
            <div style={{ width:10, height:10, background:col, borderRadius:2,
              marginBottom:3 }} />
            <div style={{ color:col, fontSize:10, fontWeight:700 }}>{name}</div>
            <div style={{ color:K.muted, fontSize:8.5, marginTop:1 }}>{desc}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  PHASE PORTRAIT (projected δ–Δω, shows sub-transient kink)
// ═══════════════════════════════════════════════════════════════════
function PhasePortrait6({ sys, params }) {
  // Simulate multiple trajectories from initial δ offsets
  const trajs = useMemo(() => {
    if (!sys) return [];
    const offsets = [-0.5, -0.3, -0.1, 0, 0.1, 0.3, 0.5, 0.7];
    return offsets.map(dOff => {
      let x = [...sys.x0]; x[0] += dOff;
      const pts = [];
      for (let s = 0; s < 3000; s++) {
        if (s % 4 === 0) pts.push({ d: x[0], w: x[1], t: s * 5e-4 });
        x = rk4Step6(ode6, s * 5e-4, x, 5e-4, params, undefined);
        if (Math.abs(x[0]) > 4 * Math.PI || Math.abs(x[1]) > 30) break;
      }
      return pts;
    });
  }, [params, sys]);

  if (!sys) return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:"100%", color:K.red, fontSize:13 }}>
      No equilibrium — adjust parameters
    </div>
  );

  const W = 520, H_svg = 420;
  const ml = 56, mr = 24, mt = 20, mb = 40;
  const pw = W - ml - mr, ph = H_svg - mt - mb;

  const allD = trajs.flatMap(t => t.map(p => p.d));
  const allW = trajs.flatMap(t => t.map(p => p.w));
  const dLo = Math.min(...allD, sys.x0[0] - 0.3);
  const dHi = Math.max(...allD, sys.x0[0] + 0.3);
  const wLo = Math.min(...allW, -0.2);
  const wHi = Math.max(...allW, 0.2);
  const px = d => lin(d, dLo, dHi, ml, ml + pw);
  const py = w => lin(w, wLo, wHi, mt + ph, mt);
  const y0 = py(0);

  const { Td0pp, Tq0pp } = params;
  // Sub-transient kink time ≈ max(T''d0, T''q0)
  const kinkTime = Math.max(Td0pp, Tq0pp) * 4;

  return (
    <div style={{ display:"flex", height:"100%", overflow:"hidden" }}>
      <div style={{ flex:"0 0 auto", padding:"12px 0 12px 12px", overflowY:"auto" }}>
        <svg viewBox={`0 0 ${W} ${H_svg}`} width={W} height={H_svg}>
          <defs>
            <clipPath id="pp6-clip">
              <rect x={ml} y={mt} width={pw} height={ph} />
            </clipPath>
          </defs>
          <rect x={ml} y={mt} width={pw} height={ph} fill={K.grid} rx={3} />
          <line x1={ml} y1={y0} x2={ml+pw} y2={y0}
            stroke={K.muted} strokeWidth={0.8} strokeDasharray="4 3" />
          {/* Trajectories coloured: early (blue) vs late (teal) */}
          {trajs.map((traj, ti) =>
            traj.slice(1).map((pt, si) => {
              const prev = traj[si];
              const early = prev.t < kinkTime;
              return (
                <line key={`${ti}-${si}`}
                  x1={px(prev.d)} y1={py(prev.w)}
                  x2={px(pt.d)}   y2={py(pt.w)}
                  stroke={early ? K.orange : K.blue}
                  strokeWidth={early ? 1.6 : 1.0}
                  opacity={early ? 1.0 : 0.7}
                  clipPath="url(#pp6-clip)" />
              );
            })
          )}
          {/* Equilibrium */}
          <circle cx={px(sys.x0[0])} cy={y0} r={5}
            fill={K.green} stroke={K.bg} strokeWidth={1.5}
            clipPath="url(#pp6-clip)" />
          <text x={px(sys.x0[0]) + 7} y={y0 - 7} fill={K.green} fontSize={9}
            clipPath="url(#pp6-clip)">
            δ₀={f1(sys.x0[0] * 180 / Math.PI)}°
          </text>
          {/* Axis labels */}
          <text x={ml + pw / 2} y={mt + ph + 30} textAnchor="middle"
            fill={K.muted} fontSize={10}>Rotor angle δ [rad]</text>
          <text x={14} y={mt + ph / 2} textAnchor="middle" fill={K.muted} fontSize={10}
            transform={`rotate(-90, 14, ${mt + ph / 2})`}>
            Speed deviation Δω [rad/s]
          </text>
        </svg>
        {/* Legend */}
        <div style={{ display:"flex", gap:14, padding:"4px 12px", fontSize:10 }}>
          <div style={{ display:"flex", alignItems:"center", gap:5 }}>
            <div style={{ width:14, height:3, background:K.orange }} />
            <span style={{ color:K.muted }}>
              t &lt; {f2(kinkTime)} s (sub-transient active)
            </span>
          </div>
          <div style={{ display:"flex", alignItems:"center", gap:5 }}>
            <div style={{ width:14, height:2, background:K.blue }} />
            <span style={{ color:K.muted }}>t &gt; {f2(kinkTime)} s (settled flux)</span>
          </div>
        </div>
      </div>
      <div style={{ flex:1, padding:"14px 18px", overflowY:"auto",
        display:"flex", flexDirection:"column", gap:10 }}>
        <div style={{ color:K.white, fontWeight:700, fontSize:13,
          borderBottom:`1px solid ${K.border}`, paddingBottom:6 }}>
          Phase Plane (δ–Δω)
        </div>
        <div style={{ fontSize:11, color:K.muted, lineHeight:1.7 }}>
          The 6th order trajectory (orange) shows a subtle kink during the
          first ≈{f2(kinkTime)} s while sub-transient fluxes ψ₁d and ψ₂q
          settle to their quasi-steady values. This is absent from the
          2nd and 3rd order phase portraits.
        </div>
        {[
          ["δ₀", f1(sys.x0[0] * 180 / Math.PI) + "°"],
          ["E'q₀", f3(sys.x0[2])],
          ["ψ₁d₀", f3(sys.x0[4])],
          ["ψ₂q₀", f3(sys.x0[5])],
        ].map(([k, v]) => (
          <div key={k} style={{ display:"flex", justifyContent:"space-between",
            borderBottom:`1px solid ${K.border}22`, padding:"3px 0", fontSize:11 }}>
            <span style={{ color:K.muted }}>{k}</span>
            <span style={{ color:K.orange }}>{v}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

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
        {activeTab === "phase-portrait6" && <PhasePortrait6  sys={sys} params={params} />}
        {activeTab === "time-domain6"   && <TimeDomain6     sys={sys} params={params} />}
        {activeTab === "pole-map6"      && <PoleMap6        sys={sys} params={params} />}
        {activeTab === "bifurcation6"   && <BifurcationPanel6 sys={sys} params={params} />}
        {activeTab === "system6"        && <SystemPanel6    sys={sys} params={params} />}
        {activeTab === "theory6"        && <TheoryPanel6    sys={sys} params={params} />}
        {!["phase-portrait6","time-domain6","pole-map6",
           "bifurcation6","system6","theory6"].includes(activeTab) && (
          <PlaceholderPanel tabId={activeTab} />
        )}
      </div>
    </>
  );
}
