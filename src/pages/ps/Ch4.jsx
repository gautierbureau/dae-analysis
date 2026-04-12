import { useState, useMemo } from "react";

// ═══════════════════════════════════════════════════════════════════
//  PALETTE
// ═══════════════════════════════════════════════════════════════════
const K = {
  bg:"#090b10", surf:"#0f1219", card:"#141720",
  border:"#1c2030", grid:"#161b28", dim:"#1e243a",
  blue:"#5b9cf6", amber:"#f0c040", green:"#4dde90",
  red:"#f0606e", purple:"#b87cf8", orange:"#f5894e",
  teal:"#3dd6c8", muted:"#5a6580", white:"#e8eaf0",
  text:"#c8ccd8",
};

// ═══════════════════════════════════════════════════════════════════
//  PARAMETERS  (6 interactive sliders; Pm0 fixed in defaults)
// ═══════════════════════════════════════════════════════════════════
export const PARAMS4 = [
  { k:"H",       label:"H",  desc:"Inertia constant [s]",        min:1,    max:15,  step:0.5,  col:K.amber  },
  { k:"D",       label:"D",  desc:"Damping coefficient [p.u.]",  min:0,    max:10,  step:0.5,  col:K.green  },
  { k:"Xs",      label:"Xs", desc:"Total reactance [p.u.]",      min:0.2,  max:2.0, step:0.05, col:K.blue   },
  { k:"E_prime", label:"E'", desc:"Internal voltage [p.u.]",     min:0.8,  max:1.4, step:0.05, col:K.purple },
  { k:"R",       label:"R",  desc:"Droop constant [p.u./p.u.]",  min:0.01, max:0.1, step:0.005,col:K.teal   },
  { k:"Tg",      label:"Tg", desc:"Governor time constant [s]",  min:0.05, max:5.0, step:0.05, col:K.orange },
];

export const DEFAULTS4 = {
  H:5.0, D:2.0, Xs:0.8, E_prime:1.05,
  V:1.0, Pm0:0.8, R:0.05, Tg:0.5, f0:50.0,
};

const TABS4 = [
  { id:"phase-portrait4", label:"Phase Portrait", glyph:"◐" },
  { id:"time-domain4",    label:"Time Domain",    glyph:"∿" },
  { id:"pole-map4",       label:"Pole Map",       glyph:"×" },
  { id:"bifurcation4",    label:"Bifurcation",    glyph:"⊕" },
  { id:"system4",         label:"System",         glyph:"Σ" },
  { id:"control4",        label:"Control",        glyph:"⚙" },
  { id:"theory4",         label:"Theory",         glyph:"§" },
];

// ═══════════════════════════════════════════════════════════════════
//  MATH HELPERS
// ═══════════════════════════════════════════════════════════════════
const f4 = v => (typeof v === "number" && isFinite(v)) ? v.toFixed(4) : "—";
const f3 = v => (typeof v === "number" && isFinite(v)) ? v.toFixed(3) : "—";
const f2 = v => (typeof v === "number" && isFinite(v)) ? v.toFixed(2) : "—";
const f1 = v => (typeof v === "number" && isFinite(v)) ? v.toFixed(1) : "—";
const lin = (v, d0, d1, r0, r1) => r0 + (v - d0) / (d1 - d0) * (r1 - r0);

// Solve a·λ³ + b·λ² + c·λ + d = 0  → [{re,im}, ...]
function solveCubic4(a, b, c, d) {
  const p = (3 * a * c - b * b) / (3 * a * a);
  const q = (2 * b * b * b - 9 * a * b * c + 27 * a * a * d) / (27 * a * a * a);
  const shift = -b / (3 * a);
  const D0 = -(4 * p * p * p + 27 * q * q);
  if (D0 > 0) {
    const m = 2 * Math.sqrt(-p / 3);
    const arg = Math.max(-1, Math.min(1, (3 * q) / (p * m)));
    const theta0 = Math.acos(arg) / 3;
    return [0, 1, 2].map(k => ({
      re: shift + m * Math.cos(theta0 - 2 * Math.PI * k / 3), im: 0,
    }));
  } else {
    const sqrtD = Math.sqrt(Math.max(0, -D0));
    const C1 = Math.cbrt(-q / 2 + sqrtD / (6 * Math.sqrt(3)));
    const C2 = Math.cbrt(-q / 2 - sqrtD / (6 * Math.sqrt(3)));
    const re2 = shift - (C1 + C2) / 2;
    const im2 = (Math.sqrt(3) / 2) * Math.abs(C1 - C2);
    return [{ re: shift + C1 + C2, im: 0 }, { re: re2, im: im2 }, { re: re2, im: -im2 }];
  }
}

// ═══════════════════════════════════════════════════════════════════
//  GOVERNOR MODEL MATH
// ═══════════════════════════════════════════════════════════════════
export function computeGov(p) {
  const { H, D, Xs, E_prime, V, Pm0, R, Tg, f0 } = p;
  const omega_s = 2 * Math.PI * f0;
  const M = 2 * H / omega_s;
  const Pmax = E_prime * V / Xs;
  if (Pm0 >= Pmax - 1e-6) return null;

  const delta0 = Math.asin(Math.min(1 - 1e-9, Pm0 / Pmax));
  const delta_u = Math.PI - delta0;
  const Ks = (E_prime * V / Xs) * Math.cos(delta0);

  // 3×3 A matrix (rows are arrays)
  const A = [
    [0,         1,                     0    ],
    [-Ks / M,  -D / M,                 1 / M ],
    [0,        -1 / (R * Tg * omega_s), -1 / Tg],
  ];

  // Characteristic polynomial: λ³ + a2·λ² + a1·λ + a0
  const a2 = D / M + 1 / Tg;
  const a1 = Ks / M + D / (M * Tg) + 1 / (M * R * Tg * omega_s);
  const a0 = Ks / (M * Tg);

  const roots = solveCubic4(1, a2, a1, a0);
  const stable = roots.every(r => r.re < 0);

  // Classify roots: complex pair → EM mode, real → governor pole
  const emRoots  = roots.filter(r => Math.abs(r.im) > 0.05);
  const govRoot  = roots.find(r => Math.abs(r.im) <= 0.05) || roots[0];
  const allReal  = emRoots.length === 0;

  let omega_n = 0, zeta = 0, freq_Hz = 0;
  if (!allReal && emRoots.length >= 1) {
    const em = emRoots.find(r => r.im > 0) || emRoots[0];
    omega_n = Math.sqrt(em.re * em.re + em.im * em.im);
    zeta    = omega_n > 0 ? -em.re / omega_n : 0;
    freq_Hz = Math.abs(em.im) / (2 * Math.PI);
  } else {
    // All real: pick the pair closest together
    const sorted = [...roots].sort((a, b) => a.re - b.re);
    omega_n = Math.sqrt(Math.abs(sorted[0].re * sorted[1].re));
    zeta    = 1.0; // overdamped
    freq_Hz = 0;
  }

  const tau_gov = govRoot && govRoot.re < -1e-9 ? -1 / govRoot.re : Tg;
  const sigma   = roots.reduce((s, r) => s - r.re, 0) / 3; // mean damping

  return {
    omega_s, M, Pmax, delta0, delta_u, Ks,
    A, a2, a1, a0, roots, stable,
    omega_n, zeta, freq_Hz, sigma, tau_gov,
    govRoot, emRoots, allReal,
  };
}

// ═══════════════════════════════════════════════════════════════════
//  ODE + RK4 + LOAD-STEP SIMULATION
// ═══════════════════════════════════════════════════════════════════
function ode4(t, x, p, loadStep) {
  const [delta, domega, Pm] = x;
  const { H, D, Xs, E_prime, V, Pm0, R, Tg, f0 } = p;
  const omega_s = 2 * Math.PI * f0;
  const Pe = (E_prime * V / Xs) * Math.sin(delta);
  const Pm0_eff = (loadStep && t >= loadStep.time) ? Pm0 - loadStep.dPL : Pm0;
  const Pm_ref  = Pm0_eff - (1 / R) * (domega / omega_s);
  return [
    domega,
    (omega_s / (2 * H)) * (Pm - Pe - D * domega / omega_s),
    (Pm_ref - Pm) / Tg,
  ];
}

function rk4Step4(f, t, x, dt, ...args) {
  const k1 = f(t,        x,                               ...args);
  const k2 = f(t + dt/2, x.map((v, i) => v + k1[i]*dt/2), ...args);
  const k3 = f(t + dt/2, x.map((v, i) => v + k2[i]*dt/2), ...args);
  const k4 = f(t + dt,   x.map((v, i) => v + k3[i]*dt),   ...args);
  return x.map((v, i) => v + (k1[i] + 2*k2[i] + 2*k3[i] + k4[i]) * dt / 6);
}

export function simulateLoadStep4(params, sys, loadStep = { time: 1.0, dPL: 0.05 },
                                  tEnd = 20, dt = 0.01) {
  if (!sys) return { withGov: [], noGov: [] };
  const x0 = [sys.delta0, 0, params.Pm0];
  const pNoGov = { ...params, R: 1e6, Tg: 0.001 };
  const withGov = [], noGov = [];
  let xW = [...x0], xN = [...x0];
  const steps = Math.round(tEnd / dt);
  const skip = 2;
  for (let s = 0; s < steps; s++) {
    if (s % skip === 0) {
      withGov.push({ t: s * dt, delta: xW[0], domega: xW[1], Pm: xW[2] });
      noGov.push({  t: s * dt, delta: xN[0], domega: xN[1], Pm: xN[2] });
    }
    xW = rk4Step4(ode4, s * dt, xW, dt, params,  loadStep);
    xN = rk4Step4(ode4, s * dt, xN, dt, pNoGov, loadStep);
    if (!isFinite(xW[0]) || Math.abs(xW[1]) > 500) break;
  }
  return { withGov, noGov };
}

// ═══════════════════════════════════════════════════════════════════
//  3×3 MATRIX MATH  (used by Control tab)
// ═══════════════════════════════════════════════════════════════════
const m3mul = (A, B) => {
  const C = [[0,0,0],[0,0,0],[0,0,0]];
  for (let i=0;i<3;i++) for (let j=0;j<3;j++) for (let k=0;k<3;k++) C[i][j] += A[i][k]*B[k][j];
  return C;
};
const m3T   = A => [[A[0][0],A[1][0],A[2][0]],[A[0][1],A[1][1],A[2][1]],[A[0][2],A[1][2],A[2][2]]];
const m3add = (A, B) => A.map((r,i) => r.map((v,j) => v + B[i][j]));
const m3sub = (A, B) => A.map((r,i) => r.map((v,j) => v - B[i][j]));
const m3sc  = (A, s) => A.map(r => r.map(v => v * s));
const m3I   = ()    => [[1,0,0],[0,1,0],[0,0,1]];
const m3mv  = (A, v) => A.map(r => r[0]*v[0] + r[1]*v[1] + r[2]*v[2]);
const m3det = A => {
  const [[a,b,c],[d,e,f],[g,h,ii]] = A;
  return a*(e*ii-f*h) - b*(d*ii-f*g) + c*(d*h-e*g);
};
const m3inv = A => {
  const det = m3det(A);
  if (Math.abs(det) < 1e-14) return null;
  const [[a,b,c],[d,e,f],[g,h,ii]] = A;
  return [
    [(e*ii-f*h)/det,  -(b*ii-c*h)/det,  (b*f-c*e)/det ],
    [-(d*ii-f*g)/det,  (a*ii-c*g)/det, -(a*f-c*d)/det ],
    [(d*h-e*g)/det,   -(a*h-b*g)/det,   (a*e-b*d)/det ],
  ];
};

// Gaussian elimination for n×n system Ax=b
function gaussElim(A, b) {
  const n = b.length;
  const M = A.map((r,i) => [...r, b[i]]);
  for (let col=0; col<n; col++) {
    let maxR = col;
    for (let r=col+1; r<n; r++) if (Math.abs(M[r][col]) > Math.abs(M[maxR][col])) maxR = r;
    [M[col], M[maxR]] = [M[maxR], M[col]];
    if (Math.abs(M[col][col]) < 1e-14) return null;
    const piv = M[col][col];
    for (let r=0; r<n; r++) {
      if (r === col) continue;
      const f = M[r][col] / piv;
      for (let c=col; c<=n; c++) M[r][c] -= f * M[col][c];
    }
  }
  return M.map((r, i) => r[n] / r[i]);
}

// Solve Lyapunov: A·X + X·A^T = −C  (3×3 symmetric, via 9×9 Kronecker system)
function solveLyap3(A, C) {
  const M9 = Array.from({ length: 9 }, () => Array(9).fill(0));
  // (I⊗A): M9[j*3+s][j*3+t] += A[s][t]
  for (let j=0;j<3;j++) for (let s=0;s<3;s++) for (let t=0;t<3;t++)
    M9[j*3+s][j*3+t] += A[s][t];
  // (A⊗I): M9[j*3+i][k*3+i] += A[j][k]
  for (let j=0;j<3;j++) for (let i=0;i<3;i++) for (let k=0;k<3;k++)
    M9[j*3+i][k*3+i] += A[j][k];
  const rhs = Array(9).fill(0);
  for (let j=0;j<3;j++) for (let i=0;i<3;i++) rhs[j*3+i] = -C[i][j];
  const sol = gaussElim(M9, rhs);
  if (!sol) return null;
  const X = [[0,0,0],[0,0,0],[0,0,0]];
  for (let j=0;j<3;j++) for (let i=0;i<3;i++) X[i][j] = sol[j*3+i];
  return X;
}

// Ackermann pole placement for 3×3 system (A, B=[B0,B1,B2] col-vector)
export function ackermann3(A, B, desiredPoles) {
  const Ab  = m3mv(A, B);
  const A2b = m3mv(A, Ab);
  const Wc  = [[B[0],Ab[0],A2b[0]],[B[1],Ab[1],A2b[1]],[B[2],Ab[2],A2b[2]]];
  const Wci = m3inv(Wc);
  if (!Wci) return null;

  const cplx = desiredPoles.filter(p => Math.abs(p.im) > 1e-6);
  const real = desiredPoles.filter(p => Math.abs(p.im) <= 1e-6);
  let d2, d1, d0;
  if (cplx.length >= 2 && real.length >= 1) {
    const a = cplx[0].re, b = Math.abs(cplx[0].im), c = real[0].re;
    d2 = -(2*a + c); d1 = (a*a + b*b) + 2*a*c; d0 = -c*(a*a + b*b);
  } else {
    const [p1, p2, p3] = desiredPoles.map(p => p.re);
    d2 = -(p1+p2+p3); d1 = p1*p2+p1*p3+p2*p3; d0 = -p1*p2*p3;
  }

  const A2  = m3mul(A, A);
  const A3  = m3mul(A2, A);
  const pdA = m3add(m3add(m3add(A3, m3sc(A2, d2)), m3sc(A, d1)), m3sc(m3I(), d0));
  const WciPdA = m3mul(Wci, pdA);
  return [WciPdA[2][0], WciPdA[2][1], WciPdA[2][2]];
}

// LQR via Kleinman iteration (CARE: A^T P + PA − PBR⁻¹B^T P + Q = 0)
// B: [B0,B1,B2] col-vector, R_sc: scalar control cost
export function solveCARE3(A, B, Q, R_sc, K0) {
  let K = K0 ? [...K0] : [0, 0, 0];
  let P = Q.map(r => [...r]);
  const Rinv = 1 / R_sc;
  for (let iter = 0; iter < 40; iter++) {
    const BK = [[B[0]*K[0],B[0]*K[1],B[0]*K[2]],
                [B[1]*K[0],B[1]*K[1],B[1]*K[2]],
                [B[2]*K[0],B[2]*K[1],B[2]*K[2]]];
    const Acl = m3sub(A, BK);
    const KtRK = [[K[0]*K[0]*R_sc,K[0]*K[1]*R_sc,K[0]*K[2]*R_sc],
                  [K[1]*K[0]*R_sc,K[1]*K[1]*R_sc,K[1]*K[2]*R_sc],
                  [K[2]*K[0]*R_sc,K[2]*K[1]*R_sc,K[2]*K[2]*R_sc]];
    const Qeff = m3add(Q, KtRK);
    const Pnew = solveLyap3(m3T(Acl), Qeff);
    if (!Pnew) break;
    P = Pnew;
    K = [0,1,2].map(j => Rinv * (B[0]*P[0][j] + B[1]*P[1][j] + B[2]*P[2][j]));
    // Convergence check
    const AclT = m3T(Acl);
    const res  = m3add(m3add(m3mul(AclT, P), m3mul(P, Acl)), Q);
    if (res.flat().reduce((s,v) => s + v*v, 0) < 1e-12) break;
  }
  return { P, K };
}

// Closed-loop eigenvalues for A, B, K
function clEigs(A, B, K) {
  const BK  = [[B[0]*K[0],B[0]*K[1],B[0]*K[2]],
               [B[1]*K[0],B[1]*K[1],B[1]*K[2]],
               [B[2]*K[0],B[2]*K[1],B[2]*K[2]]];
  const Acl = m3sub(A, BK);
  const tr  = -(Acl[0][0]+Acl[1][1]+Acl[2][2]);
  const m00 = Acl[1][1]*Acl[2][2]-Acl[1][2]*Acl[2][1];
  const m11 = Acl[0][0]*Acl[2][2]-Acl[0][2]*Acl[2][0];
  const m22 = Acl[0][0]*Acl[1][1]-Acl[0][1]*Acl[1][0];
  return solveCubic4(1, tr, m00+m11+m22, -m3det(Acl));
}

// ═══════════════════════════════════════════════════════════════════
//  POLE MAP  (default tab — shows EM mode + governor pole)
// ═══════════════════════════════════════════════════════════════════
function PoleMap4({ sys }) {
  if (!sys) return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:300, color:K.red, fontSize:13 }}>No equilibrium — adjust parameters</div>
  );

  const W=560, Hs=400, ml=56, mr=20, mt=20, mb=40;
  const pw = W-ml-mr, ph = Hs-mt-mb;

  const reVals = sys.roots.map(r => r.re);
  const imVals = sys.roots.flatMap(r => [r.im, -r.im]);
  const reMin = Math.min(...reVals) * 1.25, reMax = Math.max(0, Math.max(...reVals)) + 0.5;
  const imAbs = Math.max(1, ...imVals.map(Math.abs)) * 1.3;

  const px = v => lin(v, reMin, reMax, ml, ml+pw);
  const py = v => lin(v, -imAbs, imAbs, mt+ph, mt);
  const xO = px(0), yO = py(0);

  // ωn circle through EM mode (if complex)
  const wnCircle = !sys.allReal && sys.omega_n > 0;

  // Classify roots for colour/label
  const classified = sys.roots.map(r => {
    if (Math.abs(r.im) > 0.05) return { ...r, col: K.blue,   lab: "EM", marker:"×" };
    // Among real roots, the slowest is usually governor, fastest is EM real
    return { ...r, col: K.orange, lab: "Gov", marker:"×" };
  });
  // If all real: assign gov to slowest (closest to 0), EM to others
  if (sys.allReal) {
    const sorted = [...classified].sort((a, b) => b.re - a.re); // most negative first reversed
    // slowest (closest to 0, most positive real)
    sorted[0] = { ...sorted[0], col: K.orange, lab: "Gov" };
    sorted[1] = { ...sorted[1], col: K.blue,   lab: "EM-fast" };
    sorted[2] = { ...sorted[2], col: K.blue,   lab: "EM-slow" };
  }

  return (
    <div style={{ display:"flex", gap:16, padding:"12px 8px", alignItems:"flex-start" }}>
      <svg viewBox={`0 0 ${W} ${Hs}`} style={{ flex:"0 0 auto", background:K.grid, borderRadius:6 }}>
        {/* Background */}
        <rect x={ml} y={mt} width={pw} height={ph} fill={K.dim} rx="2"/>
        {/* LHP shading */}
        <rect x={ml} y={mt} width={Math.max(0, xO-ml)} height={ph} fill={K.green+"0d"}/>
        {/* Axes */}
        <line x1={ml} y1={yO} x2={ml+pw} y2={yO} stroke={K.muted} strokeWidth="0.8" opacity="0.5"/>
        <line x1={xO} y1={mt} x2={xO} y2={mt+ph} stroke={K.muted} strokeWidth="0.8" opacity="0.5"/>
        {/* ωn circle */}
        {wnCircle && (() => {
          const r_px = Math.abs(px(sys.omega_n) - px(0));
          return <circle cx={xO} cy={yO} r={r_px} fill="none"
            stroke={K.blue} strokeWidth="0.8" strokeDasharray="4,3" opacity="0.4"/>;
        })()}
        {/* ζ=0.1 guide line */}
        {!sys.allReal && (() => {
          const ang = Math.acos(0.1);
          const len = Math.min(pw, ph) * 0.8;
          return <>
            <line x1={xO} y1={yO} x2={xO - len*Math.cos(Math.PI-ang)} y2={yO - len*Math.sin(Math.PI-ang)}
              stroke={K.green} strokeWidth="0.7" strokeDasharray="3,3" opacity="0.35"/>
            <line x1={xO} y1={yO} x2={xO - len*Math.cos(Math.PI-ang)} y2={yO + len*Math.sin(Math.PI-ang)}
              stroke={K.green} strokeWidth="0.7" strokeDasharray="3,3" opacity="0.35"/>
            <text x={xO - len*Math.cos(Math.PI-ang) + 4} y={mt+14} fill={K.green} fontSize="9" opacity="0.6">ζ=0.1</text>
          </>;
        })()}
        {/* Eigenvalue markers */}
        {classified.map((r, i) => (
          <g key={i}>
            <text x={px(r.re)} y={py(r.im)} textAnchor="middle" dominantBaseline="middle"
              fill={r.col} fontSize="16" fontWeight="700">×</text>
            {r.im !== 0 && (
              <text x={px(r.re)} y={py(-r.im)} textAnchor="middle" dominantBaseline="middle"
                fill={r.col} fontSize="16" fontWeight="700">×</text>
            )}
            <text x={px(r.re)+10} y={py(r.im)-6} fill={r.col} fontSize="9">{r.lab}</text>
          </g>
        ))}
        {/* X-axis ticks */}
        {[reMin*0.8, reMin*0.5, reMin*0.25, 0].map(v => (
          <g key={v}>
            <line x1={px(v)} y1={mt+ph} x2={px(v)} y2={mt+ph+4} stroke={K.muted} strokeWidth="0.8"/>
            <text x={px(v)} y={mt+ph+14} textAnchor="middle" fill={K.muted} fontSize="9">{f1(v)}</text>
          </g>
        ))}
        {/* Y-axis ticks */}
        {[-imAbs*0.6, 0, imAbs*0.6].map(v => (
          <g key={v}>
            <line x1={ml-4} y1={py(v)} x2={ml} y2={py(v)} stroke={K.muted} strokeWidth="0.8"/>
            <text x={ml-6} y={py(v)+3} textAnchor="end" fill={K.muted} fontSize="9">{f1(v)}</text>
          </g>
        ))}
        <text x={ml+pw/2} y={Hs-4} textAnchor="middle" fill={K.muted} fontSize="10">Real σ [rad/s]</text>
        <text x={12} y={mt+ph/2} textAnchor="middle" fill={K.muted} fontSize="10"
          transform={`rotate(-90,12,${mt+ph/2})`}>Imag jω [rad/s]</text>
      </svg>

      {/* Info panel */}
      <div style={{ flex:1, fontSize:12, color:K.text }}>
        <div style={{ color:K.white, fontWeight:600, marginBottom:10 }}>
          Three Eigenvalues — Governor Mode Inventory
        </div>
        {sys.roots.map((r, i) => {
          const isEM  = Math.abs(r.im) > 0.05;
          const isGov = !isEM && Math.abs(r.re) < 10;
          const col   = isEM ? K.blue : K.orange;
          const name  = isEM ? "Electromechanical (EM)" : "Governor / Mechanical";
          if (r.im < 0) return null; // skip conjugate
          const om = Math.sqrt(r.re*r.re + r.im*r.im);
          const ze = om > 0 ? -r.re/om : 1;
          return (
            <div key={i} style={{ background:K.card, border:`1px solid ${K.border}`,
              borderLeft:`3px solid ${col}`, borderRadius:6, padding:"8px 10px", marginBottom:8 }}>
              <div style={{ color:col, fontWeight:600, marginBottom:4 }}>{name}</div>
              <div style={{ color:K.muted }}>
                λ = <span style={{ color:K.white }}>{f3(r.re)}{r.im>=0?'+':''}{f3(r.im)}j</span>
              </div>
              <div style={{ color:K.muted }}>ωn = <span style={{ color:col }}>{f3(om)} rad/s</span></div>
              <div style={{ color:K.muted }}>ζ = <span style={{ color:col }}>{f3(ze)}</span></div>
              {isEM && !sys.allReal && (
                <div style={{ color:K.muted }}>fn = <span style={{ color:col }}>{f3(sys.freq_Hz)} Hz</span></div>
              )}
              {!isEM && (
                <div style={{ color:K.muted }}>τ = <span style={{ color:col }}>{f2(sys.tau_gov)} s</span></div>
              )}
            </div>
          );
        })}
        {sys.allReal && (
          <div style={{ background:K.surf, border:`1px solid ${K.amber}30`,
            borderRadius:6, padding:"8px 10px", marginBottom:8, fontSize:11 }}>
            <span style={{ color:K.amber }}>Overdamped</span>
            <span style={{ color:K.muted }}> — all eigenvalues real (ζ &gt; 1).</span>
            <div style={{ color:K.muted, marginTop:4 }}>Reduce D to see oscillatory EM mode.</div>
          </div>
        )}
        {sys.stable
          ? <div style={{ background:`${K.green}18`, border:`1px solid ${K.green}40`,
              borderRadius:6, padding:"6px 10px", color:K.green, fontWeight:600, fontSize:11 }}>STABLE</div>
          : <div style={{ background:`${K.red}18`, border:`1px solid ${K.red}40`,
              borderRadius:6, padding:"6px 10px", color:K.red, fontWeight:600, fontSize:11 }}>UNSTABLE</div>
        }
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  TIME DOMAIN  (load-step response, 3 subplots)
// ═══════════════════════════════════════════════════════════════════
function TimeDomain4({ sys, params }) {
  const [dPL, setDPL] = useState(0.05);
  const loadStep = useMemo(() => ({ time: 1.0, dPL }), [dPL]);
  const { withGov, noGov } = useMemo(
    () => simulateLoadStep4(params, sys, loadStep, 20, 0.01),
    [params, sys, loadStep]
  );

  if (!sys) return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:300, color:K.red, fontSize:13 }}>No equilibrium — adjust parameters</div>
  );

  const W=720, ml=60, mr=20, mt=8, mb=22, panH=90, gap=10;
  const totalH = 3*(panH+gap) + mb + mt + 20;
  const pw = W - ml - mr;

  const allT  = withGov.map(d => d.t);
  const tMax  = allT[allT.length-1] || 20;

  const xp = t => lin(t, 0, tMax, ml, ml+pw);

  // Panel definitions
  const f0 = params.f0;
  const deltaEq_post = sys.Pmax > params.Pm0 - dPL
    ? Math.asin(Math.min(1-1e-9, (params.Pm0 - dPL)/sys.Pmax)) * 180/Math.PI : null;

  const panels = [
    { key:"delta",  label:"δ [°]",   col:K.blue,
      wVal: d => d.delta * 180/Math.PI,
      nVal: d => d.delta * 180/Math.PI,
      eq0:  sys.delta0 * 180/Math.PI,
      eq1:  deltaEq_post },
    { key:"freq",   label:"Δf [Hz]", col:K.green,
      wVal: d => d.domega / (2*Math.PI),
      nVal: d => d.domega / (2*Math.PI),
      eq0:  0, eq1: 0 },
    { key:"pm",     label:"Pm [p.u.]",col:K.orange,
      wVal: d => d.Pm,
      nVal: d => d.Pm,
      eq0:  params.Pm0, eq1: params.Pm0 - dPL },
  ];

  return (
    <div style={{ padding:"12px 8px" }}>
      {/* Controls */}
      <div style={{ display:"flex", alignItems:"center", gap:16, marginBottom:10, fontSize:12 }}>
        <span style={{ color:K.muted }}>Load step ΔPL:</span>
        <input type="range" min={0.01} max={0.15} step={0.01} value={dPL}
          onChange={e => setDPL(+e.target.value)}
          style={{ accentColor:K.orange, width:120 }}/>
        <span style={{ color:K.orange, fontWeight:600 }}>{(dPL*100).toFixed(0)}%</span>
        <span style={{ color:K.muted, fontSize:11 }}>load increase at t=1 s</span>
      </div>
      <svg viewBox={`0 0 ${W} ${totalH}`} style={{ width:"100%", background:K.grid, borderRadius:6 }}>
        {panels.map(({ key, label, col, wVal, nVal, eq0, eq1 }, pi) => {
          const yTop = mt + pi*(panH+gap);
          const wVals = withGov.map(wVal);
          const nVals = noGov.map(nVal);
          const allV  = [...wVals, ...nVals];
          const vMin  = Math.min(...allV), vMax = Math.max(...allV);
          const pad   = Math.max(0.01, (vMax-vMin)*0.15);
          const y0 = vMin - pad, y1 = vMax + pad;
          const yp = v => lin(v, y0, y1, yTop+panH, yTop);

          const wPath = withGov.map((d,i) => `${i===0?'M':'L'}${xp(d.t).toFixed(1)},${yp(wVal(d)).toFixed(1)}`).join(' ');
          const nPath = noGov.map((d,i)  => `${i===0?'M':'L'}${xp(d.t).toFixed(1)},${yp(nVal(d)).toFixed(1)}`).join(' ');

          return (
            <g key={key}>
              <rect x={ml} y={yTop} width={pw} height={panH} fill={K.dim} rx="2"/>
              {/* Equilibrium line */}
              {eq0 !== null && <line x1={ml} y1={yp(eq0)} x2={ml+pw} y2={yp(eq0)}
                stroke={K.muted} strokeWidth="0.7" strokeDasharray="3,3" opacity="0.5"/>}
              {eq1 !== null && <line x1={xp(loadStep.time)} y1={yp(eq1)} x2={ml+pw} y2={yp(eq1)}
                stroke={col} strokeWidth="0.6" strokeDasharray="2,2" opacity="0.4"/>}
              {/* Load-step marker */}
              <line x1={xp(1)} y1={yTop} x2={xp(1)} y2={yTop+panH}
                stroke={K.red} strokeWidth="1" strokeDasharray="4,2" opacity="0.6"/>
              {/* Traces */}
              <path d={nPath} fill="none" stroke={K.muted} strokeWidth="1.2" strokeDasharray="5,3" opacity="0.7"/>
              <path d={wPath} fill="none" stroke={col} strokeWidth="1.8"/>
              {/* Label */}
              <text x={ml+6} y={yTop+14} fill={col} fontSize="10" fontWeight="600">{label}</text>
              {/* Y-ticks */}
              {[y0+pad*0.5, (y0+y1)/2, y1-pad*0.5].map(v => (
                <g key={v}>
                  <line x1={ml-3} y1={yp(v)} x2={ml} y2={yp(v)} stroke={K.muted} strokeWidth="0.8"/>
                  <text x={ml-5} y={yp(v)+3} textAnchor="end" fill={K.muted} fontSize="8">{f2(v)}</text>
                </g>
              ))}
            </g>
          );
        })}
        {/* Shared time axis */}
        {[0,2,4,6,8,10,12,14,16,18,20].filter(v => v <= tMax).map(v => (
          <g key={v}>
            <line x1={xp(v)} y1={mt+3*(panH+gap)} x2={xp(v)} y2={mt+3*(panH+gap)+4}
              stroke={K.muted} strokeWidth="0.8"/>
            <text x={xp(v)} y={mt+3*(panH+gap)+14} textAnchor="middle" fill={K.muted} fontSize="9">{v}</text>
          </g>
        ))}
        <text x={ml+pw/2} y={totalH-4} textAnchor="middle" fill={K.muted} fontSize="10">Time [s]</text>
        {/* Legend */}
        <rect x={ml+pw-160} y={mt+4} width={152} height={30} fill={K.surf} rx="3" opacity="0.9"/>
        <line x1={ml+pw-148} y1={mt+14} x2={ml+pw-128} y2={mt+14} stroke={K.blue} strokeWidth="1.8"/>
        <text x={ml+pw-122} y={mt+18} fill={K.text} fontSize="9">With governor</text>
        <line x1={ml+pw-148} y1={mt+26} x2={ml+pw-128} y2={mt+26} stroke={K.muted} strokeWidth="1.2" strokeDasharray="5,3"/>
        <text x={ml+pw-122} y={mt+30} fill={K.text} fontSize="9">No governor (Pm fixed)</text>
      </svg>
      <div style={{ fontSize:11, color:K.muted, marginTop:6 }}>
        With governor: Pm adjusts via droop (R={params.R}, Tg={params.Tg}s) → frequency recovers.
        Without governor: Pm is constant → permanent frequency deviation.
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  PHASE PORTRAIT  (δ–Δω projection with load-step trajectories)
// ═══════════════════════════════════════════════════════════════════
function PhasePortrait4({ sys, params }) {
  const loadStep = { time: 1.0, dPL: 0.05 };
  const { withGov, noGov } = useMemo(
    () => simulateLoadStep4(params, sys, loadStep, 20, 0.01),
    [params, sys]
  );

  if (!sys) return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:300, color:K.red, fontSize:13 }}>No equilibrium</div>
  );

  const W=680, Hs=360, ml=60, mr=20, mt=20, mb=36;
  const pw = W-ml-mr, ph = Hs-mt-mb;

  const allD = [...withGov, ...noGov].map(d => d.delta * 180 / Math.PI);
  const allW = [...withGov, ...noGov].map(d => d.domega);
  const dPad = (Math.max(...allD)-Math.min(...allD))*0.15 + 1;
  const wPad = (Math.max(...allW)-Math.min(...allW))*0.15 + 0.1;
  const dMin = Math.min(...allD)-dPad, dMax = Math.max(...allD)+dPad;
  const wMin = Math.min(...allW)-wPad, wMax = Math.max(...allW)+wPad;

  const xp = v => lin(v, dMin, dMax, ml, ml+pw);
  const yp = v => lin(v, wMin, wMax, mt+ph, mt);

  const mkPath = pts => pts.map((d,i) =>
    `${i===0?'M':'L'}${xp(d.delta*180/Math.PI).toFixed(1)},${yp(d.domega).toFixed(1)}`
  ).join(' ');

  // Post-step equilibrium
  const newDelta = sys.Pmax > params.Pm0 - 0.05 + 1e-6
    ? Math.asin(Math.min(1-1e-9, (params.Pm0-0.05)/sys.Pmax)) * 180/Math.PI : null;

  return (
    <div style={{ padding:"12px 8px" }}>
      <div style={{ color:K.text, fontSize:12, marginBottom:8 }}>
        5% load step at t=1s projected onto (δ, Δω) plane.
      </div>
      <svg viewBox={`0 0 ${W} ${Hs}`} style={{ width:"100%", background:K.grid, borderRadius:6 }}>
        <rect x={ml} y={mt} width={pw} height={ph} fill={K.dim} rx="2"/>
        <line x1={ml} y1={yp(0)} x2={ml+pw} y2={yp(0)} stroke={K.muted} strokeWidth="0.8" opacity="0.5"/>
        {/* Trajectories */}
        <path d={mkPath(noGov)}   fill="none" stroke={K.muted} strokeWidth="1.5" strokeDasharray="5,3" opacity="0.7"/>
        <path d={mkPath(withGov)} fill="none" stroke={K.blue}  strokeWidth="2"/>
        {/* Initial equilibrium */}
        <circle cx={xp(sys.delta0*180/Math.PI)} cy={yp(0)} r={5} fill={K.green}/>
        <text x={xp(sys.delta0*180/Math.PI)+8} y={yp(0)+4} fill={K.green} fontSize="9">δ₀={f1(sys.delta0*180/Math.PI)}°</text>
        {/* Post-step equilibrium (with gov) */}
        {newDelta !== null && (
          <>
            <circle cx={xp(newDelta)} cy={yp(0)} r={4} fill="none" stroke={K.amber} strokeWidth="1.5"/>
            <text x={xp(newDelta)+7} y={yp(0)-7} fill={K.amber} fontSize="9">δ_new</text>
          </>
        )}
        {/* Axes labels */}
        <text x={ml+pw/2} y={Hs-4} textAnchor="middle" fill={K.muted} fontSize="10">δ [degrees]</text>
        <text x={12} y={mt+ph/2} textAnchor="middle" fill={K.muted} fontSize="10"
          transform={`rotate(-90,12,${mt+ph/2})`}>Δω [rad/s]</text>
        {/* Ticks */}
        {[dMin+dPad, (dMin+dMax)/2, dMax-dPad].map(v => (
          <g key={v}>
            <line x1={xp(v)} y1={mt+ph} x2={xp(v)} y2={mt+ph+4} stroke={K.muted} strokeWidth="0.8"/>
            <text x={xp(v)} y={mt+ph+14} textAnchor="middle" fill={K.muted} fontSize="9">{f1(v)}°</text>
          </g>
        ))}
        {/* Legend */}
        <rect x={ml+pw-155} y={mt+6} width={148} height={30} fill={K.surf} rx="3" opacity="0.9"/>
        <line x1={ml+pw-143} y1={mt+16} x2={ml+pw-123} y2={mt+16} stroke={K.blue} strokeWidth="2"/>
        <text x={ml+pw-117} y={mt+20} fill={K.text} fontSize="9">With governor</text>
        <line x1={ml+pw-143} y1={mt+28} x2={ml+pw-123} y2={mt+28} stroke={K.muted} strokeWidth="1.5" strokeDasharray="5,3"/>
        <text x={ml+pw-117} y={mt+32} fill={K.text} fontSize="9">No governor</text>
      </svg>
      <div style={{ display:"flex", gap:8, marginTop:8, flexWrap:"wrap" }}>
        {[
          { label:"δ₀",  val:`${f1(sys.delta0*180/Math.PI)}°`, col:K.green  },
          { label:"Pmax",val:f3(sys.Pmax)+" p.u.",             col:K.amber  },
          { label:"Ks",  val:f3(sys.Ks)+" p.u./rad",          col:K.blue   },
          { label:"τgov",val:`${f2(sys.tau_gov)} s`,           col:K.orange },
        ].map(({ label, val, col }) => (
          <div key={label} style={{ background:K.card, border:`1px solid ${K.border}`,
            borderRadius:6, padding:"4px 10px", fontSize:11 }}>
            <span style={{ color:K.muted }}>{label} = </span>
            <span style={{ color:col }}>{val}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  BIFURCATION  (eigenvalue loci vs Tg and vs R)
// ═══════════════════════════════════════════════════════════════════
function BifurcationPanel4({ sys, params }) {
  // Sweep Tg 0.05–5 and R 0.01–0.15
  const tgLoci = useMemo(() => {
    const pts = [];
    for (let i=0; i<=40; i++) {
      const Tg = 0.05 + i*(5.0-0.05)/40;
      const s = computeGov({ ...params, Tg });
      if (s) pts.push({ Tg, roots: s.roots });
    }
    return pts;
  }, [params]);

  const rLoci = useMemo(() => {
    const pts = [];
    for (let i=0; i<=40; i++) {
      const R = 0.01 + i*(0.12-0.01)/40;
      const s = computeGov({ ...params, R });
      if (s) pts.push({ R, roots: s.roots });
    }
    return pts;
  }, [params]);

  const W=340, Hs=300, ml=50, mr=10, mt=16, mb=30;
  const pw=W-ml-mr, ph=Hs-mt-mb;

  const drawLocus = (loci, paramKey, paramVals) => {
    const allRe = loci.flatMap(p => p.roots.map(r => r.re));
    const allIm = loci.flatMap(p => p.roots.map(r => r.im));
    const reMin = Math.min(...allRe)*1.1, reMax = 0.5;
    const imAbs = Math.max(1, ...allIm.map(Math.abs)) * 1.2;

    const xp = v => lin(v, reMin, reMax, ml, ml+pw);
    const yp = v => lin(v, -imAbs, imAbs, mt+ph, mt);
    const xO = xp(0), yO = yp(0);

    const cols = [K.blue, K.orange, K.blue];

    return { allRe, allIm, reMin, reMax, imAbs, xp, yp, xO, yO, cols };
  };

  const tgInfo = drawLocus(tgLoci, "Tg", tgLoci.map(p => p.Tg));
  const rInfo  = drawLocus(rLoci,  "R",  rLoci.map(p => p.R));

  const renderSvg = (loci, info, xlabel) => (
    <svg viewBox={`0 0 ${W} ${Hs}`} style={{ background:K.grid, borderRadius:6 }}>
      <rect x={ml} y={mt} width={pw} height={ph} fill={K.dim} rx="2"/>
      <line x1={ml} y1={info.yO} x2={ml+pw} y2={info.yO} stroke={K.muted} strokeWidth="0.7" opacity="0.5"/>
      <line x1={info.xO} y1={mt} x2={info.xO} y2={mt+ph} stroke={K.muted} strokeWidth="0.7" opacity="0.5"/>
      {loci.map((pt, pi) => {
        const alpha = 0.3 + 0.7 * pi / loci.length;
        return pt.roots.map((r, ri) => (
          <g key={`${pi}-${ri}`}>
            <circle cx={info.xp(r.re)} cy={info.yp(r.im)} r={2}
              fill={ri===1||ri===2 ? K.blue : K.orange} opacity={alpha * 0.8}/>
          </g>
        ));
      })}
      {/* Start markers */}
      {loci[0]?.roots.map((r, ri) => (
        <text key={ri} x={info.xp(r.re)} y={info.yp(r.im)}
          textAnchor="middle" dominantBaseline="middle"
          fill={ri===1||ri===2 ? K.blue : K.orange} fontSize="12" fontWeight="700">×</text>
      ))}
      {/* Current param */}
      {loci[Math.round(loci.length/2)]?.roots.map((r,ri) => (
        <circle key={ri} cx={info.xp(r.re)} cy={info.yp(r.im)} r={4}
          fill="none" stroke={K.white} strokeWidth="1.5" opacity="0.6"/>
      ))}
      {[info.reMin*0.7, info.reMin*0.4, 0].map(v => (
        <g key={v}>
          <line x1={info.xp(v)} y1={mt+ph} x2={info.xp(v)} y2={mt+ph+4} stroke={K.muted} strokeWidth="0.8"/>
          <text x={info.xp(v)} y={mt+ph+13} textAnchor="middle" fill={K.muted} fontSize="8">{f1(v)}</text>
        </g>
      ))}
      <text x={ml+pw/2} y={Hs-4} textAnchor="middle" fill={K.muted} fontSize="10">{xlabel}</text>
      <text x={12} y={mt+ph/2} textAnchor="middle" fill={K.muted} fontSize="9"
        transform={`rotate(-90,12,${mt+ph/2})`}>jω [rad/s]</text>
    </svg>
  );

  return (
    <div style={{ padding:"12px 8px" }}>
      <div style={{ color:K.white, fontWeight:600, fontSize:13, marginBottom:10 }}>
        Eigenvalue Loci — Governor Parameter Sweep
      </div>
      <div style={{ display:"flex", gap:12, flexWrap:"wrap" }}>
        <div>
          <div style={{ color:K.orange, fontSize:11, marginBottom:6 }}>
            vs Tg (0.05 → 5 s)  — blue: EM mode, orange: governor pole
          </div>
          {renderSvg(tgLoci, tgInfo, "σ (Tg sweep)")}
        </div>
        <div>
          <div style={{ color:K.teal, fontSize:11, marginBottom:6 }}>
            vs R (1% → 12%)  — droop effect on poles
          </div>
          {renderSvg(rLoci, rInfo, "σ (R sweep)")}
        </div>
      </div>
      <div style={{ fontSize:11, color:K.muted, marginTop:10 }}>
        Larger Tg → governor pole moves toward origin (slower response).
        Smaller R → tighter droop (faster frequency recovery, may interact with EM mode).
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  SYSTEM PANEL  (A matrix, eigenvalue table, droop analysis)
// ═══════════════════════════════════════════════════════════════════
function SystemPanel4({ sys, params }) {
  if (!sys) return (
    <div style={{ padding:16, color:K.red }}>No equilibrium</div>
  );

  const { A, roots, a2, a1, a0, omega_s, M, Ks, tau_gov } = sys;
  const { H, D, Xs, E_prime, V, Pm0, R, Tg, f0 } = params;

  // Steady-state frequency deviation for load step ΔPL (simplified: Δf_ss ≈ -R·ΔPL·f0)
  const dPL = 0.05;
  const df_ss_gov  = -R * dPL * f0;         // with governor (droop limits deviation)
  const df_ss_nogov = -dPL * f0 / (D/(2*Math.PI*f0) + 1e-6); // no governor approx

  const row = (label, val, unit="") => (
    <tr key={label}>
      <td style={{ color:K.muted, padding:"3px 10px 3px 0", fontSize:11 }}>{label}</td>
      <td style={{ color:K.white, padding:"3px 0", fontSize:11, fontFamily:"monospace" }}>{val}{unit && <span style={{ color:K.muted }}> {unit}</span>}</td>
    </tr>
  );

  return (
    <div style={{ padding:"12px 8px", display:"flex", gap:20, flexWrap:"wrap", alignItems:"flex-start" }}>
      {/* A matrix */}
      <div style={{ flex:"0 0 auto" }}>
        <div style={{ color:K.white, fontWeight:600, fontSize:12, marginBottom:8 }}>
          Modal Analysis — 3rd Order Governor
        </div>
        <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:6, padding:12, marginBottom:12 }}>
          <div style={{ color:K.muted, fontSize:10, marginBottom:6 }}>Linearised A matrix (3×3)</div>
          <table style={{ borderCollapse:"collapse", fontFamily:"monospace", fontSize:10 }}>
            <tbody>
              {A.map((row_vals, i) => (
                <tr key={i}>
                  {row_vals.map((v, j) => (
                    <td key={j} style={{ padding:"3px 8px", color:Math.abs(v)>0.001?K.blue:K.dim,
                      border:`1px solid ${K.border}`, textAlign:"right", minWidth:70 }}>
                      {f3(v)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <div style={{ marginTop:8, fontSize:10, color:K.muted }}>
            States: [δ, Δω, Pm] &nbsp;|&nbsp; A[2][1] = −1/(R·Tg·ωs)
          </div>
        </div>

        <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:6, padding:12 }}>
          <div style={{ color:K.muted, fontSize:10, marginBottom:6 }}>Eigenvalue Table</div>
          <table style={{ borderCollapse:"collapse", fontSize:11 }}>
            <thead>
              <tr>
                {["Mode","λ (real)","λ (imag)","ωn","ζ"].map(h => (
                  <th key={h} style={{ color:K.muted, fontWeight:400, padding:"2px 8px",
                    borderBottom:`1px solid ${K.border}`, fontSize:10 }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {roots.map((r, i) => {
                if (r.im < 0) return null;
                const om = Math.sqrt(r.re*r.re + r.im*r.im);
                const ze = om > 0 ? -r.re/om : 1;
                const isEM = Math.abs(r.im) > 0.05;
                return (
                  <tr key={i}>
                    <td style={{ color: isEM ? K.blue : K.orange, padding:"3px 8px", fontSize:10 }}>
                      {isEM ? "EM" : "Governor"}
                    </td>
                    <td style={{ color:K.white, padding:"3px 8px", fontFamily:"monospace", fontSize:10 }}>{f3(r.re)}</td>
                    <td style={{ color:K.white, padding:"3px 8px", fontFamily:"monospace", fontSize:10 }}>{f3(r.im)}</td>
                    <td style={{ color:K.amber, padding:"3px 8px", fontFamily:"monospace", fontSize:10 }}>{f3(om)}</td>
                    <td style={{ color:K.teal,  padding:"3px 8px", fontFamily:"monospace", fontSize:10 }}>{f3(ze)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Droop analysis */}
      <div style={{ flex:"1 1 220px" }}>
        <div style={{ color:K.white, fontWeight:600, fontSize:12, marginBottom:8 }}>
          Stiffness and Droop Analysis
        </div>
        <table style={{ borderCollapse:"collapse", width:"100%" }}>
          <tbody>
            {row("Ks (sync. coeff.)",  f3(Ks),    "p.u./rad")}
            {row("M (inertia)",        f4(M),     "s²/rad")}
            {row("ωn (natural freq.)", f3(sys.omega_n), "rad/s")}
            {row("τ_gov (gov. lag)",   f2(tau_gov), "s")}
            {row("Char. poly a₂",      f3(a2))}
            {row("Char. poly a₁",      f3(a1))}
            {row("Char. poly a₀",      f3(a0))}
          </tbody>
        </table>

        <div style={{ marginTop:12, background:K.card, border:`1px solid ${K.border}`,
          borderRadius:6, padding:10 }}>
          <div style={{ color:K.muted, fontSize:10, marginBottom:6 }}>
            Steady-state response to 5% load step
          </div>
          <div style={{ display:"flex", gap:8, flexWrap:"wrap" }}>
            <div style={{ flex:1, background:K.dim, borderRadius:4, padding:"6px 10px" }}>
              <div style={{ color:K.orange, fontSize:10, fontWeight:600 }}>With Governor</div>
              <div style={{ color:K.white, fontSize:12, fontFamily:"monospace" }}>{f3(df_ss_gov)} Hz</div>
              <div style={{ color:K.muted, fontSize:9 }}>Δf_ss ≈ −R·ΔPL·f₀</div>
            </div>
            <div style={{ flex:1, background:K.dim, borderRadius:4, padding:"6px 10px" }}>
              <div style={{ color:K.muted, fontSize:10, fontWeight:600 }}>No Governor</div>
              <div style={{ color:K.red, fontSize:12, fontFamily:"monospace" }}>large</div>
              <div style={{ color:K.muted, fontSize:9 }}>only load self-regulation</div>
            </div>
          </div>
        </div>

        <div style={{ marginTop:10, background:K.card, border:`1px solid ${K.border}`,
          borderRadius:6, padding:10 }}>
          <div style={{ color:K.amber, fontSize:11, fontWeight:600, marginBottom:6 }}>
            Stiffness and Time-Scale Separation
          </div>
          <div style={{ fontSize:10, color:K.text, lineHeight:1.6 }}>
            <div>• <span style={{ color:K.blue }}>EM mode:</span> fast oscillation ~ωn = {f2(sys.omega_n)} rad/s</div>
            <div>• <span style={{ color:K.orange }}>Governor mode:</span> slow lag ~1/Tg = {f2(1/Tg)} rad/s</div>
            <div style={{ marginTop:4, color:K.muted }}>
              Time-scale separation: EM is {f1(sys.omega_n/(1/Tg))}× faster than governor.
              Good separation → modes weakly coupled.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  BLOCK DIAGRAM SVG
// ═══════════════════════════════════════════════════════════════════
function BlockDiagram({ sys, params }) {
  const { H, D, R, Tg, f0 } = params;
  const Ks_str = sys ? f3(sys.Ks) : "Ks";
  const M_str  = sys ? f4(sys.M)  : "M";

  const W = 720, Ht = 270;

  // Layout constants
  const ym  = 108; // main forward path y
  const yD  = 178; // damping feedback y
  const yR  = 205; // droop feedback y
  const yKs = 235; // Ks feedback y

  // X positions
  const xPm0 = 30;
  const xS1  = 90;                    // Σ₁ droop junction
  const xGov = 125, xGovR = 240;     // governor box
  const xS2  = 282;                   // Σ₂ swing junction
  const xIn  = 318, xInR  = 430;     // inertia box
  const xDw  = 472;                   // Δω node
  const xInt = 506, xIntR = 578;     // integrator box
  const xDl  = 622;                   // δ node
  const bh   = 44;                    // box height

  // Arrow helper (line + filled triangle head)
  const Arr = ({ x1, y1, x2, y2, col = "#5a6580", lbl = "", lx, ly }) => {
    const dx = x2-x1, dy = y2-y1;
    const len = Math.sqrt(dx*dx+dy*dy);
    if (len < 2) return null;
    const nx = dx/len, ny = dy/len;
    const hw = 4.5;
    const pts = [
      `${x2},${y2}`,
      `${x2 - hw*nx + hw*0.55*ny},${y2 - hw*ny - hw*0.55*nx}`,
      `${x2 - hw*nx - hw*0.55*ny},${y2 - hw*ny + hw*0.55*nx}`,
    ].join(' ');
    return (
      <g>
        <line x1={x1} y1={y1} x2={x2-hw*nx} y2={y2-hw*ny} stroke={col} strokeWidth="1.5"/>
        <polygon points={pts} fill={col}/>
        {lbl && <text x={lx ?? (x1+x2)/2} y={ly ?? (y1+y2)/2-5}
          fill={col} fontSize="9" textAnchor="middle">{lbl}</text>}
      </g>
    );
  };

  // Box helper
  const Box = ({ x, y, w, h, title, sub, col }) => (
    <g>
      <rect x={x} y={y} width={w} height={h} rx={5}
        fill="#141720" stroke={col} strokeWidth="1.5"/>
      <text x={x+w/2} y={y + (sub ? h*0.4 : h/2)} textAnchor="middle"
        dominantBaseline="middle" fill={col} fontSize="11" fontWeight="600">{title}</text>
      {sub && <text x={x+w/2} y={y+h*0.72} textAnchor="middle"
        dominantBaseline="middle" fill="#5a6580" fontSize="9">{sub}</text>}
    </g>
  );

  // Junction circle
  const Junc = ({ x, y, col }) => (
    <g>
      <circle cx={x} cy={y} r={15} fill="#1e243a" stroke={col} strokeWidth="1.5"/>
      <text x={x} y={y+1} textAnchor="middle" dominantBaseline="middle"
        fill={col} fontSize="13" fontWeight="700">Σ</text>
    </g>
  );

  // Dot node
  const Dot = ({ x, y, col }) => <circle cx={x} cy={y} r={4} fill={col}/>;

  return (
    <svg viewBox={`0 0 ${W} ${Ht}`}
      style={{ width:"100%", background:"#161b28", borderRadius:8, display:"block" }}>

      {/* ───── FORWARD PATH ───── */}

      {/* Pm₀ label + arrow → Σ₁ */}
      <text x={xPm0} y={ym+4} fill={K.amber} fontSize="11" fontWeight="700">Pm₀</text>
      <Arr x1={xPm0+24} y1={ym} x2={xS1-15} y2={ym} col={K.amber}/>

      {/* Σ₁: droop summing junction */}
      <Junc x={xS1} y={ym} col={K.orange}/>
      <text x={xS1-12} y={ym-19} fill={K.muted} fontSize="9" textAnchor="middle">+</text>
      <text x={xS1-3}  y={ym+26} fill={K.red}   fontSize="9" textAnchor="middle">−</text>
      <text x={xS1-28} y={ym-6}  fill={K.muted} fontSize="8">droop</text>

      {/* Σ₁ → Governor */}
      <Arr x1={xS1+15} y1={ym} x2={xGov-1} y2={ym} col={K.muted} lbl="Pm_ref"
        lx={(xS1+15+xGov)/2} ly={ym-8}/>

      {/* Governor box */}
      <Box x={xGov} y={ym-bh/2} w={xGovR-xGov} h={bh}
        title="1/(sTg+1)" sub={`Tg=${Tg} s`} col={K.orange}/>

      {/* Governor → Σ₂ */}
      <Arr x1={xGovR} y1={ym} x2={xS2-15} y2={ym} col={K.muted} lbl="Pm"
        lx={(xGovR+xS2-15)/2} ly={ym-8}/>

      {/* Σ₂: swing summing junction */}
      <Junc x={xS2} y={ym} col={K.blue}/>
      <text x={xS2-12} y={ym-19} fill={K.muted} fontSize="9" textAnchor="middle">+</text>
      <text x={xS2+3}  y={ym+26} fill={K.red}   fontSize="9" textAnchor="middle">−</text>
      <text x={xS2+14} y={ym-19} fill={K.red}   fontSize="9" textAnchor="middle">−</text>
      <text x={xS2-28} y={ym-8}  fill={K.muted} fontSize="8">swing</text>

      {/* ΔPL disturbance into Σ₂ from above */}
      <line x1={xS2} y1={ym-15} x2={xS2} y2={ym-36}
        stroke={K.red} strokeWidth="1.2" strokeDasharray="3,2"/>
      <polygon points={`${xS2},${ym-15} ${xS2-4},${ym-22} ${xS2+4},${ym-22}`} fill={K.red}/>
      <text x={xS2+5} y={ym-38} fill={K.red} fontSize="9">−ΔPL</text>

      {/* Σ₂ → Inertia */}
      <Arr x1={xS2+15} y1={ym} x2={xIn-1} y2={ym} col={K.muted}/>

      {/* Inertia box */}
      <Box x={xIn} y={ym-bh/2} w={xInR-xIn} h={bh}
        title="ωs/(2Hs)" sub={`M=${M_str}`} col={K.blue}/>

      {/* Inertia → Δω node */}
      <Arr x1={xInR} y1={ym} x2={xDw-4} y2={ym} col={K.muted} lbl="Δω"
        lx={(xInR+xDw)/2} ly={ym-8}/>
      <Dot x={xDw} y={ym} col={K.green}/>

      {/* Δω → Integrator */}
      <line x1={xDw} y1={ym} x2={xInt} y2={ym} stroke={K.muted} strokeWidth="1.5"/>
      <Arr x1={xDw+4} y1={ym} x2={xInt-1} y2={ym} col={K.muted}/>

      {/* Integrator box */}
      <Box x={xInt} y={ym-bh/2} w={xIntR-xInt} h={bh}
        title="1/s" sub="" col={K.purple}/>

      {/* Integrator → δ node */}
      <Arr x1={xIntR} y1={ym} x2={xDl-4} y2={ym} col={K.muted} lbl="δ"
        lx={(xIntR+xDl)/2} ly={ym-8}/>
      <Dot x={xDl} y={ym} col={K.amber}/>
      <text x={xDl+10} y={ym+4} fill={K.amber} fontSize="11" fontWeight="700">δ</text>

      {/* Δω output arrow to right edge */}
      <line x1={xDl+18} y1={ym} x2={W-12} y2={ym} stroke={K.muted} strokeWidth="1" strokeDasharray="4,3" opacity="0.4"/>

      {/* ───── FEEDBACK PATHS ───── */}

      {/* 1. DAMPING feedback: Δω → D/ωs → −Σ₂ */}
      {/* Down from Δω node */}
      <line x1={xDw} y1={ym+4} x2={xDw} y2={yD} stroke={K.green} strokeWidth="1.3"/>
      {/* Left to below Σ₂ */}
      <line x1={xDw} y1={yD} x2={xS2} y2={yD} stroke={K.green} strokeWidth="1.3"/>
      {/* Label box D/ωs */}
      <rect x={(xS2+xDw)/2-25} y={yD-11} width={50} height={22} rx={3}
        fill="#141720" stroke={K.green} strokeWidth="1"/>
      <text x={(xS2+xDw)/2} y={yD+1} textAnchor="middle" dominantBaseline="middle"
        fill={K.green} fontSize="10">D/ωs</text>
      {/* Up to Σ₂ */}
      <Arr x1={xS2} y1={yD} x2={xS2} y2={ym+15} col={K.green}/>
      <text x={xS2+16} y={(yD+ym)/2} fill={K.green} fontSize="8">damp</text>

      {/* 2. DROOP feedback: Δω → 1/(R·ωs) → −Σ₁ */}
      {/* Down from Δω node */}
      <line x1={xDw-2} y1={ym+4} x2={xDw-2} y2={yR} stroke={K.teal} strokeWidth="1.3"/>
      {/* Left to below Σ₁ */}
      <line x1={xDw-2} y1={yR} x2={xS1} y2={yR} stroke={K.teal} strokeWidth="1.3"/>
      {/* Label box 1/(R·ωs) */}
      <rect x={(xS1+xDw)/2-32} y={yR-11} width={64} height={22} rx={3}
        fill="#141720" stroke={K.teal} strokeWidth="1"/>
      <text x={(xS1+xDw)/2} y={yR+1} textAnchor="middle" dominantBaseline="middle"
        fill={K.teal} fontSize="9">1/(R·ωs)</text>
      {/* Up to Σ₁ */}
      <Arr x1={xS1} y1={yR} x2={xS1} y2={ym+15} col={K.teal}/>
      <text x={xS1-40} y={(yR+ym)/2} fill={K.teal} fontSize="8">droop</text>

      {/* 3. Ks SYNCHRONIZING feedback: δ → Ks → −Σ₂ */}
      {/* Down from δ node */}
      <line x1={xDl} y1={ym+4} x2={xDl} y2={yKs} stroke={K.amber} strokeWidth="1.3"/>
      {/* Left to below Σ₂ */}
      <line x1={xDl} y1={yKs} x2={xS2} y2={yKs} stroke={K.amber} strokeWidth="1.3"/>
      {/* Ks label box */}
      <rect x={(xS2+xDl)/2-24} y={yKs-11} width={48} height={22} rx={3}
        fill="#141720" stroke={K.amber} strokeWidth="1"/>
      <text x={(xS2+xDl)/2} y={yKs+1} textAnchor="middle" dominantBaseline="middle"
        fill={K.amber} fontSize="10">Ks={Ks_str}</text>
      {/* Up to Σ₂ */}
      <Arr x1={xS2} y1={yKs} x2={xS2} y2={ym+15} col={K.amber}/>
      <text x={xS2+16} y={(yKs+ym+15)/2} fill={K.amber} fontSize="8">Pe≈Ks·δ</text>

      {/* ───── STATE LABELS (bottom-left) ───── */}
      <text x={10} y={Ht-18} fill={K.muted} fontSize="9">
        States: x = [δ, Δω, Pm]   Input: u (supplementary)   Disturbance: ΔPL
      </text>
    </svg>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  THEORY PANEL
// ═══════════════════════════════════════════════════════════════════
function TheoryPanel4({ sys, params }) {
  const { H, D, Xs, E_prime, V, Pm0, R, Tg, f0 } = params;
  const M_val  = sys ? f4(sys.M)  : "—";
  const Ks_val = sys ? f3(sys.Ks) : "—";

  const eq = (label, formula, note = "") => (
    <div key={label} style={{ background:K.card, border:`1px solid ${K.border}`,
      borderRadius:6, padding:"7px 11px", marginBottom:5 }}>
      <div style={{ display:"flex", justifyContent:"space-between" }}>
        <div>
          <span style={{ color:K.muted, fontSize:10, marginRight:8 }}>{label}</span>
          <span style={{ color:K.white, fontFamily:"monospace", fontSize:11 }}>{formula}</span>
        </div>
        {note && <span style={{ color:K.muted, fontSize:10 }}>{note}</span>}
      </div>
    </div>
  );

  // Block-to-equation mapping rows
  const blockEqs = [
    { block:"Droop law",          tf:"(algebraic)",        col:K.orange, tdeq:"Pm_ref = Pm₀ − (1/R)·(Δω/ωs)",      arrow:"→" },
    { block:"Governor  1/(sTg+1)",tf:"G(s)=1/(1+s·Tg)",   col:K.orange, tdeq:"dPm/dt = (Pm_ref − Pm) / Tg",       arrow:"→" },
    { block:"Inertia   ωs/(2Hs)", tf:"H(s)=ωs/(2Hs)",     col:K.blue,   tdeq:"dΔω/dt = (ωs/2H)·(Pm − Pe − D·Δω/ωs)", arrow:"→" },
    { block:"Integrator  1/s",    tf:"I(s)=1/s",           col:K.purple, tdeq:"dδ/dt = Δω",                        arrow:"→" },
    { block:"Sync. coeff  Ks",    tf:"Pe = Ks·δ",          col:K.amber,  tdeq:"Pe ≈ (E'·V/Xs)·cos(δ₀)·δ",         arrow:"→" },
    { block:"Damping   D/ωs",     tf:"(feedback gain)",    col:K.green,  tdeq:"contributes −(D/M)·Δω in A[1][1]",  arrow:"→" },
  ];

  return (
    <div style={{ padding:"12px 8px" }}>

      {/* ─── SECTION 1: Block Diagram ─── */}
      <div style={{ color:K.white, fontWeight:600, fontSize:13, marginBottom:8 }}>
        Block Diagram — SMIB + Governor (TGOV1)
      </div>
      <BlockDiagram sys={sys} params={params}/>

      {/* ─── SECTION 2: Block → Equation mapping ─── */}
      <div style={{ color:K.white, fontWeight:600, fontSize:12, margin:"14px 0 8px" }}>
        From Block Diagram to State-Space Equations
      </div>
      <div style={{ overflowX:"auto" }}>
        <table style={{ borderCollapse:"collapse", width:"100%", fontSize:11 }}>
          <thead>
            <tr style={{ borderBottom:`1px solid ${K.border}` }}>
              {["Block","Transfer Function (s-domain)","","Time-domain Equation"].map(h => (
                <th key={h} style={{ color:K.muted, fontWeight:500, padding:"5px 10px",
                  textAlign:"left", fontSize:10 }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {blockEqs.map(({ block, tf, col, tdeq, arrow }) => (
              <tr key={block} style={{ borderBottom:`1px solid ${K.border}20` }}>
                <td style={{ padding:"5px 10px", color:col, fontWeight:600, minWidth:160,
                  borderLeft:`3px solid ${col}`, paddingLeft:8 }}>{block}</td>
                <td style={{ padding:"5px 10px", color:K.muted, fontFamily:"monospace", fontSize:10, minWidth:180 }}>{tf}</td>
                <td style={{ padding:"5px 4px", color:K.muted, fontSize:14 }}>→</td>
                <td style={{ padding:"5px 10px", color:K.white, fontFamily:"monospace", fontSize:10 }}>{tdeq}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* ─── SECTION 3: Equations + Notes side by side ─── */}
      <div style={{ display:"flex", gap:16, flexWrap:"wrap", marginTop:14 }}>
        <div style={{ flex:"1 1 280px" }}>
          <div style={{ color:K.white, fontWeight:600, fontSize:12, marginBottom:8 }}>
            State-Space Equations (3rd Order)
          </div>
          {eq("dδ/dt =",   "Δω")}
          {eq("dΔω/dt =",  "(ωs/2H)·(Pm − Pe − D·Δω/ωs)", "swing")}
          {eq("dPm/dt =",  "(Pm_ref − Pm) / Tg",            "governor lag")}
          {eq("Pm_ref =",  "Pm₀ − (1/R)·(Δω/ωs)",          "droop law")}
          {eq("Pe ≈",      `Ks·δ,  Ks=${Ks_val} p.u./rad`,  "linearised")}
          <div style={{ marginTop:10, color:K.white, fontWeight:600, fontSize:12, marginBottom:8 }}>
            Linearised A Matrix (3×3)
          </div>
          {eq("A[0] =", "[  0,       1,              0   ]")}
          {eq("A[1] =", "[ −Ks/M,  −D/M,           1/M  ]")}
          {eq("A[2] =", "[  0,   −1/(R·Tg·ωs),   −1/Tg  ]")}
          {eq("M =",    `2H/ωs = ${M_val} s²/rad`)}
        </div>

        <div style={{ flex:"1 1 260px" }}>
          <div style={{ color:K.white, fontWeight:600, fontSize:12, marginBottom:8 }}>
            Model Reduction Rationale
          </div>
          {[
            { title:"Droop R", col:K.teal,
              body:`Speed-droop: +1% Δω/ωs → reduces Pm by 1/R p.u. R=${(R*100).toFixed(1)}% gives Δf_ss = −R·ΔPL·f₀.` },
            { title:"Governor lag Tg", col:K.orange,
              body:`First-order lag models valve + turbine. Tg=${Tg}s → pole at s≈−${f2(1/Tg)} rad/s. Small Tg can interact with EM mode.` },
            { title:"Frequency restoration", col:K.green,
              body:"Without governor Pm is fixed → permanent Δf. Governor adds integral-like action via droop: Pm adjusts until steady state." },
            { title:"2nd → 3rd order", col:K.blue,
              body:"Governor adds state Pm(t). Char. polynomial: λ³+a₂λ²+a₁λ+a₀=0. Third eigenvalue near s≈−1/Tg." },
            { title:"Stiffness", col:K.purple,
              body:`EM mode ≈ ${sys ? f2(sys.omega_n) : "ωn"} rad/s, governor ≈ ${f2(1/Tg)} rad/s. Ratio = ${sys ? f1(sys.omega_n*Tg) : "—"}×. Large ratio → stiff.` },
          ].map(({ title, col, body }) => (
            <div key={title} style={{ background:K.card, border:`1px solid ${K.border}`,
              borderLeft:`3px solid ${col}`, borderRadius:6, padding:"7px 11px", marginBottom:7 }}>
              <div style={{ color:col, fontWeight:600, fontSize:11, marginBottom:3 }}>{title}</div>
              <div style={{ color:K.text, fontSize:11, lineHeight:1.5 }}>{body}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  CONTROL PANEL  (Ackermann pole placement + LQR)
// ═══════════════════════════════════════════════════════════════════
function ControlPanel4({ sys, params }) {
  // Control input B: supplementary signal added to governor equation
  // dPm/dt = (Pm_ref - Pm)/Tg + u  →  B = [0, 0, 1]
  const B = [0, 0, 1];

  // Ackermann sub-panel
  const [zetaDes,  setZetaDes]  = useState(0.5);
  const [sigGovDes,setSigGovDes]= useState(-3.0);

  // LQR sub-panel
  const [qDelta,  setQDelta]  = useState(10);
  const [qOmega,  setQOmega]  = useState(1);
  const [qPm,     setQPm]     = useState(0.1);
  const [rCtrl,   setRCtrl]   = useState(1);

  const [subTab, setSubTab] = useState("ackermann");

  if (!sys) return (
    <div style={{ padding:16, color:K.red, fontSize:13 }}>No equilibrium</div>
  );

  const { A, omega_n } = sys;

  // Ackermann: desired poles = complex EM pair at (-zetaDes·ωn ± j·ωn·√(1-ζ²)) + real gov pole
  const ackResult = useMemo(() => {
    const zd  = Math.min(0.95, Math.max(0.05, zetaDes));
    const sig = -zd * omega_n;
    const om  = omega_n * Math.sqrt(Math.max(0, 1 - zd*zd));
    const pd  = [{ re: sig, im: om }, { re: sig, im: -om }, { re: sigGovDes, im: 0 }];
    const K   = ackermann3(A, B, pd);
    if (!K) return null;
    const clE = clEigs(A, B, K);
    return { K, clE, pd };
  }, [A, zetaDes, sigGovDes, omega_n]);

  // LQR
  const lqrResult = useMemo(() => {
    const Q = [[qDelta,0,0],[0,qOmega,0],[0,0,qPm]];
    // Need a stabilizing K0 — use simple gain K=[0, D/M, 0] as init
    const K0 = [0, params.D / (2 * sys.M), 0];
    const res = solveCARE3(A, B, Q, rCtrl, K0);
    if (!res) return null;
    const clE = clEigs(A, B, res.K);
    return { ...res, clE };
  }, [A, params, sys, qDelta, qOmega, qPm, rCtrl]);

  const kRow = (Kgain, label) => Kgain ? (
    <div style={{ fontFamily:"monospace", fontSize:11, color:K.white, background:K.dim,
      borderRadius:4, padding:"6px 10px", marginTop:6 }}>
      <span style={{ color:K.muted }}>{label}: </span>
      [{f3(Kgain[0])}, {f3(Kgain[1])}, {f3(Kgain[2])}]
    </div>
  ) : (
    <div style={{ color:K.red, fontSize:11, marginTop:6 }}>Not controllable with these parameters</div>
  );

  const eigRow = (eigs) => eigs ? (
    <div style={{ display:"flex", gap:6, flexWrap:"wrap", marginTop:8 }}>
      {eigs.filter(r => r.im >= 0).map((r,i) => {
        const om = Math.sqrt(r.re*r.re+r.im*r.im);
        const ze = om>0 ? -r.re/om : 1;
        return (
          <div key={i} style={{ background:K.card, border:`1px solid ${K.border}`,
            borderRadius:5, padding:"4px 8px", fontSize:10, fontFamily:"monospace" }}>
            <span style={{ color:K.blue }}>{f3(r.re)}{r.im>=0?'+':''}{f3(r.im)}j</span>
            <span style={{ color:K.muted }}> ζ={f3(ze)}</span>
          </div>
        );
      })}
    </div>
  ) : null;

  const slRow = (label, val, setVal, min, max, step, col, fmt=f3) => (
    <div style={{ display:"flex", alignItems:"center", gap:8, marginBottom:6, fontSize:11 }}>
      <span style={{ color:K.muted, minWidth:70 }}>{label}:</span>
      <input type="range" min={min} max={max} step={step} value={val}
        onChange={e => setVal(+e.target.value)}
        style={{ accentColor:col, flex:1, maxWidth:140 }}/>
      <span style={{ color:col, fontFamily:"monospace", minWidth:40 }}>{fmt(val)}</span>
    </div>
  );

  return (
    <div style={{ padding:"12px 8px" }}>
      {/* Sub-tabs */}
      <div style={{ display:"flex", gap:6, marginBottom:12 }}>
        {[["ackermann","⊕ Pole Placement (Ackermann)"],["lqr","◎ LQR (CARE)"]].map(([id,lbl]) => (
          <button key={id} onClick={() => setSubTab(id)}
            style={{ padding:"6px 14px", borderRadius:6, border:"none", cursor:"pointer",
              fontSize:11, fontFamily:"monospace",
              background: subTab===id ? K.orange : K.card,
              color: subTab===id ? K.bg : K.muted }}>
            {lbl}
          </button>
        ))}
      </div>

      {subTab === "ackermann" && (
        <div style={{ display:"flex", gap:16, flexWrap:"wrap" }}>
          <div style={{ flex:"0 0 280px" }}>
            <div style={{ color:K.white, fontWeight:600, fontSize:12, marginBottom:8 }}>
              Desired Closed-Loop Poles
            </div>
            <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:6, padding:10 }}>
              {slRow("ζ desired (EM)", zetaDes,  setZetaDes,  0.05, 0.95, 0.05, K.blue, f2)}
              {slRow("σ_gov desired", sigGovDes, setSigGovDes,-8,  -0.5, 0.1,  K.orange, f2)}
              <div style={{ marginTop:8, color:K.muted, fontSize:10 }}>
                EM poles: {zetaDes > 0 && omega_n > 0 ? (
                  `${f3(-zetaDes*omega_n)} ± j${f3(omega_n*Math.sqrt(Math.max(0,1-zetaDes*zetaDes)))}`
                ) : "—"}
              </div>
              <div style={{ color:K.muted, fontSize:10 }}>
                Gov pole: {f2(sigGovDes)}
              </div>
            </div>
            {kRow(ackResult?.K ?? null, "K_ackermann")}
            <div style={{ marginTop:10, color:K.white, fontWeight:600, fontSize:11 }}>
              Closed-loop eigenvalues:
            </div>
            {eigRow(ackResult?.clE)}
            <div style={{ marginTop:10, background:K.card, border:`1px solid ${K.border}`,
              borderRadius:6, padding:"8px 10px", fontSize:10, color:K.muted }}>
              Ackermann: K = e₃ᵀ · Wc⁻¹ · pd(A) where Wc=[B|AB|A²B], B=[0,0,1]
            </div>
          </div>
          <div style={{ flex:"1 1 200px" }}>
            <div style={{ color:K.white, fontWeight:600, fontSize:12, marginBottom:8 }}>
              Open vs Closed Loop
            </div>
            <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:6, padding:10 }}>
              <div style={{ color:K.muted, fontSize:10, marginBottom:6 }}>Open-loop poles</div>
              {eigRow(sys.roots.filter(r => r.im >= 0).map(r => r))}
              <div style={{ color:K.muted, fontSize:10, marginTop:10, marginBottom:6 }}>Closed-loop poles</div>
              {eigRow(ackResult?.clE)}
            </div>
          </div>
        </div>
      )}

      {subTab === "lqr" && (
        <div style={{ display:"flex", gap:16, flexWrap:"wrap" }}>
          <div style={{ flex:"0 0 280px" }}>
            <div style={{ color:K.white, fontWeight:600, fontSize:12, marginBottom:8 }}>
              LQR Weights (Bryson's Rule)
            </div>
            <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:6, padding:10 }}>
              {slRow("Q_δ",  qDelta,  setQDelta,  1, 200, 5,   K.blue,   f1)}
              {slRow("Q_Δω", qOmega,  setQOmega,  0.1, 50, 0.5, K.green, f2)}
              {slRow("Q_Pm", qPm,     setQPm,     0.01, 5, 0.05, K.orange, f3)}
              {slRow("R",    rCtrl,   setRCtrl,   0.01, 20, 0.5, K.red,   f2)}
              <div style={{ marginTop:8, fontSize:9, color:K.muted, lineHeight:1.5 }}>
                Bryson: set Q[i,i]=1/max_deviation². Larger Q_Δω → tighter frequency control.
              </div>
            </div>
            {kRow(lqrResult?.K ?? null, "K_LQR")}
            <div style={{ marginTop:10, color:K.white, fontWeight:600, fontSize:11 }}>
              Closed-loop eigenvalues:
            </div>
            {eigRow(lqrResult?.clE)}
          </div>
          <div style={{ flex:"1 1 200px" }}>
            <div style={{ color:K.white, fontWeight:600, fontSize:12, marginBottom:8 }}>
              CARE Solution P matrix
            </div>
            {lqrResult?.P ? (
              <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:6, padding:10 }}>
                <div style={{ color:K.muted, fontSize:10, marginBottom:6 }}>P (3×3 cost matrix)</div>
                <table style={{ borderCollapse:"collapse", fontFamily:"monospace", fontSize:10 }}>
                  <tbody>
                    {lqrResult.P.map((row, i) => (
                      <tr key={i}>
                        {row.map((v, j) => (
                          <td key={j} style={{ padding:"3px 8px", color:K.white,
                            border:`1px solid ${K.border}`, textAlign:"right", minWidth:65 }}>
                            {f3(v)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div style={{ marginTop:8, fontSize:9, color:K.muted }}>
                  Cost: J = ∫(x^T Q x + u^T R u) dt.  K = R⁻¹ B^T P
                </div>
              </div>
            ) : (
              <div style={{ color:K.red, fontSize:11 }}>CARE did not converge</div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  Ch4  MAIN COMPONENT
// ═══════════════════════════════════════════════════════════════════
export default function Ch4() {
  const [params, setParams] = useState(DEFAULTS4);
  const [tab, setTab]       = useState("pole-map4");

  const sys = useMemo(() => computeGov(params), [params]);

  const setP = (k, v) => setParams(prev => {
    const next = { ...prev, [k]: v };
    // Cap Pm0 below Pmax
    const Pmax = next.E_prime * next.V / next.Xs;
    if (next.Pm0 >= Pmax) next.Pm0 = Math.max(0.1, Pmax * 0.85);
    return next;
  });

  // Header badge values
  const badges = sys ? [
    { label:"δ₀",   val:`${f1(sys.delta0*180/Math.PI)}°`,   col:K.amber  },
    { label:"ωn",   val:`${f2(sys.omega_n)} rad/s`,          col:K.blue   },
    { label:"ζ",    val:f3(sys.zeta),                        col:K.green  },
    { label:"1/Tg", val:`${f2(1/params.Tg)} rad/s`,         col:K.orange },
    { label:"R",    val:`${(params.R*100).toFixed(1)}%`,     col:K.teal   },
  ] : [];

  return (
    <div style={{ background:K.bg, color:K.text, fontFamily:"'JetBrains Mono','Fira Code',monospace",
      fontSize:12, minHeight:"100vh" }}>

      {/* HEADER */}
      <div style={{ background:K.surf, borderBottom:`1px solid ${K.border}`, padding:"12px 20px" }}>
        <div style={{ color:K.muted, fontSize:11 }}>Power Systems · Chapter 4</div>
        <div style={{ color:K.white, fontSize:18, fontWeight:700, marginTop:2 }}>
          SMIB + Governor — TGOV1 Simplified
        </div>
        <div style={{ display:"flex", gap:8, marginTop:8, flexWrap:"wrap", alignItems:"center" }}>
          {sys ? (
            <>
              <div style={{ background: sys.stable ? `${K.green}20` : `${K.red}20`,
                border:`1px solid ${sys.stable ? K.green : K.red}50`,
                borderRadius:5, padding:"3px 10px", fontSize:11, fontWeight:600,
                color: sys.stable ? K.green : K.red }}>
                {sys.stable ? "STABLE" : "UNSTABLE"}
              </div>
              {badges.map(({ label, val, col }) => (
                <div key={label} style={{ background:K.card, border:`1px solid ${K.border}`,
                  borderRadius:5, padding:"3px 10px", fontSize:11 }}>
                  <span style={{ color:K.muted }}>{label} = </span>
                  <span style={{ color:col }}>{val}</span>
                </div>
              ))}
            </>
          ) : (
            <div style={{ background:`${K.red}20`, border:`1px solid ${K.red}50`,
              borderRadius:5, padding:"3px 10px", fontSize:11, color:K.red }}>
              NO EQUILIBRIUM — Pm0 ≥ Pmax
            </div>
          )}
        </div>
      </div>

      {/* SLIDERS */}
      <div style={{ background:K.surf, borderBottom:`1px solid ${K.border}`,
        padding:"10px 20px", display:"flex", gap:12, flexWrap:"wrap" }}>
        {PARAMS4.map(({ k, label, desc, min, max, step, col }) => {
          const val = params[k];
          return (
            <div key={k} style={{ background:K.card, border:`1px solid ${K.border}`,
              borderRadius:8, padding:"8px 12px", minWidth:140, flex:"1 1 140px", maxWidth:200 }}>
              <div style={{ display:"flex", justifyContent:"space-between", marginBottom:4 }}>
                <span style={{ color:col, fontWeight:600, fontSize:12 }}>{label}</span>
                <span style={{ color:K.white, fontSize:12 }}>{val}</span>
              </div>
              <input type="range" min={min} max={max} step={step} value={val}
                onChange={e => setP(k, +e.target.value)}
                style={{ width:"100%", accentColor:col, margin:0 }}/>
              <div style={{ color:K.muted, fontSize:9, marginTop:3 }}>{desc}</div>
            </div>
          );
        })}
      </div>

      {/* TAB BAR */}
      <div style={{ background:K.surf, borderBottom:`1px solid ${K.border}`,
        padding:"0 20px", display:"flex", gap:4, overflowX:"auto" }}>
        {TABS4.map(({ id, label, glyph }) => (
          <button key={id} onClick={() => setTab(id)}
            style={{ padding:"8px 14px", border:"none", borderRadius:0, cursor:"pointer",
              background:"transparent", fontFamily:"inherit", fontSize:11,
              color: tab === id ? K.orange : K.muted,
              borderBottom: tab === id ? `2px solid ${K.orange}` : "2px solid transparent",
              whiteSpace:"nowrap" }}>
            {glyph} {label}
          </button>
        ))}
      </div>

      {/* CONTENT */}
      <div style={{ padding:"0 8px", overflow:"auto" }}>
        {tab === "phase-portrait4" && <PhasePortrait4 sys={sys} params={params}/>}
        {tab === "time-domain4"    && <TimeDomain4    sys={sys} params={params}/>}
        {tab === "pole-map4"       && <PoleMap4        sys={sys} params={params}/>}
        {tab === "bifurcation4"    && <BifurcationPanel4 sys={sys} params={params}/>}
        {tab === "system4"         && <SystemPanel4    sys={sys} params={params}/>}
        {tab === "control4"        && <ControlPanel4   sys={sys} params={params}/>}
        {tab === "theory4"         && <TheoryPanel4    sys={sys} params={params}/>}
      </div>
    </div>
  );
}
