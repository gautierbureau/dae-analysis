import { useState, useMemo } from "react";

// ═══════════════════════════════════════════════════════════════════
//  PALETTE
// ═══════════════════════════════════════════════════════════════════
const K = {
  bg:"#090b10", surf:"#0f1219", card:"#141720",
  border:"#1c2030", grid:"#161b28", dim:"#1e243a",
  blue:"#5b9cf6", amber:"#f0c040", green:"#4dde90",
  red:"#f0606e", purple:"#b87cf8", orange:"#f5894e",
  teal:"#3dd4c8", text:"#c8d2e8", muted:"#5a6380", white:"#eef2ff",
};

// ═══════════════════════════════════════════════════════════════════
//  PARAMETERS  (6 sliders)
// ═══════════════════════════════════════════════════════════════════
export const PARAMS7 = [
  { k:"H",       label:"H",  desc:"Inertia constant [s]",       min:1,    max:15,  step:0.5,  col:K.amber  },
  { k:"D",       label:"D",  desc:"Damping coefficient [p.u.]", min:0.5,  max:10,  step:0.5,  col:K.green  },
  { k:"Xs",      label:"Xs", desc:"Total reactance [p.u.]",     min:0.2,  max:2.0, step:0.05, col:K.orange },
  { k:"Pm",      label:"Pm", desc:"Mechanical power [p.u.]",    min:0.1,  max:1.3, step:0.05, col:K.blue   },
  { k:"Af",      label:"Af", desc:"Forcing amplitude [p.u.]",   min:0.01, max:0.3, step:0.01, col:K.red    },
  { k:"Omega_f", label:"Ωf", desc:"Forcing frequency [Hz]",     min:0.1,  max:5.0, step:0.05, col:K.purple },
];

export const DEFAULTS7 = {
  H:5.0, D:2.0, Xs:0.8, E_prime:1.05, V:1.0, Pm:0.8, f0:50.0,
  Af:0.05, Omega_f:1.0,
};

// ═══════════════════════════════════════════════════════════════════
//  TABS  (7 tabs)
// ═══════════════════════════════════════════════════════════════════
const TABS7 = [
  { id:"bode7",          label:"Bode",          glyph:"〜" },
  { id:"time-domain7",   label:"Time Domain",   glyph:"∿" },
  { id:"phase-portrait7",label:"Phase Portrait",glyph:"◐" },
  { id:"nyquist7",       label:"Nyquist",       glyph:"○" },
  { id:"bifurcation7",   label:"Bifurcation",   glyph:"⊕" },
  { id:"system7",        label:"System",        glyph:"Σ" },
  { id:"theory7",        label:"Theory",        glyph:"∂" },
];

// ═══════════════════════════════════════════════════════════════════
//  UTILITIES
// ═══════════════════════════════════════════════════════════════════
const f3 = v => (typeof v==="number"&&isFinite(v)) ? v.toFixed(3) : "—";
const f2 = v => (typeof v==="number"&&isFinite(v)) ? v.toFixed(2) : "—";
const f1 = v => (typeof v==="number"&&isFinite(v)) ? v.toFixed(1) : "—";
const lin = (v,d0,d1,r0,r1) => r0+(v-d0)/(d1-d0)*(r1-r0);

function svgPath(data, xFn, yFn, clip) {
  let d="";
  data.forEach((pt,i)=>{
    const x=xFn(pt,i), y=yFn(pt,i);
    if(!isFinite(x)||!isFinite(y)) return;
    if(clip&&(x<clip.x0||x>clip.x1||y<clip.y0||y>clip.y1)) return;
    d+=(d===""?"M":"L")+x.toFixed(2)+","+y.toFixed(2);
  });
  return d;
}

// ═══════════════════════════════════════════════════════════════════
//  MATH: equilibrium + linear analysis + frequency response
// ═══════════════════════════════════════════════════════════════════
function computeForced7(p) {
  const ws = 2 * Math.PI * p.f0;
  const Pmax = p.E_prime * p.V / p.Xs;
  if (p.Pm >= Pmax) return null;
  const delta0  = Math.asin(p.Pm / Pmax);
  const delta_u = Math.PI - delta0;
  const Ks   = Pmax * Math.cos(delta0);
  // Linearised A = [[0,1],[-wn2,-a]]
  const a     = p.D / (2 * p.H);              // 2ζωn  (= D/(2H))
  const wn2   = Ks * ws / (2 * p.H);          // ωn²
  const omega_n = Math.sqrt(wn2);
  const zeta    = a / (2 * omega_n);
  const sigma   = a / 2;                       // ζωn  (decay rate)
  const freq_Hz = omega_n / (2 * Math.PI);
  const omega_d = Math.sqrt(Math.max(0, wn2 - sigma*sigma));
  const c       = ws / (2 * p.H);             // gain factor (= 1/M)
  // H₂ norm: ‖H_ω/Pm‖₂ = c/√(2a)
  const H2norm  = c / Math.sqrt(2 * a);
  const Q       = omega_n / a;                 // quality factor
  // Steady-state amplitude at current Ωf
  const Omega_f  = 2 * Math.PI * p.Omega_f;
  const re_d     = wn2 - Omega_f * Omega_f;
  const im_d     = a * Omega_f;
  const denom2   = re_d*re_d + im_d*im_d;
  const amp_omega = denom2 > 0 ? c * Omega_f / Math.sqrt(denom2) : 0;
  const amp_delta = denom2 > 0 ? c / Math.sqrt(denom2) : 0;
  const peak_omega = amp_omega * p.Af;
  const peak_delta = amp_delta * p.Af;
  // Closed-form Gramians (diagonal: Wc12=Wo12=0)
  const Wc11 = sigma > 0 ? c*c / (4*sigma*wn2) : 0;
  const Wc22 = sigma > 0 ? c*c / (4*sigma)     : 0;
  const Wo11 = sigma > 0 ? 1   / (4*sigma*wn2) : 0;
  const Wo22 = sigma > 0 ? 1   / (4*sigma)     : 0;
  // H∞ norm of H_δ (peak of |H_δ(jΩ)|): c/(a·ωd)
  const Hinf_delta = omega_d > 0 ? c / (a * omega_d) : Infinity;
  return {
    ws, Pmax, delta0, delta_u, Ks, a, wn2, omega_n, zeta, sigma,
    freq_Hz, omega_d, c, H2norm, Q, Omega_f,
    amp_omega, amp_delta, peak_omega, peak_delta,
    Wc11, Wc22, Wo11, Wo22, Hinf_delta, stable: true,
  };
}

// ─── ODE ────────────────────────────────────────────────────────────
function forcedSmibOde(t, x, p, omega_f) {
  const [delta, domega] = x;
  const ws   = 2 * Math.PI * p.f0;
  const Pmax = p.E_prime * p.V / p.Xs;
  const Pe   = Pmax * Math.sin(delta);
  const ddelta   = domega;
  const ddomega  = (ws/(2*p.H))*(p.Pm + p.Af*Math.sin(omega_f*t) - Pe - p.D*domega/ws);
  return [ddelta, ddomega];
}

function rk4Step7(f, t, x, dt, ...args) {
  const add = (a,b,s) => a.map((v,i)=>v+s*b[i]);
  const k1 = f(t,       x,              ...args);
  const k2 = f(t+dt/2,  add(x,k1,dt/2),...args);
  const k3 = f(t+dt/2,  add(x,k2,dt/2),...args);
  const k4 = f(t+dt,    add(x,k3,dt),  ...args);
  return x.map((v,i)=>v+dt/6*(k1[i]+2*k2[i]+2*k3[i]+k4[i]));
}

function simulateForced7(p, sys, tEnd=25, dt=0.01) {
  const omega_f = sys.Omega_f;
  let x = [sys.delta0 + 0.05, 0];
  const records = [];
  const steps = Math.round(tEnd / dt);
  for (let i = 0; i <= steps; i++) {
    if (i % 3 === 0) records.push({ t:i*dt, delta:x[0], domega:x[1] });
    if (i < steps) x = rk4Step7(forcedSmibOde, i*dt, x, dt, p, omega_f);
  }
  return records;
}

function simulateFree7(p, sys, tEnd=25, dt=0.01) {
  const p0 = { ...p, Af: 0 };
  let x = [sys.delta0 + 0.05, 0];
  const records = [];
  const steps = Math.round(tEnd / dt);
  for (let i = 0; i <= steps; i++) {
    if (i % 3 === 0) records.push({ t:i*dt, delta:x[0], domega:x[1] });
    if (i < steps) x = rk4Step7(forcedSmibOde, i*dt, x, dt, p0, 0);
  }
  return records;
}

// ─── Analytical frequency sweep ────────────────────────────────────
function freqSweep7(sys, nPts=250) {
  const results = [];
  const f_min=0.02, f_max=12;
  for (let i=0; i<=nPts; i++) {
    const f_Hz  = f_min * Math.exp(Math.log(f_max/f_min)*i/nPts);
    const Omega = 2*Math.PI*f_Hz;
    const re_d  = sys.wn2 - Omega*Omega;
    const im_d  = sys.a * Omega;
    const denom2 = re_d*re_d + im_d*im_d;
    const mag_omega = sys.c * Omega / Math.sqrt(denom2);
    const phase_deg = Math.atan2(re_d, im_d)*180/Math.PI; // 90°→0°→-90°
    results.push({ f_Hz, Omega, mag_omega, mag_dB:20*Math.log10(mag_omega), phase_deg });
  }
  return results;
}

// ─── Nyquist curve of H_δ(jΩ), Ω ≥ 0 ────────────────────────────────
function nyquistCurve7(sys, nPts=400) {
  const pts = [];
  for (let i=0; i<=nPts; i++) {
    const Omega = 0.005 * Math.exp(Math.log(5000/0.005)*i/nPts);
    const re_d  = sys.wn2 - Omega*Omega;
    const im_d  = sys.a * Omega;
    const denom2 = re_d*re_d + im_d*im_d;
    // H_delta(jOmega) = c / (re_d + j*im_d)
    pts.push({ Omega, re: sys.c*re_d/denom2, im: -sys.c*im_d/denom2 });
  }
  return pts;
}

// === COMPONENTS APPENDED BELOW ===
