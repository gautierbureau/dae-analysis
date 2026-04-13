import { useState, useMemo } from "react";
import Eq from '../components/Eq.jsx';
import TaxonomyPage from './ps/TaxonomyPage.jsx';
import Ch2 from './ps/Ch2.jsx';
import Ch3 from './ps/Ch3.jsx';
import Ch4 from './ps/Ch4.jsx';
import Ch5 from './ps/Ch5.jsx';
import Ch6 from './ps/Ch6.jsx';
import Ch7 from './ps/Ch7.jsx';
import Ch8 from './ps/Ch8.jsx';

// ═══════════════════════════════════════════════════════════════════
//  PALETTE
// ═══════════════════════════════════════════════════════════════════
const K = {
  bg:     "#090b10", surf:   "#0f1219", card:   "#141720",
  border: "#1c2030", grid:   "#161b28", dim:    "#1e243a",
  blue:   "#5b9cf6", amber:  "#f0c040", green:  "#4dde90",
  red:    "#f0606e", purple: "#b87cf8", orange: "#f5894e",
  teal:   "#3dd4c8",
  text:   "#c8d2e8", muted:  "#5a6380", white:  "#eef2ff",
};

// ═══════════════════════════════════════════════════════════════════
//  STATICS
// ═══════════════════════════════════════════════════════════════════
const PARAMS = [
  { k:"H",       label:"H",  desc:"Inertia constant [s]",       min:1,   max:15,  step:0.5,  col:K.amber  },
  { k:"D",       label:"D",  desc:"Damping coefficient [p.u.]", min:0,   max:10,  step:0.5,  col:K.green  },
  { k:"Xs",      label:"Xs", desc:"Total reactance [p.u.]",     min:0.2, max:2.0, step:0.05, col:K.orange },
  { k:"E_prime", label:"E'", desc:"Internal voltage [p.u.]",    min:0.8, max:1.4, step:0.05, col:K.purple },
  { k:"Pm",      label:"Pm", desc:"Mechanical power [p.u.]",    min:0.1, max:1.3, step:0.05, col:K.red    },
];

const DEFAULTS = { H:5.0, D:2.0, Xs:0.8, E_prime:1.05, V:1.0, Pm:0.8, f0:50.0 };

const TABS = [
  { id:"phase-portrait", label:"Phase Portrait",    glyph:"◐" },
  { id:"power-angle",    label:"Power-Angle Curve", glyph:"〜" },
  { id:"pole-map",       label:"Pole Map",           glyph:"×"  },
  { id:"time-domain",    label:"Time Domain",        glyph:"∿"  },
  { id:"bifurcation",    label:"Bifurcation",        glyph:"⊕"  },
  { id:"system",         label:"System",             glyph:"Σ"  },
  { id:"control",        label:"Control",            glyph:"⚙"  },
  { id:"theory",         label:"Theory",             glyph:"§"  },
];

// All chapters with prerequisite locking
const CHAPTERS = [
  { id:'ch0', label:'Ch.0 — Mode Atlas',             short:'Mode Atlas',       prereq:[]        },
  { id:'ch1', label:'Ch.1 — 2nd Order Classical',   short:'SMIB 2nd',        prereq:[]        },
  { id:'ch2', label:'Ch.2 — 3rd Order Flux Decay',  short:'Flux Decay',      prereq:['ch1']   },
  { id:'ch3', label:'Ch.3 — 6th Order Salient Pole',short:'6th Order',       prereq:['ch2']   },
  { id:'ch4', label:'Ch.4 — TGOV1 Governor',        short:'Governor',        prereq:['ch1']   },
  { id:'ch5', label:'Ch.5 — SEXS Exciter/AVR',      short:'Exciter/AVR',     prereq:['ch3']   },
  { id:'ch6', label:'Ch.6 — Lead-Lag PSS',           short:'PSS',             prereq:['ch5']   },
  { id:'ch7', label:'Ch.7 — Forced Oscillations',   short:'Forced Osc.',     prereq:['ch1']   },
  { id:'ch8', label:'Ch.8 — Multi-Machine',         short:'Multi-Machine',   prereq:['ch1']   },
];

// ═══════════════════════════════════════════════════════════════════
//  SMIB MATH
// ═══════════════════════════════════════════════════════════════════
function computeSmib({ H, D, Xs, E_prime, V, Pm, f0 }) {
  const omega_s = 2 * Math.PI * f0;
  const M       = 2 * H / omega_s;
  const Pmax    = E_prime * V / Xs;
  if (Pm >= Pmax) return null;
  const delta0  = Math.asin(Pm / Pmax);
  const delta_u = Math.PI - delta0;
  const Ks      = (E_prime * V / Xs) * Math.cos(delta0);
  const sigma   = D / (2 * M);
  const omega_n = Math.sqrt(Ks / M);
  const zeta    = D / (2 * Math.sqrt(Ks * M));
  const disc    = Ks / M - sigma * sigma;
  const lambda_re = -sigma;
  const lambda_im = disc >= 0 ? Math.sqrt(disc) : 0;
  const freq_Hz   = omega_n / (2 * Math.PI);
  const tau       = sigma > 0 ? 1 / sigma : Infinity;
  return {
    omega_s, M, Pmax, delta0, delta_u, Ks,
    sigma, lambda_re, lambda_im, omega_n, zeta, freq_Hz, tau,
    stable: lambda_re < 0,
  };
}

// ═══════════════════════════════════════════════════════════════════
//  RK4 SIMULATION
// ═══════════════════════════════════════════════════════════════════
function rk4Step(f, t, x, dt) {
  const k1 = f(t, x);
  const k2 = f(t + dt / 2, x.map((v, i) => v + dt / 2 * k1[i]));
  const k3 = f(t + dt / 2, x.map((v, i) => v + dt / 2 * k2[i]));
  const k4 = f(t + dt,     x.map((v, i) => v + dt       * k3[i]));
  return x.map((v, i) => v + (dt / 6) * (k1[i] + 2*k2[i] + 2*k3[i] + k4[i]));
}

function simulateFault({ H, D, Xs, E_prime, V, Pm, f0 }, delta0,
                        clearTime = 0.1, tEnd = 6.0, dt = 0.01) {
  const omega_s = 2 * Math.PI * f0;
  const pts = [];
  let x = [delta0, 0];
  let t = 0, step = 0;
  const ode = (t, x) => {
    const [delta, domega] = x;
    const Xs_eff = t < clearTime ? 1e9 : Xs;
    const Pe = (E_prime * V / Xs_eff) * Math.sin(delta);
    return [
      domega,
      (omega_s / (2 * H)) * (Pm - Pe - D * domega / omega_s),
    ];
  };
  while (t <= tEnd + dt / 2) {
    if (step % 2 === 0) pts.push({ t, delta: x[0], domega: x[1] });
    x = rk4Step(ode, t, x, dt);
    t += dt; step++;
  }
  return pts;
}

// ═══════════════════════════════════════════════════════════════════
//  SVG HELPERS
// ═══════════════════════════════════════════════════════════════════
const lin = (v, d0, d1, r0, r1) =>
  r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);

function svgPath(data, xFn, yFn, clip) {
  const [lo, hi] = clip || [-1e9, 1e9];
  let d = "", on = false;
  for (const pt of data) {
    const x = xFn(pt), y = yFn(pt);
    if (!isFinite(x) || !isFinite(y) || y < lo - 6 || y > hi + 6) {
      on = false; continue;
    }
    d += on
      ? `L${x.toFixed(1)} ${y.toFixed(1)}`
      : `M${x.toFixed(1)} ${y.toFixed(1)}`;
    on = true;
  }
  return d || null;
}

function niceStep(rng) {
  const p = Math.pow(10, Math.floor(Math.log10(Math.abs(rng) || 1)));
  const m = rng / p;
  return m < 2 ? p : m < 5 ? 2 * p : 5 * p;
}

const f3 = v => (!isFinite(v) || isNaN(v) ? "—" : v.toFixed(3));
const f2 = v => (!isFinite(v) || isNaN(v) ? "—" : v.toFixed(2));
const f1 = v => (!isFinite(v) || isNaN(v) ? "—" : v.toFixed(1));

// ═══════════════════════════════════════════════════════════════════
//  BDF1 DEMO HELPERS  (Appendix A — didactic Newton solver)
// ═══════════════════════════════════════════════════════════════════

// Solve 3×3 linear system J·x = b using Cramer's rule
function solve3x3(J, b) {
  const [[a00,a01,a02],[a10,a11,a12],[a20,a21,a22]] = J;
  const [b0,b1,b2] = b;
  const det = a00*(a11*a22-a12*a21) - a01*(a10*a22-a12*a20) + a02*(a10*a21-a11*a20);
  if (Math.abs(det) < 1e-14) return [0, 0, 0];
  return [
    (b0*(a11*a22-a12*a21) - a01*(b1*a22-a12*b2) + a02*(b1*a21-a11*b2)) / det,
    (a00*(b1*a22-a12*b2) - b0*(a10*a22-a12*a20) + a02*(a10*b2-b1*a20)) / det,
    (a00*(a11*b2-b1*a21) - a01*(a10*b2-b1*a20) + b0*(a10*a21-a11*a20)) / det,
  ];
}

// BDF1-Newton DAE solver: x = [δ, Δω, Pe]
// Returns { pts: [{t, delta, domega}], iterCounts: [int] }
function simulateBdf1Demo(params, delta0, h, clearTime, tEnd) {
  const { H, D, Xs, E_prime, V, Pm, f0 } = params;
  const omega_s = 2 * Math.PI * f0;
  const pts = [], iterCounts = [];
  let delta = delta0, domega = 0;
  let Pe = (E_prime * V / Xs) * Math.sin(delta0);
  let t = 0;
  while (t <= tEnd + h * 0.5) {
    pts.push({ t, delta, domega });
    const Xs_eff = t < clearTime ? 1e9 : Xs;
    const dn = delta, dwn = domega;
    let x = [delta, domega, Pe];
    let niters = 0;
    for (let iter = 0; iter < 25; iter++) {
      niters++;
      const [di, dw, pe] = x;
      const F = [
        (di - dn) / h - dw,
        (dw - dwn) / h - (omega_s / (2 * H)) * (Pm - pe - D * dw / omega_s),
        pe - (E_prime * V / Xs_eff) * Math.sin(di),
      ];
      const norm = Math.sqrt(F[0] ** 2 + F[1] ** 2 + F[2] ** 2);
      if (norm < 1e-10) break;
      const Jac = [
        [1 / h,  -1,  0],
        [0,  1 / h + D / (2 * H),  omega_s / (2 * H)],
        [-(E_prime * V / Xs_eff) * Math.cos(di),  0,  1],
      ];
      const dx = solve3x3(Jac, F);
      x = [x[0] - dx[0], x[1] - dx[1], x[2] - dx[2]];
      if (!isFinite(x[0])) break;
    }
    iterCounts.push(niters);
    [delta, domega, Pe] = x;
    t += h;
    if (!isFinite(delta) || Math.abs(delta) > 25 || Math.abs(domega) > 300) break;
  }
  return { pts, iterCounts };
}

// RK4 simulation with variable step h (marks divergence with a NaN sentinel)
function rk4DemoH(params, delta0, h, clearTime, tEnd) {
  const { H, D, Xs, E_prime, V, Pm, f0 } = params;
  const omega_s = 2 * Math.PI * f0;
  const pts = [];
  let x = [delta0, 0];
  let t = 0;
  const ode = (t, x) => {
    const Xs_eff = t < clearTime ? 1e9 : Xs;
    const Pe = (E_prime * V / Xs_eff) * Math.sin(x[0]);
    return [x[1], (omega_s / (2 * H)) * (Pm - Pe - D * x[1] / omega_s)];
  };
  while (t <= tEnd + h * 0.5) {
    pts.push({ t, delta: x[0], domega: x[1] });
    x = rk4Step(ode, t, x, h);
    t += h;
    if (!isFinite(x[0]) || Math.abs(x[0]) > 25 || Math.abs(x[1]) > 300) {
      pts.push({ t, delta: NaN, domega: NaN }); // divergence sentinel
      break;
    }
  }
  return pts;
}

// RK4 fault simulation with state-feedback control (Appendix B — pole placement)
// u = -(k1*(δ−δ0) + k2*Δω), applied as ΔPm after fault clears
function simulateFaultControlled(params, sys, k1, k2, clearTime, tEnd, dt) {
  const { H, D, Xs, E_prime, V, Pm, f0 } = params;
  const omega_s = 2 * Math.PI * f0;
  const pts = [];
  let x = [sys.delta0, 0];
  let t = 0, step = 0;
  const ode = (t, x) => {
    const [delta, domega] = x;
    const Xs_eff = t < clearTime ? 1e9 : Xs;
    const Pe = (E_prime * V / Xs_eff) * Math.sin(delta);
    const u = t >= clearTime ? -(k1 * (delta - sys.delta0) + k2 * domega) : 0;
    return [
      domega,
      (omega_s / (2 * H)) * (Pm + u - Pe - D * domega / omega_s),
    ];
  };
  while (t <= tEnd + dt / 2) {
    if (step % 2 === 0) pts.push({ t, delta: x[0], domega: x[1] });
    x = rk4Step(ode, t, x, dt);
    t += dt; step++;
    if (!isFinite(x[0]) || Math.abs(x[0]) > 12 || Math.abs(x[1]) > 150) break;
  }
  return pts;
}

// Observer-based output-feedback simulation (Appendix B.3/B.4)
// Plant driven by u = -K*x̂; observer tracks true y=Δω (C=[0,1])
// Returns pts: { t, delta, domega, dHat, oHat }
function simulateFaultObserver(params, sys, k1, k2, l1, l2, clearTime, tEnd, dt) {
  const { H, D, Xs, E_prime, V, Pm, f0 } = params;
  const omega_s = 2 * Math.PI * f0;
  const M = 2 * H / omega_s;
  const pts = [];
  // [delta, domega, deltaHat, domegaHat]
  let s = [sys.delta0, 0, sys.delta0 * 0.5, 0]; // start observer offset to show convergence
  let t = 0, step = 0;
  while (t <= tEnd + dt / 2) {
    const [del, dom, dh, oh] = s;
    if (step % 2 === 0) pts.push({ t, delta: del, domega: dom, dHat: dh, oHat: oh });
    const Xs_eff = t < clearTime ? 1e9 : Xs;
    const Pe = (E_prime * V / Xs_eff) * Math.sin(del);
    const u  = t >= clearTime ? -(k1 * (dh - sys.delta0) + k2 * oh) : 0;
    // Plant derivatives
    const ddel = dom;
    const ddom = (omega_s / (2 * H)) * (Pm + u - Pe - D * dom / omega_s);
    // Observer derivatives (innovation = y - C*x̂ = dom - oh, since C=[0,1])
    const Ks = sys.Ks;
    const innov = dom - oh;
    const ddh  = oh + l1 * innov;
    const doh  = -(Ks / M) * dh - (D / M) * oh + (omega_s / (2 * H)) * (Pm + u) + l2 * innov;
    // Forward Euler for combined system
    s = [del + dt*ddel, dom + dt*ddom, dh + dt*ddh, oh + dt*doh];
    t += dt; step++;
    if (!isFinite(s[0]) || Math.abs(s[0]) > 12 || Math.abs(s[1]) > 150) break;
  }
  return pts;
}

// ═══════════════════════════════════════════════════════════════════
//  PHASE PORTRAIT
// ═══════════════════════════════════════════════════════════════════
function PhasePortraitPlot({ sys, params }) {
  if (!sys) return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:"100%", color:K.red, fontSize:13 }}>
      No equilibrium — reduce Pm or increase E′·V/Xs
    </div>
  );
  const W = 720, SH = 460;
  const ml = 70, mr = 24, mt = 20, mb = 48;
  const pw = W - ml - mr, ph = SH - mt - mb;
  const { delta0, delta_u, omega_n, M } = sys;
  const { H, D, Xs, E_prime, V, Pm, f0 } = params;
  const omega_s = 2 * Math.PI * f0;

  const ode = (_, x) => {
    const Pe = (E_prime * V / Xs) * Math.sin(x[0]);
    return [x[1], (omega_s / (2*H)) * (Pm - Pe - D * x[1] / omega_s)];
  };

  const dLo = -0.15, dHi = Math.PI + 0.15;
  const wMax = Math.max(omega_n * 3, 1.5);
  const Xp = d => ml + (d - dLo) / (dHi - dLo) * pw;
  const Yp = w => mt + (wMax - w) / (2 * wMax) * ph;

  // Vector field (short arrow segments)
  const VNX = 15, VNY = 11;
  const arrows = [];
  const sc = 0.024 * pw / (dHi - dLo);
  for (let i = 0; i < VNX; i++) {
    for (let j = 0; j < VNY; j++) {
      const d = dLo + (i + 0.5) * (dHi - dLo) / VNX;
      const w = -wMax + (j + 0.5) * 2 * wMax / VNY;
      const [fd, fw] = ode(0, [d, w]);
      const mag = Math.hypot(fd, fw) || 1;
      const dx = (fd / mag) * sc;
      const dy = -(fw / mag) * sc * ph / (2 * wMax);
      arrows.push({ x: Xp(d), y: Yp(w), dx, dy });
    }
  }

  // 6 trajectories from spread ICs
  const ICs = [
    [delta0 + 0.4, 0], [delta0 - 0.4, 0],
    [delta0, omega_n * 0.4], [delta0, -omega_n * 0.4],
    [delta0 + 0.7, omega_n * 0.25], [delta0 - 0.6, -omega_n * 0.3],
  ];
  const trajectories = ICs.map(ic => {
    const pts = []; let x = [...ic], t = 0;
    for (let s = 0; s < 500; s++) {
      pts.push({ d: x[0], w: x[1] });
      x = rk4Step(ode, t, x, 0.04); t += 0.04;
      if (Math.abs(x[1]) > wMax * 2.5 || x[0] < dLo - 1 || x[0] > dHi + 1) break;
    }
    return { pts, escaped: Math.abs(x[0] - delta0) > 1.4 };
  });

  // Separatrix — stable manifold of saddle via backward integration
  const Ks_u = (E_prime * V / Xs) * Math.cos(delta_u);
  const bS = D / M, cS = Ks_u / M;
  const discS = bS * bS - 4 * cS;
  const lamNeg = discS > 0 ? (-bS - Math.sqrt(discS)) / 2 : -bS;
  const evMag = Math.hypot(1, lamNeg) || 1;
  const eps = 0.07;
  const separatrices = [
    [delta_u + eps / evMag, lamNeg * eps / evMag],
    [delta_u - eps / evMag, -lamNeg * eps / evMag],
  ].map(ic => {
    const pts = []; let x = [...ic], t = 0;
    for (let s = 0; s < 600; s++) {
      pts.push({ d: x[0], w: x[1] });
      x = rk4Step(ode, t, x, -0.04); t -= 0.04; // backward
      if (x[0] < dLo - 1 || x[0] > dHi + 1 || Math.abs(x[1]) > wMax * 2.5) break;
    }
    return pts;
  });

  const fault = simulateFault(params, delta0, 0.1, 4.0, 0.02);
  const clipId = "ppclip";

  return (
    <div style={{ overflow:"auto", height:"100%", display:"flex",
      justifyContent:"center", padding:"10px 0" }}>
      <svg viewBox={`0 0 ${W} ${SH}`} style={{ width:W, height:SH, maxWidth:"100%" }}>
        <defs>
          <clipPath id={clipId}>
            <rect x={ml} y={mt} width={pw} height={ph} />
          </clipPath>
        </defs>
        <rect x={ml} y={mt} width={pw} height={ph} fill={K.grid} />
        {[0,30,60,90,120,150,180].map(deg => {
          const x = Xp(deg * Math.PI / 180);
          return x > ml && x < ml+pw
            ? <line key={deg} x1={x} y1={mt} x2={x} y2={mt+ph} stroke={K.border} strokeWidth={0.5} />
            : null;
        })}
        {[-wMax*0.5, 0, wMax*0.5].map(w => (
          <line key={w} x1={ml} y1={Yp(w)} x2={ml+pw} y2={Yp(w)}
            stroke={w===0 ? `${K.muted}80` : K.border}
            strokeWidth={w===0 ? 1 : 0.5} strokeDasharray={w===0 ? undefined : "3,3"} />
        ))}
        <g clipPath={`url(#${clipId})`}>
          {arrows.map(({ x, y, dx, dy }, i) => (
            <line key={i} x1={x-dx/2} y1={y-dy/2} x2={x+dx/2} y2={y+dy/2}
              stroke={K.dim} strokeWidth={1.1} strokeOpacity={0.9} />
          ))}
          {separatrices.map((pts, i) => {
            const p = svgPath(pts, q => Xp(q.d), q => Yp(q.w), [mt, mt+ph]);
            return p ? <path key={i} d={p} fill="none" stroke={K.red}
              strokeWidth={1.5} strokeDasharray="5,3" opacity={0.85} /> : null;
          })}
          {trajectories.map(({ pts, escaped }, i) => {
            const p = svgPath(pts, q => Xp(q.d), q => Yp(q.w), [mt, mt+ph]);
            return p ? <path key={i} d={p} fill="none"
              stroke={escaped ? K.amber : K.blue} strokeWidth={1.2} opacity={0.75} /> : null;
          })}
          {(() => {
            const p = svgPath(fault, q => Xp(q.delta), q => Yp(q.domega), [mt, mt+ph]);
            return p ? <path d={p} fill="none" stroke={K.orange} strokeWidth={2} opacity={0.9} /> : null;
          })()}
        </g>
        <rect x={ml} y={mt} width={pw} height={ph} fill="none" stroke={K.border} strokeWidth={1} />
        {[0,30,60,90,120,150,180].map(deg => {
          const x = Xp(deg * Math.PI / 180);
          return x >= ml-1 && x <= ml+pw+1 ? (
            <g key={deg}>
              <line x1={x} y1={mt+ph} x2={x} y2={mt+ph+4} stroke={K.muted} strokeWidth={1} />
              <text x={x} y={mt+ph+14} textAnchor="middle" fill={K.muted} fontSize={9}>{deg}°</text>
            </g>
          ) : null;
        })}
        {[-wMax*0.5, 0, wMax*0.5].map(w => (
          <g key={w}>
            <line x1={ml-4} y1={Yp(w)} x2={ml} y2={Yp(w)} stroke={K.muted} strokeWidth={1} />
            <text x={ml-7} y={Yp(w)+3.5} textAnchor="end" fill={K.muted} fontSize={9}>{f2(w)}</text>
          </g>
        ))}
        <circle cx={Xp(delta0)} cy={Yp(0)} r={6} fill={K.green} stroke={K.bg} strokeWidth={1.5} />
        <text x={Xp(delta0)+9} y={Yp(0)+4} fill={K.green} fontSize={9}>δ₀={f1(delta0*180/Math.PI)}°</text>
        <circle cx={Xp(delta_u)} cy={Yp(0)} r={6} fill={K.bg} stroke={K.red} strokeWidth={2} />
        <text x={Xp(delta_u)-9} y={Yp(0)-8} fill={K.red} fontSize={9} textAnchor="end">δu={f1(delta_u*180/Math.PI)}°</text>
        <text x={ml+pw/2} y={SH-8} textAnchor="middle" fill={K.muted} fontSize={10}>Rotor angle δ [degrees]</text>
        <text x={14} y={mt+ph/2} textAnchor="middle" fill={K.muted} fontSize={10}
          transform={`rotate(-90,14,${mt+ph/2})`}>Δω [rad/s]</text>
        {[{col:K.blue,dash:undefined,lbl:"Stable traj."},
          {col:K.amber,dash:undefined,lbl:"Unstable traj."},
          {col:K.red,dash:"5,2",lbl:"Separatrix"},
          {col:K.orange,dash:undefined,lbl:"Fault (tcl=0.1 s)"}
        ].map(({col,dash,lbl},i) => (
          <g key={i} transform={`translate(${ml+pw-126},${mt+12+i*16})`}>
            <line x1={0} y1={6} x2={16} y2={6} stroke={col} strokeWidth={1.5} strokeDasharray={dash} />
            <text x={20} y={9.5} fill={K.muted} fontSize={8.5}>{lbl}</text>
          </g>
        ))}
      </svg>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  BIFURCATION (saddle-node: Pm → Pmax)
// ═══════════════════════════════════════════════════════════════════
function BifurcationPlot({ sys, params }) {
  const { H, D, Xs, E_prime, V, Pm, f0 } = params;
  const Pmax = E_prime * V / Xs;
  const N = 200;
  const data = Array.from({ length: N }, (_, i) => {
    const pm = Pmax * (i + 0.5) / N * 0.999;
    const s  = computeSmib({ H, D, Xs, E_prime, V, Pm: pm, f0 });
    if (!s) return null;
    return { pm, d0: s.delta0 * 180 / Math.PI, du: s.delta_u * 180 / Math.PI,
             wn: s.omega_n, z: s.zeta };
  }).filter(Boolean);

  const W = 720, TH = 220, BH = 190;
  const ml = 60, mr = 20, mt = 18, mb = 36;
  const pw = W - ml - mr, pht = TH - mt - 14, phb = BH - 14 - mb;
  const pmLo = 0, pmHi = Pmax * 1.01;
  const Xp = pm => ml + (pm - pmLo) / (pmHi - pmLo) * pw;
  const Yt  = deg => mt + (1 - deg / 180) * pht;
  const maxWn = data.length ? Math.max(...data.map(d => d.wn)) * 1.05 : 2;
  const maxZ  = Math.max(data.length ? Math.max(...data.map(d => Math.min(d.z, 3))) : 1, 0.5) * 1.1;
  const Yb1 = w => TH + 14 + (1 - w / maxWn) * phb;
  const Yb2 = z => TH + 14 + (1 - Math.min(z, maxZ) / maxZ) * phb;
  const d0Path = svgPath(data, d => Xp(d.pm), d => Yt(d.d0), [mt, mt+pht]);
  const duPath = svgPath(data, d => Xp(d.pm), d => Yt(d.du), [mt, mt+pht]);
  const wnPath = svgPath(data, d => Xp(d.pm), d => Yb1(d.wn), [TH+14, TH+14+phb]);
  const ztPath = svgPath(data, d => Xp(d.pm), d => Yb2(d.z),  [TH+14, TH+14+phb]);
  const xPm = Xp(Pm), xSN = Xp(Pmax);
  const SH = TH + BH;

  return (
    <div style={{ overflow:"auto", height:"100%", display:"flex",
      justifyContent:"center", padding:"10px 0" }}>
      <svg viewBox={`0 0 ${W} ${SH}`} style={{ width:W, height:SH, maxWidth:"100%" }}>
        {/* ── Top panel: δ0 and δu vs Pm ── */}
        <rect x={ml} y={mt} width={pw} height={pht} fill={K.grid} />
        {[30,60,90,120,150].map(d => (
          <line key={d} x1={ml} y1={Yt(d)} x2={ml+pw} y2={Yt(d)} stroke={K.border} strokeWidth={0.5} />
        ))}
        <line x1={ml} y1={Yt(90)} x2={ml+pw} y2={Yt(90)}
          stroke={K.muted} strokeWidth={0.6} strokeDasharray="4,3" />
        {d0Path && <path d={d0Path} fill="none" stroke={K.blue} strokeWidth={2} />}
        {duPath && <path d={duPath} fill="none" stroke={K.red} strokeWidth={2} strokeDasharray="6,3" />}
        <circle cx={xSN} cy={Yt(90)} r={5} fill={K.red} opacity={0.85} />
        <text x={xSN-6} y={Yt(90)-7} fill={K.red} fontSize={8} textAnchor="end">saddle-node</text>
        <line x1={xPm} y1={mt} x2={xPm} y2={mt+pht} stroke={K.orange} strokeWidth={1.5} strokeDasharray="4,2" />
        <text x={xPm+3} y={mt+10} fill={K.orange} fontSize={8}>Pm={f2(Pm)}</text>
        <rect x={ml} y={mt} width={pw} height={pht} fill="none" stroke={K.border} />
        {[0,30,60,90,120,150,180].map(d => (
          <g key={d}>
            <line x1={ml-3} y1={Yt(d)} x2={ml} y2={Yt(d)} stroke={K.muted} strokeWidth={1} />
            <text x={ml-5} y={Yt(d)+3.5} textAnchor="end" fill={K.muted} fontSize={8.5}>{d}°</text>
          </g>
        ))}
        <text x={14} y={mt+pht/2} textAnchor="middle" fill={K.muted} fontSize={9}
          transform={`rotate(-90,14,${mt+pht/2})`}>Angle [deg]</text>
        <line x1={ml+pw-100} y1={mt+10} x2={ml+pw-84} y2={mt+10} stroke={K.blue} strokeWidth={2} />
        <text x={ml+pw-80} y={mt+13} fill={K.muted} fontSize={8}>δ₀ stable eq.</text>
        <line x1={ml+pw-100} y1={mt+22} x2={ml+pw-84} y2={mt+22} stroke={K.red} strokeWidth={2} strokeDasharray="5,2" />
        <text x={ml+pw-80} y={mt+25} fill={K.muted} fontSize={8}>δu saddle pt.</text>

        {/* ── Bottom panel: ωn and ζ vs Pm ── */}
        <rect x={ml} y={TH+14} width={pw} height={phb} fill={K.grid} />
        {[0.25,0.5,0.75,1.0].map(fr => (
          <line key={fr} x1={ml} y1={Yb1(maxWn*fr)} x2={ml+pw} y2={Yb1(maxWn*fr)}
            stroke={K.border} strokeWidth={0.5} />
        ))}
        {wnPath && <path d={wnPath} fill="none" stroke={K.amber} strokeWidth={2} />}
        {ztPath && <path d={ztPath} fill="none" stroke={K.green} strokeWidth={2} strokeDasharray="4,2" />}
        <line x1={xPm} y1={TH+14} x2={xPm} y2={TH+14+phb}
          stroke={K.orange} strokeWidth={1.5} strokeDasharray="4,2" />
        <rect x={ml} y={TH+14} width={pw} height={phb} fill="none" stroke={K.border} />
        {[0.25,0.5,0.75,1.0].map(fr => (
          <g key={fr}>
            <line x1={ml-3} y1={Yb1(maxWn*fr)} x2={ml} y2={Yb1(maxWn*fr)} stroke={K.muted} strokeWidth={1} />
            <text x={ml-5} y={Yb1(maxWn*fr)+3.5} textAnchor="end" fill={K.amber} fontSize={8}>
              {f2(maxWn*fr)}
            </text>
          </g>
        ))}
        <text x={14} y={TH+14+phb/2} textAnchor="middle" fill={K.amber} fontSize={9}
          transform={`rotate(-90,14,${TH+14+phb/2})`}>ωn [r/s]</text>
        <line x1={ml+pw-100} y1={TH+20} x2={ml+pw-84} y2={TH+20} stroke={K.amber} strokeWidth={2} />
        <text x={ml+pw-80} y={TH+23} fill={K.muted} fontSize={8}>ωn (rad/s)</text>
        <line x1={ml+pw-100} y1={TH+32} x2={ml+pw-84} y2={TH+32} stroke={K.green} strokeWidth={2} strokeDasharray="4,2" />
        <text x={ml+pw-80} y={TH+35} fill={K.muted} fontSize={8}>ζ (right axis)</text>
        {/* ζ right-axis ticks */}
        {[0.25,0.5,0.75,1.0].map(fr => (
          <g key={fr}>
            <line x1={ml+pw} y1={Yb2(maxZ*fr)} x2={ml+pw+3} y2={Yb2(maxZ*fr)} stroke={K.muted} strokeWidth={1} />
            <text x={ml+pw+5} y={Yb2(maxZ*fr)+3.5} fill={K.green} fontSize={8}>{f2(maxZ*fr)}</text>
          </g>
        ))}
        {/* Shared X-axis */}
        {[0,0.2,0.4,0.6,0.8,1.0].map(fr => {
          const pm = Pmax * fr, x = Xp(pm);
          return (
            <g key={fr}>
              <line x1={x} y1={SH-mb} x2={x} y2={SH-mb+4} stroke={K.muted} strokeWidth={1} />
              <text x={x} y={SH-mb+14} textAnchor="middle" fill={K.muted} fontSize={9}>{f2(pm)}</text>
              <line x1={x} y1={mt} x2={x} y2={mt+pht} stroke={K.border} strokeWidth={0.3} />
              <line x1={x} y1={TH+14} x2={x} y2={TH+14+phb} stroke={K.border} strokeWidth={0.3} />
            </g>
          );
        })}
        <text x={ml+pw/2} y={SH-4} textAnchor="middle" fill={K.muted} fontSize={10}>
          Mechanical power Pm [p.u.]
        </text>
        <text x={xSN+4} y={TH+14+phb-6} fill={K.red} fontSize={8}>← Pmax={f2(Pmax)}</text>
      </svg>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  SYSTEM TAB
// ═══════════════════════════════════════════════════════════════════
function SystemPanel({ sys, params }) {
  if (!sys) return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:"100%", color:K.red, fontSize:13 }}>
      No equilibrium — reduce Pm or increase E′·V/Xs
    </div>
  );
  const { H, D, Xs, E_prime, V, Pm, f0 } = params;
  const { omega_s, M, Ks, omega_n, zeta, lambda_re, lambda_im, freq_Hz, tau, Pmax, delta0, delta_u } = sys;

  // A, B, C matrices
  const A21 = -Ks / M, A22 = -D / M;
  const B2  = omega_s / (2 * H);
  const AB1 = 1 * B2, AB2 = A22 * B2; // A*B: col 1 of Mc = B = [0, B2], col 2 = AB = [A12*B2, A22*B2]
  const CA1 = A21, CA2 = A22;          // CA = [0,1]*A = [A21, A22] = [-Ks/M, -D/M]
  const detMc = Math.abs(B2 * AB1);    // = (ωs/2H)²
  const detOc = Math.abs(Ks / M);      // = Ks/M

  // H₂ norm: H(s)=(ωs/2H)·s/(s²+(D/M)s+Ks/M) → ‖H‖₂ = n1/√(2·D/M)
  const n1 = omega_s / (2 * H), a1 = D / M;
  const H2 = a1 > 1e-12 ? n1 / Math.sqrt(2 * a1) : Infinity;

  // Eigenvalue sensitivity (numerical ±1% per param)
  const sensKeys   = ["H","D","Xs","Pm","E_prime"];
  const sensLabels = ["H","D","Xs","Pm","E′"];
  const sensColors = [K.amber, K.green, K.orange, K.red, K.purple];
  const dh = 0.01;
  const sensData = sensKeys.map(k => {
    const hi = computeSmib({ ...params, [k]: params[k] * (1+dh) });
    const lo = computeSmib({ ...params, [k]: params[k] * (1-dh) });
    if (!hi || !lo) return { dRe: 0, dWn: 0 };
    return {
      dRe: Math.abs((hi.lambda_re - lo.lambda_re) / (2*dh*params[k])),
      dWn: Math.abs((hi.omega_n  - lo.omega_n)  / (2*dh*params[k])),
    };
  });
  const maxRe = Math.max(...sensData.map(s => s.dRe), 1e-12);
  const maxWn = Math.max(...sensData.map(s => s.dWn), 1e-12);

  const Sec = ({ title, col, children }) => (
    <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:6,
      padding:"10px 12px" }}>
      <div style={{ fontSize:9, letterSpacing:"0.14em", textTransform:"uppercase",
        color: col || K.orange, marginBottom:8, fontWeight:700 }}>{title}</div>
      {children}
    </div>
  );
  const Row = ({ label, value, color, sub }) => (
    <div style={{ display:"flex", justifyContent:"space-between", alignItems:"baseline",
      padding:"3px 0", borderBottom:`1px solid ${K.border}`, fontSize:10.5 }}>
      <span style={{ color:K.muted }}>{label}</span>
      <span style={{ color: color || K.text, fontVariantNumeric:"tabular-nums", textAlign:"right" }}>
        {value}{sub && <span style={{ color:K.muted, fontSize:8.5, marginLeft:4 }}>{sub}</span>}
      </span>
    </div>
  );
  const MRow = ({ vals, color }) => (
    <div style={{ display:"flex", gap:10, padding:"2px 0", fontSize:10.5,
      fontFamily:"monospace", color: color || K.text }}>
      {vals.map((v,i) => (
        <span key={i} style={{ width:72, textAlign:"right" }}>
          {typeof v === "number" ? (v >= 0 ? " " : "") + f3(v) : v}
        </span>
      ))}
    </div>
  );

  return (
    <div style={{ overflow:"auto", height:"100%", padding:"12px 16px" }}>
      <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr 1fr", gap:10, maxWidth:1100 }}>

        <Sec title="State-Space Matrices">
          <div style={{ fontSize:9, color:K.blue, marginBottom:3 }}>A  (2×2)</div>
          <div style={{ background:K.bg, borderRadius:4, padding:"6px 8px", marginBottom:8 }}>
            <MRow vals={[0, 1]} color={K.blue} />
            <MRow vals={[A21, A22]} color={K.blue} />
          </div>
          <div style={{ fontSize:9, color:K.green, marginBottom:3 }}>B  (Pm input)</div>
          <div style={{ background:K.bg, borderRadius:4, padding:"6px 8px" }}>
            <MRow vals={[0]} color={K.green} />
            <MRow vals={[B2]} color={K.green} />
          </div>
          <div style={{ fontSize:8.5, color:K.muted, marginTop:6, lineHeight:1.7 }}>
            A₂₁ = −Ks/M = {f3(A21)}<br/>
            A₂₂ = −D/M = {f3(A22)}<br/>
            B₂ = ωs/2H = {f3(B2)}
          </div>
        </Sec>

        <Sec title="Modal Analysis">
          <Row label="ωn" value={`${f3(omega_n)} rad/s`} color={K.amber} />
          <Row label="fn" value={`${f3(freq_Hz)} Hz`} color={K.amber} />
          <Row label="ζ" value={f3(zeta)} color={zeta >= 0.05 ? K.green : K.red}
            sub={zeta < 0.05 ? "⚠ low" : ""} />
          <Row label="σ (decay)" value={`${f3(-lambda_re)} s⁻¹`} color={K.blue} />
          <Row label="ωd (damped)" value={`${f3(lambda_im)} rad/s`} color={K.blue} />
          <Row label="τ (time const.)" value={`${f3(tau)} s`} color={K.teal} />
          <Row label="Ks (sync. coeff.)" value={`${f3(Ks)} p.u.`} color={K.purple} />
          <Row label="M (inertia coeff.)" value={`${f3(M)} s²/rad`} color={K.amber} />
          <Row label="H₂ norm ‖TΔω/Pm‖₂"
            value={isFinite(H2) ? `${f3(H2)} (r/s)/p.u.` : "∞"}
            color={K.teal} sub="freq. quality" />
          <Row label="Pmax = E′V/Xs" value={`${f3(Pmax)} p.u.`} color={K.blue} />
          <Row label="Security margin" value={`${f1((delta_u-delta0)*180/Math.PI)}°`}
            color={(delta_u-delta0)*180/Math.PI < 30 ? K.red : K.green} />
        </Sec>

        <Sec title="Controllability &amp; Observability">
          <div style={{ fontSize:9, color:K.blue, marginBottom:3 }}>Mc = [B | AB]  (from Pm)</div>
          <div style={{ background:K.bg, borderRadius:4, padding:"6px 8px", marginBottom:4 }}>
            <MRow vals={[0, AB1]} color={K.blue} />
            <MRow vals={[B2, AB2]} color={K.blue} />
          </div>
          <div style={{ fontSize:9, color:K.muted, marginBottom:10 }}>
            rank = 2 ✓ &nbsp; |det| = {f3(detMc)}
          </div>
          <div style={{ fontSize:9, color:K.purple, marginBottom:3 }}>Oc = [C ; CA]  (y = Δω)</div>
          <div style={{ background:K.bg, borderRadius:4, padding:"6px 8px", marginBottom:4 }}>
            <MRow vals={[0, 1]} color={K.purple} />
            <MRow vals={[CA1, CA2]} color={K.purple} />
          </div>
          <div style={{ fontSize:9, color:K.muted }}>
            rank = 2 ✓ &nbsp; |det| = Ks/M = {f3(detOc)}
          </div>
        </Sec>

        <Sec title="Eigenvalue Sensitivity  |∂/∂π|" col={K.teal}>
          <div style={{ fontSize:9, color:K.muted, marginBottom:6 }}>
            Numerical ±1% perturbation per parameter
          </div>
          {sensKeys.map((k, i) => {
            const { dRe, dWn } = sensData[i];
            return (
              <div key={k} style={{ display:"flex", alignItems:"center", gap:6,
                padding:"4px 0", borderBottom:`1px solid ${K.border}` }}>
                <span style={{ color:sensColors[i], fontWeight:700, fontSize:13, width:20 }}>
                  {sensLabels[i]}
                </span>
                <div style={{ flex:1, display:"flex", flexDirection:"column", gap:2 }}>
                  <div style={{ height:5, background:K.bg, borderRadius:2, overflow:"hidden" }}>
                    <div style={{ width:`${(dRe/maxRe)*100}%`, height:"100%",
                      background:K.blue, borderRadius:2 }} />
                  </div>
                  <div style={{ height:5, background:K.bg, borderRadius:2, overflow:"hidden" }}>
                    <div style={{ width:`${(dWn/maxWn)*100}%`, height:"100%",
                      background:K.amber, borderRadius:2 }} />
                  </div>
                </div>
                <div style={{ fontSize:8.5, color:K.muted, width:80, textAlign:"right",
                  fontVariantNumeric:"tabular-nums" }}>
                  {f3(dRe)}<br/>{f3(dWn)}
                </div>
              </div>
            );
          })}
          <div style={{ marginTop:6, fontSize:8.5, color:K.muted }}>
            <span style={{ color:K.blue }}>■</span> |∂Re(λ)/∂π| &nbsp;
            <span style={{ color:K.amber }}>■</span> |∂ωn/∂π|
          </div>
        </Sec>

      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  POWER-ANGLE CURVE
// ═══════════════════════════════════════════════════════════════════
function PowerAnglePlot({ sys, params }) {
  if (!sys) return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:"100%", color:K.red, fontSize:13 }}>
      No equilibrium — reduce Pm or increase E′·V/Xs
    </div>
  );

  const W = 720, H = 380;
  const ml = 56, mr = 24, mt = 20, mb = 40;
  const ph = H - mt - mb;
  const yMax = sys.Pmax * 1.15;

  const Xd = rad => lin(rad, 0, Math.PI, ml, W - mr);
  const Yp = pw  => lin(pw,  0, yMax,   H - mb, mt);

  const curveData = Array.from({ length: 300 }, (_, i) => {
    const delta = (i / 299) * Math.PI;
    return { delta, Pe: sys.Pmax * Math.sin(delta) };
  });
  const curvePath = svgPath(curveData, d => Xd(d.delta), d => Yp(d.Pe), [mt-2, H-mb+2]);

  const yStep = niceStep(yMax / 4);
  const yTicks = [];
  for (let y = 0; y <= yMax + yStep / 2; y += yStep) yTicks.push(y);
  const xDeg = [0, 30, 60, 90, 120, 150, 180];
  const d0deg = sys.delta0 * 180 / Math.PI;

  return (
    <div style={{ width:"100%", height:"100%", display:"flex", flexDirection:"column", overflow:"hidden" }}>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ flex:1, minHeight:0, width:"100%", display:"block" }}>
        <rect x={ml} y={mt} width={W-ml-mr} height={ph} fill={K.grid} />
        {yTicks.map(y => (
          <g key={y}>
            <line x1={ml} x2={W-mr} y1={Yp(y)} y2={Yp(y)} stroke={K.border} strokeWidth={y===0?1.2:0.6} />
            <text x={ml-6} y={Yp(y)+4} textAnchor="end" fontSize={9} fill={K.muted}>{y.toFixed(1)}</text>
          </g>
        ))}
        {xDeg.map(deg => (
          <g key={deg}>
            <line x1={Xd(deg*Math.PI/180)} x2={Xd(deg*Math.PI/180)} y1={mt} y2={H-mb} stroke={K.border} strokeWidth={0.6} />
            <text x={Xd(deg*Math.PI/180)} y={H-mb+14} textAnchor="middle" fontSize={9} fill={K.muted}>{deg}°</text>
          </g>
        ))}
        <text x={W/2} y={H-2} textAnchor="middle" fontSize={10} fill={K.muted}>Rotor angle δ [degrees]</text>
        <text x={12} y={mt+ph/2} textAnchor="middle" fontSize={10} fill={K.muted}
          transform={`rotate(-90,12,${mt+ph/2})`}>Power [p.u.]</text>
        {curvePath && <path d={curvePath} fill="none" stroke={K.blue} strokeWidth={2.5} />}
        {/* Pm line */}
        <line x1={ml} x2={W-mr} y1={Yp(params.Pm)} y2={Yp(params.Pm)}
          stroke={K.red} strokeWidth={1.5} strokeDasharray="6,3" />
        <text x={W-mr-4} y={Yp(params.Pm)-5} textAnchor="end" fontSize={9} fill={K.red}>
          Pm={params.Pm.toFixed(2)}
        </text>
        {/* Stable eq */}
        <line x1={Xd(sys.delta0)} x2={Xd(sys.delta0)} y1={mt} y2={H-mb}
          stroke={K.green} strokeWidth={1.2} strokeDasharray="4,3" />
        <circle cx={Xd(sys.delta0)} cy={Yp(params.Pm)} r={6}
          fill={K.green} stroke={K.bg} strokeWidth={1.5} />
        <text x={Xd(sys.delta0)+8} y={Yp(params.Pm)-8} fontSize={9} fill={K.green}>
          δ₀={d0deg.toFixed(1)}°
        </text>
        {/* Unstable eq */}
        <line x1={Xd(sys.delta_u)} x2={Xd(sys.delta_u)} y1={mt} y2={H-mb}
          stroke={K.amber} strokeWidth={1} strokeDasharray="2,4" opacity={0.6} />
        <circle cx={Xd(sys.delta_u)} cy={Yp(params.Pm)} r={5}
          fill="none" stroke={K.amber} strokeWidth={1.5} />
        <text x={Xd(sys.delta_u)+8} y={Yp(params.Pm)-8} fontSize={9} fill={K.amber}>
          δᵤ={f1(sys.delta_u*180/Math.PI)}°
        </text>
        <text x={W-mr-4} y={Yp(sys.Pmax)-5} textAnchor="end" fontSize={9} fill={K.blue}>
          Pmax={sys.Pmax.toFixed(3)}
        </text>
      </svg>
      <div style={{ background:K.surf, borderTop:`1px solid ${K.border}`,
        padding:"8px 20px", display:"flex", gap:12, flexWrap:"wrap", flexShrink:0 }}>
        {[
          { l:"Pmax", v:`${sys.Pmax.toFixed(3)} p.u.`, c:K.blue   },
          { l:"δ₀",   v:`${d0deg.toFixed(2)}°`,         c:K.green  },
          { l:"δᵤ",   v:`${f1(sys.delta_u*180/Math.PI)}°`, c:K.amber },
          { l:"Ks",   v:`${f3(sys.Ks)} p.u./rad`,       c:K.orange },
          { l:"M",    v:`${f3(sys.M)} s²/rad`,           c:K.purple },
        ].map(({ l, v, c }) => (
          <span key={l} style={{ background:K.card, border:`1px solid ${c}33`, color:c,
            padding:"3px 9px", borderRadius:4, fontSize:10.5 }}>{l} = {v}</span>
        ))}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  POLE MAP
// ═══════════════════════════════════════════════════════════════════
function PoleMapPlot({ sys, params }) {
  if (!sys) return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:"100%", color:K.red, fontSize:13 }}>
      No equilibrium — reduce Pm or increase E′·V/Xs
    </div>
  );

  const W = 440, H = 380;
  const pad = 48;
  const axRange = Math.max(sys.omega_n * 1.6, Math.abs(sys.sigma) * 2.5, 2);
  const Xc = v => lin(v, -axRange, axRange, pad, W - pad);
  const Yc = v => lin(v, -axRange, axRange, H - pad, pad);

  const circleData = Array.from({ length: 200 }, (_, i) => {
    const th = (i / 199) * 2 * Math.PI;
    return { x: sys.omega_n * Math.cos(th), y: sys.omega_n * Math.sin(th) };
  });
  const circlePath = svgPath(circleData, d => Xc(d.x), d => Yc(d.y));

  const step = niceStep(axRange / 3);
  const ticks = [];
  for (let v = -axRange; v <= axRange + step / 2; v += step) {
    const r = Math.round(v * 1000) / 1000;
    if (Math.abs(r) > 0.001) ticks.push(r);
  }

  const zetaAngle = sys.zeta < 1 ? Math.acos(Math.min(sys.zeta, 1)) : 0;

  return (
    <div style={{ width:"100%", height:"100%", display:"flex", overflow:"hidden" }}>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ flexShrink:0, width:W, height:"100%", display:"block" }}>
        <rect x={pad} y={pad} width={W-2*pad} height={H-2*pad} fill={K.grid} />
        {ticks.map(v => (
          <g key={v}>
            <line x1={Xc(v)} x2={Xc(v)} y1={pad} y2={H-pad} stroke={K.border} strokeWidth={0.6} />
            <line x1={pad} x2={W-pad} y1={Yc(v)} y2={Yc(v)} stroke={K.border} strokeWidth={0.6} />
            <text x={Xc(v)} y={H-pad+12} textAnchor="middle" fontSize={8} fill={K.muted}>{v.toFixed(1)}</text>
            <text x={pad-4} y={Yc(v)+3} textAnchor="end" fontSize={8} fill={K.muted}>{v.toFixed(1)}</text>
          </g>
        ))}
        <line x1={pad} x2={W-pad} y1={Yc(0)} y2={Yc(0)} stroke={K.muted} strokeWidth={1} />
        <line x1={Xc(0)} x2={Xc(0)} y1={pad} y2={H-pad} stroke={K.muted} strokeWidth={1} />
        <text x={W-pad+2} y={Yc(0)+4} fontSize={10} fill={K.muted}>σ</text>
        <text x={Xc(0)+4} y={pad-4} fontSize={10} fill={K.muted}>jω</text>
        <text x={W/2} y={H-4} textAnchor="middle" fontSize={9} fill={K.muted}>Real [rad/s]</text>
        <text x={10} y={H/2} textAnchor="middle" fontSize={9} fill={K.muted}
          transform={`rotate(-90,10,${H/2})`}>Imaginary [rad/s]</text>
        {circlePath && (
          <path d={circlePath} fill="none" stroke={K.blue}
            strokeWidth={1.2} strokeDasharray="5,3" opacity={0.5} />
        )}
        {sys.lambda_im > 0.001 && zetaAngle > 0 && (
          <>
            <line x1={Xc(0)} y1={Yc(0)}
              x2={Xc(-axRange * Math.cos(zetaAngle))} y2={Yc( axRange * Math.sin(zetaAngle))}
              stroke={K.green} strokeWidth={1} strokeDasharray="3,4" opacity={0.4} />
            <line x1={Xc(0)} y1={Yc(0)}
              x2={Xc(-axRange * Math.cos(zetaAngle))} y2={Yc(-axRange * Math.sin(zetaAngle))}
              stroke={K.green} strokeWidth={1} strokeDasharray="3,4" opacity={0.4} />
          </>
        )}
        {[sys.lambda_im, -sys.lambda_im].map((im, i) => (
          <g key={i}>
            <line x1={Xc(sys.lambda_re)-7} x2={Xc(sys.lambda_re)+7} y1={Yc(im)} y2={Yc(im)}
              stroke={K.red} strokeWidth={2.2} />
            <line x1={Xc(sys.lambda_re)} x2={Xc(sys.lambda_re)} y1={Yc(im)-7} y2={Yc(im)+7}
              stroke={K.red} strokeWidth={2.2} />
          </g>
        ))}
        <text x={Xc(sys.lambda_re)+10} y={Yc(sys.lambda_im)-4} fontSize={9} fill={K.red}>
          {f3(sys.lambda_re)}+j{f3(sys.lambda_im)}
        </text>
        {sys.lambda_im > 0.001 && (
          <text x={Xc(sys.lambda_re)+10} y={Yc(-sys.lambda_im)+13} fontSize={9} fill={K.red}>
            {f3(sys.lambda_re)}−j{f3(sys.lambda_im)}
          </text>
        )}
        <text x={Xc(sys.omega_n * 0.65)} y={Yc(sys.omega_n * 0.65)-5}
          fontSize={9} fill={K.blue} opacity={0.8}>ωn={f3(sys.omega_n)}</text>
      </svg>

      <div style={{ flex:1, padding:"20px 24px", display:"flex", flexDirection:"column",
        gap:10, overflowY:"auto", borderLeft:`1px solid ${K.border}` }}>
        <div style={{ color:K.white, fontSize:13, fontWeight:700, marginBottom:4 }}>
          Electromechanical Mode
        </div>
        {[
          { label:"Natural freq ωn", val:`${f3(sys.omega_n)} rad/s`, col:K.blue   },
          { label:"Frequency fn",    val:`${f3(sys.freq_Hz)} Hz`,     col:K.blue   },
          { label:"Damping ratio ζ", val:f3(sys.zeta),                col:sys.zeta >= 0.05 ? K.green : K.amber },
          { label:"Decay rate σ",    val:`${f3(sys.sigma)} rad/s`,    col:K.teal   },
          { label:"Time constant τ", val:`${f2(sys.tau)} s`,          col:K.teal   },
          { label:"Stability",       val:sys.stable ? "STABLE" : "UNSTABLE",
            col:sys.stable ? K.green : K.red },
        ].map(({ label, val, col }) => (
          <div key={label} style={{ background:K.card, border:`1px solid ${K.border}`,
            borderRadius:6, padding:"9px 12px" }}>
            <div style={{ fontSize:9, color:K.muted, letterSpacing:"0.12em",
              textTransform:"uppercase", marginBottom:3 }}>{label}</div>
            <div style={{ fontSize:15, color:col, fontWeight:700 }}>{val}</div>
          </div>
        ))}
        <div style={{ marginTop:4, color:K.muted, fontSize:10, lineHeight:1.7 }}>
          <div style={{ color:K.white, fontSize:11, marginBottom:6 }}>A matrix</div>
          <div style={{ fontFamily:"monospace", background:K.card, padding:"8px 12px",
            borderRadius:4, border:`1px solid ${K.border}`, fontSize:11 }}>
            <div>[ 0,      1     ]</div>
            <div>[ {f3(-sys.Ks/sys.M)},  {f3(-params.D/sys.M)} ]</div>
          </div>
          <div style={{ marginTop:5, fontSize:9 }}>
            −Ks/M = {f3(-sys.Ks/sys.M)} &nbsp;·&nbsp; −D/M = {f3(-params.D/sys.M)}
          </div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  TIME DOMAIN
// ═══════════════════════════════════════════════════════════════════
function TimeDomainPlot({ sys, params }) {
  const [clearTime, setClearTime] = useState(0.1);

  const tdData = useMemo(() => {
    if (!sys) return null;
    return simulateFault(params, sys.delta0, clearTime, 6.0, 0.01);
  }, [sys, params, clearTime]);

  if (!sys || !tdData) return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:"100%", color:K.red, fontSize:13 }}>
      No equilibrium — reduce Pm or increase E′·V/Xs
    </div>
  );

  const W = 720, H = 380;
  const ml = 56, mr = 24, mt = 14, mb = 30;
  const tEnd = tdData[tdData.length - 1].t;
  const mid  = mt + (H - mt - mb) / 2 - 6;
  const sep  = 10;

  const deltaDegs = tdData.map(d => d.delta * 180 / Math.PI);
  const dMin = Math.min(...deltaDegs), dMax = Math.max(...deltaDegs);
  const dPad = (dMax - dMin) * 0.15 + 5;

  const domegaVals = tdData.map(d => d.domega);
  const wMin = Math.min(...domegaVals), wMax = Math.max(...domegaVals);
  const wPad = (wMax - wMin) * 0.15 + 0.1;

  const Xt = t => lin(t, 0, tEnd, ml, W - mr);
  const Yd = v => lin(v, dMin - dPad, dMax + dPad, mid - 2, mt);
  const Yw = v => lin(v, wMin - wPad, wMax + wPad, H - mb, mid + sep);

  const deltaPath  = svgPath(tdData, d => Xt(d.t), d => Yd(d.delta * 180 / Math.PI), [mt-2, mid]);
  const domegaPath = svgPath(tdData, d => Xt(d.t), d => Yw(d.domega), [mid+sep-2, H-mb+2]);

  const d0deg   = sys.delta0 * 180 / Math.PI;
  const tStep   = niceStep(tEnd / 5);

  return (
    <div style={{ width:"100%", height:"100%", display:"flex", flexDirection:"column", overflow:"hidden" }}>
      <div style={{ background:K.surf, borderBottom:`1px solid ${K.border}`,
        padding:"6px 20px", display:"flex", alignItems:"center", gap:12, flexShrink:0 }}>
        <span style={{ fontSize:10, color:K.muted }}>Fault clear time:</span>
        <input type="range" min={0.02} max={0.5} step={0.01} value={clearTime}
          onChange={e => setClearTime(+e.target.value)}
          style={{ accentColor:K.red, width:160, cursor:"pointer" }} />
        <span style={{ background:K.card, border:`1px solid ${K.red}44`, color:K.red,
          padding:"2px 8px", borderRadius:3, fontSize:11 }}>
          t_c = {clearTime.toFixed(2)} s
        </span>
        <span style={{ color:K.muted, fontSize:10 }}>
          (3-phase fault: Pe→0, cleared at t_c)
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ flex:1, minHeight:0, width:"100%", display:"block" }}>
        <rect x={ml} y={mt}     width={W-ml-mr} height={mid-mt-2}     fill={K.grid} />
        <rect x={ml} y={mid+sep} width={W-ml-mr} height={H-mb-mid-sep} fill={K.grid} />
        {Array.from({ length: Math.floor(tEnd / tStep) + 1 }, (_, i) => i * tStep)
          .filter(t => t <= tEnd + 0.01).map(t => (
          <g key={t}>
            <line x1={Xt(t)} x2={Xt(t)} y1={mt} y2={H-mb} stroke={K.border} strokeWidth={0.6} />
            <text x={Xt(t)} y={H-mb+12} textAnchor="middle" fontSize={8.5} fill={K.muted}>
              {t.toFixed(1)}s
            </text>
          </g>
        ))}
        <line x1={Xt(clearTime)} x2={Xt(clearTime)} y1={mt} y2={H-mb}
          stroke={K.red} strokeWidth={1.2} strokeDasharray="4,3" opacity={0.8} />
        <text x={Xt(clearTime)+4} y={mt+12} fontSize={9} fill={K.red}>
          t_c={clearTime.toFixed(2)}s
        </text>
        <line x1={ml} x2={W-mr} y1={Yd(d0deg)} y2={Yd(d0deg)}
          stroke={K.muted} strokeWidth={0.8} strokeDasharray="3,4" />
        <line x1={ml} x2={W-mr} y1={Yw(0)} y2={Yw(0)}
          stroke={K.muted} strokeWidth={0.8} strokeDasharray="3,4" />
        {deltaPath  && <path d={deltaPath}  fill="none" stroke={K.blue}  strokeWidth={2} />}
        {domegaPath && <path d={domegaPath} fill="none" stroke={K.green} strokeWidth={2} />}
        <text x={ml+8} y={mt+14}      fontSize={9} fill={K.blue}>δ [degrees]</text>
        <text x={ml+8} y={mid+sep+14} fontSize={9} fill={K.green}>Δω [rad/s]</text>
        <text x={W/2}  y={H-2} textAnchor="middle" fontSize={9} fill={K.muted}>Time [s]</text>
      </svg>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  THEORY PANEL
// ═══════════════════════════════════════════════════════════════════
function TheoryPanel({ sys, params }) {
  const [hBdf1, setHBdf1] = useState(0.05);
  const { H, D, Xs, E_prime, V, f0 } = params;
  const omega_s_val = 2 * Math.PI * f0;
  const DEMO_TC = 0.1, DEMO_TEND = 3.0;
  const bdf1Data = useMemo(
    () => sys
      ? simulateBdf1Demo(params, sys.delta0, hBdf1, DEMO_TC, DEMO_TEND)
      : { pts: [], iterCounts: [] },
    [sys, params, hBdf1]);
  const bdf1Pts        = bdf1Data.pts;
  const bdf1IterCounts = bdf1Data.iterCounts;
  const rk4Pts  = useMemo(
    () => sys ? rk4DemoH(params, sys.delta0, hBdf1, DEMO_TC, DEMO_TEND) : [],
    [sys, params, hBdf1]);
  const bdf1RK4Stable = rk4Pts.length > 0 && isFinite(rk4Pts[rk4Pts.length - 1].delta);
  // Fast eigenvalue for RK4 stability limit
  const fastLam = sys
    ? (sys.lambda_im > 0
        ? sys.omega_n
        : sys.sigma + Math.sqrt(Math.max(0, sys.sigma * sys.sigma - sys.omega_n * sys.omega_n)))
    : 1;
  const slowLam = sys
    ? (sys.lambda_im > 0
        ? sys.sigma
        : Math.abs(-sys.sigma + Math.sqrt(Math.max(0, sys.sigma * sys.sigma - sys.omega_n * sys.omega_n))))
    : 1;
  const h_max_rk4 = 2.785 / (fastLam || 1);
  const stiffRatio = slowLam > 1e-12 ? fastLam / slowLam : Infinity;
  // BDF1 Jacobian at current δ₀ with h = 0.01 s
  const h_d = 0.01;
  const j11 = 1 / h_d, j12 = -1, j13 = 0;
  const j21 = 0, j22 = 1 / h_d + D / (2 * H), j23 = omega_s_val / (2 * H);
  const j31 = sys ? -(E_prime * V / Xs) * Math.cos(sys.delta0) : 0, j32 = 0, j33 = 1;
  const eqRows = [
    { label: "States",           tex: String.raw`\delta\text{ (rotor angle)},\quad \Delta\omega\text{ (speed dev.)}` },
    { label: "Swing eq.",        tex: String.raw`\frac{d\delta}{dt} = \Delta\omega` },
    { label: "",                 tex: String.raw`\frac{d\Delta\omega}{dt} = \frac{\omega_s}{2H}\!\left(P_m - P_e - \frac{D\,\Delta\omega}{\omega_s}\right)` },
    { label: "Elec. power",      tex: String.raw`P_e = \frac{E'V}{X_s}\sin\delta` },
    { label: "Inertia M",        tex: String.raw`M = \frac{2H}{\omega_s}` },
    { label: "Sync. coeff.",     tex: String.raw`K_s = \frac{E'V}{X_s}\cos\delta_0` },
    { label: "A matrix",         tex: String.raw`\mathbf{A} = \begin{bmatrix}0&1\\-K_s/M&-D/M\end{bmatrix}` },
    { label: "Natural freq.",    tex: String.raw`\omega_n = \sqrt{K_s/M}` },
    { label: "Damping ratio",    tex: String.raw`\zeta = \dfrac{D}{2\sqrt{K_s M}}` },
    { label: "Eigenvalues",      tex: String.raw`\lambda = -\tfrac{D}{2M} \pm j\sqrt{\tfrac{K_s}{M} - \!\left(\tfrac{D}{2M}\right)^{\!2}}` },
  ];

  const influences = [
    { p: String.raw`H\uparrow`,   e: String.raw`M\uparrow \Rightarrow \omega_n\downarrow,\;\zeta\downarrow`,  d:"Higher inertia slows both frequency and damping", c:K.amber  },
    { p: String.raw`D\uparrow`,   e: String.raw`\zeta\uparrow\text{ (only)}`,            d:"Damping only affects ζ, not ωn",                 c:K.green  },
    { p: String.raw`X_s\uparrow`, e: String.raw`K_s\downarrow \Rightarrow \omega_n\downarrow,\;\zeta\downarrow`,  d:"Weaker coupling reduces synchronising torque",    c:K.orange },
    { p: String.raw`P_m\uparrow`, e: String.raw`\delta_0\uparrow \Rightarrow K_s\downarrow`,        d:"Higher loading pushes δ₀ toward 90°, reducing Ks",c:K.red   },
    { p: String.raw`E'\uparrow`,  e: String.raw`K_s\uparrow \Rightarrow \omega_n\uparrow,\;\zeta\uparrow`,  d:"Higher excitation increases synchronising torque",c:K.purple },
  ];

  return (
    <div style={{ width:"100%", height:"100%", overflowY:"auto",
      padding:"24px 32px", display:"grid", gridTemplateColumns:"1fr 1fr", gap:24 }}>
      <div>
        <div style={{ color:K.white, fontSize:13, fontWeight:700, marginBottom:14 }}>
          Model Equations
        </div>
        <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:8, overflow:"hidden" }}>
          {eqRows.map(({ label, tex }, i) => (
            <div key={i} style={{ display:"grid", gridTemplateColumns:"130px 1fr",
              borderBottom: i < eqRows.length-1 ? `1px solid ${K.border}` : "none",
              padding:"9px 14px", background: i%2===0 ? "transparent" : K.surf,
              alignItems:"center" }}>
              <div style={{ color:K.muted, fontSize:10, letterSpacing:"0.08em",
                textTransform:"uppercase", paddingTop:1 }}>{label}</div>
              <div style={{ color:K.teal }}>
                <Eq>{tex}</Eq>
              </div>
            </div>
          ))}
        </div>
      </div>

      <div>
        <div style={{ color:K.white, fontSize:13, fontWeight:700, marginBottom:14 }}>
          Parameter Influence on Mode
        </div>
        <div style={{ display:"flex", flexDirection:"column", gap:8 }}>
          {influences.map(({ p, e, d, c }) => (
            <div key={p} style={{ background:K.card, border:`1px solid ${c}33`,
              borderRadius:6, padding:"10px 14px" }}>
              <div style={{ display:"flex", alignItems:"center", gap:16, marginBottom:4 }}>
                <span style={{ color:c, minWidth:40 }}>
                  <Eq>{p}</Eq>
                </span>
                <span style={{ color:K.white }}>
                  <Eq>{e}</Eq>
                </span>
              </div>
              <div style={{ color:K.muted, fontSize:10 }}>{d}</div>
            </div>
          ))}
        </div>
        {sys && (
          <div style={{ marginTop:16, background:K.card, border:`1px solid ${K.blue}33`,
            borderRadius:6, padding:"12px 14px" }}>
            <div style={{ color:K.blue, fontSize:11, fontWeight:700, marginBottom:8 }}>
              Current Values
            </div>
            {[
              { l:"ωs",   v:`${sys.omega_s.toFixed(2)} rad/s` },
              { l:"M",    v:`${f3(sys.M)} s²/rad` },
              { l:"Pmax", v:`${f3(sys.Pmax)} p.u.` },
              { l:"δ₀",   v:`${(sys.delta0*180/Math.PI).toFixed(2)}°` },
              { l:"Ks",   v:`${f3(sys.Ks)} p.u./rad` },
              { l:"ωn",   v:`${f3(sys.omega_n)} rad/s` },
              { l:"ζ",    v:f3(sys.zeta) },
            ].map(({ l, v }) => (
              <div key={l} style={{ display:"flex", justifyContent:"space-between",
                padding:"2px 0", fontSize:11, borderBottom:`1px solid ${K.border}` }}>
                <span style={{ color:K.muted }}>{l}</span>
                <span style={{ color:K.teal, fontFamily:"monospace" }}>{v}</span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* ── DAE vs ODE Formulation (full-width) ── */}
      <div style={{ gridColumn:"1/-1" }}>
        <div style={{ color:K.white, fontSize:13, fontWeight:700, marginBottom:14, marginTop:8 }}>
          DAE vs ODE Formulation  <span style={{ color:K.muted, fontSize:10, fontWeight:400 }}>
            (Appendix A — didactic BDF1-Newton)
          </span>
        </div>
        <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:16 }}>

          {/* Left: why keep Pe explicit */}
          <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:8,
            padding:"14px 16px" }}>
            <div style={{ color:K.amber, fontSize:10, letterSpacing:"0.14em",
              textTransform:"uppercase", marginBottom:10, fontWeight:700 }}>
              ODE form (substituted) vs DAE form (explicit Pe)
            </div>
            {[
              { lbl:"ODE — 2 states",  tex: String.raw`\mathbf{x}=[\delta,\Delta\omega]^\top`,       col:K.blue   },
              { lbl:"",               tex: String.raw`P_e\text{ substituted: }P_e=\tfrac{E'V}{X_s}\sin\delta`, col:K.teal },
              { lbl:"",               tex: String.raw`\text{works only when }X_s\text{ is constant}`, col:K.muted  },
              { lbl:"DAE — 3 states", tex: String.raw`\mathbf{x}=[\delta,\Delta\omega,P_e]^\top`,     col:K.green  },
              { lbl:"Differential",   tex: String.raw`\frac{d\delta}{dt}=\Delta\omega`,                col:K.teal   },
              { lbl:"Differential",   tex: String.raw`\frac{d\Delta\omega}{dt}=\frac{\omega_s}{2H}\!\left(P_m-P_e-\frac{D\Delta\omega}{\omega_s}\right)`, col:K.teal },
              { lbl:"Algebraic",      tex: String.raw`0=P_e-\tfrac{E'V}{X_s}\sin\delta`,              col:K.red    },
              { lbl:"Mass matrix",    tex: String.raw`\mathbf{M}_\text{dae}=\mathrm{diag}(1,1,0)`,    col:K.amber  },
              { lbl:"",               tex: String.raw`\text{zeros mark algebraic rows}`,               col:K.muted  },
              { lbl:"Why DAE?",       tex: String.raw`E'_q\text{ is a state}\Rightarrow X_{s,\text{eff}}\text{ varies}`, col:K.teal },
              { lbl:"",               tex: String.raw`P_e=\tfrac{E'_q V}{X'_d}\sin\delta\text{ cannot be pre-substituted}`, col:K.muted },
            ].map(({ lbl, tex, col }, i) => (
              <div key={i} style={{ display:"grid", gridTemplateColumns:"110px 1fr",
                padding:"5px 0",
                borderBottom: i < 10 ? `1px solid ${K.border}` : "none",
                background: i % 2 === 0 ? "transparent" : `${K.surf}88`,
                alignItems:"center" }}>
                <span style={{ color:K.muted, fontSize:9, letterSpacing:"0.07em",
                  textTransform: lbl ? "uppercase" : "none", paddingTop:2 }}>{lbl}</span>
                <span style={{ color: col, fontSize:10.5 }}>
                  <Eq>{tex}</Eq>
                </span>
              </div>
            ))}
          </div>

          {/* Right: BDF1 equations + Jacobian + stability */}
          <div>
            <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:8,
              padding:"14px 16px", marginBottom:12 }}>
              <div style={{ color:K.purple, fontSize:10, letterSpacing:"0.14em",
                textTransform:"uppercase", marginBottom:10, fontWeight:700 }}>
                BDF1 at step n→n+1: solve F(xₙ₊₁)=0
              </div>
              {[
                { lbl:"F_1", tex: String.raw`\frac{\delta - \delta_n}{h} - \Delta\omega = 0` },
                { lbl:"F_2", tex: String.raw`\frac{\Delta\omega-\Delta\omega_n}{h} - \frac{\omega_s}{2H}\!\left(P_m-P_e-\frac{D\Delta\omega}{\omega_s}\right)=0` },
                { lbl:"F_3", tex: String.raw`P_e - \frac{E'V}{X_s}\sin\delta = 0` },
              ].map(({ lbl, tex }) => (
                <div key={lbl} style={{ display:"flex", gap:10, padding:"7px 0",
                  borderBottom:`1px solid ${K.border}`, alignItems:"center" }}>
                  <span style={{ color:K.purple, minWidth:22 }}>
                    <Eq>{lbl}</Eq>
                  </span>
                  <span style={{ color:K.teal }}>
                    <Eq>{tex}</Eq>
                  </span>
                </div>
              ))}
              <div style={{ marginTop:10, color:K.muted, fontSize:9.5, lineHeight:1.7 }}>
                Jacobian <Eq>{String.raw`\mathbf{J} = \partial\mathbf{F}/\partial\mathbf{x}`}</Eq> at current{" "}
                <Eq>{String.raw`\delta_0`}</Eq> (h = {h_d} s shown):
              </div>
              <div style={{ background:K.bg, borderRadius:5, padding:"8px 10px",
                fontFamily:"monospace", fontSize:10, color:K.text, marginTop:4, lineHeight:1.9 }}>
                J = [ {f3(j11)},  {f3(j12)},  {f3(j13)} ]<br/>
                    [ {f3(j21)},  {f3(j22)},   {f3(j23)} ]<br/>
                    [ {f3(j31)},  {f3(j32)},   {f3(j33)} ]
              </div>
            </div>

            <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:8,
              padding:"14px 16px" }}>
              <div style={{ color:K.green, fontSize:10, letterSpacing:"0.14em",
                textTransform:"uppercase", marginBottom:10, fontWeight:700 }}>
                A-stability vs RK4 step-size limit
              </div>
              {[
                { lbl:"λ_fast (current)", val: isFinite(fastLam) ? `${f2(fastLam)} rad/s` : "—", col:K.red    },
                { lbl:"λ_slow (current)", val: isFinite(slowLam) ? `${f2(slowLam)} rad/s` : "—", col:K.blue   },
                { lbl:"Stiffness ratio",  val: isFinite(stiffRatio) ? f1(stiffRatio) : "—",       col:K.amber  },
                { lbl:"h_max RK4",        val: `${f3(h_max_rk4)} s  (= 2.785/|λ_fast|)`,         col:K.orange },
                { lbl:"BDF1 h limit",     val: "none  (A-stable for all h > 0)",                  col:K.green  },
              ].map(({ lbl, val, col }) => (
                <div key={lbl} style={{ display:"flex", justifyContent:"space-between",
                  padding:"4px 0", borderBottom:`1px solid ${K.border}`, fontSize:10.5 }}>
                  <span style={{ color:K.muted }}>{lbl}</span>
                  <span style={{ color: col, fontFamily:"monospace" }}>{val}</span>
                </div>
              ))}
              <div style={{ marginTop:8, fontSize:9.5, color:K.muted, lineHeight:1.7 }}>
                BDF1 = implicit Euler (1st order, A-stable). Use for teaching only;
                production solvers use scipy <span style={{ color:K.teal }}>'Radau'</span> or{" "}
                <span style={{ color:K.teal }}>'BDF'</span> (variable-order).
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* ── Interactive BDF1 Stability Demo ── */}
      <div style={{ gridColumn:"1/-1", marginTop:8 }}>
        <div style={{ color:K.white, fontSize:13, fontWeight:700, marginBottom:12 }}>
          Interactive BDF1 Stability Demo{" "}
          <span style={{ color:K.muted, fontSize:10, fontWeight:400 }}>
            — drag h past h_max to see RK4 diverge while BDF1 stays bounded
          </span>
        </div>
        {!sys
          ? <div style={{ color:K.red, fontSize:12 }}>No equilibrium — reduce Pm</div>
          : (() => {
            // Derived SVG geometry
            const dW = 720, dH = 220, dml = 60, dmr = 20, dmt = 14, dmb = 36;
            const dpw = dW - dml - dmr, dph = dH - dmt - dmb;
            const bDegs = bdf1Pts.map(p => p.delta * 180 / Math.PI);
            const yLo = Math.min(...bDegs, sys.delta0 * 180 / Math.PI) - 8;
            const yHi = Math.max(...bDegs, sys.delta0 * 180 / Math.PI) + 12;
            const dXt = t => dml + (t / DEMO_TEND) * dpw;
            const dYd = v => dmt + dph * (1 - (v - yLo) / (yHi - yLo));
            const bPath = svgPath(bdf1Pts, p => dXt(p.t), p => dYd(p.delta * 180/Math.PI), [dmt, dH - dmb]);
            const rPath = svgPath(rk4Pts,  p => dXt(p.t), p => dYd(p.delta * 180/Math.PI), [dmt, dH - dmb]);
            const yStep = niceStep((yHi - yLo) / 4);
            const yTicks = [];
            for (let v = Math.ceil(yLo / yStep) * yStep; v <= yHi + 0.01; v += yStep) yTicks.push(v);
            const tTicks = [0, 0.5, 1, 1.5, 2, 2.5, 3];
            const rk4Col = bdf1RK4Stable ? K.blue : K.red;
            return (
              <>
                {/* Controls row */}
                <div style={{ display:"flex", alignItems:"center", gap:10, marginBottom:10, flexWrap:"wrap" }}>
                  <span style={{ color:K.muted, fontSize:10 }}>Step size h:</span>
                  <input type="range" min={0.01} max={0.12} step={0.005} value={hBdf1}
                    onChange={e => setHBdf1(+e.target.value)}
                    style={{ accentColor: bdf1RK4Stable ? K.green : K.red, width:180, cursor:"pointer" }} />
                  <span style={{ fontFamily:"monospace", fontSize:11,
                    color: bdf1RK4Stable ? K.green : K.red }}>
                    h = {hBdf1.toFixed(3)} s
                  </span>
                  <span style={{ color:K.muted, fontSize:10 }}>
                    h_max RK4 ≈ {f3(h_max_rk4)} s
                  </span>
                  <span style={{ padding:"2px 8px", borderRadius:4, fontSize:10, fontWeight:700,
                    background: bdf1RK4Stable ? `${K.blue}22` : `${K.red}22`,
                    border: `1px solid ${bdf1RK4Stable ? K.blue : K.red}`,
                    color: bdf1RK4Stable ? K.blue : K.red }}>
                    RK4 {bdf1RK4Stable ? "stable" : "DIVERGES"}
                  </span>
                  <span style={{ padding:"2px 8px", borderRadius:4, fontSize:10, fontWeight:700,
                    background:`${K.green}22`, border:`1px solid ${K.green}`, color:K.green }}>
                    BDF1 stable (any h)
                  </span>
                </div>
                {/* SVG plot */}
                <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:8, overflow:"hidden" }}>
                  <svg viewBox={`0 0 ${dW} ${dH}`} style={{ width:"100%", display:"block" }}>
                    <rect x={dml} y={dmt} width={dpw} height={dph} fill={K.grid} />
                    {/* Grid / axis ticks */}
                    {tTicks.map(t => (
                      <g key={t}>
                        <line x1={dXt(t)} x2={dXt(t)} y1={dmt} y2={dH-dmb}
                          stroke={K.border} strokeWidth={0.6} />
                        <text x={dXt(t)} y={dH-dmb+12} textAnchor="middle" fontSize={8.5} fill={K.muted}>
                          {t.toFixed(1)}s
                        </text>
                      </g>
                    ))}
                    {yTicks.map(v => (
                      <g key={v}>
                        <line x1={dml} x2={dW-dmr} y1={dYd(v)} y2={dYd(v)}
                          stroke={K.border} strokeWidth={0.4} />
                        <text x={dml-4} y={dYd(v)+3} textAnchor="end" fontSize={8.5} fill={K.muted}>
                          {v.toFixed(0)}°
                        </text>
                      </g>
                    ))}
                    {/* Fault clear vertical line */}
                    <line x1={dXt(DEMO_TC)} x2={dXt(DEMO_TC)} y1={dmt} y2={dH-dmb}
                      stroke={K.red} strokeWidth={1} strokeDasharray="4,3" opacity={0.6} />
                    <text x={dXt(DEMO_TC)+3} y={dmt+10} fontSize={8} fill={K.red}>t_c</text>
                    {/* δ₀ equilibrium reference */}
                    <line x1={dml} x2={dW-dmr}
                      y1={dYd(sys.delta0*180/Math.PI)} y2={dYd(sys.delta0*180/Math.PI)}
                      stroke={K.muted} strokeWidth={0.7} strokeDasharray="3,4" />
                    {/* Simulation paths */}
                    {bPath && <path d={bPath} fill="none" stroke={K.green} strokeWidth={2.5} />}
                    {rPath && bdf1RK4Stable  && <path d={rPath} fill="none" stroke={K.blue} strokeWidth={2} />}
                    {rPath && !bdf1RK4Stable && <path d={rPath} fill="none" stroke={K.red}  strokeWidth={2} strokeDasharray="8,4" />}
                    {/* Axis labels */}
                    <text transform={`translate(11,${(dmt+dH-dmb)/2}) rotate(-90)`}
                      textAnchor="middle" fontSize={9} fill={K.muted}>δ [deg]</text>
                    <text x={(dml+dW-dmr)/2} y={dH-3} textAnchor="middle" fontSize={9} fill={K.muted}>Time [s]</text>
                    {/* Legend */}
                    <line x1={dml+8} x2={dml+26} y1={dmt+12} y2={dmt+12}
                      stroke={K.green} strokeWidth={2.5} />
                    <text x={dml+30} y={dmt+16} fontSize={9} fill={K.green}>
                      BDF1 (h = {hBdf1.toFixed(3)} s)
                    </text>
                    <line x1={dml+8} x2={dml+26} y1={dmt+28} y2={dmt+28}
                      stroke={rk4Col} strokeWidth={2} />
                    <text x={dml+30} y={dmt+32} fontSize={9} fill={rk4Col}>
                      RK4 {bdf1RK4Stable ? "(stable)" : "(DIVERGES — path truncated)"}
                    </text>
                  </svg>
                </div>
                {/* Newton iterations bar chart */}
                {bdf1IterCounts.length > 0 && (() => {
                  const bcW = 720, bcH = 72, bcml = 60, bcmr = 20, bcmt = 10, bcmb = 22;
                  const bcpw = bcW - bcml - bcmr, bcph = bcH - bcmt - bcmb;
                  const maxI = 5;
                  const barW = bcpw / bdf1IterCounts.length;
                  const iterCol = [K.green, K.green, K.amber, K.orange, K.red];
                  const tcStep = Math.round(DEMO_TC / hBdf1);
                  return (
                    <div style={{ background:K.card, border:`1px solid ${K.border}`,
                      borderRadius:8, overflow:"hidden", marginTop:8 }}>
                      <div style={{ padding:"6px 12px 0", color:K.purple, fontSize:9,
                        letterSpacing:"0.14em", textTransform:"uppercase", fontWeight:700 }}>
                        Newton iterations per BDF1 step — typically 2–3; spike at fault-clear (step {tcStep})
                      </div>
                      <svg viewBox={`0 0 ${bcW} ${bcH}`} style={{ width:"100%", display:"block" }}>
                        <rect x={bcml} y={bcmt} width={bcpw} height={bcph} fill={K.grid} />
                        {[1,2,3,4,5].filter(v => v <= maxI).map(v => {
                          const ly = bcmt + bcph * (1 - v / maxI);
                          return (
                            <g key={v}>
                              <line x1={bcml} x2={bcW-bcmr} y1={ly} y2={ly}
                                stroke={K.border} strokeWidth={0.4} />
                              <text x={bcml-3} y={ly+3} textAnchor="end" fontSize={8} fill={K.muted}>{v}</text>
                            </g>
                          );
                        })}
                        {bdf1IterCounts.map((cnt, i) => {
                          const bx = bcml + i * barW;
                          const bh2 = bcph * (Math.min(cnt, maxI) / maxI);
                          const col = iterCol[Math.min(cnt - 1, iterCol.length - 1)];
                          return (
                            <rect key={i} x={bx + 0.5} y={bcmt + bcph - bh2}
                              width={Math.max(barW - 1, 0.5)} height={bh2}
                              fill={col} opacity={0.85} />
                          );
                        })}
                        <text transform={`translate(10,${bcmt + bcph/2}) rotate(-90)`}
                          textAnchor="middle" fontSize={8} fill={K.muted}>iters</text>
                        <text x={(bcml+bcW-bcmr)/2} y={bcH-3} textAnchor="middle" fontSize={8} fill={K.muted}>
                          step index  ({bdf1IterCounts.length} steps, h = {hBdf1.toFixed(3)} s)
                        </text>
                      </svg>
                    </div>
                  );
                })()}
                <div style={{ marginTop:6, fontSize:9.5, color:K.muted, lineHeight:1.6 }}>
                  3-phase fault: Pe→0 at t=0, cleared at t_c = {DEMO_TC} s.
                  BDF1 uses a hand-coded 3×3 Newton step (≤ 25 iterations/step,
                  converges in ≈ 2–3). Python reference:{" "}
                  <span style={{ color:K.teal }}>ps_smib_dae_bdf1.py</span>.
                </div>
              </>
            );
          })()
        }
      </div>
    </div>
  );
}

// Analytical 2×2 SMIB CARE solution (Appendix B.2 — LQR)
// A=[[0,1],[-Ks/M,-D/M]], B=[0,1/M]ᵀ, Q=diag(q1,q2), R=r
// Returns { p11, p12, p22, k1, k2 } or null
function solveCare2x2(Ks, D, M, q1, q2, r) {
  const a = Ks / M, d = D / M, beta = r * M * M;
  const dp12 = a * a + q1 / beta;
  if (dp12 < 0) return null;
  const p12 = beta * (-a + Math.sqrt(dp12));
  const dp22 = d * d + (2 * p12 + q2) / beta;
  if (dp22 < 0) return null;
  const p22 = beta * (-d + Math.sqrt(dp22));
  const p11 = d * p12 + a * p22 + p12 * p22 / beta;
  return { p11, p12, p22, k1: p12 / (r * M), k2: p22 / (r * M) };
}

// Luenberger observer gains for 2×2 SMIB, output y = Δω (C = [0,1])
// A−LC char poly: λ²+(D/M+l2)λ+Ks/M·(1−l1) = desired λ²+2ζo·ωno·λ+ωno²
// Returns { l1, l2 } always (closed-form, no iteration)
function obsGains2x2(Ks, D, M, zetaO, wnO) {
  const l1 = 1 - wnO * wnO * M / Ks;
  const l2 = 2 * zetaO * wnO - D / M;
  return { l1, l2 };
}

// Kalman filter CARE for 2×2 SMIB, y = Δω (C = [0,1]) — Appendix B.4
// Filter CARE: AS + SAᵀ − S·Cᵀ·Rn⁻¹·C·S + Qn = 0  →  L = S·Cᵀ/Rn
// Analytical closed-form (3 CARE entries give sequential solution):
//   (1,1): s12 = Rn·(1 − √(1+qd/Rn))   [negative for qd>0]
//   (2,2): s22 = Rn·(−D/M + √((D/M)²+(qw−2·Ks/M·s12)/Rn))
//   (1,2): s11 = (s22·(1−s12/Rn) − D/M·s12) / (Ks/M)
// Returns { s11,s12,s22, l1:s12/Rn, l2:s22/Rn } or null
function solveKalmanCare2x2(Ks, D, M, qd, qw, Rn) {
  const a = Ks / M, d = D / M;
  const disc12 = 1 + qd / Rn;
  if (disc12 < 0) return null;
  const s12 = Rn * (1 - Math.sqrt(disc12));          // ≤ 0
  const disc22 = d * d + (qw - 2 * a * s12) / Rn;
  if (disc22 < 0) return null;
  const s22 = Rn * (-d + Math.sqrt(disc22));
  if (s22 <= 0) return null;
  const s11 = (s22 * (1 - s12 / Rn) - d * s12) / a;
  if (s11 <= 0 || !isFinite(s11)) return null;
  return { s11, s12, s22, l1: s12 / Rn, l2: s22 / Rn };
}

// ═══════════════════════════════════════════════════════════════════
//  CONTROL PANEL  (Appendix B.1 — Pole Placement via Ackermann)
// ═══════════════════════════════════════════════════════════════════
function ControlPanel1({ sys, params }) {
  const [mode,  setMode]  = useState("pp");   // "pp" | "lqr"
  const [zetaD, setZetaD] = useState(0.5);
  const [wnD,   setWnD]   = useState(3.0);
  // LQR weights — Bryson defaults: δmax≈0.5 rad, Δωmax≈0.1 rad/s, ΔPmmax≈0.2 pu
  const [qDel, setQDel]   = useState(4.0);
  const [qOme, setQOme]   = useState(100.0);
  const [rLqr, setRLqr]   = useState(25.0);
  // Luenberger observer natural freq & damping (default: 3× PP ωn_d)
  const [zetaO, setZetaO] = useState(0.7);
  const [wnO,   setWnO]   = useState(9.0);
  // Kalman noise covariances (Bryson-like: Qn=diag(qd,qw), Rn scalar)
  const [kfQd,  setKfQd]  = useState(0.01);  // process noise on δ
  const [kfQw,  setKfQw]  = useState(1.0);   // process noise on Δω (load disturbance)
  const [kfRn,  setKfRn]  = useState(0.01);  // measurement noise on Δω

  if (!sys) return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:"100%", color:K.red, fontSize:13 }}>
      No equilibrium — reduce Pm or increase E′·V/Xs
    </div>
  );

  const { H, D, Xs, E_prime, V, Pm: Pm0, f0 } = params;
  const omega_s = 2 * Math.PI * f0;
  const M = 2 * H / omega_s;

  // Closed-form Ackermann gains for 2×2 SMIB, B = [0, 1/M]ᵀ
  // k1: angle-feedback gain (adds synchronising torque)
  // k2: speed-feedback gain (adds damping torque — this is what a PSS does)
  const k1 = M * wnD * wnD - sys.Ks;
  const k2 = 2 * M * zetaD * wnD - D;

  const sigmaD = zetaD * wnD;
  const wdD    = wnD * Math.sqrt(Math.max(0, 1 - zetaD * zetaD));

  // LQR: solve CARE analytically
  const lqr = useMemo(
    () => solveCare2x2(sys.Ks, D, M, qDel, qOme, rLqr),
    [sys.Ks, D, M, qDel, qOme, rLqr]);
  // LQR closed-loop mode shape
  const lqrCl = useMemo(() => {
    if (!lqr) return null;
    const a11 = -(sys.Ks + lqr.k1) / M;
    const a22 = -(D + lqr.k2) / M;
    const wnL = Math.sqrt(Math.max(0, -a11));
    const zetaL = wnL > 1e-9 ? -a22 / (2 * wnL) : 0;
    return { wnL, zetaL, sigma: zetaL * wnL, wd: wnL * Math.sqrt(Math.max(0, 1 - zetaL * zetaL)) };
  }, [lqr, sys.Ks, D, M]);

  // Luenberger observer gains (closed-form, C=[1,0] → y=δ measurement)
  const obs = useMemo(
    () => obsGains2x2(sys.Ks, D, M, zetaO, wnO),
    [sys.Ks, D, M, zetaO, wnO]);
  const obsSigma = zetaO * wnO;
  const obsWd    = wnO * Math.sqrt(Math.max(0, 1 - zetaO * zetaO));

  // Kalman filter CARE (analytical, C=[0,1])
  const kal = useMemo(
    () => solveKalmanCare2x2(sys.Ks, D, M, kfQd, kfQw, kfRn),
    [sys.Ks, D, M, kfQd, kfQw, kfRn]);

  // Active gains (depends on mode)
  const k1Act = mode === "pp" ? k1 : (lqr ? lqr.k1 : 0);
  const k2Act = mode === "pp" ? k2 : (lqr ? lqr.k2 : 0);

  // Time-domain simulations
  const olPts   = useMemo(() => simulateFault(params, sys.delta0, 0.1, 6.0, 0.01),
    [params, sys]);
  const ppPts   = useMemo(() => simulateFaultControlled(params, sys, k1, k2, 0.1, 6.0, 0.01),
    [params, sys, zetaD, wnD]);
  const lqrPts  = useMemo(
    () => lqr ? simulateFaultControlled(params, sys, lqr.k1, lqr.k2, 0.1, 6.0, 0.01) : [],
    [params, sys, lqr]);
  const luePts  = useMemo(
    () => simulateFaultObserver(params, sys, k1, k2, obs.l1, obs.l2, 0.1, 6.0, 0.002),
    [params, sys, zetaD, wnD, obs]);
  const kalPts  = useMemo(
    () => kal ? simulateFaultObserver(params, sys, k1, k2, kal.l1, kal.l2, 0.1, 6.0, 0.002) : [],
    [params, sys, zetaD, wnD, kal]);
  const lqgPts  = useMemo(
    () => (lqr && kal) ? simulateFaultObserver(params, sys, lqr.k1, lqr.k2, kal.l1, kal.l2, 0.1, 6.0, 0.002) : [],
    [params, sys, lqr, kal]);
  const ctrlPts = mode === "pp" ? ppPts
    : mode === "lqr" ? lqrPts
    : mode === "lue" ? luePts
    : mode === "kal" ? kalPts
    : lqgPts;

  // SVG geometry
  const W = 720, SH = 340, ml = 56, mr = 24, mt = 14, mb = 28;
  const pw = W - ml - mr;
  const mid = mt + (SH - mt - mb) / 2 - 6;
  const sep = 10;
  const tEnd = olPts.length ? olPts[olPts.length - 1].t : 6;

  const allD = [...olPts, ...ctrlPts].map(p => p.delta * 180 / Math.PI).filter(isFinite);
  const allW = [...olPts, ...ctrlPts].map(p => p.domega).filter(isFinite);
  const dMin = Math.min(...allD), dMax = Math.max(...allD);
  const wMin = Math.min(...allW), wMax = Math.max(...allW);
  const dPad = (dMax - dMin) * 0.15 + 3;
  const wPad = (wMax - wMin) * 0.15 + 0.05;

  const Xt   = t => lin(t, 0, tEnd, ml, W - mr);
  const Ydel = v => lin(v, dMin-dPad, dMax+dPad, mid-2, mt);
  const Ydom = v => lin(v, wMin-wPad, wMax+wPad, SH-mb, mid+sep);

  const olDPath = svgPath(olPts,   p => Xt(p.t), p => Ydel(p.delta*180/Math.PI), [mt, mid]);
  const clDPath = svgPath(ctrlPts, p => Xt(p.t), p => Ydel(p.delta*180/Math.PI), [mt, mid]);
  const olWPath = svgPath(olPts,   p => Xt(p.t), p => Ydom(p.domega), [mid+sep, SH-mb]);
  const clWPath = svgPath(ctrlPts, p => Xt(p.t), p => Ydom(p.domega), [mid+sep, SH-mb]);

  const tStep = niceStep(tEnd / 5);

  return (
    <div style={{ width:"100%", height:"100%", overflowY:"auto",
      padding:"24px 32px", display:"flex", flexDirection:"column", gap:20 }}>

      {/* ── Mode switcher ── */}
      <div style={{ display:"flex", gap:6, alignItems:"center", flexWrap:"wrap" }}>
        {[["pp","⊕ Pole Placement","B.1"],["lqr","◎ LQR","B.2"],["lue","⊡ Observer","B.3"],["kal","∿ Kalman","B.4"],["lqg","⊛ LQG","B.5"]].map(([id,lbl,sub]) => (
          <button key={id} onClick={() => setMode(id)} style={{
            background: mode===id ? K.card : "transparent",
            border: `1px solid ${mode===id ? K.orange : K.border}`,
            color: mode===id ? K.orange : K.muted,
            borderRadius:5, padding:"5px 18px", fontSize:12,
            cursor:"pointer", fontFamily:"inherit",
          }}>
            {lbl}{" "}<span style={{ fontSize:9, color:K.muted }}>App. {sub}</span>
          </button>
        ))}
        <span style={{ color:K.muted, fontSize:9, marginLeft:6 }}>
          {mode==="pp"  ? "Exact eigenvalue placement via Ackermann's formula"
          : mode==="lqr" ? "Optimal Q/R trade-off via analytical CARE"
          : mode==="lue" ? "Deterministic observer — poles placed 3–5× faster than plant"
          : mode==="kal" ? "Optimal observer — noise covariances Qn/Rn drive gains"
          :                "LQR + Kalman: separation principle (B.2 + B.4 combined)"}
        </span>
        {D >= 0.4 && mode !== "lqr" && (
          <span style={{ color:K.amber, fontSize:9, marginLeft:"auto" }}>
            Tip: lower D below 0.4 to see underdamped oscillation
          </span>
        )}
      </div>

      {/* ── Sliders + results card (mode-dependent) ── */}
      <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr 1fr", gap:14 }}>
        {mode === "pp" ? (<>
          <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px" }}>
            <div style={{ display:"flex", justifyContent:"space-between", marginBottom:6 }}>
              <span style={{ color:K.purple, fontWeight:700, fontSize:13 }}>ζ_d</span>
              <span style={{ color:K.white, fontFamily:"monospace" }}>{zetaD.toFixed(2)}</span>
            </div>
            <input type="range" min={0.1} max={0.95} step={0.05} value={zetaD}
              onChange={e => setZetaD(+e.target.value)}
              style={{ width:"100%", accentColor:K.purple, cursor:"pointer" }} />
            <div style={{ fontSize:8.5, color:K.muted, marginTop:2 }}>desired damping ratio</div>
          </div>
          <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px" }}>
            <div style={{ display:"flex", justifyContent:"space-between", marginBottom:6 }}>
              <span style={{ color:K.teal, fontWeight:700, fontSize:13 }}>ωn_d [rad/s]</span>
              <span style={{ color:K.white, fontFamily:"monospace" }}>{wnD.toFixed(1)}</span>
            </div>
            <input type="range" min={0.5} max={12} step={0.5} value={wnD}
              onChange={e => setWnD(+e.target.value)}
              style={{ width:"100%", accentColor:K.teal, cursor:"pointer" }} />
            <div style={{ fontSize:8.5, color:K.muted, marginTop:2 }}>OL ωn = {f2(sys.omega_n)} rad/s</div>
          </div>
          <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px" }}>
            <div style={{ color:K.amber, fontSize:9, letterSpacing:"0.1em", textTransform:"uppercase", marginBottom:8, fontWeight:700 }}>Ackermann gains</div>
            {[
              { l:"k₁ (angle)", v:f3(k1), c:k1>=0?K.green:K.orange, n:k1>=0?"adds sync.":"reduces sync." },
              { l:"k₂ (speed)", v:f3(k2), c:k2>=0?K.green:K.orange, n:k2>=0?"adds damp.":"reduces damp." },
              { l:"CL Re(λ)", v:`${f3(-sigmaD)} rad/s`, c:K.blue },
              { l:"CL Im(λ)", v:`±${f3(wdD)} rad/s`,   c:K.purple },
            ].map(({ l, v, c, n }) => (
              <div key={l} style={{ display:"flex", justifyContent:"space-between", padding:"3px 0", borderBottom:`1px solid ${K.border}`, fontSize:10 }}>
                <span style={{ color:K.muted }}>{l}<span style={{ fontSize:8, marginLeft:3 }}>({n})</span></span>
                <span style={{ color:c, fontFamily:"monospace" }}>{v}</span>
              </div>
            ))}
          </div>
        </>) : mode === "lqr" ? (<>
          {[
            { lbl:"Qδ", val:qDel, set:setQDel, min:0.1, max:100, step:0.5, col:K.amber,
              note:"angle weight · Bryson: 1/δmax² (δmax=0.5→Qδ≈4)" },
            { lbl:"QΔω", val:qOme, set:setQOme, min:1, max:500, step:5, col:K.green,
              note:"speed weight · Bryson: 1/Δωmax² (0.1 rad/s→100)" },
            { lbl:"R", val:rLqr, set:setRLqr, min:0.1, max:200, step:1, col:K.red,
              note:"effort penalty · Bryson: 1/ΔPmmax² (0.2 pu→25)" },
          ].map(({ lbl, val, set, min, max, step, col, note }) => (
            <div key={lbl} style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px" }}>
              <div style={{ display:"flex", justifyContent:"space-between", marginBottom:6 }}>
                <span style={{ color:col, fontWeight:700, fontSize:13 }}>{lbl}</span>
                <span style={{ color:K.white, fontFamily:"monospace" }}>{val.toFixed(1)}</span>
              </div>
              <input type="range" min={min} max={max} step={step} value={val}
                onChange={e => set(+e.target.value)}
                style={{ width:"100%", accentColor:col, cursor:"pointer" }} />
              <div style={{ fontSize:8.5, color:K.muted, marginTop:3 }}>{note}</div>
            </div>
          ))}
        </>) : mode === "lue" ? (<>
          <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px" }}>
            <div style={{ display:"flex", justifyContent:"space-between", marginBottom:6 }}>
              <span style={{ color:K.purple, fontWeight:700, fontSize:13 }}>ζ_o</span>
              <span style={{ color:K.white, fontFamily:"monospace" }}>{zetaO.toFixed(2)}</span>
            </div>
            <input type="range" min={0.1} max={1.0} step={0.05} value={zetaO}
              onChange={e => setZetaO(+e.target.value)}
              style={{ width:"100%", accentColor:K.purple, cursor:"pointer" }} />
            <div style={{ fontSize:8.5, color:K.muted, marginTop:2 }}>observer damping ratio</div>
          </div>
          <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px" }}>
            <div style={{ display:"flex", justifyContent:"space-between", marginBottom:6 }}>
              <span style={{ color:K.orange, fontWeight:700, fontSize:13 }}>ωn_o [rad/s]</span>
              <span style={{ color:K.white, fontFamily:"monospace" }}>{wnO.toFixed(1)}</span>
            </div>
            <input type="range" min={1} max={30} step={0.5} value={wnO}
              onChange={e => setWnO(+e.target.value)}
              style={{ width:"100%", accentColor:K.orange, cursor:"pointer" }} />
            <div style={{ fontSize:8.5, color:K.muted, marginTop:2 }}>
              rule: ωn_o ≈ 3–5× ωn_plant ({f2(sys.omega_n)} rad/s)
            </div>
          </div>
          <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px" }}>
            <div style={{ color:K.amber, fontSize:9, letterSpacing:"0.1em", textTransform:"uppercase", marginBottom:8, fontWeight:700 }}>Ackermann gains (dual)</div>
            {[
              { l:"l₁ (angle)", v:f3(obs.l1) },
              { l:"l₂ (speed)", v:f3(obs.l2) },
              { l:"Obs Re(λ)", v:`${f3(-obsSigma)} rad/s` },
              { l:"Obs Im(λ)", v:`±${f3(obsWd)} rad/s` },
            ].map(({ l, v }) => (
              <div key={l} style={{ display:"flex", justifyContent:"space-between", padding:"3px 0", borderBottom:`1px solid ${K.border}`, fontSize:10 }}>
                <span style={{ color:K.muted }}>{l}</span>
                <span style={{ color:K.orange, fontFamily:"monospace" }}>{v}</span>
              </div>
            ))}
          </div>
        </>) : mode === "kal" ? (<>
          {[
            { lbl:"Qd", val:kfQd, set:setKfQd, min:0.001, max:1,   step:0.01, col:K.blue,
              note:"process noise on δ — load angle disturbance σ²" },
            { lbl:"Qω", val:kfQw, set:setKfQw, min:0.01,  max:10,  step:0.1,  col:K.teal,
              note:"process noise on Δω — load/renewable intermittency σ²" },
            { lbl:"Rn", val:kfRn, set:setKfRn, min:0.001, max:0.5, step:0.005, col:K.purple,
              note:"Δω measurement noise — PMU frequency resolution σ²" },
          ].map(({ lbl, val, set, min, max, step, col, note }) => (
            <div key={lbl} style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px" }}>
              <div style={{ display:"flex", justifyContent:"space-between", marginBottom:6 }}>
                <span style={{ color:col, fontWeight:700, fontSize:13 }}>{lbl}</span>
                <span style={{ color:K.white, fontFamily:"monospace" }}>{val.toFixed(3)}</span>
              </div>
              <input type="range" min={min} max={max} step={step} value={val}
                onChange={e => set(+e.target.value)}
                style={{ width:"100%", accentColor:col, cursor:"pointer" }} />
              <div style={{ fontSize:8.5, color:K.muted, marginTop:3 }}>{note}</div>
            </div>
          ))}
        </>) : mode === "lqg" ? (<>
          <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px", gridColumn:"span 3" }}>
            <div style={{ color:K.amber, fontSize:9, letterSpacing:"0.1em", textTransform:"uppercase", marginBottom:8, fontWeight:700 }}>LQG = LQR (B.2) + Kalman Filter (B.4) — Separation Principle</div>
            <div style={{ display:"flex", gap:24, flexWrap:"wrap", fontSize:10.5, fontFamily:"monospace", color:K.text, lineHeight:2 }}>
              <div><span style={{ color:K.teal }}>Controller K:</span> k₁={lqr?f3(lqr.k1):"—"}, k₂={lqr?f3(lqr.k2):"—"}</div>
              <div><span style={{ color:K.purple }}>Observer L:</span> l₁={kal?f3(kal.l1):"—"}, l₂={kal?f3(kal.l2):"—"}</div>
              <div style={{ color:K.muted, fontSize:9 }}>Uses current LQR Q/R and Kalman Qn/Rn settings — adjust in those tabs.</div>
            </div>
          </div>
        </>) : null}
      </div>

      {/* ── Formula / P-matrix info bar ── */}
      {mode === "pp" ? (
        <div style={{ background:K.card, border:`1px solid ${K.border}`,
          borderRadius:8, padding:"12px 16px", display:"flex", gap:32, alignItems:"center", flexWrap:"wrap" }}>
          <div>
            <div style={{ color:K.muted, fontSize:9, letterSpacing:"0.12em", textTransform:"uppercase", marginBottom:6 }}>A_cl = A − B·K</div>
            <div style={{ fontFamily:"monospace", fontSize:10.5, color:K.text, lineHeight:2 }}>
              [ 0,  1 ]<br/>
              [ {f3(-wnD*wnD)},  {f3(-2*sigmaD)} ]
            </div>
          </div>
          <div style={{ borderLeft:`1px solid ${K.border}`, paddingLeft:28 }}>
            <div style={{ color:K.muted, fontSize:9, letterSpacing:"0.12em", textTransform:"uppercase", marginBottom:6 }}>Ackermann (2×2)</div>
            <div style={{ fontFamily:"monospace", fontSize:10.5, color:K.text, lineHeight:2 }}>
              k₁ = M·ωn_d² − Ks = {f3(k1)}<br/>
              k₂ = 2M·ζ_d·ωn_d − D = {f3(k2)}
            </div>
          </div>
        </div>
      ) : lqr ? (
        <div style={{ background:K.card, border:`1px solid ${K.border}`,
          borderRadius:8, padding:"12px 16px", display:"flex", gap:32, alignItems:"center", flexWrap:"wrap" }}>
          <div>
            <div style={{ color:K.muted, fontSize:9, letterSpacing:"0.12em", textTransform:"uppercase", marginBottom:6 }}>CARE solution P (symmetric)</div>
            <div style={{ fontFamily:"monospace", fontSize:10.5, color:K.text, lineHeight:2 }}>
              [ {f3(lqr.p11)},  {f3(lqr.p12)} ]<br/>
              [ {f3(lqr.p12)},  {f3(lqr.p22)} ]
            </div>
          </div>
          <div style={{ borderLeft:`1px solid ${K.border}`, paddingLeft:28 }}>
            <div style={{ color:K.muted, fontSize:9, letterSpacing:"0.12em", textTransform:"uppercase", marginBottom:6 }}>LQR gains K = R⁻¹BᵀP</div>
            <div style={{ fontFamily:"monospace", fontSize:10.5, color:K.text, lineHeight:2 }}>
              k₁ = p₁₂/(r·M) = {f3(lqr.k1)}<br/>
              k₂ = p₂₂/(r·M) = {f3(lqr.k2)}
            </div>
          </div>
          {lqrCl && (
            <div style={{ borderLeft:`1px solid ${K.border}`, paddingLeft:28 }}>
              <div style={{ color:K.muted, fontSize:9, letterSpacing:"0.12em", textTransform:"uppercase", marginBottom:6 }}>Closed-loop poles</div>
              <div style={{ fontFamily:"monospace", fontSize:10.5, color:K.text, lineHeight:2 }}>
                Re = {f3(-lqrCl.sigma)} rad/s<br/>
                Im = ±{f3(lqrCl.wd)} rad/s
              </div>
            </div>
          )}
        </div>
      ) : mode === "lue" ? (
        <div style={{ background:K.card, border:`1px solid ${K.border}`,
          borderRadius:8, padding:"12px 16px", display:"flex", gap:32, alignItems:"center", flexWrap:"wrap" }}>
          <div>
            <div style={{ color:K.muted, fontSize:9, letterSpacing:"0.12em", textTransform:"uppercase", marginBottom:6 }}>A − L·C (observer, C=[0,1])</div>
            <div style={{ fontFamily:"monospace", fontSize:10.5, color:K.text, lineHeight:2 }}>
              [ 0,  {f3(1 - obs.l1)} ]<br/>
              [ {f3(-sys.Ks/M)},  {f3(-D/M - obs.l2)} ]
            </div>
          </div>
          <div style={{ borderLeft:`1px solid ${K.border}`, paddingLeft:28 }}>
            <div style={{ color:K.muted, fontSize:9, letterSpacing:"0.12em", textTransform:"uppercase", marginBottom:6 }}>Dual Ackermann gains L</div>
            <div style={{ fontFamily:"monospace", fontSize:10.5, color:K.text, lineHeight:2 }}>
              l₁ = 1 − ωn_o²·M/Ks = {f3(obs.l1)}<br/>
              l₂ = 2ζ_o·ωn_o − D/M = {f3(obs.l2)}
            </div>
          </div>
          <div style={{ borderLeft:`1px solid ${K.border}`, paddingLeft:28 }}>
            <div style={{ color:K.muted, fontSize:9, letterSpacing:"0.12em", textTransform:"uppercase", marginBottom:6 }}>Observer poles</div>
            <div style={{ fontFamily:"monospace", fontSize:10.5, color:K.text, lineHeight:2 }}>
              Re = {f3(-obsSigma)} rad/s<br/>
              Im = ±{f3(obsWd)} rad/s
            </div>
          </div>
        </div>
      ) : mode === "kal" ? (
        kal ? (
          <div style={{ background:K.card, border:`1px solid ${K.border}`,
            borderRadius:8, padding:"12px 16px", display:"flex", gap:32, alignItems:"center", flexWrap:"wrap" }}>
            <div>
              <div style={{ color:K.muted, fontSize:9, letterSpacing:"0.12em", textTransform:"uppercase", marginBottom:6 }}>Filter CARE solution S (C=[0,1])</div>
              <div style={{ fontFamily:"monospace", fontSize:10.5, color:K.text, lineHeight:2 }}>
                [ {f3(kal.s11)},  {f3(kal.s12)} ]<br/>
                [ {f3(kal.s12)},  {f3(kal.s22)} ]
              </div>
            </div>
            <div style={{ borderLeft:`1px solid ${K.border}`, paddingLeft:28 }}>
              <div style={{ color:K.muted, fontSize:9, letterSpacing:"0.12em", textTransform:"uppercase", marginBottom:6 }}>Kalman gains L = S·Cᵀ/Rn</div>
              <div style={{ fontFamily:"monospace", fontSize:10.5, color:K.text, lineHeight:2 }}>
                l₁ = s₁₂/Rn = {f3(kal.l1)}<br/>
                l₂ = s₂₂/Rn = {f3(kal.l2)}
              </div>
            </div>
          </div>
        ) : <div style={{ color:K.red, fontSize:11 }}>Filter CARE failed — adjust Qn/Rn.</div>
      ) : mode === "lqg" ? (
        (lqr && kal) ? (
          <div style={{ background:K.card, border:`1px solid ${K.border}`,
            borderRadius:8, padding:"12px 16px", display:"flex", gap:32, alignItems:"center", flexWrap:"wrap" }}>
            <div>
              <div style={{ color:K.muted, fontSize:9, letterSpacing:"0.12em", textTransform:"uppercase", marginBottom:6 }}>LQR poles (controller)</div>
              <div style={{ fontFamily:"monospace", fontSize:10.5, color:K.text, lineHeight:2 }}>
                K = [{f3(lqr.k1)}, {f3(lqr.k2)}]
              </div>
            </div>
            <div style={{ borderLeft:`1px solid ${K.border}`, paddingLeft:28 }}>
              <div style={{ color:K.muted, fontSize:9, letterSpacing:"0.12em", textTransform:"uppercase", marginBottom:6 }}>Kalman poles (observer)</div>
              <div style={{ fontFamily:"monospace", fontSize:10.5, color:K.text, lineHeight:2 }}>
                L = [{f3(kal.l1)}, {f3(kal.l2)}]ᵀ
              </div>
            </div>
            <div style={{ borderLeft:`1px solid ${K.border}`, paddingLeft:28 }}>
              <div style={{ color:K.muted, fontSize:9, letterSpacing:"0.12em", textTransform:"uppercase", marginBottom:6 }}>Separation principle</div>
              <div style={{ fontFamily:"monospace", fontSize:10.5, color:K.text, lineHeight:2 }}>
                CL poles = K-poles ∪ L-poles<br/>
                4 eigenvalues total (2+2)
              </div>
            </div>
          </div>
        ) : <div style={{ color:K.red, fontSize:11 }}>LQG requires valid LQR and Kalman solutions.</div>
      ) : (
        <div style={{ color:K.red, fontSize:11 }}>CARE returned no solution — adjust Q/R.</div>
      )}

      {/* ── Time-domain comparison ── */}
      <div style={{ background:K.card, border:`1px solid ${K.border}`,
        borderRadius:8, overflow:"hidden" }}>
        <div style={{ padding:"8px 14px", borderBottom:`1px solid ${K.border}`,
          display:"flex", gap:20, alignItems:"center", fontSize:9.5 }}>
          <span style={{ color:K.blue }}>— open-loop</span>
          <span style={{ color: mode==="pp"?K.green : mode==="lqr"?K.teal : mode==="lue"?K.orange : mode==="kal"?K.purple : K.amber }}>
            — {mode==="pp"?"pole placement" : mode==="lqr"?"LQR" : mode==="lue"?"observer (K·x̂)" : mode==="kal"?"Kalman (K·x̂)" : "LQG"}
          </span>
          {(mode==="lue"||mode==="kal"||mode==="lqg") && <span style={{ color:mode==="lue"?K.orange:mode==="kal"?K.purple:K.amber, opacity:0.6 }}>- - estimated x̂</span>}
          <span style={{ color:K.muted }}>fault cleared at t_c=0.1 s</span>
        </div>
        <svg viewBox={`0 0 ${W} ${SH}`} style={{ width:"100%", display:"block" }}>
          <rect x={ml} y={mt}      width={pw} height={mid-mt-2}        fill={K.grid} />
          <rect x={ml} y={mid+sep} width={pw} height={SH-mb-mid-sep}   fill={K.grid} />
          {Array.from({ length: Math.floor(tEnd / tStep) + 1 }, (_, i) => i * tStep)
            .filter(t => t <= tEnd + 0.01).map(t => (
            <g key={t}>
              <line x1={Xt(t)} x2={Xt(t)} y1={mt} y2={SH-mb} stroke={K.border} strokeWidth={0.6} />
              <text x={Xt(t)} y={SH-mb+12} textAnchor="middle" fontSize={8.5} fill={K.muted}>{t.toFixed(1)}s</text>
            </g>
          ))}
          <line x1={Xt(0.1)} x2={Xt(0.1)} y1={mt} y2={SH-mb}
            stroke={K.red} strokeWidth={1.2} strokeDasharray="4,3" opacity={0.7} />
          {/* δ₀ reference */}
          <line x1={ml} x2={W-mr} y1={Ydel(sys.delta0*180/Math.PI)} y2={Ydel(sys.delta0*180/Math.PI)}
            stroke={K.muted} strokeWidth={0.7} strokeDasharray="3,4" />
          <line x1={ml} x2={W-mr} y1={Ydom(0)} y2={Ydom(0)}
            stroke={K.muted} strokeWidth={0.7} strokeDasharray="3,4" />
          {/* Open-loop paths */}
          {olDPath && <path d={olDPath} fill="none" stroke={K.blue}  strokeWidth={1.8} />}
          {olWPath && <path d={olWPath} fill="none" stroke={K.blue}  strokeWidth={1.8} />}
          {/* Closed-loop paths */}
          {(() => {
            const col = mode==="pp"?K.green : mode==="lqr"?K.teal : mode==="lue"?K.orange : mode==="kal"?K.purple : K.amber;
            return (<>
              {clDPath && <path d={clDPath} fill="none" stroke={col} strokeWidth={2.2} />}
              {clWPath && <path d={clWPath} fill="none" stroke={col} strokeWidth={2.2} />}
            </>);
          })()}
          {/* Estimated-state dashed traces for observer modes */}
          {(mode==="lue"||mode==="kal"||mode==="lqg") && (() => {
            const src  = mode==="lue" ? luePts : mode==="kal" ? kalPts : lqgPts;
            const col  = mode==="lue" ? K.orange : mode==="kal" ? K.purple : K.amber;
            const dhPath = svgPath(src, p => Xt(p.t), p => Ydel(p.dHat*180/Math.PI), [mt, mid]);
            const ohPath = svgPath(src, p => Xt(p.t), p => Ydom(p.oHat), [mid+sep, SH-mb]);
            return (<>
              {dhPath && <path d={dhPath} fill="none" stroke={col} strokeWidth={1.4} strokeDasharray="5,3" opacity={0.7} />}
              {ohPath && <path d={ohPath} fill="none" stroke={col} strokeWidth={1.4} strokeDasharray="5,3" opacity={0.7} />}
            </>);
          })()}
          <text x={ml+8} y={mt+14}      fontSize={9} fill={K.blue}>δ [deg]</text>
          <text x={ml+8} y={mid+sep+14} fontSize={9} fill={K.blue}>Δω [rad/s]</text>
          <text x={W/2}  y={SH-3} textAnchor="middle" fontSize={9} fill={K.muted}>Time [s]</text>
        </svg>
      </div>

      {/* ── Footer note ── */}
      <div style={{ fontSize:9.5, color:K.muted, lineHeight:1.7 }}>
        {mode === "pp"
          ? "Pole Placement places eigenvalues exactly. k₂>0 adds damping torque — same principle as a PSS. k₁>0 adds synchronising torque."
          : mode === "lqr"
          ? "LQR minimises J=∫(Qδ·δ²+QΔω·Δω²+R·u²)dt. Increasing Qδ/QΔω vs R → more aggressive gains. Bryson's rule: set Q=diag(1/x²max), R=1/u²max."
          : mode === "lue"
          ? "Luenberger observer reconstructs [δ̂,Δω̂] from y=Δω (C=[0,1]). Dual Ackermann places observer poles 3–5× faster than plant. u=−K·x̂ (output feedback). Dashed = estimated state converging to true trajectory."
          : mode === "kal"
          ? "Kalman filter is the LQR dual: filter CARE AS+SAᵀ−SCᵀRn⁻¹CS+Qn=0 → L=SCᵀ/Rn. Larger Qn/Rn → more aggressive observer. Optimal in minimum-variance sense for Gaussian noise."
          : "LQG = LQR controller (K) + Kalman filter (L). Certainty Equivalence: u=−K·x̂. Separation Principle: CL poles = K-poles ∪ L-poles independently. Adjust weights in LQR/Kalman tabs."}
      </div>

    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  ROOT COMPONENT
// ═══════════════════════════════════════════════════════════════════
export default function PowerSystems() {
  const [params, setParams] = useState(DEFAULTS);
  const [activeTab, setTab] = useState("power-angle");
  const [chapter, setChapter] = useState('ch1');
  const [visited, setVisited] = useState(() => new Set(['ch1']));

  // Navigate to a chapter (marks it visited)
  const goTo = (id) => {
    const ch = CHAPTERS.find(c => c.id === id);
    if (!ch) return;
    const unlocked = ch.prereq.every(p => visited.has(p));
    if (!unlocked) return;
    setVisited(v => { const nv = new Set(v); nv.add(id); return nv; });
    setChapter(id);
  };

  // Is a given chapter accessible?
  const isUnlocked = (id) => {
    const ch = CHAPTERS.find(c => c.id === id);
    return ch ? ch.prereq.every(p => visited.has(p)) : false;
  };

  // Prev / Next in the ordered chapter list
  const chIdx   = CHAPTERS.findIndex(c => c.id === chapter);
  const prevCh  = chIdx > 0 ? CHAPTERS[chIdx - 1] : null;
  const nextCh  = chIdx < CHAPTERS.length - 1 ? CHAPTERS[chIdx + 1] : null;

  const setP = (k, v) => setParams(p => {
    const next = { ...p, [k]: +v };
    const newPmax = next.E_prime * next.V / next.Xs;
    if (next.Pm >= newPmax) next.Pm = Math.round(newPmax * 0.9 * 20) / 20;
    return next;
  });

  const sys = useMemo(() => computeSmib(params), [params]);
  const Pmax = params.E_prime * params.V / params.Xs;

  const headerBadges = sys ? [
    { l:`ωn = ${f3(sys.omega_n)} rad/s`, c: K.blue  },
    { l:`ζ  = ${f3(sys.zeta)}`,           c: sys.zeta >= 0.05 ? K.green : K.amber },
    { l:`δ₀ = ${f1(sys.delta0 * 180 / Math.PI)}°`, c: K.orange },
    { l:`fn = ${f3(sys.freq_Hz)} Hz`,      c: K.teal  },
  ] : [
    { l: "NO EQUILIBRIUM", c: K.red },
  ];

  return (
    <div style={{
      background: K.bg, height: "100vh", display: "flex",
      flexDirection: "column", color: K.text, overflow: "hidden",
      fontFamily: "'IBM Plex Mono','Fira Code',Consolas,monospace",
    }}>

      {/* CHAPTER NAV */}
      <div style={{
        background: K.bg, borderBottom: `1px solid ${K.border}`,
        padding: "5px 20px", display: "flex", gap: 6, flexShrink: 0,
        alignItems: "center", flexWrap: "wrap",
      }}>
        {CHAPTERS.map(({ id, label }) => {
          const active  = chapter === id;
          const unlocked = isUnlocked(id);
          const done    = visited.has(id) && !active;
          return (
            <button key={id} onClick={() => goTo(id)} style={{
              background: active ? K.surf : 'transparent',
              border: `1px solid ${active ? K.orange : unlocked ? K.border : K.dim}`,
              color: active ? K.orange : unlocked ? (done ? K.green : K.muted) : K.muted,
              borderRadius: 4, padding: "3px 10px", fontSize: 11,
              cursor: unlocked ? "pointer" : "not-allowed",
              fontFamily: "inherit", opacity: unlocked ? 1 : 0.4,
              position: "relative",
            }}>
              {done && <span style={{ color: K.green, marginRight: 3, fontSize: 10 }}>✓</span>}
              {!unlocked && <span style={{ color: K.muted, marginRight: 3, fontSize: 10 }}>⊘</span>}
              {label}
            </button>
          );
        })}
        {/* Progress pill */}
        <span style={{
          marginLeft: "auto", fontSize: 10, color: K.muted,
          border: `1px solid ${K.border}`, borderRadius: 10,
          padding: "2px 10px", whiteSpace: "nowrap",
        }}>
          {visited.size}/{CHAPTERS.length} chapters visited
        </span>
      </div>

      {chapter === 'ch1' && (<>
      {/* HEADER */}
      <div style={{
        background: K.surf, borderBottom: `1px solid ${K.border}`,
        padding: "10px 20px", display: "flex", alignItems: "center",
        gap: 12, flexWrap: "wrap", flexShrink: 0,
      }}>
        <div>
          <div style={{ fontSize: 9, letterSpacing: "0.2em",
            textTransform: "uppercase", color: K.orange, marginBottom: 2 }}>
            Power Systems · Chapter 1
          </div>
          <div style={{ fontSize: "1.05rem", color: K.white, fontWeight: 700,
            fontFamily: "Georgia,'Times New Roman',serif" }}>
            SMIB Classical Model — 2nd Order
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
        gridTemplateColumns: `repeat(${PARAMS.length},1fr)`, gap: 8, flexShrink: 0,
      }}>
        {PARAMS.map(({ k, label, desc, min, max, step, col }) => {
          const effMax = k === "Pm"
            ? Math.min(max, Math.round(Pmax * 0.95 * 20) / 20)
            : max;
          return (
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
              <input type="range" min={min} max={effMax} step={step} value={params[k]}
                onChange={e => setP(k, e.target.value)}
                style={{ width: "100%", accentColor: col, cursor: "pointer" }} />
              <div style={{ display: "flex", justifyContent: "space-between",
                fontSize: 8, color: K.muted, marginTop: 1 }}>
                <span>{min}</span><span>{effMax}</span>
              </div>
            </div>
          );
        })}
      </div>

      {/* TAB BAR */}
      <div style={{
        background: K.surf, borderBottom: `1px solid ${K.border}`,
        display: "flex", flexShrink: 0, paddingLeft: 4,
      }}>
        {TABS.map(({ id, label, glyph }) => {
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
        {/* Stability indicator — like NonlinearSystem's Hopf badge */}
        <div style={{ marginLeft:"auto", padding:"0 18px", display:"flex", alignItems:"center", gap:8, fontSize:10 }}>
          {sys ? (
            sys.zeta < 0 ? (
              <span style={{ color:K.red, fontWeight:700 }}>● UNSTABLE</span>
            ) : params.Pm >= sys.Pmax * 0.98 ? (
              <span style={{ color:K.amber }}>⚠ near saddle-node (Pm ≈ Pmax)</span>
            ) : sys.zeta < 0.05 ? (
              <span style={{ color:K.amber }}>⚠ low damping  damp={sys.zeta.toFixed(3)}</span>
            ) : (
              <span style={{ color:K.green }}>● stable  damp={sys.zeta.toFixed(3)}</span>
            )
          ) : (
            <span style={{ color:K.red }}>⊗ no equilibrium</span>
          )}
        </div>
      </div>

      {/* CONTENT */}
      <div style={{ flex: 1, overflow: "hidden", position: "relative" }}>
        {activeTab === "phase-portrait" && <PhasePortraitPlot sys={sys} params={params} />}
        {activeTab === "power-angle"    && <PowerAnglePlot    sys={sys} params={params} />}
        {activeTab === "pole-map"       && <PoleMapPlot       sys={sys} params={params} />}
        {activeTab === "time-domain"    && <TimeDomainPlot    sys={sys} params={params} />}
        {activeTab === "bifurcation"    && <BifurcationPlot   sys={sys} params={params} />}
        {activeTab === "system"         && <SystemPanel        sys={sys} params={params} />}
        {activeTab === "control"        && <ControlPanel1      sys={sys} params={params} />}
        {activeTab === "theory"         && <TheoryPanel        sys={sys} params={params} />}
      </div>
      </>)}
      {chapter === 'ch0' && <TaxonomyPage goTo={goTo} />}
      {chapter === 'ch2' && <Ch2 />}
      {chapter === 'ch3' && <Ch3 />}
      {chapter === 'ch4' && <Ch4 />}
      {chapter === 'ch5' && <Ch5 />}
      {chapter === 'ch6' && <Ch6 />}
      {chapter === 'ch7' && <Ch7 />}
      {chapter === 'ch8' && <Ch8 />}

      {/* BOTTOM NAV — Prev / Next */}
      <div style={{
        background: K.surf, borderTop: `1px solid ${K.border}`,
        padding: "6px 20px", display: "flex", alignItems: "center",
        justifyContent: "space-between", flexShrink: 0, gap: 12,
      }}>
        {/* Prev button */}
        {prevCh ? (
          <button onClick={() => goTo(prevCh.id)} style={{
            background: 'transparent',
            border: `1px solid ${K.border}`,
            color: K.muted, borderRadius: 4, padding: "4px 16px",
            fontSize: 12, cursor: "pointer", fontFamily: "inherit",
          }}>
            ← {prevCh.short}
          </button>
        ) : <span />}

        {/* Center: chapter position indicator */}
        <div style={{ display: "flex", gap: 5, alignItems: "center" }}>
          {CHAPTERS.map(({ id }) => (
            <div key={id} style={{
              width: id === chapter ? 18 : 7,
              height: 7,
              borderRadius: 4,
              background: id === chapter
                ? K.orange
                : visited.has(id)
                  ? K.green
                  : isUnlocked(id)
                    ? K.border
                    : K.dim,
              transition: "width 0.2s",
              cursor: isUnlocked(id) ? "pointer" : "default",
            }} onClick={() => isUnlocked(id) && goTo(id)} />
          ))}
        </div>

        {/* Next button */}
        {nextCh ? (
          <button
            onClick={() => isUnlocked(nextCh.id) && goTo(nextCh.id)}
            disabled={!isUnlocked(nextCh.id)}
            title={!isUnlocked(nextCh.id)
              ? `Complete prerequisites first: ${nextCh.prereq.join(', ')}`
              : `Go to ${nextCh.label}`}
            style={{
              background: isUnlocked(nextCh.id) ? K.orange : 'transparent',
              border: `1px solid ${isUnlocked(nextCh.id) ? K.orange : K.dim}`,
              color: isUnlocked(nextCh.id) ? K.bg : K.muted,
              borderRadius: 4, padding: "4px 16px",
              fontSize: 12,
              cursor: isUnlocked(nextCh.id) ? "pointer" : "not-allowed",
              fontFamily: "inherit", opacity: isUnlocked(nextCh.id) ? 1 : 0.45,
            }}>
            {nextCh.short} →
          </button>
        ) : (
          <span style={{ fontSize: 11, color: K.green }}>
            ✓ All chapters complete
          </span>
        )}
      </div>
    </div>
  );
}
