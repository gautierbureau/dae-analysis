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

  // Equilibrium: closed-form E'q(δ) from dE'q/dt=0, iterate on δ only.
  // dE'q/dt=0 → E'q = Efd - (Xd-X'd)·Id  and  Id = (E'q - V·cos δ)/Xt
  // Solving for E'q explicitly:
  //   E'q·(Xt + Xd - X'd) = Efd·Xt + (Xd - X'd)·V·cos δ
  //   E'q = (Efd·Xt + (Xd-X'd)·V·cos δ) / (Xt + Xd - X'd)
  const denom = Xt + Xd - Xdp; // = Xs + Xd (always > 0)

  // Good initial δ guess: use small-angle approx via E'q ≈ Efd·Xt/denom
  let delta = Math.asin(Math.min(0.95, Pm * denom / (Efd * Xt * V + 0.01)));
  let converged = false;
  for (let i = 0; i < 80; i++) {
    const EqEq  = (Efd * Xt + (Xd - Xdp) * V * Math.cos(delta)) / denom;
    if (EqEq <= 0) break; // no solution for this branch
    const Pmax_i = EqEq * V / Xt;
    if (Pmax_i < Pm + 1e-9) break; // Pm too high
    const dNew = Math.asin(Math.min(1 - 1e-9, Pm / Pmax_i));
    if (Math.abs(dNew - delta) < 1e-10) { delta = dNew; converged = true; break; }
    delta = 0.5 * delta + 0.5 * dNew;
  }
  if (!converged) return null;

  const delta0 = delta;
  const Eq0    = (Efd * Xt + (Xd - Xdp) * V * Math.cos(delta0)) / denom;
  if (Eq0 <= 0) return null;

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
//  ODE INTEGRATOR & FAULT SIMULATION (3rd order)
// ═══════════════════════════════════════════════════════════════════
function rk4Step3(f, t, x, dt) {
  const k1 = f(t, x);
  const k2 = f(t + dt / 2, x.map((xi, i) => xi + k1[i] * dt / 2));
  const k3 = f(t + dt / 2, x.map((xi, i) => xi + k2[i] * dt / 2));
  const k4 = f(t + dt, x.map((xi, i) => xi + k3[i] * dt));
  return x.map((xi, i) => xi + (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) * dt / 6);
}

// Simulate 3rd-order SMIB fault: 3-phase fault (Xt→∞) then cleared at clearTime
// State: [δ, Δω, E'q]
function simulateFault3(p, sys, clearTime = 0.1, tEnd = 8, dt = 0.01) {
  if (!sys) return [];
  const { H, D, Xdp, Xs, Efd, Td0p, Xd, V, Pm, f0 } = p;
  const omega_s = 2 * Math.PI * f0;
  const Xt_pre  = Xdp + Xs;

  const ode = (t, x) => {
    const [delta, domega, Eq] = x;
    const Xt_eff = t < clearTime ? 1e8 : Xt_pre; // fault: open circuit
    const Pe   = Eq * V / Xt_eff * Math.sin(delta);
    const Id   = (Eq - V * Math.cos(delta)) / Xt_eff;
    const dDelta = domega;
    const dOmega = (omega_s / (2 * H)) * (Pm - Pe - D * domega / omega_s);
    const dEq    = (Efd - Eq - (Xd - Xdp) * Id) / Td0p;
    return [dDelta, dOmega, dEq];
  };

  let x = [sys.delta0, 0, sys.Eq0];
  const pts = [];
  const skip = 2;
  for (let step = 0; step * dt <= tEnd; step++) {
    if (step % skip === 0) pts.push({ t: step * dt, delta: x[0], domega: x[1], Eq: x[2] });
    x = rk4Step3(ode, step * dt, x, dt);
    if (Math.abs(x[0]) > 4 * Math.PI || Math.abs(x[1]) > 50) break;
  }
  return pts;
}

// ═══════════════════════════════════════════════════════════════════
//  SVG HELPERS
// ═══════════════════════════════════════════════════════════════════
const lin = (v, d0, d1, r0, r1) => r0 + (v - d0) / (d1 - d0) * (r1 - r0);

// ═══════════════════════════════════════════════════════════════════
//  PHASE PORTRAIT (projected δ–Δω plane, colour-coded by E'q)
// ═══════════════════════════════════════════════════════════════════
// Simulate multiple trajectories from various initial δ offsets
function multiTrajectories3(p, sys, tEnd = 6, dt = 0.01) {
  if (!sys) return [];
  const { H, D, Xdp, Xs, Efd, Td0p, Xd, V, Pm, f0 } = p;
  const omega_s = 2 * Math.PI * f0;
  const Xt = Xdp + Xs;

  const ode = (t, x) => {
    const [delta, domega, Eq] = x;
    const Pe = Eq * V / Xt * Math.sin(delta);
    const Id = (Eq - V * Math.cos(delta)) / Xt;
    return [
      domega,
      (omega_s / (2 * H)) * (Pm - Pe - D * domega / omega_s),
      (Efd - Eq - (Xd - Xdp) * Id) / Td0p,
    ];
  };

  const offsets = [-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0];
  return offsets.map(dOff => {
    let x = [sys.delta0 + dOff, 0, sys.Eq0];
    const pts = [];
    for (let step = 0; step * dt <= tEnd; step++) {
      if (step % 3 === 0) pts.push({ d: x[0], w: x[1], Eq: x[2] });
      x = rk4Step3(ode, step * dt, x, dt);
      if (Math.abs(x[0]) > 4 * Math.PI || Math.abs(x[1]) > 30) break;
    }
    return pts;
  });
}

function PhasePortrait3({ sys, params }) {
  const trajs = useMemo(
    () => multiTrajectories3(params, sys),
    [params, sys]
  );

  if (!sys) {
    return (
      <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
        height:"100%", color:K.red, fontSize:13 }}>
        No equilibrium — adjust Pm or Efd
      </div>
    );
  }

  const W = 560, H_svg = 460;
  const ml = 56, mr = 24, mt = 20, mb = 40;
  const pw = W - ml - mr, ph = H_svg - mt - mb;

  // Determine bounds from all trajectories
  const allD = trajs.flatMap(t => t.map(p => p.d));
  const allW = trajs.flatMap(t => t.map(p => p.w));
  const allEq = trajs.flatMap(t => t.map(p => p.Eq));
  const dLo = Math.min(...allD, sys.delta0 - 0.2);
  const dHi = Math.max(...allD, sys.delta0 + 0.2);
  const wLo = Math.min(...allW, -0.2);
  const wHi = Math.max(...allW, 0.2);
  const eqLo = Math.min(...allEq);
  const eqHi = Math.max(...allEq);

  const px = d => lin(d, dLo, dHi, ml, ml + pw);
  const py = w => lin(w, wLo, wHi, mt + ph, mt);

  // Colour each point by E'q (cool=low, warm=high)
  const eqColor = (eq) => {
    const t = eqHi > eqLo ? (eq - eqLo) / (eqHi - eqLo) : 0.5;
    // interpolate teal→orange
    const r = Math.round(0x3d + t * (0xf5 - 0x3d));
    const g = Math.round(0xd6 + t * (0x89 - 0xd6));
    const b = Math.round(0xc8 + t * (0x4e - 0xc8));
    return `rgb(${r},${g},${b})`;
  };

  // Build coloured polylines: split each traj into segments by E'q
  const dTick = Array.from({ length: 7 }, (_, i) =>
    dLo + (i / 6) * (dHi - dLo)
  );
  const wTick = Array.from({ length: 5 }, (_, i) =>
    wLo + (i / 4) * (wHi - wLo)
  );

  // Equilibrium points
  const x0 = px(sys.delta0), y0 = py(0);
  const xu = px(sys.delta_u), yu = py(0);

  return (
    <div style={{ display:"flex", height:"100%", overflow:"hidden" }}>
      <div style={{ flex:"0 0 auto", padding:"12px 0 12px 12px", overflowY:"auto" }}>
        <svg viewBox={`0 0 ${W} ${H_svg}`} width={W} height={H_svg}>
          <defs>
            <clipPath id="pp3-clip">
              <rect x={ml} y={mt} width={pw} height={ph} />
            </clipPath>
          </defs>
          <rect x={ml} y={mt} width={pw} height={ph} fill={K.grid} rx={3} />
          {/* Grid */}
          {dTick.map((v, i) => (
            <line key={`d${i}`} x1={px(v)} y1={mt} x2={px(v)} y2={mt+ph}
              stroke={K.border} strokeWidth={0.5} />
          ))}
          {wTick.map((v, i) => (
            <line key={`w${i}`} x1={ml} y1={py(v)} x2={ml+pw} y2={py(v)}
              stroke={K.border} strokeWidth={0.5} />
          ))}
          {/* Δω=0 axis */}
          <line x1={ml} y1={y0} x2={ml+pw} y2={y0}
            stroke={K.muted} strokeWidth={0.8} strokeDasharray="4 3" />

          {/* Coloured trajectories */}
          {trajs.map((traj, ti) =>
            traj.slice(1).map((pt, si) => {
              const prev = traj[si];
              return (
                <line key={`${ti}-${si}`}
                  x1={px(prev.d)} y1={py(prev.w)}
                  x2={px(pt.d)}  y2={py(pt.w)}
                  stroke={eqColor(pt.Eq)} strokeWidth={1.4} opacity={0.85}
                  clipPath="url(#pp3-clip)" />
              );
            })
          )}

          {/* Stable eq. — filled green circle */}
          <circle cx={x0} cy={y0} r={5} fill={K.green} stroke={K.bg} strokeWidth={1.5}
            clipPath="url(#pp3-clip)" />
          <text x={x0+7} y={y0-6} fill={K.green} fontSize={9}
            clipPath="url(#pp3-clip)">
            δ₀={f1(sys.delta0 * 180 / Math.PI)}°
          </text>
          {/* Unstable eq. — open red circle */}
          <circle cx={xu} cy={yu} r={5} fill="none" stroke={K.red} strokeWidth={1.5}
            clipPath="url(#pp3-clip)" />
          <text x={xu+7} y={yu-6} fill={K.red} fontSize={9}
            clipPath="url(#pp3-clip)">
            δᵤ={f1(sys.delta_u * 180 / Math.PI)}°
          </text>

          {/* Axis labels */}
          <text x={ml + pw / 2} y={mt + ph + 30} textAnchor="middle"
            fill={K.muted} fontSize={10}>Rotor angle δ [rad]</text>
          <text x={14} y={mt + ph / 2} textAnchor="middle"
            fill={K.muted} fontSize={10}
            transform={`rotate(-90, 14, ${mt + ph / 2})`}>
            Speed deviation Δω [rad/s]
          </text>
          {/* Tick labels */}
          {dTick.map((v, i) => (
            <text key={`dtl${i}`} x={px(v)} y={mt+ph+14} textAnchor="middle"
              fill={K.muted} fontSize={8}>{v.toFixed(2)}</text>
          ))}
          {wTick.map((v, i) => (
            <text key={`wtl${i}`} x={ml-4} y={py(v)+4} textAnchor="end"
              fill={K.muted} fontSize={8}>{v.toFixed(2)}</text>
          ))}
        </svg>

        {/* E'q colour scale legend */}
        <div style={{ display:"flex", alignItems:"center", gap:8,
          padding:"4px 12px", fontSize:10, color:K.muted }}>
          <span>E'q lo={f3(eqLo)}</span>
          <div style={{
            width:120, height:8, borderRadius:4,
            background: `linear-gradient(to right, ${eqColor(eqLo)}, ${eqColor(eqHi)})`,
          }} />
          <span>hi={f3(eqHi)}</span>
        </div>
      </div>

      {/* Info panel */}
      <div style={{ flex:1, padding:"16px 20px", overflowY:"auto",
        display:"flex", flexDirection:"column", gap:12 }}>
        <div style={{ color:K.white, fontWeight:700, fontSize:13,
          borderBottom:`1px solid ${K.border}`, paddingBottom:6 }}>
          Phase Plane (δ–Δω)
        </div>
        <div style={{ fontSize:11, color:K.muted, lineHeight:1.7 }}>
          Projected phase portrait of the 3rd-order system onto the
          (δ, Δω) plane. Each trajectory is colour-coded by the
          instantaneous E'q value — teal indicates low (demagnetised),
          orange indicates high (over-excited).
        </div>
        {[
          ["δ₀ (stable eq.)",   `${f1(sys.delta0 * 180 / Math.PI)}°`],
          ["δᵤ (unstable eq.)", `${f1(sys.delta_u * 180 / Math.PI)}°`],
          ["E'q₀",              f3(sys.Eq0)],
          ["Pmax (Xt)",         f3(sys.Pmax)],
        ].map(([k, v]) => (
          <div key={k} style={{ display:"flex", justifyContent:"space-between",
            fontSize:12, borderBottom:`1px solid ${K.border}22`, paddingBottom:4 }}>
            <span style={{ color:K.muted }}>{k}</span>
            <span style={{ color:K.orange }}>{v}</span>
          </div>
        ))}
        <div style={{ fontSize:11, color:K.muted, marginTop:8, lineHeight:1.6 }}>
          Unlike the 2nd-order model, E'q varies during the transient.
          When E'q drops (flux weakening), the restoring torque decreases
          and the stability margin shrinks — the phase portrait captures
          this via the colour gradient along each trajectory.
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  TIME DOMAIN (3rd order — δ, Δω, E'q subplots)
// ═══════════════════════════════════════════════════════════════════
function svgPath3(data, xFn, yFn) {
  if (!data.length) return "";
  return data.map((d, i) => `${i === 0 ? "M" : "L"}${xFn(d).toFixed(1)},${yFn(d).toFixed(1)}`).join(" ");
}

function TimeDomain3({ sys, params }) {
  const [clearTime, setClearTime] = useState(0.1);

  const traj = useMemo(
    () => simulateFault3(params, sys, clearTime, 8, 0.01),
    [params, sys, clearTime]
  );

  if (!sys) {
    return (
      <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
        height:"100%", color:K.red, fontSize:13 }}>
        No equilibrium — adjust Pm or Efd
      </div>
    );
  }

  const W = 720, H_top = 160, H_mid = 140, H_bot = 130, gap = 10;
  const H_svg = H_top + gap + H_mid + gap + H_bot + 60;
  const ml = 56, mr = 24, mt = 16, mb = 40;
  const pw = W - ml - mr;

  const tEnd   = traj.length ? traj[traj.length - 1].t : 8;
  const dArr   = traj.map(d => d.delta * 180 / Math.PI);
  const wArr   = traj.map(d => d.domega);
  const eqArr  = traj.map(d => d.Eq);
  const tArr   = traj.map(d => d.t);

  const dMin = Math.min(...dArr, sys.delta0 * 180 / Math.PI - 5);
  const dMax = Math.max(...dArr, sys.delta0 * 180 / Math.PI + 5);
  const wMin = Math.min(...wArr, -0.5);
  const wMax = Math.max(...wArr,  0.5);
  const eMin = Math.min(...eqArr, sys.Eq0 - 0.1);
  const eMax = Math.max(...eqArr, sys.Eq0 + 0.1);

  const panel = (yTop, height, vMin, vMax) => ({
    x:  t => lin(t, 0, tEnd, ml, ml + pw),
    y:  v => lin(v, vMin, vMax, yTop + height, yTop),
    yTop, height, vMin, vMax,
  });

  const pD  = panel(mt, H_top, dMin - 2, dMax + 2);
  const pW  = panel(mt + H_top + gap, H_mid, wMin - 0.1, wMax + 0.1);
  const pEq = panel(mt + H_top + gap + H_mid + gap, H_bot, eMin - 0.05, eMax + 0.05);

  const tTicks = [0, 1, 2, 3, 4, 5, 6, 7, 8].filter(v => v <= tEnd + 0.5);
  const xClear = lin(clearTime, 0, tEnd, ml, ml + pw);

  const renderPanel = (p, color, label, unit, eqVal) => (
    <>
      <rect x={ml} y={p.yTop} width={pw} height={p.height}
        fill={K.grid} rx={2} />
      {/* Equilibrium dashed line */}
      <line x1={ml} y1={p.y(eqVal)} x2={ml+pw} y2={p.y(eqVal)}
        stroke={K.muted} strokeWidth={0.7} strokeDasharray="4 4" />
      {/* Fault clear line */}
      <line x1={xClear} y1={p.yTop} x2={xClear} y2={p.yTop + p.height}
        stroke={K.red} strokeWidth={1.2} strokeDasharray="3 3" />
      {/* Trajectory */}
      <path d={svgPath3(traj, d => p.x(d.t), d => {
        const v = label === "δ" ? d.delta * 180 / Math.PI
                : label === "Δω" ? d.domega : d.Eq;
        return p.y(v);
      })}
        fill="none" stroke={color} strokeWidth={1.5} clipPath="url(#td3-clip)" />
      {/* Y-axis label */}
      <text x={ml - 10} y={p.yTop + p.height / 2} textAnchor="middle"
        fill={color} fontSize={9.5}
        transform={`rotate(-90, ${ml - 10}, ${p.yTop + p.height / 2})`}>
        {label} [{unit}]
      </text>
      {/* Y min/max */}
      <text x={ml - 4} y={p.yTop + 10} textAnchor="end"
        fill={K.muted} fontSize={8}>{p.vMax.toFixed(1)}</text>
      <text x={ml - 4} y={p.yTop + p.height} textAnchor="end"
        fill={K.muted} fontSize={8}>{p.vMin.toFixed(1)}</text>
    </>
  );

  return (
    <div style={{ display:"flex", flexDirection:"column", height:"100%",
      overflow:"hidden", padding:12 }}>
      {/* Control bar */}
      <div style={{ display:"flex", gap:16, alignItems:"center",
        padding:"6px 8px", background:K.surf, borderRadius:4,
        border:`1px solid ${K.border}`, marginBottom:8, flexShrink:0 }}>
        <span style={{ color:K.muted, fontSize:11 }}>Fault clear time</span>
        <input type="range" min={0.02} max={0.5} step={0.01} value={clearTime}
          onChange={e => setClearTime(+e.target.value)}
          style={{ accentColor: K.red, cursor:"pointer", width:140 }} />
        <span style={{ color:K.red, fontSize:12, minWidth:40 }}>{clearTime.toFixed(2)} s</span>
        <span style={{ color:K.muted, fontSize:10 }}>
          3-phase bolted fault at t=0, cleared at tcl
        </span>
      </div>

      <div style={{ flex:1, overflowY:"auto" }}>
        <svg viewBox={`0 0 ${W} ${H_svg}`} width={W} height={H_svg}
          style={{ display:"block" }}>
          <defs>
            <clipPath id="td3-clip">
              <rect x={ml} y={mt} width={pw}
                height={pEq.yTop + pEq.height - mt} />
            </clipPath>
          </defs>
          {renderPanel(pD,  K.orange, "δ",  "deg",  sys.delta0 * 180 / Math.PI)}
          {renderPanel(pW,  K.blue,   "Δω", "rad/s", 0)}
          {renderPanel(pEq, K.teal,   "E'q","p.u.",  sys.Eq0)}
          {/* Shared time axis */}
          {tTicks.map(t => (
            <g key={t}>
              <line x1={lin(t, 0, tEnd, ml, ml+pw)}
                y1={pEq.yTop + pEq.height}
                x2={lin(t, 0, tEnd, ml, ml+pw)}
                y2={pEq.yTop + pEq.height + 5}
                stroke={K.muted} strokeWidth={0.8} />
              <text x={lin(t, 0, tEnd, ml, ml+pw)}
                y={pEq.yTop + pEq.height + 15}
                textAnchor="middle" fill={K.muted} fontSize={9}>{t}</text>
            </g>
          ))}
          <text x={ml + pw / 2} y={H_svg - 4} textAnchor="middle"
            fill={K.muted} fontSize={10}>Time [s]</text>
        </svg>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  POLE MAP (3rd order — 3 eigenvalues)
// ═══════════════════════════════════════════════════════════════════
function PoleMap3({ sys, params }) {
  if (!sys) {
    return (
      <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
        height:"100%", color:K.red, fontSize:13 }}>
        No equilibrium — adjust Pm or Efd
      </div>
    );
  }

  const W = 560, H_svg = 420;
  const ml = 64, mr = 24, mt = 24, mb = 44;
  const pw = W - ml - mr, ph = H_svg - mt - mb;

  const roots = sys.roots;

  // Determine axis bounds that nicely fit all poles
  const allRe = roots.map(r => r.re);
  const allIm = roots.map(r => Math.abs(r.im));
  const reMin = Math.min(...allRe) * 1.4 - 0.5;
  const reMax = Math.max(0.5, Math.max(...allRe) * 1.4 + 0.5);
  const imMax = Math.max(2, Math.max(...allIm) * 1.4 + 0.5);
  const imMin = -imMax;

  const px = re => lin(re, reMin, reMax, ml, ml + pw);
  const py = im => lin(im, imMin, imMax, mt + ph, mt);

  // Tick values
  const reTicks = [];
  const step_re = (reMax - reMin) / 5;
  for (let v = Math.ceil(reMin / step_re) * step_re; v <= reMax + 1e-9; v += step_re) {
    reTicks.push(Math.round(v * 10) / 10);
  }
  const imTicks = [];
  const step_im = imMax / 3;
  for (let v = -imMax; v <= imMax + 1e-9; v += step_im) {
    imTicks.push(Math.round(v * 10) / 10);
  }

  const xO = px(0), yO = py(0);

  // Pole colours: EM pair = blue, electrical = teal
  // Sort roots: the real root is the electrical mode (largest |re|, im=0)
  const sorted = [...roots].sort((a, b) => Math.abs(b.im) - Math.abs(a.im));
  // sorted[0],[1] = complex pair (EM mode), sorted[2] = real (electrical mode)
  const emPoles  = sorted.filter(r => r.im !== 0);
  const elecPole = sorted.find(r => r.im === 0) || sorted[2];

  const emPairRoot = emPoles[0] || roots[0];
  const omega_n_em = Math.sqrt(emPairRoot.re * emPairRoot.re + emPairRoot.im * emPairRoot.im);
  const zeta_em = omega_n_em > 1e-9 ? -emPairRoot.re / omega_n_em : 0;
  const freq_em = Math.abs(emPairRoot.im) / (2 * Math.PI);

  return (
    <div style={{ display:"flex", height:"100%", overflow:"hidden" }}>
      {/* SVG */}
      <div style={{ flex:"0 0 auto", padding:"12px 0 12px 12px" }}>
        <svg viewBox={`0 0 ${W} ${H_svg}`} width={W} height={H_svg}>
          <defs>
            <clipPath id="pm3-clip">
              <rect x={ml} y={mt} width={pw} height={ph} />
            </clipPath>
          </defs>
          {/* Background */}
          <rect x={ml} y={mt} width={pw} height={ph}
            fill={K.grid} rx={3} />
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
          {/* Axis labels */}
          <text x={ml + pw / 2} y={mt + ph + 34} textAnchor="middle"
            fill={K.muted} fontSize={10}>Real axis σ [rad/s]</text>
          <text x={14} y={mt + ph / 2} textAnchor="middle"
            fill={K.muted} fontSize={10}
            transform={`rotate(-90, 14, ${mt + ph / 2})`}>
            Imaginary axis ω [rad/s]
          </text>
          {/* Tick labels */}
          {reTicks.map((v, i) => (
            <text key={`rtl${i}`} x={px(v)} y={mt+ph+14} textAnchor="middle"
              fill={K.muted} fontSize={8.5}>{v.toFixed(1)}</text>
          ))}
          {imTicks.map((v, i) => (
            <text key={`itl${i}`} x={ml-6} y={py(v)+4} textAnchor="end"
              fill={K.muted} fontSize={8.5}>{v.toFixed(1)}</text>
          ))}

          {/* EM mode constant-ωn circle */}
          {omega_n_em > 0.1 && (
            <circle cx={xO} cy={yO} r={omega_n_em / (reMax - reMin) * pw}
              fill="none" stroke={K.blue + "55"} strokeWidth={1}
              strokeDasharray="4 4" clipPath="url(#pm3-clip)" />
          )}
          {/* EM poles (blue ×) */}
          {emPoles.map((r, i) => (
            <g key={`em${i}`} clipPath="url(#pm3-clip)">
              <line x1={px(r.re)-7} y1={py(r.im)-7} x2={px(r.re)+7} y2={py(r.im)+7}
                stroke={K.blue} strokeWidth={2} />
              <line x1={px(r.re)+7} y1={py(r.im)-7} x2={px(r.re)-7} y2={py(r.im)+7}
                stroke={K.blue} strokeWidth={2} />
            </g>
          ))}
          {/* Electrical pole (teal ×) */}
          {elecPole && (
            <g clipPath="url(#pm3-clip)">
              <line x1={px(elecPole.re)-7} y1={py(elecPole.im)-7}
                x2={px(elecPole.re)+7} y2={py(elecPole.im)+7}
                stroke={K.teal} strokeWidth={2} />
              <line x1={px(elecPole.re)+7} y1={py(elecPole.im)-7}
                x2={px(elecPole.re)-7} y2={py(elecPole.im)+7}
                stroke={K.teal} strokeWidth={2} />
              <text x={px(elecPole.re)+10} y={py(elecPole.im)-6}
                fill={K.teal} fontSize={9}>λ₃={f2(elecPole.re)}</text>
            </g>
          )}
          {/* EM label */}
          {emPoles[0] && (
            <text x={px(emPoles[0].re)+10} y={py(emPoles[0].im)-6}
              fill={K.blue} fontSize={9} clipPath="url(#pm3-clip)">
              λ₁={f2(emPoles[0].re)}±{f2(Math.abs(emPoles[0].im))}j
            </text>
          )}
        </svg>
      </div>

      {/* INFO PANEL */}
      <div style={{
        flex: 1, padding: "16px 20px", overflowY: "auto",
        display: "flex", flexDirection: "column", gap: 12,
      }}>
        <div style={{ color: K.white, fontWeight: 700, fontSize: 13,
          borderBottom: `1px solid ${K.border}`, paddingBottom: 6 }}>
          Electromechanical Mode (EM)
        </div>
        {[
          ["λ₁,₂", emPoles[0] ? `${f3(emPoles[0].re)} ± ${f3(Math.abs(emPoles[0].im))}j` : "—"],
          ["ωn (EM)", `${f3(omega_n_em)} rad/s`],
          ["freq",   `${f3(freq_em)} Hz`],
          ["ζ (EM)", f3(zeta_em)],
        ].map(([k, v]) => (
          <div key={k} style={{ display:"flex", justifyContent:"space-between",
            fontSize:12, borderBottom:`1px solid ${K.border}22`, paddingBottom:4 }}>
            <span style={{ color: K.muted }}>{k}</span>
            <span style={{ color: K.blue }}>{v}</span>
          </div>
        ))}

        <div style={{ color: K.white, fontWeight: 700, fontSize: 13,
          borderBottom: `1px solid ${K.border}`, paddingBottom: 6, marginTop: 8 }}>
          Electrical Mode (flux)
        </div>
        {[
          ["λ₃",   elecPole ? f3(elecPole.re) : "—"],
          ["τ_E",  elecPole && elecPole.re < -1e-9 ? `${f3(-1 / elecPole.re)} s` : "—"],
        ].map(([k, v]) => (
          <div key={k} style={{ display:"flex", justifyContent:"space-between",
            fontSize:12, borderBottom:`1px solid ${K.border}22`, paddingBottom:4 }}>
            <span style={{ color: K.muted }}>{k}</span>
            <span style={{ color: K.teal }}>{v}</span>
          </div>
        ))}

        <div style={{ color: K.white, fontWeight: 700, fontSize: 13,
          borderBottom: `1px solid ${K.border}`, paddingBottom: 6, marginTop: 8 }}>
          Stability
        </div>
        <div style={{
          background: sys.stable ? K.green + "22" : K.red + "22",
          border: `1px solid ${sys.stable ? K.green : K.red}55`,
          borderRadius: 4, padding: "6px 10px", fontSize: 11,
          color: sys.stable ? K.green : K.red, textAlign: "center",
        }}>
          {sys.stable ? "All poles in LHP — STABLE" : "Pole(s) in RHP — UNSTABLE"}
        </div>

        <div style={{ marginTop: 8 }}>
          <div style={{ color: K.muted, fontSize: 10, marginBottom: 4,
            letterSpacing: "0.1em", textTransform: "uppercase" }}>A matrix (3×3)</div>
          {[
            ["0", "1", "0"],
            [f3(sys.a21), f3(sys.a22), f3(sys.a23)],
            [f3(sys.a31), "0", f3(sys.a33)],
          ].map((row, i) => (
            <div key={i} style={{ display:"flex", gap:4, marginBottom:2 }}>
              {["δ","Δω","E'q"].map((lbl, j) => (
                <span key={j} style={{
                  background: K.card, border: `1px solid ${K.border}`,
                  borderRadius: 3, padding: "2px 7px", fontSize: 10,
                  color: K.text, minWidth: 58, textAlign: "center",
                }}>{row[j]}</span>
              ))}
            </div>
          ))}
          <div style={{ display:"flex", gap:4, marginTop:2 }}>
            {["∂/∂δ","∂/∂Δω","∂/∂E'q"].map((h, j) => (
              <span key={j} style={{ fontSize:8, color:K.muted,
                minWidth:58, textAlign:"center" }}>{h}</span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  SYSTEM TAB — 3×3 A matrix, B/C vectors, PBH tests
// ═══════════════════════════════════════════════════════════════════
// Matrix multiply (2D arrays)
function matMul(A, B) {
  const n = A.length, m = B[0].length, p = B.length;
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: m }, (_, j) =>
      Array.from({ length: p }, (_, k) => A[i][k] * B[k][j]).reduce((a, b) => a + b, 0)
    )
  );
}
// Matrix determinant (3×3)
function det3(M) {
  return M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1])
        -M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0])
        +M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]);
}

function SystemPanel3({ sys, params }) {
  if (!sys) {
    return (
      <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
        height:"100%", color:K.red, fontSize:13 }}>
        No equilibrium — adjust Pm or Efd
      </div>
    );
  }

  const { a21, a22, a23, a31, a33, roots } = sys;
  const { Td0p, Xdp, Xs } = params;
  const Xt = Xdp + Xs;

  // A matrix (3×3), B vector (input: Efd), C vector (output: ΔVt ≈ E'q·cos... approx)
  // B = dF/dEfd = [0, 0, 1/Td0p]^T
  // C = dΔVt/dx ≈ [0, 0, 1] (simplified: ΔVt ≈ ΔE'q for lossless)
  const A = [[0, 1, 0], [a21, a22, a23], [a31, 0, a33]];
  const B = [[0], [0], [1 / Td0p]];
  const C = [[0, 0, 1]]; // output: E'q (proxy for terminal voltage)

  // Controllability matrix Wc = [B, AB, A²B]
  const AB  = matMul(A, B);
  const A2B = matMul(A, AB);
  const Wc  = [[B[0][0], AB[0][0], A2B[0][0]],
               [B[1][0], AB[1][0], A2B[1][0]],
               [B[2][0], AB[2][0], A2B[2][0]]];
  const rankWc = Math.abs(det3(Wc)) > 1e-6 ? 3 : "< 3 (uncontrollable)";

  // Observability matrix Wo = [C; CA; CA²]
  const CA  = matMul(C, A);
  const CA2 = matMul(C, matMul(A, A));
  const Wo  = [[C[0][0],  C[0][1],  C[0][2]],
               [CA[0][0], CA[0][1], CA[0][2]],
               [CA2[0][0],CA2[0][1],CA2[0][2]]];
  const rankWo = Math.abs(det3(Wo)) > 1e-6 ? 3 : "< 3 (unobservable)";

  const fmt = v => (Math.abs(v) < 0.0001 ? "0" : v.toFixed(4));
  const rows = ["δ", "Δω", "E'q"];

  return (
    <div style={{ height:"100%", overflowY:"auto", padding:"16px 24px",
      display:"flex", flexDirection:"column", gap:20 }}>

      <div style={{ color:K.white, fontWeight:700, fontSize:14,
        borderBottom:`1px solid ${K.border}`, paddingBottom:8 }}>
        Modal Analysis (3rd Order)
      </div>

      {/* Eigenvalues table */}
      <div>
        <div style={{ color:K.muted, fontSize:10, letterSpacing:"0.1em",
          textTransform:"uppercase", marginBottom:8 }}>Eigenvalues</div>
        <table style={{ borderCollapse:"collapse", fontSize:11, width:"100%" }}>
          <thead>
            <tr style={{ borderBottom:`1px solid ${K.border}` }}>
              {["Mode","λ (re)","λ (im)","Type","Stable"].map(h => (
                <th key={h} style={{ padding:"4px 8px", color:K.muted,
                  fontWeight:600, textAlign:"left" }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {roots.map((r, i) => {
              const isEM = r.im !== 0;
              const stable = r.re < 0;
              return (
                <tr key={i} style={{ borderBottom:`1px solid ${K.border}22` }}>
                  <td style={{ padding:"4px 8px", color: isEM ? K.blue : K.teal }}>
                    {isEM ? (i === 1 ? "EM (λ₁)" : "EM (λ₂)") : "Electrical (λ₃)"}
                  </td>
                  <td style={{ padding:"4px 8px", color:K.white,
                    fontFamily:"monospace" }}>{f3(r.re)}</td>
                  <td style={{ padding:"4px 8px", color:K.white,
                    fontFamily:"monospace" }}>{r.im !== 0 ? `${f3(r.im)}j` : "0"}</td>
                  <td style={{ padding:"4px 8px", color:K.muted }}>
                    {isEM ? "Complex" : "Real"}
                  </td>
                  <td style={{ padding:"4px 8px",
                    color: stable ? K.green : K.red }}>
                    {stable ? "✓" : "✗"}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* A matrix */}
      <div>
        <div style={{ color:K.muted, fontSize:10, letterSpacing:"0.1em",
          textTransform:"uppercase", marginBottom:8 }}>A Matrix (Jacobian)</div>
        <div style={{ display:"grid", gridTemplateColumns:"auto repeat(3,1fr)",
          gap:2, fontSize:10.5 }}>
          <div style={{ color:K.muted, padding:"3px 6px" }}></div>
          {rows.map(h => (
            <div key={h} style={{ color:K.muted, padding:"3px 6px",
              textAlign:"center", fontStyle:"italic" }}>{h}</div>
          ))}
          {A.map((row, i) => [
            <div key={`rl${i}`} style={{ color:K.muted, padding:"3px 6px",
              fontStyle:"italic" }}>{rows[i]}'</div>,
            ...row.map((v, j) => (
              <div key={`rv${i}${j}`} style={{
                background: K.card, border:`1px solid ${K.border}`,
                borderRadius:3, padding:"3px 8px", textAlign:"center",
                color: v !== 0 ? K.text : K.border, fontFamily:"monospace",
              }}>{fmt(v)}</div>
            )),
          ])}
        </div>
      </div>

      {/* B and C vectors */}
      <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:16 }}>
        <div>
          <div style={{ color:K.muted, fontSize:10, letterSpacing:"0.1em",
            textTransform:"uppercase", marginBottom:6 }}>B (input: Efd)</div>
          {B.map(([v], i) => (
            <div key={i} style={{ background:K.card, border:`1px solid ${K.border}`,
              borderRadius:3, padding:"3px 10px", marginBottom:2,
              color:K.purple, fontFamily:"monospace", fontSize:11 }}>
              {rows[i]}: {fmt(v)}
            </div>
          ))}
        </div>
        <div>
          <div style={{ color:K.muted, fontSize:10, letterSpacing:"0.1em",
            textTransform:"uppercase", marginBottom:6 }}>C (output: E'q≈ΔVt)</div>
          {C[0].map((v, i) => (
            <div key={i} style={{ background:K.card, border:`1px solid ${K.border}`,
              borderRadius:3, padding:"3px 10px", marginBottom:2,
              color:K.teal, fontFamily:"monospace", fontSize:11 }}>
              {rows[i]}: {fmt(v)}
            </div>
          ))}
        </div>
      </div>

      {/* Controllability / Observability */}
      <div>
        <div style={{ color:K.muted, fontSize:10, letterSpacing:"0.1em",
          textTransform:"uppercase", marginBottom:8 }}>Controllability / Observability</div>
        {[
          ["rank(Wc) — Controllability", rankWc, K.purple],
          ["rank(Wo) — Observability",   rankWo, K.teal],
        ].map(([label, val, col]) => (
          <div key={label} style={{ display:"flex", justifyContent:"space-between",
            borderBottom:`1px solid ${K.border}22`, padding:"5px 4px", fontSize:11 }}>
            <span style={{ color:K.muted }}>{label}</span>
            <span style={{ color:col, fontWeight:700 }}>{val}</span>
          </div>
        ))}
      </div>

      {/* Physical interpretation */}
      <div style={{ background:K.card, border:`1px solid ${K.border}`,
        borderRadius:6, padding:"10px 14px" }}>
        <div style={{ color:K.white, fontSize:11, fontWeight:700,
          marginBottom:6 }}>Physical Interpretation</div>
        <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.7 }}>
          The electrical mode λ₃ ≈ −(1+(Xd−X'd)/Xt)/T'd0 is the flux-decay
          time constant. When T'd0 is large (slow AVR open-circuit), this pole
          is very close to the origin — the E'q dynamics are quasi-static
          relative to the electromechanical oscillation.<br/><br/>
          The coupling terms a₂₃ and a₃₁ link the flux and angle states.
          PSS design typically targets the EM mode damping via the B vector
          (Efd input), using residue-based lead compensation at the EM frequency.
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  BIFURCATION TAB — eigenvalue locus vs T'd0 and vs Pm
// ═══════════════════════════════════════════════════════════════════
function BifurcationPanel3({ sys, params }) {
  // Sweep T'd0 and Pm; track all 3 eigenvalue real parts
  const sweep = useMemo(() => {
    const base = { ...params };
    const td0Vals = Array.from({ length: 40 }, (_, i) => 1 + i * 0.35); // 1→14.65
    const pmMax = params.Efd * params.V / (params.Xdp + params.Xs) * 0.98;
    const pmVals = Array.from({ length: 40 }, (_, i) =>
      0.1 + i * (Math.min(pmMax, 1.3) - 0.1) / 39
    );
    const byTd0 = td0Vals.map(td0 => {
      const s = computeSmib3({ ...base, Td0p: td0 });
      if (!s) return { td0, roots: null };
      return { td0, roots: s.roots };
    });
    const byPm = pmVals.map(pm => {
      const s = computeSmib3({ ...base, Pm: pm });
      if (!s) return { pm, roots: null };
      return { pm, roots: s.roots };
    });
    return { byTd0, byPm };
  }, [params]);

  const W = 400, H_svg = 220;
  const ml = 52, mr = 16, mt = 16, mb = 36;
  const pw = W - ml - mr, ph = H_svg - mt - mb;

  // Plot: x = parameter, y = λ real part (one line per eigenvalue)
  const renderLocus = (data, xKey, xLabel, xMin, xMax) => {
    const validPts = data.filter(d => d.roots);
    if (!validPts.length) return null;
    const allRe = validPts.flatMap(d => d.roots.map(r => r.re));
    const reMin = Math.min(...allRe) - 0.5;
    const reMax = Math.max(...allRe, 0.1) + 0.5;

    const px = v => lin(v, xMin, xMax, ml, ml + pw);
    const py = v => lin(v, reMin, reMax, mt + ph, mt);
    const y0 = py(0);

    // paths for each eigenvalue index
    const paths = [0, 1, 2].map(idx => ({
      d: validPts.map((d, i) =>
        `${i === 0 ? "M" : "L"}${px(d[xKey]).toFixed(1)},${py(d.roots[idx].re).toFixed(1)}`
      ).join(" "),
      col: idx < 2 ? K.blue : K.teal,
    }));

    // x ticks
    const xStep = (xMax - xMin) / 4;
    const xTicks = Array.from({ length: 5 }, (_, i) =>
      Math.round((xMin + i * xStep) * 10) / 10
    );

    return (
      <svg viewBox={`0 0 ${W} ${H_svg}`} width={W} height={H_svg}>
        <rect x={ml} y={mt} width={pw} height={ph} fill={K.grid} rx={2} />
        {/* Stability boundary */}
        <line x1={ml} y1={y0} x2={ml+pw} y2={y0}
          stroke={K.green} strokeWidth={0.8} strokeDasharray="3 3" />
        <text x={ml+pw-2} y={y0-3} textAnchor="end"
          fill={K.green} fontSize={8}>stable boundary</text>
        {/* Eigenvalue loci */}
        {paths.map(({ d, col }, i) => (
          <path key={i} d={d} fill="none" stroke={col} strokeWidth={1.5} />
        ))}
        {/* Current value marker */}
        {sys && (
          <line x1={px(params[xKey === 'td0' ? 'Td0p' : 'Pm'])}
            y1={mt} x2={px(params[xKey === 'td0' ? 'Td0p' : 'Pm'])} y2={mt+ph}
            stroke={K.orange} strokeWidth={1} strokeDasharray="4 3" />
        )}
        {/* Axes */}
        <text x={ml+pw/2} y={mt+ph+28} textAnchor="middle"
          fill={K.muted} fontSize={9}>{xLabel}</text>
        <text x={10} y={mt+ph/2} textAnchor="middle" fill={K.muted} fontSize={9}
          transform={`rotate(-90, 10, ${mt+ph/2})`}>Re(λ)</text>
        {xTicks.map((v, i) => (
          <text key={i} x={px(v)} y={mt+ph+12} textAnchor="middle"
            fill={K.muted} fontSize={7.5}>{v.toFixed(1)}</text>
        ))}
        {/* y ticks */}
        {[reMin, 0, reMax].map((v, i) => (
          <text key={i} x={ml-4} y={py(v)+4} textAnchor="end"
            fill={K.muted} fontSize={7.5}>{v.toFixed(1)}</text>
        ))}
        {/* Legend */}
        {[{col:K.blue,label:"EM pair (Re)"},
          {col:K.teal,label:"Electrical λ₃"}].map(({col,label},i) => (
          <g key={i}>
            <line x1={ml+4} y1={mt+8+i*12} x2={ml+16} y2={mt+8+i*12}
              stroke={col} strokeWidth={1.5} />
            <text x={ml+18} y={mt+12+i*12} fill={col} fontSize={8}>{label}</text>
          </g>
        ))}
      </svg>
    );
  };

  const pmMax = params.Efd * params.V / (params.Xdp + params.Xs) * 0.98;

  return (
    <div style={{ height:"100%", overflowY:"auto", padding:"12px 20px",
      display:"flex", flexDirection:"column", gap:16 }}>
      <div style={{ color:K.white, fontWeight:700, fontSize:13,
        borderBottom:`1px solid ${K.border}`, paddingBottom:6 }}>
        Eigenvalue Loci — Parameter Sweeps
      </div>

      <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:16 }}>
        <div>
          <div style={{ color:K.teal, fontSize:11, marginBottom:4 }}>
            vs T'd0 (open-circuit time constant)
          </div>
          {renderLocus(sweep.byTd0, 'td0', "T'd0 [s]", 1, 15)}
          <div style={{ fontSize:10, color:K.muted, marginTop:4, lineHeight:1.6 }}>
            As T'd0 → 0, the electrical pole λ₃ → −∞ (fast flux response).
            As T'd0 → ∞, λ₃ → 0 (very slow flux decay — near bifurcation).
          </div>
        </div>
        <div>
          <div style={{ color:K.orange, fontSize:11, marginBottom:4 }}>
            vs Pm (mechanical power loading)
          </div>
          {renderLocus(sweep.byPm, 'pm', "Pm [p.u.]", 0.1, Math.min(pmMax, 1.3))}
          <div style={{ fontSize:10, color:K.muted, marginTop:4, lineHeight:1.6 }}>
            As Pm → Pmax the EM mode poles approach the imaginary axis
            (saddle-node bifurcation), similar to the 2nd-order case.
            T'd0 shifts the exact bifurcation point via E'q interaction.
          </div>
        </div>
      </div>

      {/* Physical annotations */}
      <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:10 }}>
        {[
          ["λ₃ ≈ −1/T'd0 (approx.)", "Electrical pole ~ open-circuit TC inverse"],
          ["EM frequency",           `≈ ${sys ? f3(Math.abs((sys.roots.find(r=>r.im!==0)||{im:0}).im)/(2*Math.PI)) : "—"} Hz`],
          ["Saddle-node",            "Pm → Pmax(E'q₀)"],
          ["Hopf bifurcation",       "possible if D small and T'd0 large"],
        ].map(([k, v]) => (
          <div key={k} style={{ background:K.card, border:`1px solid ${K.border}`,
            borderRadius:4, padding:"7px 10px" }}>
            <div style={{ color:K.muted, fontSize:9.5 }}>{k}</div>
            <div style={{ color:K.white, fontSize:11, marginTop:2 }}>{v}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  THEORY TAB — model equations, 2nd vs 3rd comparison, residue
// ═══════════════════════════════════════════════════════════════════
function TheoryPanel3({ sys, params }) {
  const { H, D, Xd, Xdp, Td0p, Xs, V, Pm, f0 } = params;
  const Xt = Xdp + Xs;

  return (
    <div style={{ height:"100%", overflowY:"auto", padding:"16px 24px",
      display:"flex", flexDirection:"column", gap:20 }}>

      <div style={{ color:K.white, fontWeight:700, fontSize:14,
        borderBottom:`1px solid ${K.border}`, paddingBottom:8 }}>
        Model Equations — 3rd Order Flux-Decay
      </div>

      {/* State equations table */}
      <div>
        <div style={{ color:K.muted, fontSize:10, letterSpacing:"0.1em",
          textTransform:"uppercase", marginBottom:8 }}>State Equations</div>
        <table style={{ borderCollapse:"collapse", fontSize:11, width:"100%" }}>
          <tbody>
            {[
              ["dδ/dt",   "= Δω",                                  K.orange],
              ["dΔω/dt",  "= (ωs/2H)·(Pm − Pe − D·Δω/ωs)",       K.blue  ],
              ["dE'q/dt", "= (Efd − E'q − (Xd−X'd)·Id) / T'd0",  K.teal  ],
              ["Pe",      "= (E'q·V / Xt)·sin(δ)",                K.green ],
              ["Id",      "= (E'q − V·cos δ) / Xt",               K.muted ],
            ].map(([lhs, rhs, col]) => (
              <tr key={lhs} style={{ borderBottom:`1px solid ${K.border}22` }}>
                <td style={{ padding:"5px 10px", color:col,
                  fontFamily:"monospace", fontWeight:700, whiteSpace:"nowrap" }}>{lhs}</td>
                <td style={{ padding:"5px 10px", color:K.text,
                  fontFamily:"monospace" }}>{rhs}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Parameter definitions */}
      <div>
        <div style={{ color:K.muted, fontSize:10, letterSpacing:"0.1em",
          textTransform:"uppercase", marginBottom:8 }}>Parameters (current values)</div>
        <div style={{ display:"grid", gridTemplateColumns:"repeat(3,1fr)", gap:6 }}>
          {[
            ["Xt = X'd+Xs",  f3(Xt)          ],
            ["Xd−X'd",       f3(Xd - Xdp)    ],
            ["T'd0",         f3(Td0p) + " s" ],
            ["ωs",           f3(2*Math.PI*f0) + " rad/s"],
            ["M = 2H/ωs",    f3(2*H/(2*Math.PI*f0))],
            ["E'q₀",         sys ? f3(sys.Eq0) : "—"],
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

      {/* 2nd vs 3rd order comparison */}
      <div>
        <div style={{ color:K.muted, fontSize:10, letterSpacing:"0.1em",
          textTransform:"uppercase", marginBottom:8 }}>
          2nd Order vs 3rd Order
        </div>
        <table style={{ borderCollapse:"collapse", fontSize:10.5, width:"100%" }}>
          <thead>
            <tr style={{ borderBottom:`1px solid ${K.border}` }}>
              {["Property", "Classical (Ch.1)", "Flux-Decay (Ch.2)"].map(h => (
                <th key={h} style={{ padding:"5px 8px", color:K.muted,
                  fontWeight:600, textAlign:"left" }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {[
              ["States",      "δ, Δω",         "δ, Δω, E'q"         ],
              ["E'q",         "constant",       "dynamic (T'd0 decay)" ],
              ["Pmax",        "E'V/Xs (fixed)", "E'q·V/Xt (varies)"  ],
              ["Eigenvalues", "1 complex pair", "1 pair + 1 real"    ],
              ["AVR effect",  "not modelled",   "via Efd input"      ],
              ["Valid for",   "t < 0.1–0.5 s",  "t < 5–10 s"        ],
            ].map(([prop, v2, v3]) => (
              <tr key={prop} style={{ borderBottom:`1px solid ${K.border}22` }}>
                <td style={{ padding:"4px 8px", color:K.muted }}>{prop}</td>
                <td style={{ padding:"4px 8px", color:K.text,
                  fontFamily:"monospace" }}>{v2}</td>
                <td style={{ padding:"4px 8px", color:K.teal,
                  fontFamily:"monospace" }}>{v3}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Residue method for PSS tuning */}
      <div style={{ background:K.card, border:`1px solid ${K.border}`,
        borderRadius:6, padding:"12px 16px" }}>
        <div style={{ color:K.white, fontSize:11, fontWeight:700,
          marginBottom:8 }}>Residue Method for PSS Tuning</div>
        <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.75 }}>
          The transfer function from Efd to ΔP is:<br/>
          <code style={{ color:K.orange }}>H_ΔP/Efd(s) = C·(sI−A)⁻¹·B</code><br/><br/>
          At the EM eigenvalue λ₁ = σ±jωd, the residue R₁ determines the
          phase compensation needed for PSS design:<br/>
          <code style={{ color:K.blue }}>φ_lead = 180° − ∠R₁</code><br/><br/>
          The PSS gain k_PSS is set to achieve target damping
          ratio ζ_target (typically 0.05–0.1 for inter-area modes,
          0.1–0.2 for local modes), by moving λ₁ horizontally left
          in the s-plane.
        </div>
      </div>

      {/* Linearised A matrix values */}
      {sys && (
        <div style={{ background:K.card, border:`1px solid ${K.border}`,
          borderRadius:6, padding:"12px 16px" }}>
          <div style={{ color:K.white, fontSize:11, fontWeight:700,
            marginBottom:8 }}>Linearised A matrix entries (live)</div>
          <div style={{ display:"grid", gridTemplateColumns:"repeat(3,1fr)", gap:4 }}>
            {[
              ["a₂₁ = −(ωs/2H)·E'q·V/Xt·cos δ₀", f3(sys.a21)],
              ["a₂₂ = −D/2H",                      f3(sys.a22)],
              ["a₂₃ = (ωs/2H)·V/Xt·sin δ₀",       f3(sys.a23)],
              ["a₃₁ = −(Xd−X'd)/T'd0·V/Xt·sin δ₀", f3(sys.a31)],
              ["a₃₃ = −(1+(Xd−X'd)/Xt)/T'd0",      f3(sys.a33)],
            ].map(([k, v]) => (
              <div key={k} style={{ fontSize:9.5, padding:"3px 6px" }}>
                <span style={{ color:K.muted }}>{k}</span>
                {" = "}
                <span style={{ color:K.white, fontFamily:"monospace" }}>{v}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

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
        {activeTab === "phase-portrait3" && <PhasePortrait3  sys={sys} params={params} />}
        {activeTab === "time-domain3"    && <TimeDomain3     sys={sys} params={params} />}
        {activeTab === "pole-map3"       && <PoleMap3        sys={sys} params={params} />}
        {activeTab === "system3"         && <SystemPanel3    sys={sys} params={params} />}
        {activeTab === "bifurcation3"    && <BifurcationPanel3 sys={sys} params={params} />}
        {activeTab === "theory3"         && <TheoryPanel3      sys={sys} params={params} />}
        {activeTab !== "phase-portrait3" && activeTab !== "time-domain3"
          && activeTab !== "pole-map3" && activeTab !== "system3"
          && activeTab !== "bifurcation3" && activeTab !== "theory3" && (
          <PlaceholderPanel tabId={activeTab} />
        )}
      </div>
    </>
  );
}
