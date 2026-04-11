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
export const PARAMS5 = [
  { k:"Ka",   label:"Ka",   desc:"AVR gain",                min:1,    max:200, step:1,    col:K.orange },
  { k:"Te",   label:"Te",   desc:"Exciter time const. [s]", min:0.05, max:2.0, step:0.05, col:K.teal   },
  { k:"H",    label:"H",    desc:"Inertia constant [s]",    min:1,    max:15,  step:0.5,  col:K.amber  },
  { k:"D",    label:"D",    desc:"Damping coeff. [p.u.]",   min:0,    max:10,  step:0.5,  col:K.green  },
  { k:"Td0p", label:"T'd0", desc:"Field open-ckt TC [s]",   min:1,    max:15,  step:0.5,  col:K.blue   },
  { k:"Pm",   label:"Pm",   desc:"Mech. power [p.u.]",      min:0.1,  max:1.3, step:0.05, col:K.red    },
];

export const DEFAULTS5 = {
  H:5.0, D:2.0, Xd:1.8, Xdp:0.3, Xq:1.8, Xqp:0.3,
  Xline:0.5, Td0p:8.0, V:1.0, Pm:0.8, f0:50.0,
  Ka:50.0, Te:0.3,
};

// ═══════════════════════════════════════════════════════════════════
//  TABS  (8 tabs)
// ═══════════════════════════════════════════════════════════════════
const TABS5 = [
  { id:"phase-portrait5", label:"Phase Portrait", glyph:"◐" },
  { id:"time-domain5",    label:"Time Domain",    glyph:"∿" },
  { id:"bode5",           label:"Bode",           glyph:"〜" },
  { id:"pole-map5",       label:"Pole Map",       glyph:"×" },
  { id:"bifurcation5",    label:"Bifurcation",    glyph:"⊕" },
  { id:"system5",         label:"System",         glyph:"Σ" },
  { id:"control5",        label:"Control",        glyph:"⚙" },
  { id:"theory5",         label:"Theory",         glyph:"∂" },
];

// ═══════════════════════════════════════════════════════════════════
//  MATH UTILITIES
// ═══════════════════════════════════════════════════════════════════
const f4 = v => (typeof v==="number"&&isFinite(v)) ? v.toFixed(4) : "—";
const f3 = v => (typeof v==="number"&&isFinite(v)) ? v.toFixed(3) : "—";
const f2 = v => (typeof v==="number"&&isFinite(v)) ? v.toFixed(2) : "—";
const f1 = v => (typeof v==="number"&&isFinite(v)) ? v.toFixed(1) : "—";
const lin = (v,d0,d1,r0,r1) => r0 + (v-d0)/(d1-d0)*(r1-r0);

function svgPath(data, xFn, yFn, clip) {
  let d = "";
  data.forEach((pt, i) => {
    const x = xFn(pt, i), y = yFn(pt, i);
    if (!isFinite(x)||!isFinite(y)) return;
    if (clip && (x<clip.x0||x>clip.x1||y<clip.y0||y>clip.y1)) return;
    d += (d===""?"M":"L") + x.toFixed(2) + "," + y.toFixed(2);
  });
  return d;
}

// Terminal voltage: stator equations (Ra=0, round-rotor)
// Vt_d = Xdp·Iq,  Vt_q = E'q − Xdp·Id
function vterminal(delta, Eq_p, p) {
  const Xdp_tot = p.Xdp + p.Xline;
  const Id = (Eq_p - p.V * Math.cos(delta)) / Xdp_tot;
  const Iq = p.V * Math.sin(delta) / Xdp_tot;
  const Vt_d = p.Xdp * Iq;
  const Vt_q = Eq_p - p.Xdp * Id;
  return Math.sqrt(Vt_d*Vt_d + Vt_q*Vt_q);
}

// ODE: x = [δ, Δω, E'q, Efd]
function avrOde(_t, x, p, Vref) {
  const [delta, domega, Eq_p, Efd] = x;
  const Xdp_tot = p.Xdp + p.Xline;
  const Id = (Eq_p - p.V * Math.cos(delta)) / Xdp_tot;
  const Iq = p.V * Math.sin(delta) / Xdp_tot;
  const Pe = Eq_p * Iq;
  const Vt = vterminal(delta, Eq_p, p);
  const ddelta  = domega;
  const ddomega = (2*Math.PI*p.f0 / (2*p.H)) * (p.Pm - Pe - p.D*domega/(2*Math.PI*p.f0));
  const dEq_p   = (-Eq_p - (p.Xd-p.Xdp)*Id + Efd) / p.Td0p;
  const dEfd    = (p.Ka*(Vref-Vt) - Efd) / p.Te;
  return [ddelta, ddomega, dEq_p, dEfd];
}

// Self-consistent 4-state equilibrium
function equilibriumAvr(p) {
  const Xdp_tot = p.Xdp + p.Xline;
  const denom   = Xdp_tot + p.Xd - p.Xdp; // = Xd + Xline
  let Efd = 2.0;
  for (let outer = 0; outer < 40; outer++) {
    let delta = 0.3, Eq = 1.0;
    let ok = false;
    for (let i = 0; i < 100; i++) {
      const EqNew = (Efd*Xdp_tot + (p.Xd-p.Xdp)*p.V*Math.cos(delta)) / denom;
      if (EqNew <= 0) break;
      const Pmax = EqNew * p.V / Xdp_tot;
      if (Pmax <= p.Pm+1e-9) break;
      const dNew = Math.asin(Math.min(1-1e-9, p.Pm/Pmax));
      const diff = Math.abs(dNew-delta);
      delta = 0.5*delta + 0.5*dNew; Eq = EqNew;
      if (diff < 1e-11) { ok = true; break; }
    }
    if (!ok) return null;
    const Id0 = (Eq - p.V*Math.cos(delta)) / Xdp_tot;
    const EfdNew = Eq + (p.Xd-p.Xdp)*Id0;
    if (Math.abs(EfdNew-Efd) < 1e-9) {
      const Vt0  = vterminal(delta, Eq, p);
      const Vref = Vt0 + EfdNew / Math.max(p.Ka, 0.01);
      return { delta0:delta, Eq0:Eq, Efd0:EfdNew, Vt0, Vref,
               x0:[delta, 0, Eq, EfdNew] };
    }
    Efd = EfdNew;
  }
  return null;
}

// Numerical Jacobian 4×4
function numJacobian4(x0, p, Vref, eps=1e-6) {
  const A = Array.from({length:4},()=>new Array(4).fill(0));
  const f0 = avrOde(0, x0, p, Vref);
  for (let j=0; j<4; j++) {
    const xp = [...x0]; xp[j] += eps;
    const fp = avrOde(0, xp, p, Vref);
    for (let i=0; i<4; i++) A[i][j] = (fp[i]-f0[i])/eps;
  }
  return A;
}

// Faddeev-LeVerrier char poly for n=4
// Returns [c3,c2,c1,c0] for λ⁴ + c3λ³ + c2λ² + c1λ + c0
function charPoly4(A) {
  const n=4;
  const mm = (M1,M2) => {
    const R = Array.from({length:n},()=>new Array(n).fill(0));
    for (let i=0;i<n;i++) for (let k=0;k<n;k++) if (M1[i][k])
      for (let j=0;j<n;j++) R[i][j] += M1[i][k]*M2[k][j];
    return R;
  };
  const tr = M => M.reduce((s,r,i)=>s+r[i],0);
  const eye = () => Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>i===j?1:0));
  const add = (M1,M2,s) => M1.map((r,i)=>r.map((v,j)=>v+s*M2[i][j]));
  const coeffs = new Array(n);
  let M = eye();
  for (let k=1;k<=n;k++) {
    M = mm(A,M);
    const ck = -tr(M)/k;
    coeffs[n-k] = ck;
    M = add(M, eye(), ck);
  }
  return coeffs;
}

// Durand-Kerner roots for degree-4 monic polynomial
function polyRoots4(coeffs) {
  const n=4;
  const evalP = z => {
    let re=1,im=0;
    for (let i=0;i<n;i++) {
      const nr=re*z.re-im*z.im, ni=re*z.im+im*z.re;
      re=nr+coeffs[i]; im=ni;
    }
    return {re,im};
  };
  const sc = Math.pow(Math.max(1,Math.abs(coeffs[n-1])),1/n);
  let rs = Array.from({length:n},(_,k)=>({
    re:sc*Math.cos(2*Math.PI*k/n+0.1),
    im:sc*Math.sin(2*Math.PI*k/n+0.1),
  }));
  for (let iter=0;iter<80;iter++) {
    for (let i=0;i<n;i++) {
      const pz = evalP(rs[i]);
      let pr=1,pi=0;
      for (let j=0;j<n;j++) {
        if (j===i) continue;
        const dr=rs[i].re-rs[j].re, di=rs[i].im-rs[j].im;
        const nr=pr*dr-pi*di, ni=pr*di+pi*dr;
        pr=nr; pi=ni;
      }
      const d2=pr*pr+pi*pi;
      if (d2<1e-30) continue;
      const cr=(pz.re*pr+pz.im*pi)/d2, ci=(pz.im*pr-pz.re*pi)/d2;
      rs[i]={re:rs[i].re-cr, im:rs[i].im-ci};
    }
  }
  return rs.map(r=>({re:r.re,im:Math.abs(r.im)<0.02*Math.max(1,Math.abs(r.re))?0:r.im}));
}

// Main compute function
export function computeAvr(p) {
  try {
    const eq = equilibriumAvr(p);
    if (!eq) return null;
    const {x0, Vref, delta0, Eq0, Efd0, Vt0} = eq;
    const A = numJacobian4(x0, p, Vref);
    const coeffs = charPoly4(A);
    const roots  = polyRoots4(coeffs);
    roots.sort((a,b)=>Math.abs(b.im)-Math.abs(a.im));
    const stable  = roots.every(r=>r.re<0);
    const emMode  = roots.find(r=>Math.abs(r.im)>0.1);
    const omega_n = emMode ? Math.hypot(emMode.re,emMode.im) : 0;
    const zeta    = emMode && omega_n>0 ? -emMode.re/omega_n : 1;
    const freq_Hz = omega_n/(2*Math.PI);
    // Hopf: EM mode crossing imaginary axis
    const hopf = !stable && emMode && emMode.re >= 0;
    return {A, roots, coeffs, stable, hopf,
            delta0, Eq0, Efd0, Vt0, Vref, x0,
            omega_n, zeta, freq_Hz, emMode};
  } catch { return null; }
}

// RK4 integrator
function rk4Step5(f, t, x, dt, ...args) {
  const dx = v => f(t,v,...args);
  const k1 = dx(x).map(v=>v*dt);
  const k2 = dx(x.map((v,i)=>v+k1[i]/2)).map(v=>v*dt);
  const k3 = dx(x.map((v,i)=>v+k2[i]/2)).map(v=>v*dt);
  const k4 = dx(x.map((v,i)=>v+k3[i])).map(v=>v*dt);
  return x.map((v,i)=>v+(k1[i]+2*k2[i]+2*k3[i]+k4[i])/6);
}

// Simulate with optional perturbation
function simulateAvr5(p, sys, perturbDelta=0.1, tEnd=15, dt=0.01) {
  const {x0, Vref} = sys;
  const xi = [...x0]; xi[0] += perturbDelta;
  const out = []; let x = xi;
  const N = Math.round(tEnd/dt);
  for (let i=0;i<N;i++) {
    if (i%2===0) out.push({
      t:i*dt,
      delta:x[0]*180/Math.PI,
      domega:x[1],
      Eq_p:x[2],
      Efd:x[3],
      Vt:vterminal(x[0],x[2],p),
    });
    x = rk4Step5(avrOde, i*dt, x, dt, p, Vref);
    if (!x.every(isFinite)) break;
  }
  return out;
}

// Compare no-AVR / low / current Ka
function simulateAvrCompare(p, sys, tEnd=15, dt=0.01) {
  const {x0, Vref} = sys;
  const xi = [...x0]; xi[0] += 0.1;
  return [0, 20, p.Ka].map(Ka => {
    const p2 = {...p, Ka};
    let x = [...xi];
    const out = [];
    for (let i=0;i<Math.round(tEnd/dt);i++) {
      if (i%2===0) out.push({
        t:i*dt,
        delta:x[0]*180/Math.PI,
        Eq_p:x[2],
        Efd:x[3],
        Vt:vterminal(x[0],x[2],p2),
      });
      x = rk4Step5(avrOde, i*dt, x, dt, p2, Vref);
      if (!x.every(isFinite)) { out.push({t:i*dt,delta:NaN,Eq_p:NaN,Efd:NaN,Vt:NaN}); break; }
    }
    return {Ka, data:out};
  });
}

// Complex Gaussian elimination for (Zr + j·Zi)·h = Br (+ j·Bi = 0)
function complexSolve4(Zr, Zi, Br) {
  const n=4;
  const ar = Zr.map((r,i)=>[...r, Br[i]]);
  const ai = Zi.map((r,i)=>[...r, 0]);
  for (let col=0;col<n;col++) {
    let pivot=col, best=0;
    for (let row=col;row<n;row++) {
      const m2=ar[row][col]**2+ai[row][col]**2;
      if (m2>best){best=m2;pivot=row;}
    }
    [ar[col],ar[pivot]]=[ar[pivot],ar[col]];
    [ai[col],ai[pivot]]=[ai[pivot],ai[col]];
    const pr=ar[col][col], pi=ai[col][col], d2=pr*pr+pi*pi;
    if (d2<1e-28) continue;
    for (let row=0;row<n;row++) {
      if (row===col) continue;
      const fr=(ar[row][col]*pr+ai[row][col]*pi)/d2;
      const fi=(ai[row][col]*pr-ar[row][col]*pi)/d2;
      for (let j=col;j<=n;j++) {
        const dr=fr*ar[col][j]-fi*ai[col][j];
        const di=fr*ai[col][j]+fi*ar[col][j];
        ar[row][j]-=dr; ai[row][j]-=di;
      }
    }
  }
  return Array.from({length:n},(_,i)=>{
    const pr=ar[i][i],pi=ai[i][i],d2=pr*pr+pi*pi;
    if (d2<1e-28) return {re:0,im:0};
    const rr=ar[i][n],ri=ai[i][n];
    return {re:(rr*pr+ri*pi)/d2, im:(ri*pr-rr*pi)/d2};
  });
}

// Bode frequency response: H_Vt(jω) from Efd perturbation
function frequencyResponse5(sys, p) {
  if (!sys) return [];
  const {A, x0} = sys;
  const n=4;
  // Output row: ∂Vt/∂x_i numerically
  const eps=1e-5;
  const Vt0 = vterminal(x0[0], x0[2], p);
  const CVt = Array.from({length:n},(_,j)=>{
    const xp=[...x0]; xp[j]+=eps;
    return (vterminal(xp[0],xp[2],p)-Vt0)/eps;
  });
  // Input B: 1/Te at Efd row (index 3) — open-loop Efd→Vt channel
  const B = [0,0,0,1/p.Te];
  const freqs = Array.from({length:150},(_,i)=>Math.pow(10,-1.5+i*3.5/149));
  return freqs.map(omega=>{
    const Zr = A.map((row,i)=>row.map((a,j)=>-a));
    const Zi = Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>i===j?omega:0));
    const sol = complexSolve4(Zr, Zi, B);
    const re = CVt.reduce((s,c,i)=>s+c*sol[i].re,0);
    const im = CVt.reduce((s,c,i)=>s+c*sol[i].im,0);
    const mag = Math.hypot(re,im);
    const phase = Math.atan2(im,re)*180/Math.PI;
    return {omega, mag, magDb:20*Math.log10(Math.max(mag,1e-10)), phase};
  });
}

// ═══════════════════════════════════════════════════════════════════
//  STUB EXPORT — panels will be added in subsequent steps
// ═══════════════════════════════════════════════════════════════════
export default function Ch5() {
  return (
    <div style={{padding:24, color:K.text, fontFamily:"monospace"}}>
      Ch5 — SMIB + AVR (SEXS) — work in progress
    </div>
  );
}
