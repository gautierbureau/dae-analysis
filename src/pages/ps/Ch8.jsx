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
export const PARAMS8 = [
  { k:"H1",   label:"H₁",  desc:"Inertia machine 1 [s]",    min:1,   max:15,  step:0.5,  col:K.amber  },
  { k:"H2",   label:"H₂",  desc:"Inertia machine 2 [s]",    min:1,   max:15,  step:0.5,  col:K.orange },
  { k:"D1",   label:"D₁",  desc:"Damping machine 1 [p.u.]", min:0,   max:10,  step:0.5,  col:K.green  },
  { k:"D2",   label:"D₂",  desc:"Damping machine 2 [p.u.]", min:0,   max:10,  step:0.5,  col:K.teal   },
  { k:"Xtie", label:"Xtie",desc:"Tie-line reactance [p.u.]",min:0.1, max:3.0, step:0.05, col:K.blue   },
  { k:"Ptie", label:"Ptie",desc:"Tie-line power [p.u.]",    min:0.05,max:1.0, step:0.05, col:K.red    },
];

export const DEFAULTS8 = {
  H1:5.0, H2:5.0, D1:2.0, D2:2.0, Xtie:1.0, Ptie:0.3,
  E1:1.05, E2:1.05, f0:50.0,
};

// ═══════════════════════════════════════════════════════════════════
//  TABS  (7 tabs)
// ═══════════════════════════════════════════════════════════════════
const TABS8 = [
  { id:"pole-map8",       label:"Pole Map",       glyph:"×" },
  { id:"time-domain8",    label:"Time Domain",    glyph:"∿" },
  { id:"phase-portrait8", label:"Phase Portrait", glyph:"◐" },
  { id:"bifurcation8",    label:"Bifurcation",    glyph:"⊕" },
  { id:"system8",         label:"System",         glyph:"Σ" },
  { id:"control8",        label:"Control",        glyph:"⚙" },
  { id:"theory8",         label:"Theory",         glyph:"∂" },
];

// ═══════════════════════════════════════════════════════════════════
//  UTILITIES
// ═══════════════════════════════════════════════════════════════════
const f3 = v => (typeof v==="number"&&isFinite(v)) ? v.toFixed(3) : "—";
const f2 = v => (typeof v==="number"&&isFinite(v)) ? v.toFixed(2) : "—";
const f1 = v => (typeof v==="number"&&isFinite(v)) ? v.toFixed(1) : "—";
const lin = (v,d0,d1,r0,r1) => r0+(v-d0)/(d1-d0)*(r1-r0);
const cmag = z => Math.sqrt(z.re*z.re+z.im*z.im);
const cadd = (a,b) => ({re:a.re+b.re, im:a.im+b.im});
const cmul = (a,b) => ({re:a.re*b.re-a.im*b.im, im:a.re*b.im+a.im*b.re});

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
//  EIGENVALUE MATH (Durand-Kerner for degree-n monic polynomial)
// ═══════════════════════════════════════════════════════════════════
function polyRootsN(coeffs, n) {
  const evalP = z => {
    let re=1,im=0;
    for(let i=0;i<n;i++){
      const nr=re*z.re-im*z.im, ni=re*z.im+im*z.re;
      re=nr+coeffs[i]; im=ni;
    }
    return {re,im};
  };
  const sc = Math.pow(Math.max(0.5, Math.abs(coeffs[n-1])), 1/n);
  let rs = Array.from({length:n},(_,k)=>({
    re:sc*Math.cos(2*Math.PI*k/n+0.3),
    im:sc*Math.sin(2*Math.PI*k/n+0.3),
  }));
  for(let iter=0;iter<100;iter++){
    for(let i=0;i<n;i++){
      const pz=evalP(rs[i]);
      let pr=1,pi=0;
      for(let j=0;j<n;j++){
        if(j===i) continue;
        const dr=rs[i].re-rs[j].re, di=rs[i].im-rs[j].im;
        const nr=pr*dr-pi*di, ni=pr*di+pi*dr;
        pr=nr; pi=ni;
      }
      const d2=pr*pr+pi*pi;
      if(d2<1e-30) continue;
      const cr=(pz.re*pr+pz.im*pi)/d2, ci=(pz.im*pr-pz.re*pi)/d2;
      rs[i]={re:rs[i].re-cr,im:rs[i].im-ci};
    }
  }
  return rs;
}

// ═══════════════════════════════════════════════════════════════════
//  TWO-MACHINE EQUILIBRIUM + LINEAR ANALYSIS
// ═══════════════════════════════════════════════════════════════════
//  Model: dδ1/dt=Δω1, dΔω1/dt=(ws/2H1)·(Ptie − Pe12 − D1·Δω1/ws)
//         dδ2/dt=Δω2, dΔω2/dt=(ws/2H2)·(−Ptie + Pe12 − D2·Δω2/ws)
//  Pe12 = (E1·E2/Xtie)·sin(δ1−δ2)
// ═══════════════════════════════════════════════════════════════════
function computeTwoMachine(p) {
  const ws = 2*Math.PI*p.f0;
  const Pmax = p.E1*p.E2 / p.Xtie;
  if (p.Ptie >= Pmax) return null;
  const delta12_0 = Math.asin(p.Ptie / Pmax);
  const Ks12 = Pmax * Math.cos(delta12_0);
  // COI-zero absolute angles: δ1₀=H2/(H1+H2)·δ12, δ2₀=−H1/(H1+H2)·δ12
  const delta1_0 =  p.H2/(p.H1+p.H2) * delta12_0;
  const delta2_0 = -p.H1/(p.H1+p.H2) * delta12_0;

  // A matrix elements
  const a1 = ws*Ks12/(2*p.H1);  // = Ks12/M1
  const a2 = ws*Ks12/(2*p.H2);  // = Ks12/M2
  const b1 = p.D1/(2*p.H1);
  const b2 = p.D2/(2*p.H2);
  // A = [[0,1,0,0],[-a1,-b1,a1,0],[0,0,0,1],[a2,0,-a2,-b2]]
  const A = [[0,1,0,0],[-a1,-b1,a1,0],[0,0,0,1],[a2,0,-a2,-b2]];

  // Characteristic polynomial: det(sI−A) = s · (cubic)
  // cubic: s³ + (b1+b2)·s² + (a1+a2+b1·b2)·s + (a1·b2+a2·b1)
  const c2 = b1+b2;
  const c1 = a1+a2+b1*b2;
  const c0 = a1*b2+a2*b1;
  const cubicRoots = polyRootsN([c2,c1,c0], 3);
  // All 4 roots: zero + cubic roots
  const allRoots = [{re:0,im:0}, ...cubicRoots];
  // Sort: complex pair (inter-area, highest |Im|) + reals
  allRoots.sort((a,b)=>Math.abs(b.im)-Math.abs(a.im));
  const ia = allRoots[0]; // inter-area positive Im
  const omega_ia = cmag(ia);
  const zeta_ia  = omega_ia>0 ? -ia.re/omega_ia : 1;
  const freq_ia  = Math.abs(ia.im)/(2*Math.PI);
  const stable   = allRoots.every(r=>r.re<1e-6); // zero eigenvalue allowed

  // Right eigenvectors: v = [1, λ, p1(λ)/a1, λ·p1(λ)/a1]
  // where p1(λ) = λ²+b1·λ+a1
  function eigvec(lambda) {
    const l  = lambda;
    const l2 = cmul(l,l);
    const p1 = cadd(cadd(l2, {re:b1*l.re,im:b1*l.im}), {re:a1,im:0});
    const v2 = {re:p1.re/a1, im:p1.im/a1};
    const v3 = cmul(l, v2);
    return [{re:1,im:0}, l, v2, v3];
  }

  const modeShapes = allRoots.map(lambda=>eigvec(lambda));
  return {
    ws, Pmax, delta12_0, delta1_0, delta2_0, Ks12, A,
    a1, a2, b1, b2, allRoots, ia, omega_ia, zeta_ia, freq_ia, stable,
    modeShapes,
  };
}

// ═══════════════════════════════════════════════════════════════════
//  ODE + RK4 + SIMULATION
// ═══════════════════════════════════════════════════════════════════
function twoMachineOde(_t, x, p) {
  const [delta1, domega1, delta2, domega2] = x;
  const ws   = 2*Math.PI*p.f0;
  const Pe12 = (p.E1*p.E2/p.Xtie)*Math.sin(delta1-delta2);
  const dd1  = domega1;
  const dw1  = (ws/(2*p.H1))*(p.Ptie  - Pe12 - p.D1*domega1/ws);
  const dd2  = domega2;
  const dw2  = (ws/(2*p.H2))*(-p.Ptie + Pe12 - p.D2*domega2/ws);
  return [dd1, dw1, dd2, dw2];
}

function rk4Step8(f, t, x, dt, p) {
  const add = (a,b,s) => a.map((v,i)=>v+s*b[i]);
  const k1 = f(t,       x,             p);
  const k2 = f(t+dt/2,  add(x,k1,dt/2),p);
  const k3 = f(t+dt/2,  add(x,k2,dt/2),p);
  const k4 = f(t+dt,    add(x,k3,dt),  p);
  return x.map((v,i)=>v+dt/6*(k1[i]+2*k2[i]+2*k3[i]+k4[i]));
}

function simulate8(p, sys, perturbMachine=1, perturbAmp=0.1, tEnd=20, dt=0.01) {
  // Perturb machine 1 or 2 angle
  const x0 = [
    sys.delta1_0 + (perturbMachine===1 ? perturbAmp : 0),
    0,
    sys.delta2_0 + (perturbMachine===2 ? perturbAmp : 0),
    0,
  ];
  let x = [...x0];
  const records = [];
  const steps = Math.round(tEnd/dt);
  for (let i=0; i<=steps; i++) {
    if (i%3===0) records.push({
      t: i*dt,
      delta1: x[0], domega1: x[1],
      delta2: x[2], domega2: x[3],
      delta12: x[0]-x[2],
      domega12: x[1]-x[3],
    });
    if (i<steps) x = rk4Step8(twoMachineOde, i*dt, x, dt, p);
  }
  return records;
}

// === COMPONENTS BELOW ===
