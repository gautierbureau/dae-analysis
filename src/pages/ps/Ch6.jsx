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
//  PARAMETERS  (7 sliders)
// ═══════════════════════════════════════════════════════════════════
export const PARAMS6 = [
  { k:"Ks",  label:"Ks",  desc:"PSS gain",                 min:0,    max:30,  step:0.5,  col:K.orange },
  { k:"Tw",  label:"Tw",  desc:"Washout TC [s]",           min:1,    max:20,  step:1,    col:K.teal   },
  { k:"T1",  label:"T1",  desc:"Lead TC stage 1 [s]",      min:0.05, max:1.5, step:0.05, col:K.blue   },
  { k:"T2",  label:"T2",  desc:"Lag TC stage 1 [s]",       min:0.01, max:0.5, step:0.01, col:K.purple },
  { k:"Ka",  label:"Ka",  desc:"AVR gain",                 min:1,    max:200, step:1,    col:K.amber  },
  { k:"H",   label:"H",   desc:"Inertia constant [s]",     min:1,    max:15,  step:0.5,  col:K.green  },
  { k:"D",   label:"D",   desc:"Damping coeff. [p.u.]",    min:0,    max:10,  step:0.5,  col:K.red    },
];

export const DEFAULTS6 = {
  H:5.0, D:2.0, Xd:1.8, Xdp:0.3, Xq:1.8, Xqp:0.3,
  Xline:0.5, Td0p:8.0, V:1.0, Pm:0.8, f0:50.0,
  Ka:50.0, Te:0.3,
  Ks:5.0, Tw:10.0, T1:0.15, T2:0.04, T3:0.15, T4:0.04,
};

// ═══════════════════════════════════════════════════════════════════
//  TABS  (8 tabs)
// ═══════════════════════════════════════════════════════════════════
const TABS6 = [
  { id:"phase-portrait6", label:"Phase Portrait", glyph:"◐" },
  { id:"time-domain6",    label:"Time Domain",    glyph:"∿" },
  { id:"bode6",           label:"Bode",           glyph:"〜" },
  { id:"pole-map6",       label:"Pole Map",       glyph:"×" },
  { id:"bifurcation6",    label:"Bifurcation",    glyph:"⊕" },
  { id:"system6",         label:"System",         glyph:"Σ" },
  { id:"control6",        label:"Control",        glyph:"⚙" },
  { id:"theory6",         label:"Theory",         glyph:"∂" },
];

// ═══════════════════════════════════════════════════════════════════
//  MATH UTILITIES
// ═══════════════════════════════════════════════════════════════════
const f4 = v => (typeof v==="number"&&isFinite(v)) ? v.toFixed(4) : "—";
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

// Terminal voltage (stator equations, Ra=0, round-rotor)
function vterminal(delta, Eq_p, p) {
  const Xdp_tot = p.Xdp + p.Xline;
  const Id = (Eq_p - p.V * Math.cos(delta)) / Xdp_tot;
  const Iq = p.V * Math.sin(delta) / Xdp_tot;
  return Math.sqrt((p.Xdp*Iq)**2 + (Eq_p - p.Xdp*Id)**2);
}

// 7-state ODE: [δ, Δω, E'q, Efd, x_w, x1, x2]
function pssOde(_t, x, p, Vref) {
  const [delta, domega, Eq_p, Efd, x_w, x1, x2] = x;
  const Xdp_tot = p.Xdp + p.Xline;
  const Id = (Eq_p - p.V*Math.cos(delta)) / Xdp_tot;
  const Iq = p.V*Math.sin(delta) / Xdp_tot;
  const Pe = Eq_p * Iq;
  const Vt = vterminal(delta, Eq_p, p);
  const ws = 2*Math.PI*p.f0;

  // PSS states
  const u    = domega;                         // input: speed deviation
  const y_w  = p.Ks * u - x_w;               // washout output
  const dx_w = (p.Ks * u - x_w) / p.Tw;
  const y1   = x1*(1 - p.T1/p.T2) + (p.T1/p.T2)*y_w;
  const dx1  = (y_w - x1) / p.T2;
  const y2   = x2*(1 - p.T3/p.T4) + (p.T3/p.T4)*y1;
  const dx2  = (y1 - x2) / p.T4;
  const VPSS = y2;

  return [
    domega,
    (ws/(2*p.H))*(p.Pm - Pe - p.D*domega/ws),
    (-Eq_p - (p.Xd-p.Xdp)*Id + Efd) / p.Td0p,
    (p.Ka*(Vref + VPSS - Vt) - Efd) / p.Te,
    dx_w, dx1, dx2,
  ];
}

// 4-state AVR equilibrium (PSS states = 0 at eq)
function equilibriumAvr6(p) {
  const Xdp_tot = p.Xdp + p.Xline;
  const denom   = Xdp_tot + p.Xd - p.Xdp;
  let Efd = 2.0;
  for (let outer=0; outer<40; outer++) {
    let delta=0.3, Eq=1.0, ok=false;
    for (let i=0; i<100; i++) {
      const EqN=(Efd*Xdp_tot+(p.Xd-p.Xdp)*p.V*Math.cos(delta))/denom;
      if(EqN<=0) break;
      const Pmax=EqN*p.V/Xdp_tot;
      if(Pmax<=p.Pm+1e-9) break;
      const dN=Math.asin(Math.min(1-1e-9,p.Pm/Pmax));
      const diff=Math.abs(dN-delta);
      delta=0.5*delta+0.5*dN; Eq=EqN;
      if(diff<1e-11){ok=true;break;}
    }
    if(!ok) return null;
    const Id0=(Eq-p.V*Math.cos(delta))/Xdp_tot;
    const EfdN=Eq+(p.Xd-p.Xdp)*Id0;
    if(Math.abs(EfdN-Efd)<1e-9){
      const Vt0=vterminal(delta,Eq,p);
      const Vref=Vt0+EfdN/Math.max(p.Ka,0.01);
      return {delta0:delta, Eq0:Eq, Efd0:EfdN, Vt0, Vref,
              x0:[delta,0,Eq,EfdN,0,0,0]};
    }
    Efd=EfdN;
  }
  return null;
}

// Numerical Jacobian 7×7
function numJacobian7(x0, p, Vref, eps=1e-6) {
  const n=7;
  const A=Array.from({length:n},()=>new Array(n).fill(0));
  const f0=pssOde(0,x0,p,Vref);
  for(let j=0;j<n;j++){
    const xp=[...x0]; xp[j]+=eps;
    const fp=pssOde(0,xp,p,Vref);
    for(let i=0;i<n;i++) A[i][j]=(fp[i]-f0[i])/eps;
  }
  return A;
}

// Faddeev-LeVerrier char poly for general n
function charPolyN(A, n) {
  const mm=(M1,M2)=>{
    const R=Array.from({length:n},()=>new Array(n).fill(0));
    for(let i=0;i<n;i++) for(let k=0;k<n;k++) if(M1[i][k])
      for(let j=0;j<n;j++) R[i][j]+=M1[i][k]*M2[k][j];
    return R;
  };
  const tr=M=>M.reduce((s,r,i)=>s+r[i],0);
  const eye=()=>Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>i===j?1:0));
  const add=(M1,M2,s)=>M1.map((r,i)=>r.map((v,j)=>v+s*M2[i][j]));
  const coeffs=new Array(n);
  let M=eye();
  for(let k=1;k<=n;k++){
    M=mm(A,M);
    const ck=-tr(M)/k;
    coeffs[n-k]=ck;
    M=add(M,eye(),ck);
  }
  return coeffs;
}

// Durand-Kerner roots for monic degree-n polynomial
function polyRootsN(coeffs, n) {
  const evalP=z=>{
    let re=1,im=0;
    for(let i=0;i<n;i++){
      const nr=re*z.re-im*z.im, ni=re*z.im+im*z.re;
      re=nr+coeffs[i]; im=ni;
    }
    return {re,im};
  };
  const sc=Math.pow(Math.max(1,Math.abs(coeffs[n-1])),1/n);
  let rs=Array.from({length:n},(_,k)=>({
    re:sc*Math.cos(2*Math.PI*k/n+0.1),
    im:sc*Math.sin(2*Math.PI*k/n+0.1),
  }));
  for(let iter=0;iter<80;iter++){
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
      rs[i]={re:rs[i].re-cr, im:rs[i].im-ci};
    }
  }
  return rs.map(r=>({re:r.re,im:Math.abs(r.im)<0.02*Math.max(1,Math.abs(r.re))?0:r.im}));
}

// PSS phase lead at a given frequency (rad/s)
function pssPhaseAt(p, omega) {
  const phi1 = Math.atan(p.T1*omega) - Math.atan(p.T2*omega);
  const phi2 = Math.atan(p.T3*omega) - Math.atan(p.T4*omega);
  return (phi1+phi2)*180/Math.PI;
}

// Main compute function
export function computePss(p) {
  try {
    const eq=equilibriumAvr6(p);
    if(!eq) return null;
    const {x0,Vref,delta0,Eq0,Efd0,Vt0}=eq;
    const A=numJacobian7(x0,p,Vref);
    const coeffs=charPolyN(A,7);
    const roots=polyRootsN(coeffs,7);
    roots.sort((a,b)=>Math.abs(b.im)-Math.abs(a.im));
    const stable=roots.every(r=>r.re<0);
    const emMode=roots.find(r=>Math.abs(r.im)>0.3);
    const omega_n=emMode?Math.hypot(emMode.re,emMode.im):0;
    const zeta=emMode&&omega_n>0?-emMode.re/omega_n:1;
    const freq_Hz=omega_n/(2*Math.PI);
    const phaseAdvance=pssPhaseAt(p, omega_n);
    return {A,roots,coeffs,stable,delta0,Eq0,Efd0,Vt0,Vref,x0,
            omega_n,zeta,freq_Hz,emMode,phaseAdvance};
  } catch { return null; }
}

// RK4 integrator
function rk4Step6(f,t,x,dt,...args){
  const dx=v=>f(t,v,...args);
  const k1=dx(x).map(v=>v*dt);
  const k2=dx(x.map((v,i)=>v+k1[i]/2)).map(v=>v*dt);
  const k3=dx(x.map((v,i)=>v+k2[i]/2)).map(v=>v*dt);
  const k4=dx(x.map((v,i)=>v+k3[i])).map(v=>v*dt);
  return x.map((v,i)=>v+(k1[i]+2*k2[i]+2*k3[i]+k4[i])/6);
}

// Simulate with perturbation (single run)
function simulatePss6(p,sys,perturbDelta=0.1,tEnd=15,dt=0.01){
  const {x0,Vref}=sys;
  const xi=[...x0]; xi[0]+=perturbDelta;
  const out=[]; let x=xi;
  for(let i=0;i<Math.round(tEnd/dt);i++){
    if(i%2===0) out.push({
      t:i*dt, delta:x[0]*180/Math.PI, domega:x[1],
      Eq_p:x[2], Efd:x[3], VPSS:x[4]*(1-p.T1/p.T2)+(p.T1/p.T2)*(p.Ks*x[1]-x[4]),
      Vt:vterminal(x[0],x[2],p),
    });
    x=rk4Step6(pssOde,i*dt,x,dt,p,Vref);
    if(!x.every(isFinite)) break;
  }
  return out;
}

// Compare: no PSS (Ks=0) / with PSS / over-gain PSS
function simulatePssCompare(p,sys,tEnd=15,dt=0.01){
  const {x0,Vref}=sys;
  const xi=[...x0]; xi[0]+=0.1;
  return [0,p.Ks,p.Ks*3].map(Ks=>{
    const p2={...p,Ks};
    let x=[...xi];
    const out=[];
    for(let i=0;i<Math.round(tEnd/dt);i++){
      if(i%2===0) out.push({
        t:i*dt, delta:x[0]*180/Math.PI, Eq_p:x[2], Vt:vterminal(x[0],x[2],p2),
      });
      x=rk4Step6(pssOde,i*dt,x,dt,p2,Vref);
      if(!x.every(isFinite)){out.push({t:i*dt,delta:NaN,Eq_p:NaN,Vt:NaN});break;}
    }
    return {Ks,data:out};
  });
}

// Frequency response (complex solve 7×7)
function complexSolveN(Zr,Zi,Br,n){
  const ar=Zr.map((r,i)=>[...r,Br[i]]);
  const ai=Zi.map((r,i)=>[...r,0]);
  for(let col=0;col<n;col++){
    let pivot=col,best=0;
    for(let row=col;row<n;row++){
      const m2=ar[row][col]**2+ai[row][col]**2;
      if(m2>best){best=m2;pivot=row;}
    }
    [ar[col],ar[pivot]]=[ar[pivot],ar[col]];
    [ai[col],ai[pivot]]=[ai[pivot],ai[col]];
    const pr=ar[col][col],pi=ai[col][col],d2=pr*pr+pi*pi;
    if(d2<1e-28) continue;
    for(let row=0;row<n;row++){
      if(row===col) continue;
      const fr=(ar[row][col]*pr+ai[row][col]*pi)/d2;
      const fi=(ai[row][col]*pr-ar[row][col]*pi)/d2;
      for(let j=col;j<=n;j++){
        ar[row][j]-=fr*ar[col][j]-fi*ai[col][j];
        ai[row][j]-=fr*ai[col][j]+fi*ar[col][j];
      }
    }
  }
  return Array.from({length:n},(_,i)=>{
    const pr=ar[i][i],pi=ai[i][i],d2=pr*pr+pi*pi;
    if(d2<1e-28) return {re:0,im:0};
    const rr=ar[i][n],ri=ai[i][n];
    return {re:(rr*pr+ri*pi)/d2,im:(ri*pr-rr*pi)/d2};
  });
}

// Bode: H_Vt/Efd open-loop channel (same as Ch5 but 7×7)
function frequencyResponse6(sys,p){
  if(!sys) return [];
  const {A,x0}=sys;
  const n=7;
  const eps=1e-5;
  const Vt0=vterminal(x0[0],x0[2],p);
  const CVt=Array.from({length:n},(_,j)=>{
    const xp=[...x0]; xp[j]+=eps;
    return (vterminal(xp[0],xp[2],p)-Vt0)/eps;
  });
  const B=[0,0,0,1/p.Te,0,0,0];
  const freqs=Array.from({length:120},(_,i)=>Math.pow(10,-1.5+i*3.5/119));
  return freqs.map(omega=>{
    const Zr=A.map(row=>row.map(a=>-a));
    const Zi=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>i===j?omega:0));
    const sol=complexSolveN(Zr,Zi,B,n);
    const re=CVt.reduce((s,c,i)=>s+c*sol[i].re,0);
    const im=CVt.reduce((s,c,i)=>s+c*sol[i].im,0);
    const mag=Math.hypot(re,im);
    return {omega,mag,magDb:20*Math.log10(Math.max(mag,1e-10)),phase:Math.atan2(im,re)*180/Math.PI};
  });
}

// ═══════════════════════════════════════════════════════════════════
//  STUB EXPORT
// ═══════════════════════════════════════════════════════════════════
export default function Ch6() {
  return (
    <div style={{padding:24,color:K.text,fontFamily:"monospace"}}>
      Ch6 — SMIB + AVR + PSS — work in progress
    </div>
  );
}
