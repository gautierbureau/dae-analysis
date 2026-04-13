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
  { id:"nyquist6",        label:"Nyquist",        glyph:"○" },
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

// PSS open-loop gain L(jω) = H_plant(jω) · H_PSS(jω)
// H_plant: (jωI−A)⁻¹ from VPSS injection to Δω output
// H_PSS: Ks·washout·lead-lag1·lead-lag2  (analytical)
// Returns [{omega,re,im,mag,magDb,phase}] for ω in [0.02, 200] rad/s
function nyquistLoopGain(sys, p) {
  if (!sys) return [];
  const { A } = sys;
  const n = 7;
  // VPSS enters dEfd/dt = (Ka*(Vref+VPSS-Vt)−Efd)/Te → B index 3 = Ka/Te
  const B_vpss = Array(n).fill(0); B_vpss[3] = p.Ka / p.Te;
  // Output: Δω (index 1)
  const C_omega = Array(n).fill(0); C_omega[1] = 1;
  const freqs = Array.from({length:200}, (_,i) => Math.pow(10, -1.7 + i*4/199));
  return freqs.map(omega => {
    // H_plant = C_omega·(jωI−A)⁻¹·B_vpss via complexSolveN
    const Zr = A.map(row => row.map(a => -a));
    const Zi = Array.from({length:n}, (_,i) => Array.from({length:n}, (_,j) => i===j?omega:0));
    const sol = complexSolveN(Zr, Zi, B_vpss, n);
    const hp_r = C_omega.reduce((s,c,i) => s+c*sol[i].re, 0);
    const hp_i = C_omega.reduce((s,c,i) => s+c*sol[i].im, 0);
    // H_PSS(jω) = Ks · (jωTw/(1+jωTw)) · ((1+jωT1)/(1+jωT2)) · ((1+jωT3)/(1+jωT4))
    const { Ks, Tw, T1, T2, T3, T4 } = p;
    const wt = omega*Tw;
    const ww_r = wt*wt/(1+wt*wt), ww_i = wt/(1+wt*wt); // washout
    const t1=omega*T1,t2=omega*T2,t3=omega*T3,t4=omega*T4;
    const ll1_r=(1+t1*t2)/(1+t2*t2), ll1_i=(t1-t2)/(1+t2*t2); // lead-lag 1
    const ll2_r=(1+t3*t4)/(1+t4*t4), ll2_i=(t3-t4)/(1+t4*t4); // lead-lag 2
    // multiply: washout × ll1 × ll2 × Ks
    const m1_r=ww_r*ll1_r-ww_i*ll1_i, m1_i=ww_r*ll1_i+ww_i*ll1_r;
    const m2_r=m1_r*ll2_r-m1_i*ll2_i, m2_i=m1_r*ll2_i+m1_i*ll2_r;
    const hpss_r=Ks*m2_r, hpss_i=Ks*m2_i;
    // L = H_plant × H_PSS
    const re=hp_r*hpss_r-hp_i*hpss_i, im=hp_r*hpss_i+hp_i*hpss_r;
    const mag=Math.hypot(re,im);
    return {omega, re, im, mag, magDb:20*Math.log10(Math.max(mag,1e-10)), phase:Math.atan2(im,re)*180/Math.PI};
  });
}

// ═══════════════════════════════════════════════════════════════════
//  POLE MAP  (7 eigenvalues; Ks sweep overlay)
// ═══════════════════════════════════════════════════════════════════
function PoleMap6({ sys, params }) {
  const W=680, H=420, ml=60, mr=24, mt=20, mb=44;
  const pw=W-ml-mr, ph=H-mt-mb;
  if (!sys) return <div style={{color:K.muted,padding:32}}>No equilibrium.</div>;

  const {roots,stable}=sys;

  const locus=useMemo(()=>{
    const pts=[];
    [0,1,2,3,5,7,10,15,20,25,30].forEach(Ks=>{
      const p2={...params,Ks};
      const eq=equilibriumAvr6(p2); if(!eq) return;
      const A2=numJacobian7(eq.x0,p2,eq.Vref);
      const rs=polyRootsN(charPolyN(A2,7),7);
      rs.forEach(r=>pts.push({re:r.re,im:r.im,Ks,stable:rs.every(r2=>r2.re<0)}));
    });
    return pts;
  },[params.H,params.D,params.Ka,params.Te,params.Td0p,params.T1,params.T2,params.Tw]);

  const allRe=[...roots.map(r=>r.re),...locus.map(p=>p.re),-0.5];
  const allIm=[...roots.map(r=>Math.abs(r.im)),...locus.map(p=>Math.abs(p.im)),1];
  const reMin=Math.min(...allRe)-0.3, reMax=Math.max(...allRe.filter(v=>v<1),0.2)+0.2;
  const imMax=Math.max(...allIm)*1.2+0.5;

  const px=v=>ml+lin(v,reMin,reMax,0,pw);
  const py=v=>mt+lin(v,imMax,-imMax,0,ph);

  const modeColors=[K.blue,K.blue,K.amber,K.teal,K.orange,K.purple,K.purple];
  const modeLabels=["EM mode","EM mode*","Field mode","Exciter mode","PSS washout","PSS lead-lag 1","PSS lead-lag 2"];

  return (
    <div style={{display:"flex",gap:16,flexWrap:"wrap"}}>
      <svg width={W} height={H} style={{background:K.grid,borderRadius:6,flexShrink:0}}>
        <line x1={ml} y1={py(0)} x2={W-mr} y2={py(0)} stroke={K.border} strokeWidth={1}/>
        <line x1={px(0)} y1={mt} x2={px(0)} y2={H-mb} stroke={K.border} strokeWidth={1}/>
        {px(0)<W-mr&&<rect x={px(0)} y={mt} width={Math.max(0,W-mr-px(0))} height={ph} fill="rgba(240,96,110,0.05)"/>}
        {locus.map((p,i)=>(
          <circle key={i} cx={px(p.re)} cy={py(p.im)} r={2.5}
            fill={p.stable?K.muted:K.red} opacity={0.45}/>
        ))}
        {roots.map((r,i)=>(
          <g key={i}>
            <line x1={px(r.re)-6} y1={py(r.im)} x2={px(r.re)+6} y2={py(r.im)} stroke={modeColors[i]||K.purple} strokeWidth={2.5}/>
            <line x1={px(r.re)} y1={py(r.im)-6} x2={px(r.re)} y2={py(r.im)+6} stroke={modeColors[i]||K.purple} strokeWidth={2.5}/>
            {r.im!==0&&(
              <>
                <line x1={px(r.re)-6} y1={py(-r.im)} x2={px(r.re)+6} y2={py(-r.im)} stroke={modeColors[i]||K.purple} strokeWidth={2.5}/>
                <line x1={px(r.re)} y1={py(-r.im)-6} x2={px(r.re)} y2={py(-r.im)+6} stroke={modeColors[i]||K.purple} strokeWidth={2.5}/>
              </>
            )}
            <text x={px(r.re)+8} y={py(r.im)+4} fill={modeColors[i]||K.purple} fontSize={9}>
              {f3(r.re)}{r.im!==0?`±j${f3(Math.abs(r.im))}`:""}
            </text>
          </g>
        ))}
        <text x={W/2} y={H-6} textAnchor="middle" fill={K.muted} fontSize={11}>Real part σ [rad/s]</text>
        <text x={12} y={H/2} textAnchor="middle" fill={K.muted} fontSize={11} transform={`rotate(-90,12,${H/2})`}>Imag ω [rad/s]</text>
        <text x={W-mr} y={mt-5} textAnchor="end" fill={K.muted} fontSize={9}>Ks sweep →</text>
      </svg>
      <div style={{flex:1,minWidth:200,display:"flex",flexDirection:"column",gap:8}}>
        <div style={{background:K.card,borderRadius:6,padding:12,border:`1px solid ${stable?K.green:K.red}`}}>
          <div style={{color:stable?K.green:K.red,fontWeight:700,fontSize:13}}>{stable?"STABLE":"UNSTABLE"}</div>
          <div style={{color:K.muted,fontSize:11,marginTop:4}}>Ks={params.Ks}  Tw={params.Tw}s  T1/T2={params.T1}/{params.T2}</div>
          <div style={{color:K.teal,fontSize:11}}>PSS phase lead @ ωem: {f1(sys.phaseAdvance)}°</div>
        </div>
        {roots.map((r,i)=>(
          <div key={i} style={{background:K.surf,borderRadius:6,padding:8,borderLeft:`3px solid ${modeColors[i]||K.purple}`}}>
            <div style={{color:modeColors[i]||K.purple,fontSize:10,fontWeight:600}}>{modeLabels[i]||`Mode ${i+1}`}</div>
            <div style={{color:K.text,fontSize:11,marginTop:2}}>
              {f3(r.re)}{r.im!==0?`±j${f3(Math.abs(r.im))}`:""}
              {Math.abs(r.im)>0.1?` ζ=${f3(-r.re/Math.hypot(r.re,r.im))}`:` τ=${f2(-1/r.re)}s`}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  BIFURCATION  (ζ_EM vs Ks)
// ═══════════════════════════════════════════════════════════════════
function BifurcationPanel6({ sys, params }) {
  if (!sys) return <div style={{color:K.muted,padding:32}}>No equilibrium.</div>;
  const W=680, H=200, ml=56, mr=20, mt=16, mb=34;
  const pw=W-ml-mr, ph=H-mt-mb;

  const sweep=useMemo(()=>{
    const pts=[];
    for(let Ks=0;Ks<=30;Ks+=0.5){
      const p2={...params,Ks};
      const eq=equilibriumAvr6(p2); if(!eq) continue;
      const A2=numJacobian7(eq.x0,p2,eq.Vref);
      const rs=polyRootsN(charPolyN(A2,7),7);
      rs.sort((a,b)=>Math.abs(b.im)-Math.abs(a.im));
      const em=rs.find(r=>Math.abs(r.im)>0.3);
      if(!em) continue;
      const wn=Math.hypot(em.re,em.im);
      pts.push({Ks,sigma:em.re,zeta:wn>0?-em.re/wn:1,wn});
    }
    return pts;
  },[params.H,params.D,params.Ka,params.Te,params.Td0p,params.T1,params.T2,params.Tw,params.Xd,params.Xdp]);

  if(!sweep.length) return <div style={{color:K.muted,padding:32}}>Insufficient sweep data.</div>;

  const zetaMax=Math.max(...sweep.map(p=>p.zeta),0.3)+0.02;
  const zetaMin=Math.min(...sweep.map(p=>p.zeta),-0.05)-0.02;
  const sigMax=Math.max(...sweep.map(p=>p.sigma),0.05)+0.02;
  const sigMin=Math.min(...sweep.map(p=>p.sigma))-0.05;
  const Ks2x=v=>ml+lin(v,0,30,0,pw);
  const pyZ=v=>mt+lin(v,zetaMax,zetaMin,0,ph);
  const pyS=v=>mt+lin(v,sigMax,sigMin,0,ph);

  const bestZeta=sweep.reduce((best,p)=>p.zeta>best.zeta?p:best,sweep[0]);
  const overGainKs=sweep.find(p=>p.sigma>0)?.Ks;

  const zetaPath=svgPath(sweep,p=>Ks2x(p.Ks),p=>pyZ(p.zeta));
  const sigPath =svgPath(sweep,p=>Ks2x(p.Ks),p=>pyS(p.sigma));

  return (
    <div style={{display:"flex",flexDirection:"column",gap:14}}>
      <div style={{background:K.card,borderRadius:6,padding:12,fontSize:12,color:K.text}}>
        <strong style={{color:K.orange}}>Eigenvalue Loci — PSS Gain Sweep (Ks = 0 → 30)</strong>
        <span style={{marginLeft:16,color:K.green}}>Optimal Ks ≈ {bestZeta.Ks} (ζ={f3(bestZeta.zeta)})</span>
        {overGainKs&&<span style={{marginLeft:16,color:K.red}}>⚠ Over-gain instability near Ks ≈ {overGainKs}</span>}
      </div>
      <div>
        <div style={{color:K.muted,fontSize:11,marginLeft:ml,marginBottom:4}}>Damping ratio ζ of EM mode vs Ks</div>
        <svg width={W} height={H} style={{background:K.grid,borderRadius:6}}>
          <line x1={ml} y1={pyZ(0)} x2={W-mr} y2={pyZ(0)} stroke={K.red} strokeWidth={1} strokeDasharray="4,3" opacity={0.7}/>
          <line x1={ml} y1={pyZ(0.05)} x2={W-mr} y2={pyZ(0.05)} stroke={K.green} strokeWidth={1} strokeDasharray="3,3" opacity={0.5}/>
          <path d={zetaPath} fill="none" stroke={K.amber} strokeWidth={2}/>
          <circle cx={Ks2x(bestZeta.Ks)} cy={pyZ(bestZeta.zeta)} r={5} fill={K.green}/>
          {overGainKs&&<line x1={Ks2x(overGainKs)} y1={mt} x2={Ks2x(overGainKs)} y2={H-mb} stroke={K.red} strokeWidth={1.5} strokeDasharray="5,4"/>}
          <circle cx={Ks2x(params.Ks)} cy={pyZ(sweep.find(p=>Math.abs(p.Ks-params.Ks)<0.3)?.zeta??0)} r={5} fill={K.orange}/>
          <text x={ml} y={mt-4} fill={K.muted} fontSize={10}>ζ</text>
          <text x={W/2} y={H-3} textAnchor="middle" fill={K.muted} fontSize={9}>Ks</text>
          {[zetaMin,0,0.05,zetaMax].map((v,i)=><text key={i} x={ml-4} y={pyZ(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{f2(v)}</text>)}
        </svg>
      </div>
      <div>
        <div style={{color:K.muted,fontSize:11,marginLeft:ml,marginBottom:4}}>Real part σ of EM mode vs Ks</div>
        <svg width={W} height={H} style={{background:K.grid,borderRadius:6}}>
          <line x1={ml} y1={pyS(0)} x2={W-mr} y2={pyS(0)} stroke={K.green} strokeWidth={1} strokeDasharray="4,3" opacity={0.6}/>
          <path d={sigPath} fill="none" stroke={K.blue} strokeWidth={2}/>
          {overGainKs&&<line x1={Ks2x(overGainKs)} y1={mt} x2={Ks2x(overGainKs)} y2={H-mb} stroke={K.red} strokeWidth={1.5} strokeDasharray="5,4"/>}
          <circle cx={Ks2x(params.Ks)} cy={pyS(sweep.find(p=>Math.abs(p.Ks-params.Ks)<0.3)?.sigma??0)} r={5} fill={K.orange}/>
          <text x={ml} y={mt-4} fill={K.muted} fontSize={10}>σ</text>
          <text x={W/2} y={H-3} textAnchor="middle" fill={K.muted} fontSize={9}>Ks</text>
          {[sigMin,0,sigMax].map((v,i)=><text key={i} x={ml-4} y={pyS(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{f2(v)}</text>)}
        </svg>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  TIME DOMAIN  (no PSS / tuned PSS / over-gain PSS)
// ═══════════════════════════════════════════════════════════════════
function TimeDomain6({ sys, params }) {
  if (!sys) return <div style={{color:K.muted,padding:32}}>No equilibrium.</div>;
  const [tEnd,setTEnd]=useState(15);
  const traces=useMemo(()=>simulatePssCompare(params,sys,tEnd),
    [params.H,params.D,params.Ka,params.Te,params.Ks,params.Tw,params.T1,params.T2,params.T3,params.T4,params.Pm,tEnd]);

  const W=680, H=155, ml=54, mr=20, mt=14, mb=28, pw=W-ml-mr, ph=H-mt-mb;
  const colors=[K.muted,K.green,K.red];
  const labels=["No PSS (Ks=0)",`Tuned PSS (Ks=${params.Ks})`,`Over-gain (Ks=${(params.Ks*3).toFixed(1)})`];

  const all=(key)=>traces.flatMap(t=>t.data.map(d=>d[key])).filter(isFinite);
  const dMin=Math.min(...all("delta"))-2, dMax=Math.max(...all("delta"))+2;
  const vMin=Math.min(...all("Vt"))-0.05, vMax=Math.max(...all("Vt"))+0.05;
  const pxt=v=>ml+lin(v,0,tEnd,0,pw);

  const makeSvg=(yKey,yLab,yMn,yMx,refVal)=>{
    const py=v=>mt+lin(v,yMx,yMn,0,ph);
    return (
      <svg width={W} height={H} style={{background:K.grid,borderRadius:6,marginBottom:8}}>
        {refVal!==undefined&&<line x1={ml} y1={py(refVal)} x2={W-mr} y2={py(refVal)} stroke={K.border} strokeWidth={1} strokeDasharray="4,3"/>}
        {traces.map(({Ks,data},i)=>(
          <path key={Ks} d={svgPath(data,p=>pxt(p.t),p=>py(p[yKey]))}
            fill="none" stroke={colors[i]} strokeWidth={i===1?2:1.5} opacity={i===1?1:0.65}/>
        ))}
        <text x={ml-6} y={H/2} textAnchor="middle" fill={K.muted} fontSize={10}
          transform={`rotate(-90,${ml-6},${H/2})`}>{yLab}</text>
        <text x={W/2} y={H-3} textAnchor="middle" fill={K.muted} fontSize={9}>Time [s]</text>
        {[yMn,(yMn+yMx)/2,yMx].map((v,i)=>(
          <text key={i} x={ml-4} y={py(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{f1(v)}</text>
        ))}
      </svg>
    );
  };

  return (
    <div style={{display:"flex",flexDirection:"column",gap:4}}>
      <div style={{display:"flex",alignItems:"center",gap:16,marginBottom:6}}>
        <span style={{color:K.muted,fontSize:11}}>Duration:</span>
        <input type="range" min={5} max={30} step={5} value={tEnd}
          onChange={e=>setTEnd(+e.target.value)} style={{accentColor:K.teal}}/>
        <span style={{color:K.teal,fontSize:11}}>{tEnd} s</span>
        <span style={{color:K.text,fontSize:11,marginLeft:12}}>Initial: Δδ = 0.1 rad</span>
      </div>
      <div style={{display:"flex",gap:16,marginBottom:6}}>
        {labels.map((l,i)=><span key={l} style={{color:colors[i],fontSize:11}}>— {l}</span>)}
      </div>
      {makeSvg("delta","δ [°]",dMin,dMax,sys.delta0*180/Math.PI)}
      {makeSvg("Vt","Vt [p.u.]",vMin,vMax,sys.Vt0)}
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  BODE PANEL  (frequency response + PSS phase-lead overlay)
// ═══════════════════════════════════════════════════════════════════
function BodePanel6({ sys, params }) {
  if (!sys) return <div style={{color:K.muted,padding:32}}>No equilibrium.</div>;
  const freqResp=useMemo(()=>frequencyResponse6(sys,params),[sys.A,params.Ka,params.Te]);

  const W=680, Hm=180, Hp=150, ml=60, mr=20, mt=14, mb=28, pw=W-ml-mr;
  if(!freqResp.length) return null;

  const dbs=freqResp.map(f=>f.magDb).filter(isFinite);
  const phases=freqResp.map(f=>f.phase).filter(isFinite);
  const dbMin=Math.min(...dbs)-5, dbMax=Math.max(...dbs)+5;
  const phMin=Math.min(...phases)-5, phMax=Math.max(...phases)+5;

  const logX=v=>ml+lin(Math.log10(v),Math.log10(freqResp[0].omega),Math.log10(freqResp[freqResp.length-1].omega),0,pw);
  const pyM=v=>mt+lin(v,dbMax,dbMin,0,Hm-mt-mb);
  const pyP=v=>mt+lin(v,phMax,phMin,0,Hp-mt-mb);

  const magPath=svgPath(freqResp,f=>logX(f.omega),f=>pyM(f.magDb));
  const phasePath=svgPath(freqResp,f=>logX(f.omega),f=>pyP(f.phase));
  const freqTicks=[0.1,0.3,1,3,10,30,100].filter(f=>f>=freqResp[0].omega&&f<=freqResp[freqResp.length-1].omega);

  // PSS phase advance overlay (as dashed line on phase plot)
  const pssPhaseData=freqResp.map(({omega})=>({omega,phase:pssPhaseAt(params,omega)}));
  const phMinPss=Math.min(...pssPhaseData.map(p=>p.phase));
  const phMaxPss=Math.max(...pssPhaseData.map(p=>p.phase));
  // Normalise PSS phase to same axis range for overlay
  const pssPath=svgPath(pssPhaseData,p=>logX(p.omega),p=>pyP(Math.max(phMin,Math.min(phMax,p.phase))));

  // Mark EM natural frequency
  const omegaEm=sys.omega_n;
  const gcIdx=freqResp.findIndex((f,i)=>i>0&&freqResp[i-1].magDb>0&&f.magDb<=0);
  const gcFreq=gcIdx>0?freqResp[gcIdx].omega:null;
  const pmIdx=freqResp.findIndex((f,i)=>i>0&&freqResp[i-1].phase>-180&&f.phase<=-180);
  const pmFreq=pmIdx>0?freqResp[pmIdx].omega:null;
  const gainMargin=pmFreq?-freqResp[pmIdx].magDb:null;
  const phaseMargin=gcFreq?(freqResp[gcIdx].phase+180):null;

  return (
    <div style={{display:"flex",flexDirection:"column",gap:12}}>
      <div style={{display:"flex",gap:14,flexWrap:"wrap"}}>
        {gainMargin!==null&&<div style={{background:K.card,borderRadius:6,padding:"5px 12px",fontSize:12}}>
          <span style={{color:K.muted}}>Gain margin: </span>
          <span style={{color:gainMargin>6?K.green:K.red,fontWeight:600}}>{f1(gainMargin)} dB</span>
        </div>}
        {phaseMargin!==null&&<div style={{background:K.card,borderRadius:6,padding:"5px 12px",fontSize:12}}>
          <span style={{color:K.muted}}>Phase margin: </span>
          <span style={{color:phaseMargin>30?K.green:K.red,fontWeight:600}}>{f1(phaseMargin)}°</span>
        </div>}
        <div style={{background:K.card,borderRadius:6,padding:"5px 12px",fontSize:12}}>
          <span style={{color:K.muted}}>PSS lead @ ωem ({f2(omegaEm)} rad/s): </span>
          <span style={{color:K.teal,fontWeight:600}}>{f1(sys.phaseAdvance)}°</span>
        </div>
      </div>
      {/* Magnitude */}
      <svg width={W} height={Hm} style={{background:K.grid,borderRadius:6}}>
        <line x1={ml} y1={pyM(0)} x2={W-mr} y2={pyM(0)} stroke={K.green} strokeWidth={1} strokeDasharray="4,3" opacity={0.5}/>
        {gcFreq&&<line x1={logX(gcFreq)} y1={mt} x2={logX(gcFreq)} y2={Hm-mb} stroke={K.amber} strokeWidth={1.5} strokeDasharray="5,4"/>}
        {omegaEm>0&&<line x1={logX(Math.max(omegaEm,freqResp[0].omega))} y1={mt} x2={logX(Math.max(omegaEm,freqResp[0].omega))} y2={Hm-mb} stroke={K.blue} strokeWidth={1} strokeDasharray="3,3" opacity={0.6}/>}
        <path d={magPath} fill="none" stroke={K.blue} strokeWidth={2}/>
        {freqTicks.map(f=><line key={f} x1={logX(f)} y1={Hm-mb} x2={logX(f)} y2={Hm-mb+4} stroke={K.muted} strokeWidth={1}/>)}
        <text x={W-mr} y={mt-3} textAnchor="end" fill={K.muted} fontSize={9}>|H| dB</text>
        {[-40,-20,0,20,40].filter(v=>v>=dbMin&&v<=dbMax).map(v=>(
          <text key={v} x={ml-4} y={pyM(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{v}</text>
        ))}
      </svg>
      {/* Phase + PSS lead */}
      <svg width={W} height={Hp} style={{background:K.grid,borderRadius:6}}>
        <line x1={ml} y1={pyP(-180)} x2={W-mr} y2={pyP(-180)} stroke={K.red} strokeWidth={1} strokeDasharray="4,3" opacity={0.5}/>
        {omegaEm>0&&<line x1={logX(Math.max(omegaEm,freqResp[0].omega))} y1={mt} x2={logX(Math.max(omegaEm,freqResp[0].omega))} y2={Hp-mb} stroke={K.blue} strokeWidth={1} strokeDasharray="3,3" opacity={0.6}/>}
        <path d={phasePath} fill="none" stroke={K.amber} strokeWidth={2}/>
        <path d={pssPath} fill="none" stroke={K.teal} strokeWidth={1.5} strokeDasharray="6,3"/>
        {freqTicks.map(f=>(
          <g key={f}>
            <line x1={logX(f)} y1={Hp-mb} x2={logX(f)} y2={Hp-mb+4} stroke={K.muted} strokeWidth={1}/>
            <text x={logX(f)} y={Hp-3} textAnchor="middle" fill={K.muted} fontSize={9}>{f<1?f:Math.round(f)}</text>
          </g>
        ))}
        <text x={W/2} y={Hp-1} textAnchor="middle" fill={K.muted} fontSize={9}>ω [rad/s]</text>
        <text x={W-mr} y={mt-3} textAnchor="end" fill={K.muted} fontSize={9}>Phase [°]</text>
        {[-270,-180,-90,0].filter(v=>v>=phMin&&v<=phMax).map(v=>(
          <text key={v} x={ml-4} y={pyP(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{v}</text>
        ))}
      </svg>
      <div style={{display:"flex",gap:12,fontSize:11}}>
        <span style={{color:K.amber}}>— System phase (H_Vt/Efd)</span>
        <span style={{color:K.teal}}>– – PSS phase advance</span>
        <span style={{color:K.blue}}>| ωem</span>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  SYSTEM PANEL  (7×7 A matrix, PSS phase compensation analysis)
// ═══════════════════════════════════════════════════════════════════
function SystemPanel6({ sys, params }) {
  if (!sys) return <div style={{color:K.muted,padding:32}}>No equilibrium.</div>;
  const {A, roots, delta0, Eq0, Efd0, Vt0} = sys;
  const stateLabels=["δ","Δω","E'q","Efd","x_w","x₁","x₂"];
  const modeColors=[K.blue,K.blue,K.amber,K.teal,K.orange,K.purple,K.purple];
  const modeLabels=["EM mode","EM mode*","Field","Exciter","PSS washout","PSS lead 1","PSS lead 2"];

  const Cell=({v,hi})=>(
    <td style={{border:`1px solid ${K.border}`,padding:"2px 6px",textAlign:"right",
      background:hi?K.dim:K.surf,color:hi?K.orange:K.text,fontSize:10,fontFamily:"monospace"}}>
      {typeof v==="number"?f3(v):v}
    </td>
  );

  // Phase compensation analysis
  const emMode=roots.find(r=>Math.abs(r.im)>0.3);
  const wem=emMode?Math.hypot(emMode.re,emMode.im):sys.omega_n;
  const phaseLead=pssPhaseAt(params,wem);

  // PSS tuning guidance
  const optT1=(omega)=>{
    // Single-stage phase: max at T1/T2 = 1/ω² → T1 = 1/(ω·sqrt(T2))
    // Approximate: T1 = sqrt(T2)/omega
    return Math.sqrt(params.T2)/omega;
  };

  return (
    <div style={{display:"flex",flexDirection:"column",gap:16}}>
      {/* A matrix (7×7 — show top 4×4 + PSS sub-block) */}
      <div>
        <div style={{color:K.muted,fontSize:11,marginBottom:6}}>7×7 State Matrix A (numerical Jacobian) — first 4 states</div>
        <table style={{borderCollapse:"collapse"}}>
          <thead><tr><td style={{width:24}}/>
            {stateLabels.slice(0,5).map(l=><th key={l} style={{color:K.muted,fontSize:9,padding:"2px 6px"}}>{l}</th>)}
            <th style={{color:K.muted,fontSize:9,padding:"2px 6px"}}>…</th>
          </tr></thead>
          <tbody>{A.slice(0,5).map((row,i)=>(
            <tr key={i}>
              <td style={{color:K.muted,fontSize:9,paddingRight:4}}>{stateLabels[i]}</td>
              {row.slice(0,5).map((v,j)=><Cell key={j} v={v} hi={Math.abs(v)>0.3&&i!==j}/>)}
              <td style={{color:K.muted,fontSize:10,paddingLeft:6}}>…</td>
            </tr>
          ))}</tbody>
        </table>
        <div style={{color:K.muted,fontSize:10,marginTop:4}}>PSS sub-block (rows/cols 5–7) are decoupled except via Δω and Efd inputs.</div>
      </div>
      {/* Equilibrium */}
      <div style={{display:"flex",gap:10,flexWrap:"wrap"}}>
        {[["δ₀",`${f1(delta0*180/Math.PI)}°`,K.blue],["E'q₀",f3(Eq0),K.amber],
          ["Efd₀",f3(Efd0),K.purple],["Vt₀",f3(Vt0),K.green],["Vref",f3(sys.Vref),K.teal]
        ].map(([l,v,c])=>(
          <div key={l} style={{background:K.card,borderRadius:6,padding:"5px 12px",border:`1px solid ${K.border}`}}>
            <div style={{color:K.muted,fontSize:10}}>{l}</div>
            <div style={{color:c,fontSize:13,fontWeight:600}}>{v}</div>
          </div>
        ))}
      </div>
      {/* PSS Phase compensation */}
      <div style={{display:"flex",gap:14,flexWrap:"wrap"}}>
        <div style={{background:K.card,borderRadius:6,padding:14,flex:1,minWidth:220}}>
          <div style={{color:K.teal,fontSize:12,fontWeight:600,marginBottom:8}}>PSS Phase Compensation</div>
          <div style={{fontSize:11,color:K.text,lineHeight:1.7}}>
            <div>EM frequency: <span style={{color:K.blue}}>{f3(wem)} rad/s = {f2(wem/(2*Math.PI))} Hz</span></div>
            <div>Stage 1 phase: <span style={{color:K.blue}}>+{f1((Math.atan(params.T1*wem)-Math.atan(params.T2*wem))*180/Math.PI)}°</span></div>
            <div>Total lead: <span style={{color:phaseLead>30?K.green:K.amber,fontWeight:600}}>+{f1(phaseLead)}°</span></div>
            <div style={{marginTop:6,color:K.muted}}>Target: 30–60° total advance to shift EM mode left.</div>
            <div style={{color:K.muted}}>Suggested T1 ≈ {f3(optT1(wem))} s for this ωem.</div>
          </div>
        </div>
        <div style={{background:K.card,borderRadius:6,padding:14,flex:1,minWidth:220}}>
          <div style={{color:K.muted,fontSize:11,marginBottom:8}}>Seven Eigenvalues</div>
          {roots.map((r,i)=>(
            <div key={i} style={{display:"flex",gap:8,alignItems:"center",marginBottom:4}}>
              <span style={{color:modeColors[i],fontSize:10,width:80}}>{modeLabels[i]}</span>
              <span style={{color:K.text,fontSize:10,fontFamily:"monospace"}}>
                {f3(r.re)}{r.im!==0?`±j${f3(Math.abs(r.im))}`:""}
              </span>
              <span style={{color:K.muted,fontSize:9}}>
                {Math.abs(r.im)>0.1?`ζ=${f3(-r.re/Math.hypot(r.re,r.im))}`:r.re<0?`τ=${f2(-1/r.re)}s`:""}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  CONTROL PANEL  (PSS gain tuning + pole placement on 7-state)
// ═══════════════════════════════════════════════════════════════════
function ControlPanel6({ sys, params }) {
  if (!sys) return <div style={{color:K.muted,padding:32}}>No equilibrium.</div>;
  const [sub,setSub]=useState("tune");

  // PSS tuning via simple gain sweep
  const tuneSweep=useMemo(()=>{
    const pts=[];
    for(let Ks=0;Ks<=20;Ks+=0.25){
      const p2={...params,Ks};
      const eq=equilibriumAvr6(p2); if(!eq) continue;
      const A2=numJacobian7(eq.x0,p2,eq.Vref);
      const rs=polyRootsN(charPolyN(A2,7),7);
      rs.sort((a,b)=>Math.abs(b.im)-Math.abs(a.im));
      const em=rs.find(r=>Math.abs(r.im)>0.3);
      if(!em) continue;
      const wn=Math.hypot(em.re,em.im);
      pts.push({Ks,sigma:em.re,zeta:wn>0?-em.re/wn:1});
    }
    return pts;
  },[params.H,params.D,params.Ka,params.Te,params.Td0p,params.T1,params.T2,params.Tw]);

  const bestPt=tuneSweep.length?tuneSweep.reduce((b,p)=>p.zeta>b.zeta?p:b,tuneSweep[0]):null;
  const curPt=tuneSweep.find(p=>Math.abs(p.Ks-params.Ks)<0.3);

  const W=480, H=160, ml=54, mr=20, mt=14, mb=28, pw=W-ml-mr, ph=H-mt-mb;
  const pyZ=v=>mt+lin(v,0.4,-0.1,0,ph);
  const pxK=v=>ml+lin(v,0,20,0,pw);
  const zetaPath=svgPath(tuneSweep,p=>pxK(p.Ks),p=>pyZ(p.zeta));

  return (
    <div>
      <div style={{display:"flex",gap:0,marginBottom:14,borderRadius:6,overflow:"hidden",border:`1px solid ${K.border}`,width:"fit-content"}}>
        {[["tune","◎ PSS Gain Tuning"],["lead","〜 Phase Lead Design"]].map(([id,lbl])=>(
          <button key={id} onClick={()=>setSub(id)} style={{
            padding:"7px 20px",border:"none",cursor:"pointer",fontSize:12,
            background:sub===id?K.orange:K.surf,color:sub===id?K.bg:K.text}}>
            {lbl}
          </button>
        ))}
      </div>

      {sub==="tune"&&(
        <div style={{display:"flex",gap:16,flexWrap:"wrap"}}>
          <div>
            <div style={{color:K.muted,fontSize:11,marginBottom:6}}>ζ of EM mode vs Ks (T1={params.T1}, T2={params.T2})</div>
            <svg width={W} height={H} style={{background:K.grid,borderRadius:6}}>
              <line x1={ml} y1={pyZ(0)} x2={W-mr} y2={pyZ(0)} stroke={K.red} strokeWidth={1} strokeDasharray="4,3" opacity={0.7}/>
              <line x1={ml} y1={pyZ(0.05)} x2={W-mr} y2={pyZ(0.05)} stroke={K.green} strokeWidth={1} strokeDasharray="3,3" opacity={0.5}/>
              <path d={zetaPath} fill="none" stroke={K.amber} strokeWidth={2}/>
              {bestPt&&<circle cx={pxK(bestPt.Ks)} cy={pyZ(bestPt.zeta)} r={5} fill={K.green}/>}
              {curPt&&<circle cx={pxK(curPt.Ks)} cy={pyZ(curPt.zeta)} r={5} fill={K.orange}/>}
              <text x={W/2} y={H-4} textAnchor="middle" fill={K.muted} fontSize={9}>Ks</text>
              {[-0.1,0,0.05,0.2,0.4].map((v,i)=><text key={i} x={ml-4} y={pyZ(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{f2(v)}</text>)}
            </svg>
          </div>
          <div style={{flex:1,minWidth:200,display:"flex",flexDirection:"column",gap:10}}>
            {bestPt&&(
              <div style={{background:K.card,borderRadius:6,padding:12,borderLeft:`3px solid ${K.green}`}}>
                <div style={{color:K.green,fontSize:12,fontWeight:600}}>Optimal: Ks = {bestPt.Ks}</div>
                <div style={{color:K.muted,fontSize:11}}>ζ = {f3(bestPt.zeta)}</div>
              </div>
            )}
            {curPt&&(
              <div style={{background:K.card,borderRadius:6,padding:12,borderLeft:`3px solid ${K.orange}`}}>
                <div style={{color:K.orange,fontSize:12,fontWeight:600}}>Current: Ks = {params.Ks}</div>
                <div style={{color:K.muted,fontSize:11}}>ζ = {f3(curPt.zeta)}</div>
              </div>
            )}
            <div style={{background:K.surf,borderRadius:6,padding:10,fontSize:11,color:K.muted}}>
              Green circle: maximum ζ.<br/>
              Orange circle: current Ks.<br/>
              Increase Ks beyond optimum → over-gain → ζ decreases again.
            </div>
          </div>
        </div>
      )}

      {sub==="lead"&&(
        <div style={{display:"flex",flexDirection:"column",gap:14}}>
          <div style={{background:K.card,borderRadius:6,padding:14}}>
            <div style={{color:K.teal,fontSize:12,fontWeight:600,marginBottom:8}}>Phase Lead Design at ωem = {f3(sys.omega_n)} rad/s</div>
            <div style={{fontSize:11,color:K.text,lineHeight:1.8}}>
              <div><strong style={{color:K.blue}}>Step 1:</strong> Measure system phase lag at ωem from Bode plot.</div>
              <div><strong style={{color:K.blue}}>Step 2:</strong> Divide required compensation by 2 (two lead-lag stages).</div>
              <div><strong style={{color:K.blue}}>Step 3:</strong> For each stage, single-stage max lead φ = arcsin((T1/T2−1)/(T1/T2+1))</div>
              <div style={{marginLeft:20}}>→ solve for T1/T2, then set T1·T2 = 1/ωem² for centre frequency.</div>
              <div><strong style={{color:K.blue}}>Step 4:</strong> Tune Ks on bifurcation tab to maximise ζ.</div>
            </div>
            <div style={{marginTop:10,background:K.dim,borderRadius:6,padding:10,fontSize:11}}>
              <div style={{color:K.muted}}>Current: T1={params.T1} s, T2={params.T2} s → T1/T2 = {f2(params.T1/params.T2)}</div>
              <div style={{color:K.teal}}>Stage max lead: {f1((Math.asin((params.T1/params.T2-1)/(params.T1/params.T2+1))*180/Math.PI))}°</div>
              <div style={{color:K.teal}}>Total at ωem: {f1(pssPhaseAt(params,sys.omega_n))}°</div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  THEORY PANEL  (PSS block diagram + equations)
// ═══════════════════════════════════════════════════════════════════
function TheoryPanel6({ sys, params }) {
  const W=720, H=240;
  // y positions
  const yf=80, yPss=170;
  const xVref=30,xS1=110,xAvr=195,xS2=295,xMach=380,xDot=470,xInt=555,xOut=660;
  const bw=72, bh=30;

  const Arr=({x1,y1,x2,y2,col="#5a6380",lbl,lx,ly})=>{
    const dx=x2-x1,dy=y2-y1,len=Math.hypot(dx,dy);
    const ux=dx/len,uy=dy/len;
    const ax=x2-7*ux,ay=y2-7*uy;
    const px=ax-4*uy,py=ay+4*ux,qx=ax+4*uy,qy=ay-4*ux;
    return(<g>
      <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={col} strokeWidth={1.5}/>
      <polygon points={`${x2},${y2} ${px},${py} ${qx},${qy}`} fill={col}/>
      {lbl&&<text x={lx??((x1+x2)/2)} y={ly??((y1+y2)/2-5)} fill={col} fontSize={9} textAnchor="middle">{lbl}</text>}
    </g>);
  };
  const Box=({x,y,w,h,title,sub,col})=>(
    <g>
      <rect x={x-w/2} y={y-h/2} width={w} height={h} rx={4} fill={K.surf} stroke={col} strokeWidth={1.5}/>
      <text x={x} y={y+(sub?-4:4)} textAnchor="middle" fill={col} fontSize={10} fontWeight="600">{title}</text>
      {sub&&<text x={x} y={y+9} textAnchor="middle" fill={K.muted} fontSize={8}>{sub}</text>}
    </g>
  );
  const Junc=({x,y,col})=>(
    <g>
      <circle cx={x} cy={y} r={10} fill={K.bg} stroke={col} strokeWidth={1.5}/>
      <text x={x} y={y+4} textAnchor="middle" fill={col} fontSize={12}>Σ</text>
    </g>
  );
  const Dot=({x,y})=><circle cx={x} cy={y} r={3.5} fill={K.text}/>;

  const eqs=[
    {col:K.orange,block:"AVR  Ka/(1+sTe)",      eq:"dEfd/dt = (Ka·(Vref+VPSS−Vt) − Efd) / Te"},
    {col:K.green, block:"Inertia  ωs/(2Hs)",     eq:"dΔω/dt = (ωs/2H)·(Pm − Pe − D·Δω/ωs)"},
    {col:K.purple,block:"Integrator  1/s",        eq:"dδ/dt = Δω"},
    {col:K.blue,  block:"Field  1/(1+sT'd0)",     eq:"dE'q/dt = (Efd − E'q − (Xd−X'd)·Id) / T'd0"},
    {col:K.teal,  block:"PSS washout  sTw/(1+sTw)",eq:"dx_w/dt = (Ks·Δω − x_w) / Tw,   y_w = Ks·Δω − x_w"},
    {col:K.teal,  block:"PSS lead-lag  (1+sT1)/(1+sT2)",eq:"dx1/dt = (y_w − x1)/T2,   y1 = x1·(1−T1/T2) + (T1/T2)·y_w"},
    {col:K.teal,  block:"PSS lead-lag  (1+sT3)/(1+sT4)",eq:"dx2/dt = (y1 − x2)/T4,   VPSS = x2·(1−T3/T4) + (T3/T4)·y1"},
  ];

  return (
    <div style={{display:"flex",flexDirection:"column",gap:20}}>
      {/* Block diagram */}
      <div>
        <div style={{color:K.muted,fontSize:11,marginBottom:6}}>SMIB + AVR + PSS — Signal Flow Block Diagram</div>
        <svg width={W} height={H} style={{background:K.grid,borderRadius:6}}>
          {/* Forward path */}
          <Arr x1={xVref+20} y1={yf} x2={xS1-10} y2={yf} col={K.muted}/>
          <Arr x1={xS1+10} y1={yf} x2={xAvr-bw/2} y2={yf} col={K.orange}/>
          <Arr x1={xAvr+bw/2} y1={yf} x2={xS2-10} y2={yf} col={K.orange}/>
          <Arr x1={xS2+10} y1={yf} x2={xMach-bw/2} y2={yf} col={K.green}/>
          <Arr x1={xMach+bw/2} y1={yf} x2={xDot} y2={yf} col={K.purple}/>
          <Arr x1={xDot} y1={yf} x2={xInt-bw/2} y2={yf} col={K.purple}/>
          <Arr x1={xInt+bw/2} y1={yf} x2={xOut-10} y2={yf} col={K.purple}/>
          {/* Labels */}
          <text x={xVref-8} y={yf-14} fill={K.muted} fontSize={9} textAnchor="middle">Vref</text>
          <Arr x1={xVref-8} y1={yf-6} x2={xS1-10} y2={yf-2} col={K.muted}/>
          <text x={xOut} y={yf+4} fill={K.text} fontSize={11} fontWeight="600">δ</text>
          <text x={xDot+4} y={yf-8} fill={K.text} fontSize={11} fontWeight="600">Δω</text>
          {/* Blocks */}
          <Box x={xAvr} y={yf} w={bw} h={bh} title="Ka/(1+sTe)" sub="AVR" col={K.orange}/>
          <Box x={xMach} y={yf} w={bw} h={bh} title="ωs/(2Hs)" sub="Inertia" col={K.green}/>
          <Box x={(xDot+xInt)/2+bw/4} y={yf} w={50} h={bh} title="1/s" sub="Integ." col={K.purple}/>
          {/* Summing junctions */}
          <Junc x={xS1} y={yf} col={K.orange}/>
          <Junc x={xS2} y={yf} col={K.green}/>
          <Dot x={xDot} y={yf}/>
          {/* Damping feedback */}
          <Arr x1={xDot} y1={yf} x2={xDot} y2={yf+40} col={K.green}/>
          <Arr x1={xDot} y1={yf+40} x2={xS2+10} y2={yf+40} col={K.green}/>
          <Box x={(xDot+xS2)/2} y={yf+40} w={50} h={24} title="D/ωs" col={K.green}/>
          <Arr x1={xS2+10} y1={yf+40} x2={xS2} y2={yf+10} col={K.green} lbl="-"/>
          {/* Ks feedback */}
          <Arr x1={xOut-10} y1={yf} x2={xOut-10} y2={yf+60} col={K.amber}/>
          <Arr x1={xOut-10} y1={yf+60} x2={xS2+10} y2={yf+60} col={K.amber}/>
          <Box x={(xOut-10+xS2)/2} y={yf+60} w={60} h={24} title="Ks=E'V·cos(δ₀)/Xs" col={K.amber}/>
          <Arr x1={xS2+10} y1={yf+60} x2={xS2} y2={yf+10} col={K.amber} lbl="-"/>
          {/* Vt feedback */}
          <Arr x1={xDot} y1={yf} x2={xDot} y2={yf+55} col={K.muted}/>
          <Arr x1={xDot} y1={yf+55} x2={xS1+10} y2={yf+55} col={K.muted}/>
          <Box x={(xDot+xS1)/2} y={yf+55} w={56} h={24} title="Vt(δ,E'q)" col={K.muted}/>
          <Arr x1={xS1+10} y1={yf+55} x2={xS1} y2={yf+10} col={K.muted} lbl="-"/>
          {/* PSS path */}
          <Arr x1={xDot} y1={yf} x2={xDot} y2={yPss} col={K.teal}/>
          <Arr x1={xDot} y1={yPss} x2={165} y2={yPss} col={K.teal}/>
          <Box x={210} y={yPss} w={68} h={28} title="sTw/(1+sTw)" sub="Washout" col={K.teal}/>
          <Arr x1={246} y1={yPss} x2={300} y2={yPss} col={K.teal}/>
          <Box x={345} y={yPss} w={68} h={28} title="(1+sT1)/(1+sT2)" sub="Lead-lag×2" col={K.teal}/>
          <Arr x1={381} y1={yPss} x2={430} y2={yPss} col={K.teal}/>
          <text x={440} y={yPss+4} fill={K.teal} fontSize={10} fontWeight="600">VPSS</text>
          <Arr x1={460} y1={yPss} x2={xS1} y2={yPss} col={K.teal}/>
          <Arr x1={xS1} y1={yPss} x2={xS1} y2={yf+10} col={K.teal} lbl="+"/>
          <text x={165} y={yPss-12} fill={K.teal} fontSize={9}>Δω → PSS path</text>
        </svg>
      </div>
      {/* Equations table */}
      <table style={{borderCollapse:"collapse",width:"100%",fontSize:11}}>
        <thead>
          <tr>{["Block","Time-Domain ODE"].map(h=>(
            <th key={h} style={{color:K.muted,padding:"4px 12px",textAlign:"left",borderBottom:`1px solid ${K.border}`}}>{h}</th>
          ))}</tr>
        </thead>
        <tbody>{eqs.map(({col,block,eq})=>(
          <tr key={block}>
            <td style={{color:col,padding:"4px 12px",fontWeight:600,whiteSpace:"nowrap",minWidth:200}}>{block}</td>
            <td style={{color:K.text,padding:"4px 12px",fontFamily:"monospace"}}>{eq}</td>
          </tr>
        ))}</tbody>
      </table>
      {/* Key insight */}
      <div style={{background:K.card,borderRadius:6,padding:14,fontSize:12,color:K.text,borderLeft:`3px solid ${K.teal}`}}>
        <strong style={{color:K.teal}}>How PSS restores damping:</strong> The washout removes DC offset;
        the lead-lag advances the phase of the Δω signal so that VPSS arrives in phase with the
        damping torque component. This counteracts the phase lag introduced by the AVR/exciter loop
        (Te ≈ 0.3 s). Correct T1/T2 tuning adds ≈ {f1(sys?.phaseAdvance??0)}° phase lead at ωem,
        which moves the EM eigenvalue further left. Ks then scales the damping improvement.
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  PHASE PORTRAIT  (δ–Δω with and without PSS)
// ═══════════════════════════════════════════════════════════════════
function PhasePortrait6({ sys, params }) {
  if (!sys) return <div style={{color:K.muted,padding:32}}>No equilibrium.</div>;
  const W=680, H=400, ml=58, mr=20, mt=20, mb=44, pw=W-ml-mr, ph=H-mt-mb;

  const traces=useMemo(()=>[0,params.Ks].map(Ks=>{
    const p2={...params,Ks};
    const eq2=equilibriumAvr6(p2)||sys;
    return {Ks,data:simulatePss6(p2,eq2,0.15,12,0.01)};
  }),[params.H,params.D,params.Ka,params.Ks,params.T1,params.T2,params.Tw,params.Pm]);

  const allD=traces.flatMap(t=>t.data.map(d=>d.delta)).filter(isFinite);
  const allO=traces.flatMap(t=>t.data.map(d=>d.domega)).filter(isFinite);
  const dMin=Math.min(...allD)-2,dMax=Math.max(...allD)+2;
  const oMin=Math.min(...allO)-0.3,oMax=Math.max(...allO)+0.3;
  const px=v=>ml+lin(v,dMin,dMax,0,pw);
  const py=v=>mt+lin(v,oMax,oMin,0,ph);
  const colors=[K.muted,K.teal];

  return (
    <div style={{display:"flex",gap:16,flexWrap:"wrap"}}>
      <svg width={W} height={H} style={{background:K.grid,borderRadius:6,flexShrink:0}}>
        <line x1={ml} y1={py(0)} x2={W-mr} y2={py(0)} stroke={K.border} strokeWidth={1}/>
        <line x1={px(sys.delta0*180/Math.PI)} y1={mt} x2={px(sys.delta0*180/Math.PI)} y2={H-mb}
          stroke={K.border} strokeWidth={1} strokeDasharray="4,3"/>
        {traces.map(({Ks,data},i)=>(
          <path key={Ks} d={svgPath(data,d=>px(d.delta),d=>py(d.domega))}
            fill="none" stroke={colors[i]} strokeWidth={i===1?2:1.5} opacity={i===1?1:0.6}/>
        ))}
        <circle cx={px(sys.delta0*180/Math.PI)} cy={py(0)} r={6} fill={K.green} stroke={K.bg} strokeWidth={1.5}/>
        <text x={px(sys.delta0*180/Math.PI)+8} y={py(0)-8} fill={K.green} fontSize={10}>
          δ₀={f1(sys.delta0*180/Math.PI)}°
        </text>
        <text x={W/2} y={H-6} textAnchor="middle" fill={K.muted} fontSize={11}>Rotor angle δ [°]</text>
        <text x={12} y={H/2} textAnchor="middle" fill={K.muted} fontSize={11}
          transform={`rotate(-90,12,${H/2})`}>Speed deviation Δω [rad/s]</text>
      </svg>
      <div style={{display:"flex",flexDirection:"column",gap:8,minWidth:180}}>
        <div style={{color:K.muted,fontSize:11}}>— No PSS (Ks=0)</div>
        <div style={{color:K.teal,fontSize:11}}>— With PSS (Ks={params.Ks})</div>
        <div style={{background:K.card,borderRadius:6,padding:10,fontSize:11,color:K.muted,marginTop:6}}>
          Perturbation: Δδ = 0.15 rad<br/>
          Duration: 12 s
        </div>
        <div style={{background:K.card,borderRadius:6,padding:10,borderLeft:`3px solid ${K.teal}`,fontSize:11}}>
          <div style={{color:K.teal,fontWeight:600}}>PSS phase lead: {f1(sys.phaseAdvance)}°</div>
          <div style={{color:K.muted,marginTop:4}}>ζ = {f3(sys.zeta)}</div>
          <div style={{color:K.muted}}>Vt₀ = {f3(sys.Vt0)} p.u.</div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  NYQUIST PANEL  (Appendix B.10 — PSS loop gain)
// ═══════════════════════════════════════════════════════════════════
function NyquistPanel6({ sys, params }) {
  if (!sys) return <div style={{color:K.muted,padding:32}}>No equilibrium.</div>;
  const pts = useMemo(() => nyquistLoopGain(sys, params),
    [sys, params.Ka, params.Te, params.Ks, params.Tw, params.T1, params.T2, params.T3, params.T4]);

  // Gain crossover (|L|≈1) → phase margin
  let pm = null, gm = null;
  for (let i=1; i<pts.length; i++) {
    if (pts[i-1].mag >= 1 && pts[i].mag < 1) {
      const t = (1-pts[i-1].mag)/(pts[i].mag-pts[i-1].mag);
      const ph = pts[i-1].phase + t*(pts[i].phase-pts[i-1].phase);
      pm = 180 + ph;
    }
    if ((pts[i-1].phase >= -180 && pts[i].phase < -180) ||
        (pts[i-1].phase <= -180 && pts[i].phase > -180)) {
      const t = (-180-pts[i-1].phase)/(pts[i].phase-pts[i-1].phase);
      const m = pts[i-1].mag + t*(pts[i].mag-pts[i-1].mag);
      gm = m > 1e-6 ? -20*Math.log10(m) : null;
    }
  }

  const W=700, H=420, ml=60, mr=30, mt=20, mb=40;
  const allRe = pts.map(p=>p.re).filter(isFinite);
  const allIm = pts.map(p=>p.im).filter(isFinite);
  const rMin=Math.min(...allRe,-1.5)-0.2, rMax=Math.max(...allRe,0.5)+0.2;
  const iExt=Math.max(Math.abs(Math.min(...allIm)),Math.abs(Math.max(...allIm)),0.5)+0.2;
  const px=v=>ml+(v-rMin)/(rMax-rMin)*(W-ml-mr);
  const py=v=>mt+(iExt-v)/(2*iExt)*(H-mt-mb);

  // Build SVG path for L(jω) ω>0 and mirror (conjugate) ω<0
  let dPos="", dNeg="";
  pts.forEach((p,i)=>{
    if(!isFinite(p.re)||!isFinite(p.im)) return;
    const x=px(p.re).toFixed(1), yP=py(p.im).toFixed(1), yN=py(-p.im).toFixed(1);
    dPos+=(i===0?"M":"L")+x+","+yP;
    dNeg+=(i===0?"M":"L")+x+","+yN;
  });

  // Grid lines
  const gridRe=[...Array.from({length:7},(_,i)=>rMin+i*(rMax-rMin)/6)];
  const gridIm=[...Array.from({length:7},(_,i)=>-iExt+i*(2*iExt)/6)];

  return (
    <div style={{display:"flex",gap:16,flexWrap:"wrap"}}>
      <svg width={W} height={H} style={{background:K.grid,borderRadius:6,flexShrink:0}}>
        {gridRe.map(v=>(
          <line key={v} x1={px(v)} y1={mt} x2={px(v)} y2={H-mb} stroke={K.border} strokeWidth={0.5}/>
        ))}
        {gridIm.map(v=>(
          <line key={v} x1={ml} y1={py(v)} x2={W-mr} y2={py(v)} stroke={K.border} strokeWidth={0.5}/>
        ))}
        {/* Axes */}
        <line x1={ml} y1={py(0)} x2={W-mr} y2={py(0)} stroke={K.muted} strokeWidth={1}/>
        <line x1={px(0)} y1={mt} x2={px(0)} y2={H-mb} stroke={K.muted} strokeWidth={1}/>
        {/* Critical point -1+0j */}
        <circle cx={px(-1)} cy={py(0)} r={7} fill="none" stroke={K.red} strokeWidth={2}/>
        <circle cx={px(-1)} cy={py(0)} r={2} fill={K.red}/>
        <text x={px(-1)+10} y={py(0)-6} fontSize={9} fill={K.red}>−1</text>
        {/* L(jω) ω>0 (solid blue) and ω<0 mirror (dashed) */}
        {dPos && <path d={dPos} fill="none" stroke={K.blue} strokeWidth={2}/>}
        {dNeg && <path d={dNeg} fill="none" stroke={K.blue} strokeWidth={1.2} strokeDasharray="5,3" opacity={0.5}/>}
        {/* Start arrow at ω→0+ */}
        {pts.length>0&&isFinite(pts[0].re)&&(
          <circle cx={px(pts[0].re)} cy={py(pts[0].im)} r={4} fill={K.teal}/>
        )}
        {/* Axis labels */}
        {gridRe.map(v=>(
          <text key={v} x={px(v)} y={H-mb+14} textAnchor="middle" fontSize={8} fill={K.muted}>{f2(v)}</text>
        ))}
        {gridIm.filter((_,i)=>i!==3).map(v=>(
          <text key={v} x={ml-4} y={py(v)+3} textAnchor="end" fontSize={8} fill={K.muted}>{f2(v)}</text>
        ))}
        <text x={W/2} y={H-2} textAnchor="middle" fontSize={9} fill={K.muted}>Re L(jω)</text>
        <text x={12} y={H/2} textAnchor="middle" fontSize={9} fill={K.muted}
          transform={`rotate(-90,12,${H/2})`}>Im L(jω)</text>
      </svg>
      {/* Margins info */}
      <div style={{display:"flex",flexDirection:"column",gap:12,minWidth:180}}>
        <div style={{background:K.card,borderRadius:6,padding:12,border:`1px solid ${K.border}`}}>
          <div style={{color:K.muted,fontSize:9,letterSpacing:"0.1em",textTransform:"uppercase",marginBottom:8}}>Stability margins</div>
          {[
            {l:"Phase margin",v:pm!=null?`${f1(pm)}°`:"—",c:pm!=null&&pm>30?K.green:K.red,note:"IEEE target > 30°"},
            {l:"Gain margin",v:gm!=null?`${f1(gm)} dB`:"—",c:gm!=null&&gm>6?K.green:K.red,note:"IEEE target > 6 dB"},
          ].map(({l,v,c,note})=>(
            <div key={l} style={{borderBottom:`1px solid ${K.border}`,paddingBottom:6,marginBottom:6}}>
              <div style={{display:"flex",justifyContent:"space-between",fontSize:10.5}}>
                <span style={{color:K.muted}}>{l}</span>
                <span style={{color:c,fontFamily:"monospace",fontWeight:700}}>{v}</span>
              </div>
              <div style={{fontSize:8,color:K.muted,marginTop:2}}>{note}</div>
            </div>
          ))}
        </div>
        <div style={{background:K.card,borderRadius:6,padding:12,border:`1px solid ${K.border}`}}>
          <div style={{color:K.muted,fontSize:9,letterSpacing:"0.1em",textTransform:"uppercase",marginBottom:6}}>Legend</div>
          <div style={{fontSize:9,lineHeight:1.9,color:K.text}}>
            <span style={{color:K.blue}}>— </span>L(jω), ω &gt; 0<br/>
            <span style={{color:K.blue,opacity:0.5}}>- - </span>L(jω), ω &lt; 0<br/>
            <span style={{color:K.teal}}>● </span>ω → 0⁺<br/>
            <span style={{color:K.red}}>⊙ </span>critical point −1<br/>
          </div>
          <div style={{fontSize:8.5,color:K.muted,marginTop:8,lineHeight:1.6}}>
            Nyquist criterion: stable if L(jω) does not encircle −1+0j.<br/>
            L = H_plant(jω) · H_PSS(jω)
          </div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  CH6 MAIN COMPONENT
// ═══════════════════════════════════════════════════════════════════
export default function Ch6() {
  const [params,setParams]=useState(DEFAULTS6);
  const [tab,setTab]=useState("pole-map6");

  const sys=useMemo(()=>computePss(params),[
    params.H,params.D,params.Ka,params.Te,params.Ks,params.Tw,
    params.T1,params.T2,params.T3,params.T4,params.Td0p,params.Pm,
    params.Xd,params.Xdp,params.Xline,
  ]);

  const setP=(k,v)=>setParams(prev=>({...prev,[k]:v}));

  const badge=(label,val,col)=>(
    <div style={{background:K.dim,borderRadius:4,padding:"3px 10px",fontSize:11,display:"inline-flex",gap:6,alignItems:"center"}}>
      <span style={{color:K.muted}}>{label}</span>
      <span style={{color:col,fontWeight:600}}>{val}</span>
    </div>
  );

  return (
    <div style={{background:K.bg,color:K.text,fontFamily:"'Courier New',monospace",minHeight:"100vh",padding:20}}>
      {/* HEADER */}
      <div style={{marginBottom:16}}>
        <div style={{color:K.muted,fontSize:12,letterSpacing:2}}>Power Systems · Chapter 6</div>
        <div style={{fontSize:22,fontWeight:700,color:K.white,margin:"4px 0"}}>SMIB + AVR + PSS — Lead-Lag Stabilizer</div>
        <div style={{display:"flex",gap:8,flexWrap:"wrap",marginTop:6,alignItems:"center"}}>
          {sys ? (
            <>
              {badge("ωem",sys.omega_n>0?`${f2(sys.omega_n)} rad/s`:"—",K.blue)}
              {badge("ζ",sys.zeta<2?f3(sys.zeta):"≫1",sys.zeta>0.05?K.green:K.red)}
              {badge("PSS lead",`${f1(sys.phaseAdvance)}°`,K.teal)}
              {badge("Vt₀",f3(sys.Vt0),K.green)}
              <div style={{background:K.dim,borderRadius:4,padding:"3px 10px",fontSize:11,fontWeight:700,
                color:sys.stable?K.green:K.red}}>
                {sys.stable?"STABLE":"UNSTABLE"}
              </div>
            </>
          ) : <div style={{color:K.red,fontSize:12}}>NO EQUILIBRIUM</div>}
        </div>
      </div>

      {/* SLIDERS */}
      <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fill,minmax(200px,1fr))",gap:10,marginBottom:16}}>
        {PARAMS6.map(({k,label,desc,min,max,step,col})=>(
          <div key={k} style={{background:K.card,borderRadius:6,padding:"10px 14px",border:`1px solid ${K.border}`}}>
            <div style={{display:"flex",justifyContent:"space-between",marginBottom:4}}>
              <span style={{color:col,fontWeight:700,fontSize:13}}>{label}</span>
              <span style={{color:K.white,fontSize:13}}>{params[k]}</span>
            </div>
            <input type="range" min={min} max={max} step={step} value={params[k]}
              onChange={e=>setP(k,+e.target.value)} style={{width:"100%",accentColor:col}}/>
            <div style={{color:K.muted,fontSize:10,marginTop:2}}>{desc}</div>
          </div>
        ))}
      </div>

      {/* TAB BAR */}
      <div style={{display:"flex",gap:4,flexWrap:"wrap",marginBottom:14}}>
        {TABS6.map(({id,label,glyph})=>(
          <button key={id} onClick={()=>setTab(id)} style={{
            padding:"6px 14px",borderRadius:4,border:"none",cursor:"pointer",fontSize:12,
            background:tab===id?K.teal:K.surf,color:tab===id?K.bg:K.text,
            borderBottom:tab===id?`2px solid ${K.teal}`:"2px solid transparent",
          }}>
            {glyph} {label}
          </button>
        ))}
      </div>

      {/* CONTENT */}
      <div style={{background:K.surf,borderRadius:8,padding:20,border:`1px solid ${K.border}`}}>
        {tab==="phase-portrait6" && <PhasePortrait6 sys={sys} params={params}/>}
        {tab==="time-domain6"    && <TimeDomain6    sys={sys} params={params}/>}
        {tab==="bode6"           && <BodePanel6     sys={sys} params={params}/>}
        {tab==="nyquist6"        && <NyquistPanel6  sys={sys} params={params}/>}
        {tab==="pole-map6"       && <PoleMap6       sys={sys} params={params}/>}
        {tab==="bifurcation6"    && <BifurcationPanel6 sys={sys} params={params}/>}
        {tab==="system6"         && <SystemPanel6   sys={sys} params={params}/>}
        {tab==="control6"        && <ControlPanel6  sys={sys} params={params}/>}
        {tab==="theory6"         && <TheoryPanel6   sys={sys} params={params}/>}
      </div>
    </div>
  );
}
