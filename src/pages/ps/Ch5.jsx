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
//  POLE MAP  (4 eigenvalues; Ka root-locus overlay)
// ═══════════════════════════════════════════════════════════════════
function PoleMap5({ sys, params }) {
  const W=680, H=420, ml=60, mr=24, mt=20, mb=44;
  const pw=W-ml-mr, ph=H-mt-mb;
  if (!sys) return <div style={{color:K.muted,padding:32}}>No equilibrium — adjust parameters.</div>;

  const {roots, stable} = sys;

  // Ka root locus (sweep Ka 1…200)
  const locus = useMemo(()=>{
    const pts=[]; const kaArr=[1,5,10,20,30,50,75,100,130,160,200];
    kaArr.forEach(Ka=>{
      const p2={...params,Ka};
      const eq=equilibriumAvr(p2); if(!eq) return;
      const A2=numJacobian4(eq.x0,p2,eq.Vref);
      const rs=polyRoots4(charPoly4(A2));
      rs.forEach(r=>pts.push({re:r.re,im:r.im,Ka,stable:rs.every(r2=>r2.re<0)}));
    });
    return pts;
  },[params.H,params.D,params.Td0p,params.Te,params.Pm]);

  // Axis bounds from roots + locus
  const allRe = [...roots.map(r=>r.re), ...locus.map(p=>p.re), -0.5];
  const allIm = [...roots.map(r=>Math.abs(r.im)), ...locus.map(p=>Math.abs(p.im)), 1];
  const reMin = Math.min(...allRe, -1.5), reMax = Math.max(...allRe.map(v=>v+0.2), 0.3);
  const imMax = Math.max(...allIm) * 1.2 + 0.5;
  const px = v => ml + lin(v, reMin, reMax, 0, pw);
  const py = v => mt + lin(v, imMax, -imMax, 0, ph);

  const modeColors = [K.blue, K.blue, K.orange, K.teal];
  const modeLabels = ["EM mode","EM mode*","Field mode","Exciter mode"];

  return (
    <div style={{display:"flex",gap:16,flexWrap:"wrap"}}>
      <svg width={W} height={H} style={{background:K.grid,borderRadius:6,flexShrink:0}}>
        {/* axes */}
        <line x1={ml} y1={py(0)} x2={W-mr} y2={py(0)} stroke={K.border} strokeWidth={1}/>
        <line x1={px(0)} y1={mt} x2={px(0)} y2={H-mb} stroke={K.border} strokeWidth={1}/>
        {/* RHP shading */}
        {px(0)<W-mr && <rect x={px(0)} y={mt} width={Math.max(0,W-mr-px(0))} height={ph} fill="rgba(240,96,110,0.05)"/>}
        {/* locus dots */}
        {locus.map((p,i)=>(
          <circle key={i} cx={px(p.re)} cy={py(p.im)} r={2.5}
            fill={p.stable ? K.muted : K.red} opacity={0.5}/>
        ))}
        {/* current eigenvalues */}
        {roots.map((r,i)=>(
          <g key={i}>
            <line x1={px(r.re)-7} y1={py(r.im)} x2={px(r.re)+7} y2={py(r.im)} stroke={modeColors[i]||K.purple} strokeWidth={2.5}/>
            <line x1={px(r.re)} y1={py(r.im)-7} x2={px(r.re)} y2={py(r.im)+7} stroke={modeColors[i]||K.purple} strokeWidth={2.5}/>
            {r.im!==0 && (
              <>
                <line x1={px(r.re)-7} y1={py(-r.im)} x2={px(r.re)+7} y2={py(-r.im)} stroke={modeColors[i]||K.purple} strokeWidth={2.5}/>
                <line x1={px(r.re)} y1={py(-r.im)-7} x2={px(r.re)} y2={py(-r.im)+7} stroke={modeColors[i]||K.purple} strokeWidth={2.5}/>
              </>
            )}
            <text x={px(r.re)+9} y={py(r.im)+4} fill={modeColors[i]||K.purple} fontSize={10}>
              {f3(r.re)}{r.im!==0?`±j${f3(Math.abs(r.im))}`:""}
            </text>
          </g>
        ))}
        {/* axis labels */}
        <text x={W/2} y={H-6} textAnchor="middle" fill={K.muted} fontSize={11}>Real part σ [rad/s]</text>
        <text x={12} y={H/2} textAnchor="middle" fill={K.muted} fontSize={11} transform={`rotate(-90,12,${H/2})`}>Imag ω [rad/s]</text>
        <text x={W-mr} y={mt-6} textAnchor="end" fill={K.muted} fontSize={10}>Ka sweep →</text>
      </svg>
      {/* info panel */}
      <div style={{flex:1,minWidth:200,display:"flex",flexDirection:"column",gap:10}}>
        <div style={{background:K.card,borderRadius:6,padding:14,border:`1px solid ${stable?K.green:K.red}`}}>
          <div style={{color:stable?K.green:K.red,fontWeight:700,fontSize:13}}>
            {stable?"STABLE":"UNSTABLE — HOPF RISK"}
          </div>
          <div style={{color:K.muted,fontSize:11,marginTop:4}}>
            Ka = {params.Ka}  Te = {params.Te} s
          </div>
        </div>
        {roots.map((r,i)=>(
          <div key={i} style={{background:K.surf,borderRadius:6,padding:10,borderLeft:`3px solid ${modeColors[i]||K.purple}`}}>
            <div style={{color:modeColors[i]||K.purple,fontSize:11,fontWeight:600}}>{modeLabels[i]||`Mode ${i+1}`}</div>
            <div style={{color:K.text,fontSize:12,marginTop:4}}>
              λ = {f3(r.re)}{r.im!==0?` ± j${f3(Math.abs(r.im))}`:""}
            </div>
            {r.im!==0 ? (
              <div style={{color:K.muted,fontSize:11}}>
                ωn={f3(Math.hypot(r.re,r.im))} rad/s  ζ={f3(-r.re/Math.hypot(r.re,r.im))}
              </div>
            ) : (
              <div style={{color:K.muted,fontSize:11}}>τ = {f2(-1/r.re)} s</div>
            )}
          </div>
        ))}
        <div style={{background:K.surf,borderRadius:6,padding:10,fontSize:11,color:K.muted}}>
          Gray dots: Ka root locus (1→200).<br/>
          Red dots: unstable region. Current Ka marked with ×.
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  BIFURCATION  (ζ and σ_EM vs Ka)
// ═══════════════════════════════════════════════════════════════════
function BifurcationPanel5({ sys, params }) {
  if (!sys) return <div style={{color:K.muted,padding:32}}>No equilibrium.</div>;
  const W=680, H=200, ml=56, mr=20, mt=16, mb=36;
  const pw=W-ml-mr, ph=H-mt-mb;

  const sweep = useMemo(()=>{
    const pts=[];
    for (let Ka=1; Ka<=200; Ka+=2) {
      const p2={...params,Ka};
      const eq=equilibriumAvr(p2); if(!eq) continue;
      const A2=numJacobian4(eq.x0,p2,eq.Vref);
      const rs=polyRoots4(charPoly4(A2));
      rs.sort((a,b)=>Math.abs(b.im)-Math.abs(a.im));
      const em=rs.find(r=>Math.abs(r.im)>0.1);
      if(!em) continue;
      const wn=Math.hypot(em.re,em.im);
      pts.push({Ka, sigma:em.re, zeta:wn>0?-em.re/wn:1, wn});
    }
    return pts;
  },[params.H,params.D,params.Td0p,params.Te,params.Pm,params.Xd,params.Xdp]);

  if (!sweep.length) return <div style={{color:K.muted,padding:32}}>Insufficient data for sweep.</div>;

  const sigMin=Math.min(...sweep.map(p=>p.sigma))-0.05;
  const sigMax=Math.max(...sweep.map(p=>p.sigma),0.05)+0.05;
  const zetaMin=Math.min(...sweep.map(p=>p.zeta),-0.05)-0.02;
  const zetaMax=Math.max(...sweep.map(p=>p.zeta),0.2)+0.02;

  const mk = (d0,d1,r0,r1) => v => ml + lin(v,d0,d1,0,pw);
  const kaX = v => ml + lin(v,1,200,0,pw);

  // Two panels: sigma vs Ka, zeta vs Ka
  const pyS = v => mt + lin(v,sigMax,sigMin,0,ph);
  const pyZ = v => mt + lin(v,zetaMax,zetaMin,0,ph);
  const hopfKa = sweep.find(p=>p.sigma>=0)?.Ka;

  const sigPath  = svgPath(sweep, p=>kaX(p.Ka), p=>pyS(p.sigma));
  const zetaPath = svgPath(sweep, p=>kaX(p.Ka), p=>pyZ(p.zeta));

  return (
    <div style={{display:"flex",flexDirection:"column",gap:16}}>
      <div style={{background:K.card,borderRadius:6,padding:12,fontSize:12,color:K.text}}>
        <strong style={{color:K.orange}}>Eigenvalue Loci — AVR Gain Sweep</strong>
        {hopfKa && <span style={{marginLeft:16,color:K.red}}>⚠ Hopf bifurcation near Ka ≈ {hopfKa}</span>}
      </div>
      {/* σ vs Ka */}
      <div>
        <div style={{color:K.muted,fontSize:11,marginLeft:ml,marginBottom:4}}>Real part σ of EM mode vs Ka</div>
        <svg width={W} height={H} style={{background:K.grid,borderRadius:6}}>
          <line x1={ml} y1={pyS(0)} x2={W-mr} y2={pyS(0)} stroke={K.green} strokeWidth={1} strokeDasharray="4,3" opacity={0.6}/>
          <path d={sigPath} fill="none" stroke={K.blue} strokeWidth={2}/>
          {hopfKa && <line x1={kaX(hopfKa)} y1={mt} x2={kaX(hopfKa)} y2={H-mb} stroke={K.red} strokeWidth={1.5} strokeDasharray="5,4"/>}
          {/* current Ka marker */}
          {(() => { const p2=sweep.find(p=>Math.abs(p.Ka-params.Ka)===Math.min(...sweep.map(p=>Math.abs(p.Ka-params.Ka)))); return p2 ? <circle cx={kaX(p2.Ka)} cy={pyS(p2.sigma)} r={5} fill={K.orange}/> : null; })()}
          <text x={ml} y={mt-4} fill={K.muted} fontSize={10}>σ</text>
          <text x={W/2} y={H-4} textAnchor="middle" fill={K.muted} fontSize={10}>Ka</text>
          {[sigMin,0,sigMax].map((v,i)=><text key={i} x={ml-4} y={pyS(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{f2(v)}</text>)}
        </svg>
      </div>
      {/* ζ vs Ka */}
      <div>
        <div style={{color:K.muted,fontSize:11,marginLeft:ml,marginBottom:4}}>Damping ratio ζ of EM mode vs Ka</div>
        <svg width={W} height={H} style={{background:K.grid,borderRadius:6}}>
          <line x1={ml} y1={pyZ(0)} x2={W-mr} y2={pyZ(0)} stroke={K.red} strokeWidth={1} strokeDasharray="4,3" opacity={0.7}/>
          <line x1={ml} y1={pyZ(0.05)} x2={W-mr} y2={pyZ(0.05)} stroke={K.green} strokeWidth={1} strokeDasharray="3,3" opacity={0.5}/>
          <path d={zetaPath} fill="none" stroke={K.amber} strokeWidth={2}/>
          {hopfKa && <line x1={kaX(hopfKa)} y1={mt} x2={kaX(hopfKa)} y2={H-mb} stroke={K.red} strokeWidth={1.5} strokeDasharray="5,4"/>}
          {(() => { const p2=sweep.find(p=>Math.abs(p.Ka-params.Ka)===Math.min(...sweep.map(p=>Math.abs(p.Ka-params.Ka)))); return p2 ? <circle cx={kaX(p2.Ka)} cy={pyZ(p2.zeta)} r={5} fill={K.orange}/> : null; })()}
          <text x={ml} y={mt-4} fill={K.muted} fontSize={10}>ζ</text>
          <text x={W/2} y={H-4} textAnchor="middle" fill={K.muted} fontSize={10}>Ka</text>
          {[zetaMin,0,0.05,zetaMax].map((v,i)=><text key={i} x={ml-4} y={pyZ(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{f2(v)}</text>)}
        </svg>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  TIME DOMAIN  (compare Ka=0 / low / current)
// ═══════════════════════════════════════════════════════════════════
function TimeDomain5({ sys, params }) {
  if (!sys) return <div style={{color:K.muted,padding:32}}>No equilibrium.</div>;
  const [tEnd, setTEnd] = useState(15);
  const traces = useMemo(()=>simulateAvrCompare(params, sys, tEnd), [params.H,params.D,params.Ka,params.Te,params.Td0p,params.Pm,tEnd]);
  const W=680, H=160, ml=54, mr=20, mt=14, mb=28, pw=W-ml-mr, ph=H-mt-mb;
  const colors=[K.muted,K.blue,K.orange];
  const labels=["No AVR (Ka=0)","Low gain (Ka=20)",`Current (Ka=${params.Ka})`];

  const mkPlot = (yKey, yLab, yMin, yMax) => {
    const py = v=>mt+lin(v,yMax,yMin,0,ph);
    const px = v=>ml+lin(v,0,tEnd,0,pw);
    return (
      <svg key={yKey} width={W} height={H} style={{background:K.grid,borderRadius:6}}>
        <line x1={ml} y1={py(sys.x0[0]*180/Math.PI)} x2={W-mr} y2={py(sys.x0[0]*180/Math.PI)}
          stroke={K.border} strokeWidth={1} strokeDasharray="4,3"/>
        {traces.map(({Ka,data},i)=>{
          const d=svgPath(data,p=>px(p.t),p=>py(p[yKey]));
          return <path key={Ka} d={d} fill="none" stroke={colors[i]} strokeWidth={i===2?2:1.5} opacity={i===2?1:0.7}/>;
        })}
        <text x={ml-6} y={mt+ph/2+4} textAnchor="end" fill={K.muted} fontSize={10} transform={`rotate(-90,${ml-6},${mt+ph/2})`}>{yLab}</text>
        {[yMin,yMax].map((v,i)=><text key={i} x={ml-4} y={py(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{f1(v)}</text>)}
        {i===2 && traces.map(({Ka},i)=>(
          <text key={Ka} x={W-mr-2} y={mt+14+i*14} textAnchor="end" fill={colors[i]} fontSize={10}>{labels[i]}</text>
        ))}
      </svg>
    );
  };

  // Compute y-ranges
  const allDelta = traces.flatMap(t=>t.data.map(d=>d.delta)).filter(isFinite);
  const allVt    = traces.flatMap(t=>t.data.map(d=>d.Vt)).filter(isFinite);
  const allEfd   = traces.flatMap(t=>t.data.map(d=>d.Efd)).filter(isFinite);
  const dMin=Math.min(...allDelta)-2, dMax=Math.max(...allDelta)+2;
  const vMin=Math.min(...allVt)-0.05, vMax=Math.max(...allVt)+0.05;
  const eMin=Math.min(...allEfd)-0.2, eMax=Math.max(...allEfd)+0.2;

  const Wl=680, Hl=160, mll=54, mrl=20, mtl=14, mbl=28;
  const pyD=v=>mtl+lin(v,dMax,dMin,0,Hl-mtl-mbl);
  const pyV=v=>mtl+lin(v,vMax,vMin,0,Hl-mtl-mbl);
  const pyE=v=>mtl+lin(v,eMax,eMin,0,Hl-mtl-mbl);
  const pxt=v=>mll+lin(v,0,tEnd,0,Wl-mll-mrl);

  const makeSvg=(yKey,yLab,py,yMn,yMx,refVal)=>(
    <svg width={Wl} height={Hl} style={{background:K.grid,borderRadius:6,marginBottom:8}}>
      {refVal!==undefined && <line x1={mll} y1={py(refVal)} x2={Wl-mrl} y2={py(refVal)} stroke={K.border} strokeWidth={1} strokeDasharray="4,3"/>}
      {traces.map(({Ka,data},i)=>(
        <path key={Ka} d={svgPath(data,p=>pxt(p.t),p=>py(p[yKey]))} fill="none" stroke={colors[i]} strokeWidth={i===2?2:1.5} opacity={i===2?1:0.7}/>
      ))}
      <text x={mll-6} y={Hl/2} textAnchor="middle" fill={K.muted} fontSize={10} transform={`rotate(-90,${mll-6},${Hl/2})`}>{yLab}</text>
      <text x={Wl/2} y={Hl-4} textAnchor="middle" fill={K.muted} fontSize={9}>Time [s]</text>
      {[yMn,(yMn+yMx)/2,yMx].map((v,i)=><text key={i} x={mll-4} y={py(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{f1(v)}</text>)}
    </svg>
  );

  return (
    <div style={{display:"flex",flexDirection:"column",gap:8}}>
      <div style={{display:"flex",alignItems:"center",gap:16,marginBottom:4}}>
        <span style={{color:K.muted,fontSize:11}}>Duration:</span>
        <input type="range" min={5} max={30} step={5} value={tEnd} onChange={e=>setTEnd(+e.target.value)} style={{accentColor:K.teal}}/>
        <span style={{color:K.teal,fontSize:11}}>{tEnd} s</span>
        <span style={{color:K.text,fontSize:11,marginLeft:8}}>Initial perturbation: Δδ = 0.1 rad</span>
      </div>
      <div style={{display:"flex",gap:16,marginBottom:6}}>
        {labels.map((l,i)=><span key={l} style={{color:colors[i],fontSize:11}}>— {l}</span>)}
      </div>
      {makeSvg("delta","δ [°]",pyD,dMin,dMax,sys.delta0*180/Math.PI)}
      {makeSvg("Vt","Vt [p.u.]",pyV,vMin,vMax,sys.Vt0)}
      {makeSvg("Efd","Efd [p.u.]",pyE,eMin,eMax,sys.Efd0)}
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  BODE PANEL  (|H_Vt/Efd(jω)| magnitude and phase)
// ═══════════════════════════════════════════════════════════════════
function BodePanel5({ sys, params }) {
  if (!sys) return <div style={{color:K.muted,padding:32}}>No equilibrium.</div>;
  const freqResp = useMemo(()=>frequencyResponse5(sys, params),
    [sys.A, params.Ka, params.Te]);

  const W=680, Hm=180, Hp=140, ml=60, mr=20, mt=14, mb=28;
  const pw=W-ml-mr;

  if (!freqResp.length) return null;
  const dbs   = freqResp.map(f=>f.magDb).filter(isFinite);
  const phases = freqResp.map(f=>f.phase).filter(isFinite);
  const dbMin=Math.min(...dbs)-5, dbMax=Math.max(...dbs)+5;
  const phMin=Math.min(...phases)-5, phMax=Math.max(...phases)+5;

  const logX = v=>ml+lin(Math.log10(v), Math.log10(freqResp[0].omega), Math.log10(freqResp[freqResp.length-1].omega), 0, pw);
  const pyM  = v=>mt+lin(v,dbMax,dbMin,0,Hm-mt-mb);
  const pyP  = v=>mt+lin(v,phMax,phMin,0,Hp-mt-mb);

  const magPath   = svgPath(freqResp, f=>logX(f.omega), f=>pyM(f.magDb));
  const phasePath = svgPath(freqResp, f=>logX(f.omega), f=>pyP(f.phase));
  const freqTicks = [0.1,0.3,1,3,10,30,100].filter(f=>f>=freqResp[0].omega&&f<=freqResp[freqResp.length-1].omega);
  // Find 0 dB and -180° crossings for margins
  const gcIdx = freqResp.findIndex((f,i)=>i>0&&freqResp[i-1].magDb>0&&f.magDb<=0);
  const pmIdx = freqResp.findIndex((f,i)=>i>0&&freqResp[i-1].phase>-180&&f.phase<=-180);
  const gcFreq = gcIdx>0 ? freqResp[gcIdx].omega : null;
  const pmFreq = pmIdx>0 ? freqResp[pmIdx].omega : null;
  const gainMargin  = pmFreq ? -freqResp[pmIdx].magDb : null;
  const phaseMargin = gcFreq ? (freqResp[gcIdx].phase + 180) : null;

  return (
    <div style={{display:"flex",flexDirection:"column",gap:12}}>
      <div style={{display:"flex",gap:16,flexWrap:"wrap",marginBottom:4}}>
        {gainMargin!==null&&<div style={{background:K.card,borderRadius:6,padding:"6px 14px",fontSize:12}}>
          <span style={{color:K.muted}}>Gain margin: </span>
          <span style={{color:gainMargin>6?K.green:K.red,fontWeight:600}}>{f1(gainMargin)} dB</span>
        </div>}
        {phaseMargin!==null&&<div style={{background:K.card,borderRadius:6,padding:"6px 14px",fontSize:12}}>
          <span style={{color:K.muted}}>Phase margin: </span>
          <span style={{color:phaseMargin>30?K.green:K.red,fontWeight:600}}>{f1(phaseMargin)}°</span>
        </div>}
      </div>
      {/* Magnitude */}
      <svg width={W} height={Hm} style={{background:K.grid,borderRadius:6}}>
        <line x1={ml} y1={pyM(0)} x2={W-mr} y2={pyM(0)} stroke={K.green} strokeWidth={1} strokeDasharray="4,3" opacity={0.6}/>
        {gcFreq&&<line x1={logX(gcFreq)} y1={mt} x2={logX(gcFreq)} y2={Hm-mb} stroke={K.amber} strokeWidth={1.5} strokeDasharray="5,4"/>}
        {pmFreq&&<line x1={logX(pmFreq)} y1={mt} x2={logX(pmFreq)} y2={Hm-mb} stroke={K.red} strokeWidth={1.5} strokeDasharray="5,4"/>}
        <path d={magPath} fill="none" stroke={K.blue} strokeWidth={2}/>
        {freqTicks.map(f=><line key={f} x1={logX(f)} y1={Hm-mb} x2={logX(f)} y2={Hm-mb+4} stroke={K.muted} strokeWidth={1}/>)}
        <text x={W-mr} y={mt-3} textAnchor="end" fill={K.muted} fontSize={9}>|H(jω)| dB</text>
        {[-40,-20,0,20,40].filter(v=>v>=dbMin&&v<=dbMax).map(v=>(
          <text key={v} x={ml-4} y={pyM(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{v}</text>
        ))}
      </svg>
      {/* Phase */}
      <svg width={W} height={Hp} style={{background:K.grid,borderRadius:6}}>
        <line x1={ml} y1={pyP(-180)} x2={W-mr} y2={pyP(-180)} stroke={K.red} strokeWidth={1} strokeDasharray="4,3" opacity={0.6}/>
        {gcFreq&&<line x1={logX(gcFreq)} y1={mt} x2={logX(gcFreq)} y2={Hp-mb} stroke={K.amber} strokeWidth={1.5} strokeDasharray="5,4"/>}
        <path d={phasePath} fill="none" stroke={K.amber} strokeWidth={2}/>
        {freqTicks.map(f=>(
          <g key={f}>
            <line x1={logX(f)} y1={Hp-mb} x2={logX(f)} y2={Hp-mb+4} stroke={K.muted} strokeWidth={1}/>
            <text x={logX(f)} y={Hp-4} textAnchor="middle" fill={K.muted} fontSize={9}>{f<1?f:Math.round(f)}</text>
          </g>
        ))}
        <text x={W/2} y={Hp-1} textAnchor="middle" fill={K.muted} fontSize={9}>Frequency [rad/s]</text>
        <text x={W-mr} y={mt-3} textAnchor="end" fill={K.muted} fontSize={9}>Phase [°]</text>
        {[-270,-180,-90,0].filter(v=>v>=phMin&&v<=phMax).map(v=>(
          <text key={v} x={ml-4} y={pyP(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{v}</text>
        ))}
      </svg>
      <div style={{background:K.surf,borderRadius:6,padding:10,fontSize:11,color:K.muted}}>
        Transfer function H(jω): open-loop Efd → Vt channel.
        Amber dashed: gain crossover (0 dB). Red dashed: phase crossover (−180°).
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  SYSTEM PANEL  (A matrix + controllability/observability)
// ═══════════════════════════════════════════════════════════════════
function matMul4(A,B) {
  return Array.from({length:4},(_,i)=>Array.from({length:4},(_,j)=>
    A[i].reduce((s,v,k)=>s+v*B[k][j],0)));
}
function matColVec4(A,b) { return A.map(r=>r.reduce((s,v,j)=>s+v*b[j],0)); }
function det4(M) {
  // Cofactor expansion along first row
  const c=(r,rows,cols)=>{
    if(rows.length===1) return M[rows[0]][cols[0]];
    return cols.reduce((s,col,ci)=>{
      const rr=rows.slice(1),cc=[...cols.slice(0,ci),...cols.slice(ci+1)];
      return s+(ci%2===0?1:-1)*M[rows[0]][col]*c(r+1,rr,cc);
    },0);
  };
  return c(0,[0,1,2,3],[0,1,2,3]);
}
function controllabilityMatrix4(A,b) {
  // Wc = [b | Ab | A²b | A³b]
  const cols=[b];
  for(let k=1;k<4;k++) cols.push(matColVec4(A,cols[k-1]));
  return Array.from({length:4},(_,i)=>cols.map(c=>c[i]));
}
function observabilityMatrix4(A,C) {
  // Wo = [C; CA; CA²; CA³]
  const rows=[C];
  for(let k=1;k<4;k++) {
    const prev=rows[k-1];
    rows.push(A.map(row=>row.reduce((s,v,j)=>s+prev[j]*v,0)));
  }
  return rows;
}
function matRank4(M, tol=1e-8) {
  const m=M.map(r=>[...r]);
  let rank=0;
  for(let col=0;col<4&&rank<4;col++) {
    let pivot=rank;
    for(let row=rank+1;row<4;row++) if(Math.abs(m[row][col])>Math.abs(m[pivot][col])) pivot=row;
    [m[rank],m[pivot]]=[m[pivot],m[rank]];
    if(Math.abs(m[rank][col])<tol) continue;
    const piv=m[rank][col];
    for(let row=0;row<4;row++) {
      if(row===rank) continue;
      const f=m[row][col]/piv;
      for(let j=col;j<4;j++) m[row][j]-=f*m[rank][j];
    }
    rank++;
  }
  return rank;
}

function SystemPanel5({ sys, params }) {
  if (!sys) return <div style={{color:K.muted,padding:32}}>No equilibrium.</div>;
  const {A, roots, delta0, Eq0, Efd0, Vt0} = sys;
  const stateLabels=["δ","Δω","E'q","Efd"];
  // B input: Ka/Te at Efd row (index 3)
  const B=[0,0,0,params.Ka/params.Te];
  // Output C: numerical ∂Vt/∂x
  const eps=1e-5;
  const Vt0c=vterminal(sys.x0[0],sys.x0[2],params);
  const C=Array.from({length:4},(_,j)=>{
    const xp=[...sys.x0]; xp[j]+=eps;
    return (vterminal(xp[0],xp[2],params)-Vt0c)/eps;
  });
  const Wc=controllabilityMatrix4(A,B);
  const Wo=observabilityMatrix4(A,C);
  const rankWc=matRank4(Wc);
  const rankWo=matRank4(Wo);

  const Cell=({v,hi})=>(
    <td style={{border:`1px solid ${K.border}`,padding:"3px 8px",textAlign:"right",
      background:hi?K.dim:K.surf,color:hi?K.orange:K.text,fontSize:11,fontFamily:"monospace"}}>
      {typeof v==="number"?f3(v):v}
    </td>
  );

  return (
    <div style={{display:"flex",flexDirection:"column",gap:16}}>
      {/* A matrix */}
      <div>
        <div style={{color:K.muted,fontSize:11,marginBottom:6}}>4×4 State Matrix A (numerical Jacobian at equilibrium)</div>
        <table style={{borderCollapse:"collapse"}}>
          <thead><tr><td style={{width:28}}/>
            {stateLabels.map(l=><th key={l} style={{color:K.muted,fontSize:10,padding:"2px 8px"}}>{l}</th>)}
          </tr></thead>
          <tbody>{A.map((row,i)=>(
            <tr key={i}>
              <td style={{color:K.muted,fontSize:10,paddingRight:6}}>{stateLabels[i]}</td>
              {row.map((v,j)=><Cell key={j} v={v} hi={Math.abs(v)>0.5&&i!==j}/>)}
            </tr>
          ))}</tbody>
        </table>
      </div>
      {/* Equilibrium */}
      <div style={{display:"flex",gap:12,flexWrap:"wrap"}}>
        {[["δ₀",`${f1(delta0*180/Math.PI)}°`,K.blue],
          ["E'q₀",f3(Eq0),K.amber],
          ["Efd₀",f3(Efd0),K.purple],
          ["Vt₀",f3(Vt0),K.green],
          ["Vref",f3(sys.Vref),K.teal]
        ].map(([l,v,c])=>(
          <div key={l} style={{background:K.card,borderRadius:6,padding:"6px 14px",border:`1px solid ${K.border}`}}>
            <div style={{color:K.muted,fontSize:10}}>{l}</div>
            <div style={{color:c,fontSize:13,fontWeight:600}}>{v}</div>
          </div>
        ))}
      </div>
      {/* Controllability / Observability */}
      <div style={{display:"flex",gap:16,flexWrap:"wrap"}}>
        <div style={{background:K.card,borderRadius:6,padding:14,flex:1,minWidth:200}}>
          <div style={{color:K.muted,fontSize:11,marginBottom:6}}>Controllability (B = Ka/Te at Efd)</div>
          <div style={{color:rankWc===4?K.green:K.red,fontSize:13,fontWeight:600}}>
            rank(Wc) = {rankWc}/4 — {rankWc===4?"FULLY CONTROLLABLE":"NOT CONTROLLABLE"}
          </div>
          <div style={{color:K.muted,fontSize:11,marginTop:4}}>
            All four modes can be influenced by modifying Vref through the AVR.
          </div>
        </div>
        <div style={{background:K.card,borderRadius:6,padding:14,flex:1,minWidth:200}}>
          <div style={{color:K.muted,fontSize:11,marginBottom:6}}>Observability (output = Vt)</div>
          <div style={{color:rankWo===4?K.green:K.amber,fontSize:13,fontWeight:600}}>
            rank(Wo) = {rankWo}/4 — {rankWo===4?"FULLY OBSERVABLE":"PARTIALLY OBSERVABLE"}
          </div>
          <div style={{color:K.muted,fontSize:11,marginTop:4}}>
            Terminal voltage Vt alone may not distinguish all four modes uniquely.
          </div>
        </div>
      </div>
      {/* Eigenvalue table */}
      <div>
        <div style={{color:K.muted,fontSize:11,marginBottom:6}}>Four Eigenvalues</div>
        <table style={{borderCollapse:"collapse",width:"100%"}}>
          <thead><tr>{["Mode","λ","|λ|","ζ or τ","Description"].map(h=>(
            <th key={h} style={{color:K.muted,fontSize:10,padding:"3px 10px",textAlign:"left",borderBottom:`1px solid ${K.border}`}}>{h}</th>
          ))}</tr></thead>
          <tbody>{roots.map((r,i)=>{
            const wn=Math.hypot(r.re,r.im);
            const desc=i<2?"Electromechanical (EM) mode":i===2?"Field flux mode":"Exciter mode";
            const cols=[K.blue,K.blue,K.amber,K.teal];
            return (
              <tr key={i}>
                <td style={{color:cols[i],fontSize:11,padding:"4px 10px"}}>{i+1}</td>
                <td style={{color:K.text,fontSize:11,padding:"4px 10px",fontFamily:"monospace"}}>
                  {f3(r.re)}{r.im!==0?`±j${f3(Math.abs(r.im))}`:""}
                </td>
                <td style={{color:K.muted,fontSize:11,padding:"4px 10px"}}>{f3(wn)}</td>
                <td style={{color:K.text,fontSize:11,padding:"4px 10px"}}>
                  {r.im!==0?`ζ=${f3(-r.re/wn)}`:`τ=${f2(-1/r.re)}s`}
                </td>
                <td style={{color:K.muted,fontSize:11,padding:"4px 10px"}}>{desc}</td>
              </tr>
            );
          })}</tbody>
        </table>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  4×4 ACKERMANN  (pole placement)
// ═══════════════════════════════════════════════════════════════════
function inv4(M) {
  const m=M.map((r,i)=>[...r,...Array.from({length:4},(_,j)=>i===j?1:0)]);
  for(let col=0;col<4;col++){
    let pivot=col;
    for(let row=col+1;row<4;row++) if(Math.abs(m[row][col])>Math.abs(m[pivot][col])) pivot=row;
    [m[col],m[pivot]]=[m[pivot],m[col]];
    const piv=m[col][col];
    if(Math.abs(piv)<1e-14) return null;
    for(let j=0;j<8;j++) m[col][j]/=piv;
    for(let row=0;row<4;row++){
      if(row===col) continue;
      const f=m[row][col];
      for(let j=0;j<8;j++) m[row][j]-=f*m[col][j];
    }
  }
  return m.map(r=>r.slice(4));
}
function charPolyEval4(A, poles) {
  // Desired char poly: ∏(λ - p_i) = λ⁴ + d3λ³ + d2λ² + d1λ + d0
  // Evaluate pd(A) = A⁴ + d3A³ + d2A² + d1A + d0I
  const n=4;
  // Compute coefficients from poles
  let d=[1]; // monic
  poles.forEach(p=>{
    const nd=new Array(d.length+1).fill(0);
    d.forEach((c,i)=>{ nd[i+1]+=c; nd[i]-=c*p; });
    d=nd;
  });
  // d = [1, d3, d2, d1, d0]
  const eye4=()=>Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>i===j?1:0));
  const add4=(A2,B2,s=1)=>A2.map((r,i)=>r.map((v,j)=>v+s*B2[i][j]));
  let M=eye4(); let result=eye4().map(r=>r.map(v=>v*d[4])); // d0·I
  let A2k=A.map(r=>[...r]); // A^1
  for(let k=3;k>=1;k--){
    result=add4(result,A2k,d[k]);
    if(k>1) A2k=matMul4(A2k,A);
  }
  // A^4
  A2k=matMul4(matMul4(A,A),matMul4(A,A));
  result=add4(result,A2k,1);
  return result;
}
function ackermann4(A, B, desiredPoles) {
  // K = e4^T · Wc^{-1} · pd(A)
  const Wc=controllabilityMatrix4(A,B);
  const WcInv=inv4(Wc);
  if(!WcInv) return null;
  const pdA=charPolyEval4(A,desiredPoles);
  // e4^T · WcInv · pdA: e4^T picks last row of WcInv
  const lastRow=WcInv[3];
  // K_i = lastRow · pdA[:,i]
  return Array.from({length:4},(_,i)=>lastRow.reduce((s,v,j)=>s+v*pdA[j][i],0));
}

// ═══════════════════════════════════════════════════════════════════
//  4×4 LQR via Kleinman iteration
// ═══════════════════════════════════════════════════════════════════
function solveLyap4(A, Q) {
  // Solve A^T P + P A = -Q  via 16×16 Kronecker
  const n=4, n2=n*n;
  const idx=(i,j)=>i*n+j;
  const L=Array.from({length:n2},()=>new Array(n2+1).fill(0));
  for(let i=0;i<n;i++) for(let j=0;j<n;j++){
    const r=idx(i,j);
    for(let k=0;k<n;k++){
      L[r][idx(k,j)]+=A[k][i]; // A^T ⊗ I
      L[r][idx(i,k)]+=A[k][j]; // I ⊗ A  (transposed)
    }
    L[r][n2]=-Q[i][j];
  }
  // Gaussian elimination
  for(let col=0;col<n2;col++){
    let pivot=col;
    for(let row=col+1;row<n2;row++) if(Math.abs(L[row][col])>Math.abs(L[pivot][col])) pivot=row;
    [L[col],L[pivot]]=[L[pivot],L[col]];
    const piv=L[col][col];
    if(Math.abs(piv)<1e-14) continue;
    for(let row=0;row<n2;row++){
      if(row===col) continue;
      const f=L[row][col]/piv;
      for(let j=col;j<=n2;j++) L[row][j]-=f*L[col][j];
    }
  }
  const p=Array.from({length:n2},(_,i)=>L[i][col2=>L[i][n2]/L[i][i]]);
  // Build P matrix
  const flat=Array.from({length:n2},(_,i)=>{
    const piv=L[i][i];
    return Math.abs(piv)<1e-14?0:L[i][n2]/piv;
  });
  return Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>flat[idx(i,j)]));
}
function solveCARE4(A, B, Q, Rsc, K0=null) {
  // Kleinman iteration
  let K=K0??Array(4).fill(0);
  const Rscalar=Rsc||1;
  for(let iter=0;iter<50;iter++){
    const Acl=A.map((r,i)=>r.map((v,j)=>v-B[i]*(K[j]/Rscalar)));
    // Qeff = Q + K^T R K / Rscalar  (with scalar R, B col-vector)
    const Qeff=Q.map((r,i)=>r.map((v,j)=>v+K[i]*K[j]/Rscalar));
    const P=solveLyap4(Acl,Qeff);
    const Knew=Array.from({length:4},(_,i)=>P.reduce((s,row,j)=>s+row[i]*B[j],0)/Rscalar);
    const err=Knew.reduce((s,v,i)=>s+Math.abs(v-K[i]),0);
    K=Knew;
    if(err<1e-10) break;
  }
  return K;
}

function ControlPanel5({ sys, params }) {
  if (!sys) return <div style={{color:K.muted,padding:32}}>No equilibrium.</div>;
  const [sub, setSub] = useState("pp");
  const [poles, setPoles] = useState([-1.5,-2.0,-3.0,-4.0]);
  const [Qw, setQw] = useState([1,1,1,1]);
  const [Rw, setRw] = useState(1);

  const B=[0,0,0,params.Ka/params.Te];
  const {A, roots} = sys;

  const ppResult = useMemo(()=>{
    const K=ackermann4(A, B, poles);
    if(!K) return null;
    const Acl=A.map((r,i)=>r.map((v,j)=>v-B[i]*K[j]));
    const rs=polyRoots4(charPoly4(Acl));
    rs.sort((a,b)=>Math.abs(b.im)-Math.abs(a.im));
    return {K, clRoots:rs, stable:rs.every(r=>r.re<0)};
  },[A,B.join(),poles.join()]);

  const lqrResult = useMemo(()=>{
    const Q=Array.from({length:4},(_,i)=>Array.from({length:4},(_,j)=>i===j?Qw[i]:0));
    const K=solveCARE4(A, B, Q, Rw);
    const Acl=A.map((r,i)=>r.map((v,j)=>v-B[i]*K[j]));
    const rs=polyRoots4(charPoly4(Acl));
    rs.sort((a,b)=>Math.abs(b.im)-Math.abs(a.im));
    return {K, clRoots:rs, stable:rs.every(r=>r.re<0)};
  },[A,B.join(),Qw.join(),Rw]);

  const kRow=(Kv,lbl)=>Kv ? (
    <div style={{fontFamily:"monospace",fontSize:11,color:K.text,marginTop:4}}>
      {lbl}: [{Kv.map(v=>f3(v)).join(", ")}]
    </div>
  ) : <div style={{color:K.red,fontSize:11}}>Singular — choose different poles</div>;

  const clRootList=(rs,stable)=>rs&&(
    <div style={{marginTop:6}}>
      <span style={{color:stable?K.green:K.red,fontSize:11,fontWeight:600}}>{stable?"STABLE":"UNSTABLE"}</span>
      {rs.map((r,i)=>(
        <div key={i} style={{color:K.muted,fontSize:11}}>
          λ{i+1} = {f3(r.re)}{r.im!==0?`±j${f3(Math.abs(r.im))}`:""}
          {Math.abs(r.im)>0.1?` (ζ=${f3(-r.re/Math.hypot(r.re,r.im))})`:` (τ=${f2(-1/r.re)}s)`}
        </div>
      ))}
    </div>
  );

  const sliderStyle={accentColor:K.orange};

  return (
    <div>
      <div style={{display:"flex",gap:0,marginBottom:16,borderRadius:6,overflow:"hidden",border:`1px solid ${K.border}`,width:"fit-content"}}>
        {[["pp","⊕ Pole Placement"],["lqr","◎ LQR"]].map(([id,lbl])=>(
          <button key={id} onClick={()=>setSub(id)} style={{
            padding:"7px 20px",border:"none",cursor:"pointer",fontSize:12,
            background:sub===id?K.orange:K.surf,color:sub===id?K.bg:K.text}}>
            {lbl}
          </button>
        ))}
      </div>

      {sub==="pp" && (
        <div style={{display:"flex",gap:16,flexWrap:"wrap"}}>
          <div style={{flex:1,minWidth:260}}>
            <div style={{color:K.muted,fontSize:11,marginBottom:10}}>Desired Closed-Loop Poles</div>
            {poles.map((p,i)=>(
              <div key={i} style={{display:"flex",alignItems:"center",gap:10,marginBottom:8}}>
                <span style={{color:K.muted,fontSize:11,width:30}}>λ{i+1}</span>
                <input type="range" min={-8} max={-0.2} step={0.1} value={p} style={sliderStyle}
                  onChange={e=>setPoles(prev=>prev.map((v,j)=>j===i?+e.target.value:v))}/>
                <span style={{color:K.orange,fontSize:12,width:40}}>{f1(p)}</span>
              </div>
            ))}
            {kRow(ppResult?.K, "K_ack")}
            <div style={{color:K.muted,fontSize:11,marginTop:8}}>Closed-loop eigenvalues:</div>
            {clRootList(ppResult?.clRoots, ppResult?.stable)}
          </div>
          <div style={{flex:1,minWidth:200,background:K.surf,borderRadius:6,padding:12}}>
            <div style={{color:K.muted,fontSize:11,marginBottom:8}}>Open-loop eigenvalues:</div>
            {clRootList(roots, sys.stable)}
            <div style={{color:K.muted,fontSize:11,marginTop:12}}>
              B = [0, 0, 0, Ka/Te]ᵀ — control enters through AVR voltage reference.
            </div>
          </div>
        </div>
      )}

      {sub==="lqr" && (
        <div style={{display:"flex",gap:16,flexWrap:"wrap"}}>
          <div style={{flex:1,minWidth:260}}>
            <div style={{color:K.muted,fontSize:11,marginBottom:10}}>LQR Weights (Bryson's Rule)</div>
            {["Q_δ","Q_Δω","Q_E'q","Q_Efd"].map((lbl,i)=>(
              <div key={i} style={{display:"flex",alignItems:"center",gap:10,marginBottom:8}}>
                <span style={{color:K.muted,fontSize:11,width:46}}>{lbl}</span>
                <input type="range" min={0.1} max={20} step={0.1} value={Qw[i]} style={{...sliderStyle,accentColor:K.blue}}
                  onChange={e=>setQw(prev=>prev.map((v,j)=>j===i?+e.target.value:v))}/>
                <span style={{color:K.blue,fontSize:12,width:36}}>{f1(Qw[i])}</span>
              </div>
            ))}
            <div style={{display:"flex",alignItems:"center",gap:10,marginTop:4}}>
              <span style={{color:K.muted,fontSize:11,width:46}}>R</span>
              <input type="range" min={0.1} max={20} step={0.1} value={Rw} style={{...sliderStyle,accentColor:K.teal}}
                onChange={e=>setRw(+e.target.value)}/>
              <span style={{color:K.teal,fontSize:12,width:36}}>{f1(Rw)}</span>
            </div>
            {kRow(lqrResult?.K, "K_LQR")}
            <div style={{color:K.muted,fontSize:11,marginTop:8}}>Closed-loop eigenvalues:</div>
            {clRootList(lqrResult?.clRoots, lqrResult?.stable)}
          </div>
          <div style={{flex:1,minWidth:200,background:K.surf,borderRadius:6,padding:12}}>
            <div style={{color:K.muted,fontSize:11,marginBottom:6}}>
              LQR solves min ∫(xᵀQx + Rᵀu²)dt via CARE.
            </div>
            <div style={{color:K.muted,fontSize:11,marginTop:6}}>
              Bryson's rule: Q_i = 1/max_i², R = 1/u²_max.<br/>
              Large Q_Δω penalises frequency deviation.<br/>
              Small R allows aggressive AVR action.
            </div>
            <div style={{color:K.muted,fontSize:11,marginTop:10}}>Open-loop eigenvalues:</div>
            {clRootList(roots, sys.stable)}
          </div>
        </div>
      )}
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  THEORY PANEL  (AVR block diagram + equations)
// ═══════════════════════════════════════════════════════════════════
function TheoryPanel5({ sys, params }) {
  const W=720, H=260;
  // Layout: y=90 forward path, y=160/185/210 feedback paths
  const yf=90, yD=160, yVt=185, yKs=210;
  // x positions
  const xPm=30, xS1=110, xGov=175, xS2=270, xInt=350, xDot=440, xDelta=560;
  const bw=70, bh=32;
  const Arr=({x1,y1,x2,y2,col="#5a6380",lbl,lx,ly})=>{
    const dx=x2-x1, dy=y2-y1, len=Math.hypot(dx,dy);
    const ux=dx/len, uy=dy/len;
    const ax=x2-7*ux, ay=y2-7*uy;
    const px=ax-4*uy, py=ay+4*ux, qx=ax+4*uy, qy=ay-4*ux;
    return (<g>
      <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={col} strokeWidth={1.5}/>
      <polygon points={`${x2},${y2} ${px},${py} ${qx},${qy}`} fill={col}/>
      {lbl&&<text x={lx??((x1+x2)/2)} y={ly??((y1+y2)/2-5)} fill={col} fontSize={9} textAnchor="middle">{lbl}</text>}
    </g>);
  };
  const Box=({x,y,w,h,title,sub,col})=>(
    <g>
      <rect x={x-w/2} y={y-h/2} width={w} height={h} rx={4}
        fill={K.surf} stroke={col} strokeWidth={1.5}/>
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
    {col:K.orange, block:"AVR:  Ka/(1+sTe)",       tf:"G_a(s)=Ka/(1+s·Te)",     eq:"dEfd/dt = (Ka·(Vref−Vt) − Efd) / Te"},
    {col:K.green,  block:"Inertia: ωs/(2Hs)",       tf:"H_m(s)=ωs/(2Hs)",        eq:"dΔω/dt = (ωs/2H)·(Pm − Pe − D·Δω/ωs)"},
    {col:K.purple, block:"Integrator: 1/s",          tf:"I(s)=1/s",               eq:"dδ/dt = Δω"},
    {col:K.blue,   block:"Field: 1/(1+sT'd0)",       tf:"G_f(s)=1/(1+s·T'd0)",   eq:"dE'q/dt = (Efd − E'q − (Xd−X'd)·Id) / T'd0"},
    {col:K.teal,   block:"Vt measurement",           tf:"C(s)≈CVt·x",             eq:"Vt = √(Vt_d²+Vt_q²),  Vt_q=E'q−X'd·Id"},
    {col:K.amber,  block:"Sync. coeff: Ks",          tf:"Pe ≈ Ks·δ (linear)",    eq:"Ks = (E'·V/Xs)·cos(δ₀)  →  Pe feedback"},
  ];

  return (
    <div style={{display:"flex",flexDirection:"column",gap:20}}>
      {/* Block diagram */}
      <div>
        <div style={{color:K.muted,fontSize:11,marginBottom:6}}>SMIB + AVR (SEXS) — Signal Flow Block Diagram</div>
        <svg width={W} height={H} style={{background:K.grid,borderRadius:6}}>
          {/* Forward path arrows */}
          <Arr x1={xPm+20} y1={yf} x2={xS1-10} y2={yf} col={K.muted}/>
          <Arr x1={xS1+10} y1={yf} x2={xGov-bw/2} y2={yf} col={K.orange}/>
          <Arr x1={xGov+bw/2} y1={yf} x2={xS2-10} y2={yf} col={K.orange}/>
          <Arr x1={xS2+10} y1={yf} x2={xInt-bw/2} y2={yf} col={K.green}/>
          <Arr x1={xInt+bw/2} y1={yf} x2={xDot} y2={yf} col={K.purple}/>
          <Arr x1={xDot} y1={yf} x2={xDelta-20} y2={yf} col={K.purple}/>
          {/* Vref input */}
          <text x={xPm-10} y={yf-14} fill={K.muted} fontSize={9} textAnchor="middle">Vref</text>
          <Arr x1={xPm-10} y1={yf-6} x2={xS1-10} y2={yf-2} col={K.muted}/>
          {/* Labels */}
          <text x={xDelta+6} y={yf+4} fill={K.text} fontSize={11} fontWeight="600">δ</text>
          <text x={xDot+4} y={yf-8} fill={K.text} fontSize={11} fontWeight="600">Δω</text>
          {/* Blocks */}
          <Box x={xGov} y={yf} w={bw} h={bh} title="Ka/(1+sTe)" sub="AVR" col={K.orange}/>
          <Box x={xInt} y={yf} w={bw} h={bh} title="ωs/(2Hs)" sub="Inertia" col={K.green}/>
          <Box x={(xDot+xDelta)/2} y={yf} w={50} h={bh} title="1/s" sub="Integ." col={K.purple}/>
          {/* Field path (E'q) */}
          <text x={xS2+10} y={yf+24} fill={K.blue} fontSize={9}>E'q</text>
          <Arr x1={xGov+bw/2} y1={yf+8} x2={xGov+bw/2+30} y2={yf+30} col={K.blue}/>
          <Box x={xGov+bw/2+65} y={yf+30} w={bw} h={bh} title="1/(1+sT'd0)" sub="Field" col={K.blue}/>
          <Arr x1={xGov+bw/2+100} y1={yf+30} x2={xS2-10} y2={yf+8} col={K.blue}/>
          {/* Summing junctions */}
          <Junc x={xS1} y={yf} col={K.orange}/>
          <Junc x={xS2} y={yf} col={K.green}/>
          <Dot x={xDot} y={yf}/>
          {/* Damping feedback: D/ωs */}
          <Arr x1={xDot} y1={yf} x2={xDot} y2={yD} col={K.green}/>
          <Arr x1={xDot} y1={yD} x2={xS2+10} y2={yD} col={K.green}/>
          <Box x={(xDot+xS2)/2} y={yD} w={60} h={26} title="D/ωs" col={K.green}/>
          <Arr x1={xS2+10} y1={yD} x2={xS2} y2={yf+10} col={K.green} lbl="-"/>
          {/* Ks feedback: δ→Pe */}
          <Arr x1={xDelta-20} y1={yf} x2={xDelta-20} y2={yKs} col={K.amber}/>
          <Arr x1={xDelta-20} y1={yKs} x2={xS2+10} y2={yKs} col={K.amber}/>
          <Box x={(xDelta-20+xS2)/2} y={yKs} w={60} h={26} title="Ks=E'V·cos(δ₀)/Xs" col={K.amber}/>
          <Arr x1={xS2+10} y1={yKs} x2={xS2} y2={yf+10} col={K.amber} lbl="-"/>
          {/* Vt feedback */}
          <Arr x1={xDot} y1={yf} x2={xDot} y2={yVt} col={K.teal}/>
          <Arr x1={xDot} y1={yVt} x2={xS1+10} y2={yVt} col={K.teal}/>
          <Box x={(xDot+xS1)/2} y={yVt} w={60} h={26} title="Vt(δ,E'q)" col={K.teal}/>
          <Arr x1={xS1+10} y1={yVt} x2={xS1} y2={yf+10} col={K.teal} lbl="-"/>
          <text x={(xDot+xS1)/2-40} y={yVt-14} fill={K.teal} fontSize={9}>Vt feedback to AVR</text>
        </svg>
      </div>
      {/* Block → equation table */}
      <table style={{borderCollapse:"collapse",width:"100%",fontSize:11}}>
        <thead>
          <tr>{["Block","Transfer Fn","Time-Domain ODE"].map(h=>(
            <th key={h} style={{color:K.muted,padding:"4px 12px",textAlign:"left",borderBottom:`1px solid ${K.border}`}}>{h}</th>
          ))}</tr>
        </thead>
        <tbody>{eqs.map(({col,block,tf,eq})=>(
          <tr key={block}>
            <td style={{color:col,padding:"5px 12px",fontWeight:600,whiteSpace:"nowrap"}}>{block}</td>
            <td style={{color:K.muted,padding:"5px 12px",fontFamily:"monospace"}}>{tf}</td>
            <td style={{color:K.text,padding:"5px 12px",fontFamily:"monospace"}}>{eq}</td>
          </tr>
        ))}</tbody>
      </table>
      {/* Key insight */}
      <div style={{background:K.card,borderRadius:6,padding:14,fontSize:12,color:K.text,borderLeft:`3px solid ${K.red}`}}>
        <strong style={{color:K.red}}>Why AVR can destabilise:</strong> High Ka → strong Vt feedback → the
        negative feedback loop interacts with the electromechanical resonance (ωn ≈ {f1(sys?.omega_n||0)} rad/s).
        When the AVR lag (Te) causes phase shift ≈ 180° at ωn, the negative feedback becomes
        positive → damping ratio ζ decreases and may go negative → Hopf bifurcation.
        PSS (Ch.6) adds a phase-lead signal to restore positive damping.
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  PHASE PORTRAIT  (δ–Δω plane)
// ═══════════════════════════════════════════════════════════════════
function PhasePortrait5({ sys, params }) {
  if (!sys) return <div style={{color:K.muted,padding:32}}>No equilibrium.</div>;
  const W=680, H=400, ml=58, mr=20, mt=20, mb=44;
  const pw=W-ml-mr, ph=H-mt-mb;

  const traces = useMemo(()=>{
    return [0, params.Ka].map(Ka=>{
      const p2={...params,Ka};
      const eq2=Ka===0 ? sys : (() => { const e=equilibriumAvr(p2); return e||sys; })();
      return {Ka, data:simulateAvr5(p2, eq2, 0.15, 12, 0.01)};
    });
  },[params.H,params.D,params.Ka,params.Te,params.Td0p,params.Pm]);

  const allDelta=traces.flatMap(t=>t.data.map(d=>d.delta)).filter(isFinite);
  const allOmega=traces.flatMap(t=>t.data.map(d=>d.domega)).filter(isFinite);
  const dMin=Math.min(...allDelta)-2, dMax=Math.max(...allDelta)+2;
  const oMin=Math.min(...allOmega)-0.5, oMax=Math.max(...allOmega)+0.5;

  const px=v=>ml+lin(v,dMin,dMax,0,pw);
  const py=v=>mt+lin(v,oMax,oMin,0,ph);
  const colors=[K.muted,K.orange];
  const labels=["No AVR (Ka=0)",`With AVR (Ka=${params.Ka})`];

  return (
    <div style={{display:"flex",gap:16,flexWrap:"wrap"}}>
      <svg width={W} height={H} style={{background:K.grid,borderRadius:6,flexShrink:0}}>
        <line x1={ml} y1={py(0)} x2={W-mr} y2={py(0)} stroke={K.border} strokeWidth={1}/>
        <line x1={px(sys.delta0*180/Math.PI)} y1={mt} x2={px(sys.delta0*180/Math.PI)} y2={H-mb} stroke={K.border} strokeWidth={1} strokeDasharray="4,3"/>
        {traces.map(({Ka,data},i)=>(
          <path key={Ka}
            d={svgPath(data,d=>px(d.delta),d=>py(d.domega))}
            fill="none" stroke={colors[i]} strokeWidth={i===1?2:1.5} opacity={i===1?1:0.6}/>
        ))}
        {/* Equilibrium point */}
        <circle cx={px(sys.delta0*180/Math.PI)} cy={py(0)} r={6} fill={K.green} stroke={K.bg} strokeWidth={1.5}/>
        <text x={px(sys.delta0*180/Math.PI)+8} y={py(0)-8} fill={K.green} fontSize={10}>
          δ₀={f1(sys.delta0*180/Math.PI)}°
        </text>
        <text x={W/2} y={H-6} textAnchor="middle" fill={K.muted} fontSize={11}>Rotor angle δ [°]</text>
        <text x={12} y={H/2} textAnchor="middle" fill={K.muted} fontSize={11}
          transform={`rotate(-90,12,${H/2})`}>Speed deviation Δω [rad/s]</text>
        {/* Tick labels */}
        {[dMin,dMax].map((v,i)=><text key={i} x={px(v)} y={H-mb+14} textAnchor="middle" fill={K.muted} fontSize={9}>{f1(v)}°</text>)}
        {[oMin,oMax].map((v,i)=><text key={i} x={ml-4} y={py(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{f2(v)}</text>)}
      </svg>
      <div style={{display:"flex",flexDirection:"column",gap:8,minWidth:180}}>
        {labels.map((l,i)=><div key={l} style={{color:colors[i],fontSize:11}}>— {l}</div>)}
        <div style={{background:K.card,borderRadius:6,padding:10,fontSize:11,color:K.muted,marginTop:6}}>
          Perturbation: Δδ = 0.15 rad<br/>
          Duration: 12 s
        </div>
        <div style={{background:K.card,borderRadius:6,padding:10,borderLeft:`3px solid ${K.green}`,fontSize:11}}>
          <div style={{color:K.green,fontWeight:600}}>δ₀ = {f1(sys.delta0*180/Math.PI)}°</div>
          <div style={{color:K.muted,marginTop:4}}>Vt₀ = {f3(sys.Vt0)} p.u.</div>
          <div style={{color:K.muted}}>Efd₀ = {f3(sys.Efd0)} p.u.</div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  CH5 MAIN COMPONENT
// ═══════════════════════════════════════════════════════════════════
export default function Ch5() {
  const [params, setParams] = useState(DEFAULTS5);
  const [tab, setTab]       = useState("pole-map5");

  const sys = useMemo(() => computeAvr(params), [
    params.H, params.D, params.Ka, params.Te,
    params.Td0p, params.Pm, params.Xd, params.Xdp, params.Xline,
  ]);

  const setP = (k, v) => setParams(prev => ({ ...prev, [k]: v }));

  const omega_s = 2 * Math.PI * params.f0;
  const stable  = sys?.stable ?? false;
  const hopf    = sys?.hopf   ?? false;

  const badge = (label, val, col) => (
    <div style={{background:K.dim,borderRadius:4,padding:"3px 10px",fontSize:11,display:"inline-flex",gap:6,alignItems:"center"}}>
      <span style={{color:K.muted}}>{label}</span>
      <span style={{color:col,fontWeight:600}}>{val}</span>
    </div>
  );

  return (
    <div style={{background:K.bg,color:K.text,fontFamily:"'Courier New',monospace",minHeight:"100vh",padding:20}}>
      {/* HEADER */}
      <div style={{marginBottom:16}}>
        <div style={{color:K.muted,fontSize:12,letterSpacing:2}}>Power Systems · Chapter 5</div>
        <div style={{fontSize:22,fontWeight:700,color:K.white,margin:"4px 0"}}>SMIB + AVR — SEXS Exciter Model</div>
        <div style={{display:"flex",gap:8,flexWrap:"wrap",marginTop:6,alignItems:"center"}}>
          {sys ? (
            <>
              {badge("ωn", sys.omega_n>0?`${f2(sys.omega_n)} rad/s`:"—", K.blue)}
              {badge("ζ",  sys.zeta<2?f3(sys.zeta):"≫1", sys.zeta>0.05?K.green:K.red)}
              {badge("fn", sys.freq_Hz>0?`${f2(sys.freq_Hz)} Hz`:"—", K.purple)}
              {badge("Vt₀", f3(sys.Vt0), K.teal)}
              <div style={{background:K.dim,borderRadius:4,padding:"3px 10px",fontSize:11,fontWeight:700,
                color:hopf?K.red:stable?K.green:K.amber}}>
                {hopf?"HOPF":stable?"STABLE":"UNSTABLE"}
              </div>
            </>
          ) : (
            <div style={{color:K.red,fontSize:12}}>NO EQUILIBRIUM</div>
          )}
        </div>
      </div>

      {/* SLIDERS */}
      <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fill,minmax(200px,1fr))",gap:10,marginBottom:16}}>
        {PARAMS5.map(({k,label,desc,min,max,step,col})=>(
          <div key={k} style={{background:K.card,borderRadius:6,padding:"10px 14px",border:`1px solid ${K.border}`}}>
            <div style={{display:"flex",justifyContent:"space-between",marginBottom:4}}>
              <span style={{color:col,fontWeight:700,fontSize:13}}>{label}</span>
              <span style={{color:K.white,fontSize:13}}>{params[k]}</span>
            </div>
            <input type="range" min={min} max={max} step={step} value={params[k]}
              onChange={e=>setP(k,+e.target.value)}
              style={{width:"100%",accentColor:col}}/>
            <div style={{color:K.muted,fontSize:10,marginTop:2}}>{desc}</div>
          </div>
        ))}
      </div>

      {/* TAB BAR */}
      <div style={{display:"flex",gap:4,flexWrap:"wrap",marginBottom:14}}>
        {TABS5.map(({id,label,glyph})=>(
          <button key={id} onClick={()=>setTab(id)} style={{
            padding:"6px 14px",borderRadius:4,border:"none",cursor:"pointer",fontSize:12,
            background:tab===id?K.orange:K.surf,color:tab===id?K.bg:K.text,
            borderBottom:tab===id?`2px solid ${K.orange}`:"2px solid transparent",
          }}>
            {glyph} {label}
          </button>
        ))}
      </div>

      {/* CONTENT */}
      <div style={{background:K.surf,borderRadius:8,padding:20,border:`1px solid ${K.border}`}}>
        {tab==="phase-portrait5" && <PhasePortrait5 sys={sys} params={params}/>}
        {tab==="time-domain5"    && <TimeDomain5    sys={sys} params={params}/>}
        {tab==="bode5"           && <BodePanel5     sys={sys} params={params}/>}
        {tab==="pole-map5"       && <PoleMap5       sys={sys} params={params}/>}
        {tab==="bifurcation5"    && <BifurcationPanel5 sys={sys} params={params}/>}
        {tab==="system5"         && <SystemPanel5   sys={sys} params={params}/>}
        {tab==="control5"        && <ControlPanel5  sys={sys} params={params}/>}
        {tab==="theory5"         && <TheoryPanel5   sys={sys} params={params}/>}
      </div>
    </div>
  );
}
