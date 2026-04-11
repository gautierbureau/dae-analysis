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

// ═══════════════════════════════════════════════════════════════════
//  POLE MAP
// ═══════════════════════════════════════════════════════════════════
function PoleMap8({ sys, params }) {
  const { allRoots, ia, zeta_ia, freq_ia, omega_ia } = sys;
  // Sweep Xtie for locus overlay
  const locus = useMemo(()=>{
    const pts=[];
    for(let xt=0.2; xt<=3.0; xt+=0.05){
      const s=computeTwoMachine({...params,Xtie:xt});
      if(s) pts.push({Xtie:xt,re:s.ia.re,im:s.ia.im});
    }
    return pts;
  },[params.H1,params.H2,params.D1,params.D2,params.Ptie]);

  const W=580, H=360, ml=60, mr=20, mt=20, mb=36;
  const reArr=allRoots.map(r=>r.re).filter(isFinite);
  const imArr=allRoots.map(r=>Math.abs(r.im)).filter(isFinite);
  const reMin=Math.min(...reArr,locus.map(p=>p.re).flat())-0.2;
  const reMax=0.3;
  const imMax=Math.max(...imArr,...locus.map(p=>Math.abs(p.im)))+0.5;
  const px=v=>ml+lin(v,reMin,reMax,0,W-ml-mr);
  const py=v=>mt+lin(v,imMax,-imMax,0,H-mt-mb);
  const LABELS=[
    {r:ia, col:K.orange, name:"Inter-area"},
    {r:{re:ia.re,im:-ia.im}, col:K.orange, name:"Inter-area*"},
    {r:allRoots.find(r=>Math.abs(r.im)<0.05&&r.re<-0.05)||{re:-0.2,im:0}, col:K.blue, name:"COI (damped)"},
    {r:{re:0,im:0}, col:K.muted, name:"COI (neutral)"},
  ];
  const locusSweep = svgPath(locus.filter(p=>p.im>0), p=>px(p.re), p=>py(p.im));
  const locusSweepMir = svgPath(locus.filter(p=>p.im>0), p=>px(p.re), p=>py(-p.im));

  return (
    <div style={{padding:12,display:"flex",gap:12}}>
      <svg viewBox={`0 0 ${W} ${H}`} style={{flex:1,display:"block",background:K.grid,borderRadius:4}}>
        <rect x={ml} y={mt} width={W-ml-mr} height={H-mt-mb} fill={K.bg} opacity={0.5}/>
        <line x1={px(0)} y1={mt} x2={px(0)} y2={H-mb} stroke={K.border} strokeWidth={1}/>
        <line x1={ml} y1={py(0)} x2={W-mr} y2={py(0)} stroke={K.border} strokeWidth={1}/>
        {/* Xtie locus */}
        <path d={locusSweep} fill="none" stroke={K.blue} strokeWidth={1.5} strokeDasharray="4,3" opacity={0.6}/>
        <path d={locusSweepMir} fill="none" stroke={K.blue} strokeWidth={1.5} strokeDasharray="4,3" opacity={0.6}/>
        {/* Eigenvalue markers */}
        {LABELS.map(({r,col,name})=>(
          <g key={name}>
            <line x1={px(r.re)-6} y1={py(r.im)} x2={px(r.re)+6} y2={py(r.im)} stroke={col} strokeWidth={2.5}/>
            <line x1={px(r.re)} y1={py(r.im)-6} x2={px(r.re)} y2={py(r.im)+6} stroke={col} strokeWidth={2.5}/>
          </g>
        ))}
        {/* Labels */}
        <text x={px(ia.re)+8} y={py(ia.im)-4} fill={K.orange} fontSize={10}>Inter-area mode</text>
        <text x={px(0)+5} y={py(0)-8} fill={K.muted} fontSize={9}>COI (neutral)</text>
        <text x={ml-4} y={py(0)+4} textAnchor="end" fill={K.muted} fontSize={9}>0</text>
        <text x={W/2} y={H-4} textAnchor="middle" fill={K.muted} fontSize={9}>Real part σ [rad/s]</text>
        <text x={12} y={H/2} textAnchor="middle" fill={K.muted} fontSize={9} transform={`rotate(-90,12,${H/2})`}>Imag ω [rad/s]</text>
        <text x={W-mr-4} y={mt+14} textAnchor="end" fill={K.blue} fontSize={9} opacity={0.8}>← Xtie sweep</text>
      </svg>
      <div style={{width:200,display:"flex",flexDirection:"column",gap:6}}>
        {[
          {label:"Inter-area ωn",  val:`${f2(omega_ia)} rad/s`, col:K.orange},
          {label:"Inter-area fn",  val:`${f2(freq_ia)} Hz`,     col:K.orange},
          {label:"Inter-area ζ",   val:f3(zeta_ia),             col:zeta_ia>0.05?K.green:K.red},
          {label:"σ (decay rate)", val:`${f3(ia.re)} s⁻¹`,      col:K.blue},
        ].map(({label,val,col})=>(
          <div key={label} style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"5px 8px"}}>
            <div style={{color:K.muted,fontSize:10}}>{label}</div>
            <div style={{color:col,fontSize:12,fontWeight:600}}>{val}</div>
          </div>
        ))}
        <div style={{background:K.dim,border:`1px solid ${K.border}`,borderRadius:4,padding:"6px 8px",fontSize:10,color:K.muted,lineHeight:1.5}}>
          4 eigenvalues: 1 complex pair (inter-area), 1 negative real (COI damped), 1 zero (COI neutral — angle reference drift).
        </div>
        {allRoots.map((r,i)=>(
          <div key={i} style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"4px 8px",fontSize:10,fontFamily:"monospace"}}>
            <span style={{color:K.muted}}>λ{i+1}: </span>
            <span style={{color:Math.abs(r.im)<0.01?K.blue:K.orange}}>{f3(r.re)}{r.im>=0?"+":""}{f3(r.im)}j</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  TIME DOMAIN
// ═══════════════════════════════════════════════════════════════════
function TimeDomain8({ sys, params }) {
  const [tEnd, setTEnd] = useState(20);
  const data = useMemo(()=>simulate8(params,sys,1,0.1,tEnd),
    [params.H1,params.H2,params.D1,params.D2,params.Xtie,params.Ptie,tEnd]);
  const W=680, H=130, ml=50, mr=16, mt=10, mb=22, pw=W-ml-mr, ph=H-mt-mb;
  const tMax=tEnd;
  const px=t=>ml+lin(t,0,tMax,0,pw);

  function SubPlot({ yFn, yLabel, col1, col2, label1, label2, eq1, eq2 }) {
    const allY=[...data].map(yFn).filter(isFinite);
    const yMin=Math.min(...allY), yMax=Math.max(...allY);
    const pad=(yMax-yMin)*0.15||0.05;
    const py=v=>mt+lin(v,yMax+pad,yMin-pad,0,ph);
    return (
      <svg viewBox={`0 0 ${W} ${H}`} style={{width:"100%",display:"block",background:K.grid,borderRadius:4,marginBottom:2}}>
        <rect x={ml} y={mt} width={pw} height={ph} fill={K.bg} opacity={0.5}/>
        <line x1={ml} y1={py(eq1)} x2={ml+pw} y2={py(eq1)} stroke={K.border} strokeWidth={1} strokeDasharray="4,3"/>
        {eq2!==undefined&&<line x1={ml} y1={py(eq2)} x2={ml+pw} y2={py(eq2)} stroke={K.border} strokeWidth={1} strokeDasharray="4,3"/>}
        <path d={svgPath(data,d=>px(d.t),d=>py(yFn(d)))} fill="none" stroke={col1} strokeWidth={2}/>
        <text x={ml-4} y={py(yMin-pad)+4} textAnchor="end" fill={K.muted} fontSize={9}>{f2(yMin)}</text>
        <text x={ml-4} y={py(yMax+pad)+4} textAnchor="end" fill={K.muted} fontSize={9}>{f2(yMax)}</text>
        <text x={12} y={H/2} textAnchor="middle" fill={col1} fontSize={9} transform={`rotate(-90,12,${H/2})`}>{yLabel}</text>
        <text x={ml+4} y={mt+10} fill={col1} fontSize={9}>{label1}</text>
      </svg>
    );
  }

  const d0_1=sys.delta1_0*180/Math.PI, d0_2=sys.delta2_0*180/Math.PI;
  return (
    <div style={{padding:12}}>
      <div style={{marginBottom:6,display:"flex",gap:12,alignItems:"center",flexWrap:"wrap"}}>
        <span style={{color:K.text,fontSize:12,fontWeight:600}}>Two-Machine Time Response (Machine 1 perturbed)</span>
        <span style={{color:K.muted,fontSize:11}}>
          Duration: <input type="range" min={5} max={60} step={5} value={tEnd}
            onChange={e=>setTEnd(+e.target.value)}
            style={{verticalAlign:"middle",accentColor:K.green,width:80}}/> {tEnd}s
        </span>
      </div>
      <SubPlot yFn={d=>d.delta1*180/Math.PI} yLabel="δ₁ [°]" col1={K.blue}   label1="Machine 1" eq1={d0_1}/>
      <SubPlot yFn={d=>d.delta2*180/Math.PI} yLabel="δ₂ [°]" col1={K.orange} label1="Machine 2" eq1={d0_2}/>
      <SubPlot yFn={d=>d.delta12*180/Math.PI} yLabel="δ₁₂ [°]" col1={K.green} label1="Inter-area δ₁₂" eq1={(d0_1-d0_2)}/>
      <svg viewBox={`0 0 ${W} 20`} style={{width:"100%",display:"block"}}>
        {[0,5,10,15,20,30,40,60].filter(t=>t<=tEnd).map(t=>(
          <text key={t} x={px(t)} y={14} textAnchor="middle" fill={K.muted} fontSize={9}>{t}</text>
        ))}
        <text x={W/2} y={18} textAnchor="middle" fill={K.muted} fontSize={9}>Time [s]</text>
      </svg>
      <div style={{marginTop:6,display:"grid",gridTemplateColumns:"repeat(3,1fr)",gap:6}}>
        {[
          {label:"Inter-area fn", val:`${f2(sys.freq_ia)} Hz`, col:K.orange},
          {label:"Inter-area ζ",  val:f3(sys.zeta_ia),        col:sys.zeta_ia>0.05?K.green:K.red},
          {label:"δ₁₂ eq.",      val:`${f1((d0_1-d0_2))}°`,  col:K.green},
        ].map(({label,val,col})=>(
          <div key={label} style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"5px 8px"}}>
            <div style={{color:K.muted,fontSize:10}}>{label}</div>
            <div style={{color:col,fontSize:12,fontWeight:600}}>{val}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  PHASE PORTRAIT  (relative angle δ₁₂ vs Δω₁₂)
// ═══════════════════════════════════════════════════════════════════
function PhasePortrait8({ sys, params }) {
  const data = useMemo(()=>simulate8(params,sys,1,0.15,30),
    [params.H1,params.H2,params.D1,params.D2,params.Xtie,params.Ptie]);
  const W=540, H=320, ml=56, mr=16, mt=16, mb=36;
  const allD=data.map(d=>d.delta12*180/Math.PI).filter(isFinite);
  const allO=data.map(d=>d.domega12).filter(isFinite);
  const dMin=Math.min(...allD)-1, dMax=Math.max(...allD)+1;
  const oMin=Math.min(...allO)-0.02, oMax=Math.max(...allO)+0.02;
  const px=v=>ml+lin(v,dMin,dMax,0,W-ml-mr);
  const py=v=>mt+lin(v,oMax,oMin,0,H-mt-mb);
  const eq12=(sys.delta1_0-sys.delta2_0)*180/Math.PI;
  return (
    <div style={{padding:12}}>
      <div style={{marginBottom:6,display:"flex",gap:12,flexWrap:"wrap",alignItems:"center"}}>
        <span style={{color:K.text,fontSize:12,fontWeight:600}}>Inter-Area Phase Plane (δ₁₂ vs Δω₁₂)</span>
        <span style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"2px 8px",fontSize:11,color:K.green}}>
          Spiral to equilibrium = inter-area mode decay
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{width:"100%",display:"block",background:K.grid,borderRadius:4}}>
        <rect x={ml} y={mt} width={W-ml-mr} height={H-mt-mb} fill={K.bg} opacity={0.5}/>
        <line x1={ml} y1={py(0)} x2={W-mr} y2={py(0)} stroke={K.border} strokeWidth={1}/>
        <line x1={px(eq12)} y1={mt} x2={px(eq12)} y2={H-mb} stroke={K.border} strokeWidth={1} strokeDasharray="4,3"/>
        <path d={svgPath(data,d=>px(d.delta12*180/Math.PI),d=>py(d.domega12))} fill="none" stroke={K.orange} strokeWidth={1.8}/>
        <circle cx={px(eq12)} cy={py(0)} r={5} fill={K.green} stroke={K.bg} strokeWidth={1.5}/>
        <text x={px(eq12)+7} y={py(0)-6} fill={K.green} fontSize={10}>δ₁₂₀={f1(eq12)}°</text>
        <text x={W/2} y={H-4} textAnchor="middle" fill={K.muted} fontSize={10}>Inter-area angle δ₁₂ = δ₁−δ₂ [°]</text>
        <text x={12} y={H/2} textAnchor="middle" fill={K.muted} fontSize={10} transform={`rotate(-90,12,${H/2})`}>Relative speed Δω₁₂ [rad/s]</text>
        <text x={ml+6} y={mt+12} fill={K.orange} fontSize={9}>Spiral → equilibrium (inter-area mode decays)</text>
      </svg>
      <div style={{marginTop:8,background:K.dim,border:`1px solid ${K.border}`,borderRadius:4,padding:"8px 12px",fontSize:11,color:K.muted,lineHeight:1.6}}>
        <strong style={{color:K.text}}>Key insight:</strong> The relative-angle plane removes the COI drift.
        The inward spiral shows the inter-area mode decaying as energy is dissipated by damping.
        Weaker tie-line (larger Xtie) → smaller ωn_ia → slower spiral.
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  BIFURCATION PANEL  — fn_ia and ζ_ia vs Xtie
// ═══════════════════════════════════════════════════════════════════
function BifurcationPanel8({ sys, params }) {
  const sweep = useMemo(()=>{
    const pts=[];
    for(let xt=0.1; xt<=3.0; xt+=0.04){
      const s=computeTwoMachine({...params,Xtie:xt});
      if(s) pts.push({Xtie:xt,fn:s.freq_ia,zeta:s.zeta_ia,sigma:-s.ia.re});
    }
    return pts;
  },[params.H1,params.H2,params.D1,params.D2,params.Ptie]);

  const W=640, Hf=140, Hz_=130, ml=52, mr=20, mt=14, mb=28, pw=W-ml-mr;
  const fnMax=Math.max(...sweep.map(p=>p.fn),0.5)+0.2;
  const ztMax=Math.max(...sweep.map(p=>p.zeta),0.1)+0.02;
  const pxX=xt=>ml+lin(xt,0.1,3.0,0,pw);
  const pyF=v=>mt+lin(v,fnMax,0,0,Hf-mt-mb);
  const pyZ=v=>mt+lin(v,ztMax,0,0,Hz_-mt-mb);
  const curXt=params.Xtie;
  const fnPath=svgPath(sweep,p=>pxX(p.Xtie),p=>pyF(p.fn));
  const ztPath=svgPath(sweep,p=>pxX(p.Xtie),p=>pyZ(p.zeta));
  const xtTicks=[0.5,1.0,1.5,2.0,2.5,3.0];

  return (
    <div style={{padding:12}}>
      <div style={{marginBottom:6,color:K.text,fontSize:12,fontWeight:600}}>
        Eigenvalue Loci — Xtie Sweep: Inter-Area Mode vs Tie-Line Strength
      </div>
      {/* fn vs Xtie */}
      <svg viewBox={`0 0 ${W} ${Hf}`} style={{width:"100%",display:"block",background:K.grid,borderRadius:4,marginBottom:3}}>
        <rect x={ml} y={mt} width={pw} height={Hf-mt-mb} fill={K.bg} opacity={0.5}/>
        {[0,0.5,1.0,1.5].filter(v=>v<=fnMax).map(v=><line key={v} x1={ml} y1={pyF(v)} x2={ml+pw} y2={pyF(v)} stroke={K.border} strokeWidth={1}/>)}
        {[0,0.5,1.0,1.5].filter(v=>v<=fnMax).map(v=><text key={v} x={ml-4} y={pyF(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{v}</text>)}
        <path d={fnPath} fill="none" stroke={K.orange} strokeWidth={2}/>
        <line x1={pxX(curXt)} y1={mt} x2={pxX(curXt)} y2={Hf-mb} stroke={K.purple} strokeWidth={1.5} strokeDasharray="4,3"/>
        {xtTicks.map(xt=><text key={xt} x={pxX(xt)} y={Hf-5} textAnchor="middle" fill={K.muted} fontSize={9}>{xt}</text>)}
        <text x={12} y={Hf/2} textAnchor="middle" fill={K.orange} fontSize={9} transform={`rotate(-90,12,${Hf/2})`}>fn [Hz]</text>
        <text x={pxX(curXt)+4} y={mt+11} fill={K.purple} fontSize={9}>Xtie={f2(curXt)}</text>
      </svg>
      {/* ζ vs Xtie */}
      <svg viewBox={`0 0 ${W} ${Hz_}`} style={{width:"100%",display:"block",background:K.grid,borderRadius:4}}>
        <rect x={ml} y={mt} width={pw} height={Hz_-mt-mb} fill={K.bg} opacity={0.5}/>
        <line x1={ml} y1={pyZ(0.05)} x2={ml+pw} y2={pyZ(0.05)} stroke={K.green} strokeWidth={1} strokeDasharray="3,3"/>
        {[0,0.05,0.1,0.15].filter(v=>v<=ztMax).map(v=><line key={v} x1={ml} y1={pyZ(v)} x2={ml+pw} y2={pyZ(v)} stroke={K.border} strokeWidth={1}/>)}
        {[0,0.05,0.1,0.15].filter(v=>v<=ztMax).map(v=><text key={v} x={ml-4} y={pyZ(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{v}</text>)}
        <path d={ztPath} fill="none" stroke={K.teal} strokeWidth={2}/>
        <line x1={pxX(curXt)} y1={mt} x2={pxX(curXt)} y2={Hz_-mb} stroke={K.purple} strokeWidth={1.5} strokeDasharray="4,3"/>
        {xtTicks.map(xt=><text key={xt} x={pxX(xt)} y={Hz_-5} textAnchor="middle" fill={K.muted} fontSize={9}>{xt}</text>)}
        <text x={12} y={Hz_/2} textAnchor="middle" fill={K.teal} fontSize={9} transform={`rotate(-90,12,${Hz_/2})`}>ζ_ia</text>
        <text x={W/2} y={Hz_-3} textAnchor="middle" fill={K.muted} fontSize={9}>Tie-line reactance Xtie [p.u.]</text>
        <text x={pxX(1.5)} y={pyZ(0.05)-5} fill={K.green} fontSize={8}>5% damping target</text>
      </svg>
      <div style={{marginTop:8,background:K.dim,border:`1px solid ${K.border}`,borderRadius:4,padding:"8px 12px",fontSize:11,color:K.muted,lineHeight:1.6}}>
        <strong style={{color:K.text}}>Insight:</strong> Weaker tie-line (larger Xtie) → lower fn (slower inter-area oscillation).
        Damping ratio ζ stays nearly constant as Xtie varies — the PSS must be tuned independently.
        If ζ &lt; 0.05 (red zone), a PSS is needed to restore damping.
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  SYSTEM PANEL  — A matrix, mode shapes, eigenvalue table
// ═══════════════════════════════════════════════════════════════════
function SystemPanel8({ sys }) {
  const { A, allRoots, modeShapes, a1, a2, b1, b2 } = sys;
  const modeNames = ["Inter-area", "Inter-area*", "COI damped", "COI neutral"];
  const modeColors = [K.orange, K.orange, K.blue, K.muted];
  const stateNames = ["δ₁","Δω₁","δ₂","Δω₂"];
  const Cell = ({v,col})=>(
    <td style={{padding:"3px 8px",color:col||K.text,textAlign:"center",
      border:`1px solid ${K.border}`,fontFamily:"monospace",fontSize:11}}>{v}</td>
  );
  // Normalize modeShapes: magnitude of each component relative to state 0
  const normalShapes = modeShapes.map(vs=>{
    const m0=cmag(vs[0])||1;
    return vs.map(v=>({mag:cmag(v)/m0, phase:Math.atan2(v.im,v.re)*180/Math.PI}));
  });

  // For visualization: show mode shape bars for inter-area mode (index 0)
  const iaShape = normalShapes[0];
  const maxMag = Math.max(...iaShape.map(s=>s.mag), 1);

  return (
    <div style={{padding:12,display:"grid",gridTemplateColumns:"1fr 1fr",gap:12}}>
      {/* Left: A matrix + eigenvalue table */}
      <div>
        <div style={{color:K.text,fontSize:12,fontWeight:600,marginBottom:8}}>
          Linearised A Matrix (4×4 Two-Machine)
        </div>
        <div style={{overflowX:"auto",marginBottom:10}}>
          <table style={{borderCollapse:"collapse",fontSize:10}}>
            <thead>
              <tr><td style={{padding:"2px 6px",color:K.muted,fontSize:9}}/>
                {stateNames.map(s=><th key={s} style={{padding:"2px 6px",color:K.muted,fontSize:9,textAlign:"center"}}>{s}</th>)}
              </tr>
            </thead>
            <tbody>
              {A.map((row,i)=>(
                <tr key={i}>
                  <td style={{padding:"2px 6px",color:K.muted,fontSize:9}}>{stateNames[i]}'</td>
                  {row.map((v,j)=><Cell key={j} v={v===0?"0":f3(v)} col={v!==0?K.blue:K.muted}/>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div style={{marginBottom:6,color:K.text,fontSize:11,fontWeight:600}}>Eigenvalues</div>
        {allRoots.map((r,i)=>(
          <div key={i} style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"4px 8px",marginBottom:4,
            display:"flex",justifyContent:"space-between",fontSize:10}}>
            <span style={{color:modeColors[i],fontWeight:600}}>{modeNames[i]}</span>
            <span style={{color:K.text,fontFamily:"monospace"}}>
              {f3(r.re)}{r.im>=0?"+":""}{f3(r.im)}j
            </span>
            <span style={{color:Math.abs(r.im)>0.01?K.orange:K.blue}}>
              {Math.abs(r.im)>0.01?`${f2(Math.abs(r.im)/(2*Math.PI))} Hz`:"real"}
            </span>
          </div>
        ))}
        <div style={{marginTop:8,background:K.dim,border:`1px solid ${K.border}`,borderRadius:4,padding:"6px 8px",fontSize:10,color:K.muted,lineHeight:1.5}}>
          <strong style={{color:K.text}}>A matrix structure:</strong> a₁={f3(a1)}, a₂={f3(a2)}, b₁={f3(b1)}, b₂={f3(b2)}.
          Coupling via ±aᵢ entries: increasing Xtie (weaker tie) reduces aᵢ → lowers ωn.
        </div>
      </div>
      {/* Right: Mode shapes */}
      <div>
        <div style={{color:K.text,fontSize:12,fontWeight:600,marginBottom:8}}>
          Mode Shapes — Participation per State
        </div>
        {allRoots.map((r,mi)=>(
          <div key={mi} style={{marginBottom:8,background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"6px 8px"}}>
            <div style={{color:modeColors[mi],fontSize:10,fontWeight:600,marginBottom:4}}>
              {modeNames[mi]}: {f3(r.re)}{r.im>=0?"+":""}{f3(r.im)}j
            </div>
            {normalShapes[mi].map((s,si)=>(
              <div key={si} style={{display:"flex",alignItems:"center",gap:6,marginBottom:2}}>
                <span style={{color:K.muted,fontSize:9,width:22,textAlign:"right"}}>{stateNames[si]}</span>
                <div style={{flex:1,height:10,background:K.dim,borderRadius:2,overflow:"hidden"}}>
                  <div style={{
                    width:`${Math.min(100,s.mag/maxMag*100)}%`,
                    height:"100%",
                    background:s.phase>90||s.phase<-90?K.red:K.green,
                    opacity:0.8,
                  }}/>
                </div>
                <span style={{color:s.phase>90||s.phase<-90?K.red:K.green,fontSize:9,width:36,textAlign:"right"}}>
                  {s.phase>90||s.phase<-90?"anti":"same"}
                </span>
              </div>
            ))}
          </div>
        ))}
        <div style={{background:K.dim,border:`1px solid ${K.border}`,borderRadius:4,padding:"6px 8px",fontSize:10,color:K.muted,lineHeight:1.5}}>
          Green bar = in-phase (same direction as δ₁). Red bar = anti-phase (δ₁ vs δ₂ swing in opposite directions → inter-area oscillation).
        </div>
      </div>
    </div>
  );
}

// === COMPONENTS APPENDED BELOW ===
