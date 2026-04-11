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

// ═══════════════════════════════════════════════════════════════════
//  BODE PANEL
// ═══════════════════════════════════════════════════════════════════
function BodePanel7({ sys, params }) {
  const sweep = useMemo(() => freqSweep7(sys), [sys.wn2, sys.a, sys.c]);
  const W=700, Hm=160, Hp=130, ml=58, mr=24, mt=14, mb=26;
  const pw=W-ml-mr;
  const f_min=0.02, f_max=12;
  const logX = f => ml + lin(Math.log10(f), Math.log10(f_min), Math.log10(f_max), 0, pw);
  // magnitude panel (dB)
  const dBmin=Math.min(...sweep.map(p=>p.mag_dB))-5;
  const dBmax=Math.max(...sweep.map(p=>p.mag_dB))+5;
  const pyM = v => mt + lin(v, dBmax, dBmin, 0, Hm-mt-mb);
  // phase panel
  const pyP = v => mt + lin(v, 100, -100, 0, Hp-mt-mb);

  const magPath   = svgPath(sweep, p=>logX(p.f_Hz), p=>pyM(p.mag_dB));
  const phasePath = svgPath(sweep, p=>logX(p.f_Hz), p=>pyP(p.phase_deg));
  const fn   = sys.freq_Hz;
  const bw3db = sys.omega_n * sys.a / (2*Math.PI); // ≈ fn/Q
  const freqTicks = [0.05,0.1,0.2,0.5,1,2,5,10];
  const Omega_f_Hz = params.Omega_f;

  return (
    <div style={{padding:12}}>
      <div style={{marginBottom:6,display:"flex",gap:16,alignItems:"center",flexWrap:"wrap"}}>
        <span style={{color:K.text,fontSize:12,fontWeight:600}}>
          Frequency Response: H<sub>ω</sub>(jΩ) = Δω / ΔP<sub>m</sub>
        </span>
        <span style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"2px 8px",fontSize:11,color:K.amber}}>
          Resonance: {f2(fn)} Hz
        </span>
        <span style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"2px 8px",fontSize:11,color:K.purple}}>
          Q-factor: {f2(sys.Q)}
        </span>
        <span style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"2px 8px",fontSize:11,color:K.teal}}>
          H₂ norm: {f2(sys.H2norm)} rad/s/p.u.
        </span>
      </div>
      {/* Magnitude */}
      <svg viewBox={`0 0 ${W} ${Hm}`} style={{width:"100%",display:"block",background:K.grid,borderRadius:4,marginBottom:2}}>
        <rect x={ml} y={mt} width={pw} height={Hm-mt-mb} fill={K.bg} opacity={0.5}/>
        {[-20,-10,0,10,20].map(db=><line key={db} x1={ml} y1={pyM(db)} x2={ml+pw} y2={pyM(db)} stroke={K.border} strokeWidth={1}/>)}
        {[-20,-10,0,10,20].map(db=><text key={db} x={ml-4} y={pyM(db)+4} textAnchor="end" fill={K.muted} fontSize={9}>{db}</text>)}
        <path d={magPath} fill="none" stroke={K.blue} strokeWidth={2}/>
        {/* resonance marker */}
        <line x1={logX(fn)} y1={mt} x2={logX(fn)} y2={Hm-mb} stroke={K.amber} strokeWidth={1.5} strokeDasharray="5,4"/>
        {/* current Ωf */}
        {isFinite(logX(Omega_f_Hz))&&<line x1={logX(Omega_f_Hz)} y1={mt} x2={logX(Omega_f_Hz)} y2={Hm-mb} stroke={K.purple} strokeWidth={1.5} strokeDasharray="3,3"/>}
        {freqTicks.map(f=><line key={f} x1={logX(f)} y1={Hm-mb} x2={logX(f)} y2={Hm-mb+4} stroke={K.muted} strokeWidth={1}/>)}
        {freqTicks.map(f=><text key={f} x={logX(f)} y={Hm-5} textAnchor="middle" fill={K.muted} fontSize={9}>{f}</text>)}
        <text x={12} y={Hm/2} textAnchor="middle" fill={K.muted} fontSize={10} transform={`rotate(-90,12,${Hm/2})`}>|H_ω| dB</text>
        <text x={logX(fn)+4} y={mt+12} fill={K.amber} fontSize={9}>ωn</text>
        <text x={logX(Omega_f_Hz)+4} y={mt+22} fill={K.purple} fontSize={9}>Ωf</text>
      </svg>
      {/* Phase */}
      <svg viewBox={`0 0 ${W} ${Hp}`} style={{width:"100%",display:"block",background:K.grid,borderRadius:4}}>
        <rect x={ml} y={mt} width={pw} height={Hp-mt-mb} fill={K.bg} opacity={0.5}/>
        {[90,45,0,-45,-90].map(ph=><line key={ph} x1={ml} y1={pyP(ph)} x2={ml+pw} y2={pyP(ph)} stroke={K.border} strokeWidth={1}/>)}
        {[90,45,0,-45,-90].map(ph=><text key={ph} x={ml-4} y={pyP(ph)+4} textAnchor="end" fill={K.muted} fontSize={9}>{ph}°</text>)}
        <path d={phasePath} fill="none" stroke={K.teal} strokeWidth={2}/>
        <line x1={logX(fn)} y1={mt} x2={logX(fn)} y2={Hp-mb} stroke={K.amber} strokeWidth={1.5} strokeDasharray="5,4"/>
        {isFinite(logX(Omega_f_Hz))&&<line x1={logX(Omega_f_Hz)} y1={mt} x2={logX(Omega_f_Hz)} y2={Hp-mb} stroke={K.purple} strokeWidth={1.5} strokeDasharray="3,3"/>}
        {freqTicks.map(f=><line key={f} x1={logX(f)} y1={Hp-mb} x2={logX(f)} y2={Hp-mb+4} stroke={K.muted} strokeWidth={1}/>)}
        {freqTicks.map(f=><text key={f} x={logX(f)} y={Hp-5} textAnchor="middle" fill={K.muted} fontSize={9}>{f}</text>)}
        <text x={12} y={Hp/2} textAnchor="middle" fill={K.muted} fontSize={10} transform={`rotate(-90,12,${Hp/2})`}>Phase [°]</text>
        <text x={W/2} y={Hp-3} textAnchor="middle" fill={K.muted} fontSize={9}>Frequency [Hz]</text>
      </svg>
      {/* Info row */}
      <div style={{marginTop:8,display:"grid",gridTemplateColumns:"repeat(3,1fr)",gap:8}}>
        {[
          {label:"Peak |Δω/Pm|", val:`${f2(sys.c/sys.a)} rad/s/p.u.`, col:K.blue},
          {label:"3 dB bandwidth", val:`${f2(bw3db)} Hz`, col:K.green},
          {label:"Forcing amp |Δω_ss|", val:`${f3(sys.peak_omega)} rad/s`, col:K.purple},
        ].map(({label,val,col})=>(
          <div key={label} style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"6px 10px"}}>
            <div style={{color:K.muted,fontSize:10}}>{label}</div>
            <div style={{color:col,fontSize:13,fontWeight:600}}>{val}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  TIME DOMAIN PANEL
// ═══════════════════════════════════════════════════════════════════
function TimeDomain7({ sys, params }) {
  const [tEnd, setTEnd] = useState(25);
  const forced = useMemo(()=>simulateForced7(params, sys, tEnd), [params.H,params.D,params.Xs,params.Pm,params.Af,params.Omega_f,tEnd]);
  const free   = useMemo(()=>simulateFree7(params, sys, tEnd),   [params.H,params.D,params.Xs,params.Pm,tEnd]);
  const W=700, H=150, ml=54, mr=20, mt=12, mb=28, pw=W-ml-mr, ph=H-mt-mb;
  const tMax=tEnd;
  const px = t => ml + lin(t,0,tMax,0,pw);

  function SubPlot({ data1, data2, yKey, yLabel, col1, col2, label1, label2 }) {
    const allY = [...data1,...data2].map(d=>d[yKey]).filter(isFinite);
    const yMin=Math.min(...allY), yMax=Math.max(...allY);
    const pad=(yMax-yMin)*0.15||0.05;
    const py = v=>mt+lin(v,yMax+pad,yMin-pad,0,ph);
    const eq0 = yKey==="delta"?sys.delta0*180/Math.PI:0;
    return (
      <svg viewBox={`0 0 ${W} ${H}`} style={{width:"100%",display:"block",background:K.grid,borderRadius:4,marginBottom:3}}>
        <rect x={ml} y={mt} width={pw} height={ph} fill={K.bg} opacity={0.5}/>
        <line x1={ml} y1={py(eq0)} x2={ml+pw} y2={py(eq0)} stroke={K.border} strokeWidth={1} strokeDasharray="4,3"/>
        <path d={svgPath(data1, d=>px(d.t), d=>py(yKey==="delta"?d[yKey]*180/Math.PI:d[yKey]))} fill="none" stroke={col1} strokeWidth={1.8}/>
        <path d={svgPath(data2, d=>px(d.t), d=>py(yKey==="delta"?d[yKey]*180/Math.PI:d[yKey]))} fill="none" stroke={col2} strokeWidth={1.5} strokeDasharray="5,3"/>
        {[0,yMin-pad,yMax+pad].map(v=><text key={v} x={ml-4} y={py(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{yKey==="delta"?f1(v*1):f2(v)}</text>)}
        <text x={12} y={H/2} textAnchor="middle" fill={K.muted} fontSize={9} transform={`rotate(-90,12,${H/2})`}>{yLabel}</text>
        <text x={ml+4} y={mt+10} fill={col1} fontSize={9}>{label1}</text>
        <text x={ml+4} y={mt+21} fill={col2} fontSize={9}>{label2}</text>
      </svg>
    );
  }

  return (
    <div style={{padding:12}}>
      <div style={{marginBottom:8,display:"flex",gap:12,alignItems:"center",flexWrap:"wrap"}}>
        <span style={{color:K.text,fontSize:12,fontWeight:600}}>Forced vs Free Response</span>
        <span style={{color:K.muted,fontSize:11}}>
          Duration: <input type="range" min={5} max={60} step={5} value={tEnd}
            onChange={e=>setTEnd(+e.target.value)}
            style={{verticalAlign:"middle",accentColor:K.purple,width:80}}/> {tEnd}s
        </span>
        <span style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"2px 8px",fontSize:11,color:K.blue}}>Forced (Af={params.Af})</span>
        <span style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"2px 8px",fontSize:11,color:K.muted}}>Free (Af=0)</span>
      </div>
      <SubPlot data1={forced} data2={free} yKey="delta" yLabel="δ [°]"
        col1={K.blue} col2={K.muted} label1="Forced" label2="Free"/>
      <SubPlot data1={forced} data2={free} yKey="domega" yLabel="Δω [rad/s]"
        col1={K.orange} col2={K.muted} label1="Forced" label2="Free"/>
      {/* Time axis */}
      <svg viewBox={`0 0 ${W} 20`} style={{width:"100%",display:"block"}}>
        {[0,5,10,15,20,25,30,40,50,60].filter(t=>t<=tEnd).map(t=>(
          <text key={t} x={px(t)} y={14} textAnchor="middle" fill={K.muted} fontSize={9}>{t}</text>
        ))}
        <text x={W/2} y={18} textAnchor="middle" fill={K.muted} fontSize={9}>Time [s]</text>
      </svg>
      <div style={{marginTop:6,display:"grid",gridTemplateColumns:"repeat(3,1fr)",gap:6}}>
        {[
          {label:"ωn (natural)", val:`${f2(sys.freq_Hz)} Hz`, col:K.amber},
          {label:"Forcing Ωf",   val:`${f2(params.Omega_f)} Hz`, col:K.purple},
          {label:"|Δω_ss| theory",val:`${f3(sys.peak_omega)} rad/s`,col:K.blue},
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
//  PHASE PORTRAIT PANEL
// ═══════════════════════════════════════════════════════════════════
function PhasePortrait7({ sys, params }) {
  const forced = useMemo(()=>simulateForced7(params,sys,30),  [params.H,params.D,params.Xs,params.Pm,params.Af,params.Omega_f]);
  const free   = useMemo(()=>simulateFree7(params,sys,30),    [params.H,params.D,params.Xs,params.Pm]);
  const W=600, H=340, ml=56, mr=20, mt=20, mb=36;
  const allDelta = [...forced,...free].map(d=>d.delta*180/Math.PI).filter(isFinite);
  const allOmega = [...forced,...free].map(d=>d.domega).filter(isFinite);
  const dMin=Math.min(...allDelta)-2, dMax=Math.max(...allDelta)+2;
  const oMin=Math.min(...allOmega)-0.02, oMax=Math.max(...allOmega)+0.02;
  const px = v=>ml+lin(v,dMin,dMax,0,W-ml-mr);
  const py = v=>mt+lin(v,oMax,oMin,0,H-mt-mb);
  const d0deg = sys.delta0*180/Math.PI;

  return (
    <div style={{padding:12}}>
      <div style={{marginBottom:6,display:"flex",gap:12,flexWrap:"wrap",alignItems:"center"}}>
        <span style={{color:K.text,fontSize:12,fontWeight:600}}>Phase Portrait (δ–Δω plane)</span>
        <span style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"2px 8px",fontSize:11,color:K.blue}}>Forced</span>
        <span style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"2px 8px",fontSize:11,color:K.muted}}>Free decay</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{width:"100%",display:"block",background:K.grid,borderRadius:4}}>
        <rect x={ml} y={mt} width={W-ml-mr} height={H-mt-mb} fill={K.bg} opacity={0.5}/>
        {/* axes */}
        <line x1={ml} y1={py(0)} x2={W-mr} y2={py(0)} stroke={K.border} strokeWidth={1}/>
        <line x1={px(d0deg)} y1={mt} x2={px(d0deg)} y2={H-mb} stroke={K.border} strokeWidth={1} strokeDasharray="4,3"/>
        {/* trajectories */}
        <path d={svgPath(free,   d=>px(d.delta*180/Math.PI), d=>py(d.domega))} fill="none" stroke={K.muted} strokeWidth={1.5} strokeDasharray="5,3"/>
        <path d={svgPath(forced, d=>px(d.delta*180/Math.PI), d=>py(d.domega))} fill="none" stroke={K.blue}  strokeWidth={1.8}/>
        {/* equilibrium */}
        <circle cx={px(d0deg)} cy={py(0)} r={5} fill={K.green} stroke={K.bg} strokeWidth={1.5}/>
        <text x={px(d0deg)+7} y={py(0)-6} fill={K.green} fontSize={10}>δ₀={f1(d0deg)}°</text>
        {/* axis labels */}
        <text x={W/2} y={H-4} textAnchor="middle" fill={K.muted} fontSize={10}>Rotor angle δ [°]</text>
        <text x={12} y={H/2} textAnchor="middle" fill={K.muted} fontSize={10} transform={`rotate(-90,12,${H/2})`}>Speed deviation Δω [rad/s]</text>
        <text x={ml+6} y={mt+12} fill={K.blue} fontSize={9}>Forced — approaches orbit</text>
        <text x={ml+6} y={mt+23} fill={K.muted} fontSize={9}>Free — decays to equilibrium</text>
      </svg>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  NYQUIST PANEL
// ═══════════════════════════════════════════════════════════════════
function NyquistPanel7({ sys, params }) {
  const curve = useMemo(() => nyquistCurve7(sys), [sys.wn2, sys.a, sys.c]);
  const W=520, H=320, ml=60, mr=20, mt=20, mb=36;
  const reArr = curve.map(p=>p.re).filter(isFinite);
  const imArr = curve.map(p=>p.im).filter(isFinite);
  const reMin=Math.min(...reArr)-0.1, reMax=Math.max(...reArr)+0.1;
  const imMin=Math.min(...imArr)*1.1-0.02, imMax=Math.max(0,...imArr)*1.1+0.02;
  const px = v=>ml+lin(v,reMin,reMax,0,W-ml-mr);
  const py = v=>mt+lin(v,imMax,imMin,0,H-mt-mb);
  const Hinf = sys.Hinf_delta;
  // The -1 point for gain margin context: H_delta's DC gain = c/wn2 = 1/Ks
  const dc = sys.c / sys.wn2;
  // resonance peak point: (0, -c/(a*omega_d))
  const resPeak_im = -sys.c / (sys.a * sys.omega_d);

  return (
    <div style={{padding:12}}>
      <div style={{marginBottom:6,display:"flex",gap:12,flexWrap:"wrap",alignItems:"center"}}>
        <span style={{color:K.text,fontSize:12,fontWeight:600}}>Nyquist Diagram — H<sub>δ</sub>(jΩ) = Δδ/ΔP<sub>m</sub></span>
        <span style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"2px 8px",fontSize:11,color:K.red}}>
          H∞ = {f3(Hinf)} rad/p.u.
        </span>
      </div>
      <div style={{display:"flex",gap:12}}>
        <svg viewBox={`0 0 ${W} ${H}`} style={{flex:"1",display:"block",background:K.grid,borderRadius:4}}>
          <rect x={ml} y={mt} width={W-ml-mr} height={H-mt-mb} fill={K.bg} opacity={0.5}/>
          {/* axes */}
          <line x1={ml} y1={py(0)} x2={W-mr} y2={py(0)} stroke={K.border} strokeWidth={1}/>
          <line x1={px(0)} y1={mt} x2={px(0)} y2={H-mb} stroke={K.border} strokeWidth={1}/>
          {/* grid lines */}
          {[dc/4,dc/2,3*dc/4,dc].map((v,i)=><line key={i} x1={px(v)} y1={mt} x2={px(v)} y2={H-mb} stroke={K.border} strokeWidth={1} opacity={0.5}/>)}
          {/* Nyquist curve Ω ≥ 0 */}
          <path d={svgPath(curve, p=>px(p.re), p=>py(p.im))} fill="none" stroke={K.blue} strokeWidth={2}/>
          {/* mirror Ω ≤ 0 (dashed) */}
          <path d={svgPath(curve, p=>px(p.re), p=>py(-p.im))} fill="none" stroke={K.blue} strokeWidth={1.5} strokeDasharray="4,3"/>
          {/* DC gain point */}
          <circle cx={px(dc)} cy={py(0)} r={4} fill={K.green}/>
          <text x={px(dc)+5} y={py(0)-4} fill={K.green} fontSize={9}>DC={f3(dc)}</text>
          {/* resonance peak */}
          {isFinite(resPeak_im)&&<>
            <circle cx={px(0)} cy={py(resPeak_im)} r={4} fill={K.red}/>
            <line x1={px(0)} y1={py(0)} x2={px(0)} y2={py(resPeak_im)} stroke={K.red} strokeWidth={1.5} strokeDasharray="3,2"/>
            <text x={px(0)+5} y={py(resPeak_im)-4} fill={K.red} fontSize={9}>H∞</text>
          </>}
          {/* axis ticks */}
          {[reMin,0,dc].map(v=><text key={v} x={px(v)} y={H-mb+12} textAnchor="middle" fill={K.muted} fontSize={8}>{f3(v)}</text>)}
          {[resPeak_im,0].filter(isFinite).map(v=><text key={v} x={ml-4} y={py(v)+4} textAnchor="end" fill={K.muted} fontSize={8}>{f3(v)}</text>)}
          <text x={W/2} y={H-3} textAnchor="middle" fill={K.muted} fontSize={9}>Re[H_δ(jΩ)]</text>
          <text x={12} y={H/2} textAnchor="middle" fill={K.muted} fontSize={9} transform={`rotate(-90,12,${H/2})`}>Im[H_δ(jΩ)]</text>
          <text x={ml+6} y={mt+12} fill={K.blue} fontSize={9}>Ω ≥ 0 (solid), Ω ≤ 0 (dashed)</text>
        </svg>
        <div style={{width:180,display:"flex",flexDirection:"column",gap:8}}>
          {[
            {label:"DC gain (1/Ks)",  val:f3(dc)+' rad/p.u.',   col:K.green},
            {label:"H∞ (resonance peak)", val:f3(Hinf)+' rad/p.u.', col:K.red},
            {label:"ωn",   val:f2(sys.freq_Hz)+' Hz', col:K.amber},
            {label:"ζ",    val:f3(sys.zeta),           col:sys.zeta>0.05?K.green:K.red},
            {label:"Q",    val:f2(sys.Q),               col:K.purple},
          ].map(({label,val,col})=>(
            <div key={label} style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"6px 8px"}}>
              <div style={{color:K.muted,fontSize:10}}>{label}</div>
              <div style={{color:col,fontSize:12,fontWeight:600}}>{val}</div>
            </div>
          ))}
          <div style={{background:K.dim,border:`1px solid ${K.border}`,borderRadius:4,padding:"6px 8px",fontSize:10,color:K.muted,lineHeight:1.5}}>
            H∞ = distance from peak to origin = c/(a·ω_d). Distance to −1 point determines gain margin.
          </div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  BIFURCATION PANEL  — Resonance curve: amplitude vs Ωf
// ═══════════════════════════════════════════════════════════════════
function BifurcationPanel7({ sys, params }) {
  const Dvalues = [0.5, 1, 2, 4, 8];
  const colors  = [K.red, K.orange, K.blue, K.green, K.teal];
  const fArr = useMemo(() => {
    const out = [];
    for (let f=0.05; f<=8; f+=0.04) out.push(f);
    return out;
  }, []);

  function sweepD(D) {
    const a   = D / (2 * params.H);
    const c2  = sys.c;
    return fArr.map(f_Hz => {
      const Omega = 2*Math.PI*f_Hz;
      const re_d  = sys.wn2 - Omega*Omega;
      const im_d  = a * Omega;
      const denom2 = re_d*re_d + im_d*im_d;
      return { f_Hz, amp: params.Af * c2 * Omega / Math.sqrt(denom2) };
    });
  }

  const allSweeps = useMemo(() => Dvalues.map(D => sweepD(D)), [sys.wn2, sys.c, params.Af, params.H]);
  const ampMax = Math.min(5, Math.max(...allSweeps.flat().map(p=>p.amp)));

  const W=640, H=260, ml=56, mr=20, mt=16, mb=30, pw=W-ml-mr, ph=H-mt-mb;
  const px = f  => ml + lin(f,0,8,0,pw);
  const py = amp => mt + lin(amp,ampMax*1.1,0,0,ph);
  const fn  = sys.freq_Hz;

  return (
    <div style={{padding:12}}>
      <div style={{marginBottom:6,color:K.text,fontSize:12,fontWeight:600}}>
        Resonance Amplitude Curve — |Δω_ss| vs Forcing Frequency
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{width:"100%",display:"block",background:K.grid,borderRadius:4}}>
        <rect x={ml} y={mt} width={pw} height={ph} fill={K.bg} opacity={0.5}/>
        {[0,1,2,3,4].map(v=><line key={v} x1={ml} y1={py(v)} x2={ml+pw} y2={py(v)} stroke={K.border} strokeWidth={1}/>)}
        {[0,1,2,3,4].map(v=><text key={v} x={ml-4} y={py(v)+4} textAnchor="end" fill={K.muted} fontSize={9}>{v}</text>)}
        {allSweeps.map((sw,i)=>(
          <path key={Dvalues[i]} d={svgPath(sw, p=>px(p.f_Hz), p=>py(p.amp))}
            fill="none" stroke={colors[i]} strokeWidth={i===2?2.5:1.5}/>
        ))}
        {/* resonance line */}
        <line x1={px(fn)} y1={mt} x2={px(fn)} y2={H-mb} stroke={K.amber} strokeWidth={1.5} strokeDasharray="5,4"/>
        {/* current Ωf marker */}
        <line x1={px(params.Omega_f)} y1={mt} x2={px(params.Omega_f)} y2={H-mb} stroke={K.purple} strokeWidth={1.5} strokeDasharray="3,3"/>
        {[0,1,2,3,4,5,6,7,8].map(f=><text key={f} x={px(f)} y={H-mb+12} textAnchor="middle" fill={K.muted} fontSize={9}>{f}</text>)}
        {Dvalues.map((D,i)=>(
          <text key={D} x={W-mr-2} y={py(sweepD(D).reduce((m,p)=>p.amp>m.amp?p:m,{amp:0}).amp)-4*(i-2)}
            textAnchor="end" fill={colors[i]} fontSize={9}>D={D}</text>
        ))}
        <text x={px(fn)+4} y={mt+12} fill={K.amber} fontSize={9}>ωn</text>
        <text x={px(params.Omega_f)+4} y={mt+22} fill={K.purple} fontSize={9}>Ωf</text>
        <text x={12} y={H/2} textAnchor="middle" fill={K.muted} fontSize={10} transform={`rotate(-90,12,${H/2})`}>|Δω_ss| [rad/s]</text>
        <text x={W/2} y={H-3} textAnchor="middle" fill={K.muted} fontSize={9}>Forcing frequency [Hz]</text>
      </svg>
      <div style={{marginTop:8,background:K.dim,border:`1px solid ${K.border}`,borderRadius:4,padding:"8px 12px",fontSize:11,color:K.muted,lineHeight:1.6}}>
        <strong style={{color:K.text}}>Waterbed effect:</strong> Lower damping D sharpens the resonance peak but
        also lowers the off-resonance floor. Higher D broadens and flattens the curve.
        The H₂ norm (total area under |H_ω|²) scales as 1/√(H·D).
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  SYSTEM PANEL  — A matrix, Gramians, H₂ norm
// ═══════════════════════════════════════════════════════════════════
function SystemPanel7({ sys, params }) {
  const { wn2, a, c, sigma, Q, H2norm, Wc11, Wc22, Wo11, Wo22 } = sys;
  const A = [[0, 1], [-wn2, -a]];
  const hsk1 = Math.sqrt(Wc11 * Wo11); // Hankel singular value 1
  const hsk2 = Math.sqrt(Wc22 * Wo22); // Hankel singular value 2
  const Cell = ({ val, col }) => (
    <td style={{ padding:"3px 10px", color:col||K.text, textAlign:"center",
      border:`1px solid ${K.border}`, fontFamily:"monospace", fontSize:12 }}>{val}</td>
  );

  return (
    <div style={{padding:12, display:"grid", gridTemplateColumns:"1fr 1fr", gap:12}}>
      {/* Left: A matrix + eigenvalues */}
      <div>
        <div style={{color:K.text,fontSize:12,fontWeight:600,marginBottom:8}}>
          Linearised A Matrix (2×2 classical SMIB)
        </div>
        <table style={{borderCollapse:"collapse",marginBottom:12,fontSize:11}}>
          <tbody>
            {A.map((row,i)=>(
              <tr key={i}>
                {row.map((v,j)=><Cell key={j} val={f3(v)} col={v!==0?K.blue:K.muted}/>)}
              </tr>
            ))}
          </tbody>
        </table>
        <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:6,marginBottom:10}}>
          {[
            {label:"ωn²  (=Ks/M)",  val:f3(wn2)+" rad²/s²", col:K.amber},
            {label:"a  (=D/2H)",     val:f3(a)+" s⁻¹",       col:K.green},
            {label:"ωn",             val:f2(sys.omega_n)+" rad/s", col:K.blue},
            {label:"fn",             val:f2(sys.freq_Hz)+" Hz", col:K.blue},
            {label:"ζ (damping)",    val:f3(sys.zeta),           col:sys.zeta>0.05?K.green:K.orange},
            {label:"Q-factor",       val:f2(Q),                 col:K.purple},
          ].map(({label,val,col})=>(
            <div key={label} style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"4px 8px"}}>
              <div style={{color:K.muted,fontSize:10}}>{label}</div>
              <div style={{color:col,fontSize:12,fontWeight:600}}>{val}</div>
            </div>
          ))}
        </div>
        <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"6px 10px"}}>
          <div style={{color:K.muted,fontSize:10}}>Eigenvalues λ = −σ ± jω_d</div>
          <div style={{color:K.red,fontSize:12,fontWeight:600,fontFamily:"monospace"}}>
            λ = {f3(-sigma)} ± j{f3(sys.omega_d)}
          </div>
        </div>
      </div>
      {/* Right: Gramians + H2 */}
      <div>
        <div style={{color:K.text,fontSize:12,fontWeight:600,marginBottom:8}}>
          Gramian Analysis (input=ΔPm, output=Δω)
        </div>
        <div style={{marginBottom:8,fontSize:11,color:K.muted}}>
          Controllability Gramian W<sub>c</sub> (A·Wc+Wc·Aᵀ+BBᵀ=0):
        </div>
        <table style={{borderCollapse:"collapse",marginBottom:10,fontSize:11}}>
          <tbody>
            <tr><Cell val={f3(Wc11)} col={K.blue}/><Cell val="0" col={K.muted}/></tr>
            <tr><Cell val="0" col={K.muted}/><Cell val={f3(Wc22)} col={K.blue}/></tr>
          </tbody>
        </table>
        <div style={{marginBottom:8,fontSize:11,color:K.muted}}>
          Observability Gramian W<sub>o</sub> (Aᵀ·Wo+Wo·A+CᵀC=0):
        </div>
        <table style={{borderCollapse:"collapse",marginBottom:10,fontSize:11}}>
          <tbody>
            <tr><Cell val={f3(Wo11)} col={K.teal}/><Cell val="0" col={K.muted}/></tr>
            <tr><Cell val="0" col={K.muted}/><Cell val={f3(Wo22)} col={K.teal}/></tr>
          </tbody>
        </table>
        <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:6}}>
          {[
            {label:"H₂ norm ‖H_ω/Pm‖₂", val:f2(H2norm)+" rad/s/p.u.", col:K.amber},
            {label:"H∞ norm ‖H_δ/Pm‖∞", val:f3(sys.Hinf_delta)+" rad/p.u.", col:K.red},
            {label:"Hankel σ₁ (angle)",   val:f3(hsk1),  col:K.purple},
            {label:"Hankel σ₂ (speed)",   val:f3(hsk2),  col:K.purple},
          ].map(({label,val,col})=>(
            <div key={label} style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"4px 8px"}}>
              <div style={{color:K.muted,fontSize:10}}>{label}</div>
              <div style={{color:col,fontSize:12,fontWeight:600}}>{val}</div>
            </div>
          ))}
        </div>
        <div style={{marginTop:8,background:K.dim,border:`1px solid ${K.border}`,borderRadius:4,padding:"6px 10px",fontSize:10,color:K.muted,lineHeight:1.5}}>
          Wc₂₂ = H₂² = c²/(4σ). The speed-deviation state is the dominant
          controllable/observable mode (Hankel σ₂ ≫ σ₁).
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  THEORY PANEL
// ═══════════════════════════════════════════════════════════════════
function TheoryPanel7({ sys }) {
  const rows = [
    { label:"Swing equation (forced)", eq:"dΔω/dt = (ωs/2H)·(Pm + Af·sin(Ωf·t) − Pe − D·Δω/ωs)", col:K.blue },
    { label:"Synchronising power",     eq:"Pe ≈ Pe₀ + Ks·Δδ,   Ks = Pmax·cos(δ₀)", col:K.amber },
    { label:"Linearised system",       eq:"s²+as+ωn²=0,  a=D/2H,  ωn²=Ks·ωs/2H", col:K.green },
    { label:"Transfer function",       eq:"H_ω(s) = (ωs/2H)·s / (s²+as+ωn²)", col:K.teal },
    { label:"Steady-state amplitude",  eq:"|Δω_ss| = Af·(ωs/2H)·Ωf / √((ωn²−Ωf²)²+(aΩf)²)", col:K.purple },
    { label:"Resonance peak",          eq:"At Ωf=ωn: |Δω_ss|_max = Af·(ωs/2H)/a = Af·Q/ωn", col:K.red },
    { label:"Q-factor",                eq:"Q = ωn/a = ωn·2H/D  (sharpness of resonance)", col:K.orange },
    { label:"H₂ norm",                 eq:"‖H_ω‖₂ = (ωs/2H)/√(D/H) = ωs/(2√(H·D))", col:K.amber },
  ];
  const insights = [
    { title:"Q-factor interpretation", text:"Q = ωn·2H/D. High H (large inertia) or low D (low damping) sharpens the resonance. Q ≫ 1 means a narrow, tall resonance peak — the system is very sensitive to forcing near ωn.", col:K.purple },
    { title:"Waterbed principle", text:"Reducing damping D at one frequency does not reduce the H₂ norm uniformly — it reshapes the curve, amplifying near ωn while reducing off-resonance response. Total energy (H₂²) is set by H and D only.", col:K.teal },
    { title:"Forced vs Free", text:"Free (autonomous) response: decays as e^{−σt}·cos(ωd·t). Forced response: oscillates indefinitely at Ωf. At resonance Ωf=ωn, the amplitude is limited only by damping (Q times the DC amplitude).", col:K.blue },
    { title:"Power system context", text:"Sub-synchronous resonance (SSR) occurs when a series-capacitor compensated line creates an electrical resonance that couples to the mechanical ωn. The Q-factor determines how destructive the resonance can be.", col:K.orange },
  ];

  return (
    <div style={{padding:12}}>
      <div style={{marginBottom:10,color:K.text,fontSize:12,fontWeight:600}}>
        Forced Oscillation Theory — Formulas and Insights
      </div>
      <div style={{marginBottom:10,display:"grid",gridTemplateColumns:"1fr 1fr",gap:4}}>
        {rows.map(({label,eq,col})=>(
          <div key={label} style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"5px 8px"}}>
            <div style={{color:K.muted,fontSize:10}}>{label}</div>
            <div style={{color:col,fontSize:11,fontFamily:"monospace"}}>{eq}</div>
          </div>
        ))}
      </div>
      <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:8}}>
        {insights.map(({title,text,col})=>(
          <div key={title} style={{background:K.dim,border:`1px solid ${K.border}`,borderRadius:4,padding:"8px 10px"}}>
            <div style={{color:col,fontSize:11,fontWeight:600,marginBottom:3}}>{title}</div>
            <div style={{color:K.muted,fontSize:10,lineHeight:1.5}}>{text}</div>
          </div>
        ))}
      </div>
      <div style={{marginTop:8,background:K.card,border:`1px solid ${K.border}`,borderRadius:4,padding:"8px 12px",fontSize:10,color:K.muted,lineHeight:1.6}}>
        <strong style={{color:K.text}}>Bode Sensitivity Integral (Waterbed):</strong> For a stable open-loop
        system, ∫₀^∞ ln|S(jω)| dω = π·∑ Re(p_i) where p_i are right-half-plane poles.
        For our stable SMIB there are no RHP poles, so the integral is zero:
        reducing sensitivity at one frequency range must increase it elsewhere.
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  CH7 MAIN COMPONENT
// ═══════════════════════════════════════════════════════════════════
export default function Ch7() {
  const [params, setParams] = useState(DEFAULTS7);
  const [activeTab, setTab] = useState("bode7");
  const sys = useMemo(() => computeForced7(params), [
    params.H, params.D, params.Xs, params.E_prime, params.V, params.Pm, params.f0,
    params.Af, params.Omega_f,
  ]);
  const setP = (k, v) => setParams(p => ({ ...p, [k]: v }));
  const ACCENT = K.purple;

  const badge = (label, val, col) => (
    <div key={label} style={{ background:K.card, border:`1px solid ${K.border}`,
      borderRadius:4, padding:"2px 10px", fontSize:11, display:"inline-flex",
      gap:6, alignItems:"center" }}>
      <span style={{color:K.muted}}>{label}</span>
      <span style={{color:col,fontWeight:600}}>{val}</span>
    </div>
  );

  return (
    <div style={{ background:K.bg, color:K.text, fontFamily:"monospace",
      minHeight:"100vh", padding:16 }}>
      {/* HEADER */}
      <div style={{ background:K.surf, border:`1px solid ${K.border}`,
        borderRadius:6, padding:"10px 16px", marginBottom:12 }}>
        <div style={{color:K.muted,fontSize:11}}>Power Systems · Chapter 7</div>
        <div style={{color:K.white,fontSize:16,fontWeight:700,marginBottom:6}}>
          SMIB — Forced Oscillations
        </div>
        <div style={{display:"flex",gap:8,flexWrap:"wrap"}}>
          {sys ? <>
            {badge("ωn", `${f2(sys.freq_Hz)} Hz`, K.amber)}
            {badge("ζ",  sys.zeta<2?f3(sys.zeta):"≫1", sys.zeta>0.05?K.green:K.orange)}
            {badge("Q",  f2(sys.Q), K.purple)}
            {badge("H₂", `${f2(sys.H2norm)} rad/s`, K.teal)}
            {badge("|Δω_ss|", `${f3(sys.peak_omega)} rad/s`, K.blue)}
            <div style={{background:K.green+"22",border:`1px solid ${K.green}`,
              borderRadius:4,padding:"2px 10px",fontSize:11,color:K.green,fontWeight:600}}>
              STABLE
            </div>
          </> : (
            <div style={{color:K.red,fontWeight:600,fontSize:12}}>
              NO EQUILIBRIUM (Pm ≥ Pmax)
            </div>
          )}
        </div>
      </div>

      {/* SLIDERS */}
      <div style={{ display:"grid", gridTemplateColumns:"repeat(6,1fr)",
        gap:8, marginBottom:12 }}>
        {PARAMS7.map(({ k, label, desc, min, max, step, col }) => (
          <div key={k} style={{ background:K.card, border:`1px solid ${K.border}`,
            borderRadius:6, padding:"8px 10px" }}>
            <div style={{display:"flex",justifyContent:"space-between",marginBottom:4}}>
              <span style={{color:col,fontWeight:700,fontSize:13}}>{label}</span>
              <span style={{color:K.text,fontSize:12}}>{f2(params[k])}</span>
            </div>
            <input type="range" min={min} max={max} step={step}
              value={params[k]} onChange={e=>setP(k,+e.target.value)}
              style={{width:"100%",accentColor:col}}/>
            <div style={{color:K.muted,fontSize:9,marginTop:2}}>{desc}</div>
          </div>
        ))}
      </div>

      {/* TAB BAR */}
      <div style={{ display:"flex", gap:4, marginBottom:12, flexWrap:"wrap" }}>
        {TABS7.map(({ id, label, glyph }) => {
          const active = activeTab === id;
          return (
            <button key={id} onClick={() => setTab(id)} style={{
              background: active ? K.surf : "transparent",
              border: `1px solid ${active ? ACCENT : K.border}`,
              color: active ? ACCENT : K.muted,
              borderRadius:4, padding:"4px 14px", fontSize:11,
              cursor:"pointer", fontFamily:"inherit",
              borderBottom: active ? `2px solid ${ACCENT}` : `1px solid ${K.border}`,
            }}>
              {glyph} {label}
            </button>
          );
        })}
      </div>

      {/* CONTENT */}
      <div style={{ background:K.surf, border:`1px solid ${K.border}`,
        borderRadius:6, minHeight:400 }}>
        {!sys ? (
          <div style={{padding:24,color:K.red}}>
            No equilibrium — reduce Pm below Pmax ({f2((sys?.Pmax||0))}).
          </div>
        ) : activeTab==="bode7"          ? <BodePanel7          sys={sys} params={params}/>
          : activeTab==="time-domain7"   ? <TimeDomain7         sys={sys} params={params}/>
          : activeTab==="phase-portrait7"? <PhasePortrait7       sys={sys} params={params}/>
          : activeTab==="nyquist7"       ? <NyquistPanel7        sys={sys} params={params}/>
          : activeTab==="bifurcation7"   ? <BifurcationPanel7    sys={sys} params={params}/>
          : activeTab==="system7"        ? <SystemPanel7         sys={sys} params={params}/>
          : activeTab==="theory7"        ? <TheoryPanel7         sys={sys} params={params}/>
          : null
        }
      </div>
    </div>
  );
}
