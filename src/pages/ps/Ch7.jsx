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

// === COMPONENTS APPENDED BELOW ===
