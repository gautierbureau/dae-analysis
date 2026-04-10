import { useState, useMemo, useCallback } from "react";

// ═══════════════════════════════════════════════════════════════════
//  PALETTE
// ═══════════════════════════════════════════════════════════════════
const K = {
  bg:"#090b10", surf:"#0f1219", card:"#141720",
  border:"#1c2030", grid:"#161b28", dim:"#1e243a",
  blue:"#5b9cf6", amber:"#f0c040", green:"#4dde90",
  red:"#f0606e", purple:"#b87cf8", orange:"#f5894e",
  teal:"#3dd4c8", pink:"#f472b6",
  text:"#c8d2e8", muted:"#5a6380", white:"#eef2ff",
};

// ═══════════════════════════════════════════════════════════════════
//  MODEL
//  f·ẋ = -a·x + μ·a·(1-x²-y²)·x + b·y + u   [Stuart-Landau x]
//  d·ẏ = -b·x - a·y + μ·a·(1-x²-y²)·y        [Stuart-Landau y]
//  e·ż = -c·z + μ·c·(x²+y²)                  [energy tracker]
//  Algebraics: p = b·y,  q = -b·x,  r = μ·c·(x²+y²)
//  μ=0 → exact original linear model
//  μ=1 → Hopf bifurcation (ω_H = b/√(df))
//  μ>1 → stable limit cycle, r_LC = √((μ-1)/μ) [f=d case]
//         z_LC = μ-1
// ═══════════════════════════════════════════════════════════════════

function buildSys({ a, b, c, d, e, f, mu }) {
  // Linearisation at origin: replace -a with a(μ-1) on diagonal
  const ae  = a * (mu - 1);          // effective linear coefficient
  const n0  = -b / (d * f);
  const a1  = -ae * (d + f) / (d * f); // -(ae/f + ae/d)
  const a0  = (ae*ae + b*b) / (d * f);
  const disc = a1*a1 - 4*a0;
  const sigma = -a1 / 2;
  const wd   = disc < 0 ? Math.sqrt(-disc) / 2 : 0;
  const wn   = Math.sqrt(Math.abs(a0));
  const dc   = n0 / a0;
  const nx1  = 1 / f;
  const nx0  = ae / (d * f);          // H_x zero numerator const (moves with μ)
  const dcX  = Math.abs(a0) > 1e-12 ? nx0 / a0 : 0;
  const p3   = -c / e;
  const hopf = mu > 1;
  const lcR  = hopf ? Math.sqrt((mu - 1) / mu) : 0;   // analytical (f=d)
  const lcZ  = hopf ? mu - 1 : 0;                      // z on limit cycle
  const poles = disc < 0
    ? [{ re:sigma, im:wd }, { re:sigma, im:-wd }, { re:p3, im:0 }]
    : [{ re:(-a1+Math.sqrt(Math.max(0,disc)))/2, im:0 },
       { re:(-a1-Math.sqrt(Math.max(0,disc)))/2, im:0 },
       { re:p3, im:0 }];
  const stable = poles.every(p => p.re < 0);
  return { n0,a1,a0,disc,sigma,wd,wn,dc,nx0,nx1,dcX,poles,hopf,lcR,lcZ,stable };
}

// Transfer functions (linearised at origin)
function Hjw(w, { n0, a1, a0 }) {
  const rd=a0-w*w, id=a1*w, D=rd*rd+id*id;
  if (D<1e-30) return {re:0,im:0};
  return { re:n0*rd/D, im:-n0*id/D };
}
function HxJw(w, { nx0, nx1, a1, a0 }) {
  const rn=nx0, in_=nx1*w, rd=a0-w*w, id=a1*w, D=rd*rd+id*id;
  if (D<1e-30) return {re:0,im:0};
  return { re:(rn*rd+in_*id)/D, im:(in_*rd-rn*id)/D };
}
function calcBode(sys, N=350) {
  return Array.from({length:N}, (_,i) => {
    const lw = -2+4*(i/(N-1)), w = 10**lw;
    const Hy=Hjw(w,sys), Hx=HxJw(w,sys);
    const my=Math.hypot(Hy.re,Hy.im), mx=Math.hypot(Hx.re,Hx.im);
    return { lw,
      db:  my>1e-15 ? 20*Math.log10(my) : -120,
      ph:  Math.atan2(Hy.im,Hy.re)*180/Math.PI,
      dbX: mx>1e-15 ? 20*Math.log10(mx) : -120,
      phX: Math.atan2(Hx.im,Hx.re)*180/Math.PI };
  });
}

// Nonlinear RK4
function rk4NL(p, x0, uFn, dt=0.05, steps=500) {
  const {a,b,c,d,e,f,mu}=p;
  const F=(x,u)=>{
    const r2=x[0]*x[0]+x[1]*x[1];
    return [
      (-a*x[0]+mu*a*(1-r2)*x[0]+b*x[1]+u)/f,
      (-b*x[0]-a*x[1]+mu*a*(1-r2)*x[1])/d,
      (-c*x[2]+mu*c*r2)/e,
    ];
  };
  let x=[...x0]; const out=[];
  for(let k=0;k<=steps;k++){
    const t=k*dt;
    if(k%2===0) out.push({t,xi:x[0],y:x[1],z:x[2],pout:b*x[1],r2:x[0]**2+x[1]**2});
    const u=uFn(t);
    const k1=F(x,u), xa=x.map((v,i)=>v+.5*dt*k1[i]);
    const k2=F(xa,uFn(t+.5*dt)), xb=x.map((v,i)=>v+.5*dt*k2[i]);
    const k3=F(xb,uFn(t+.5*dt)), xc=x.map((v,i)=>v+dt*k3[i]);
    const k4=F(xc,uFn(t+dt));
    x=x.map((v,i)=>v+dt/6*(k1[i]+2*k2[i]+2*k3[i]+k4[i]));
  }
  return out;
}

// Phase-portrait trajectories (8 ICs at different radii + angles)
function calcPhase(params) {
  const ics = [
    [0.15,  0,    0, K.blue],   [0.0,  0.3,  0, K.green],
    [0.5,   0.2,  0, K.amber],  [0.7,  0,    0, K.teal],
    [1.4,   0,    0, K.orange], [0,    1.5,  0, K.red],
    [1.1,   0.8,  0, K.purple], [1.8, -0.3,  0, K.pink],
  ];
  return ics.map(([x0,y0,z0,col]) => ({
    col,
    pts: rk4NL(params, [x0,y0,z0], ()=>0, 0.05, 500).map(d=>({x:d.xi, y:d.y})),
  }));
}

// Bifurcation data: r_ss vs μ (uses f=d analytical + numerical estimate)
function calcBifurc(params) {
  const rows=[];
  for(let i=0;i<=60;i++){
    const mu=i*4/60;
    const rAnal = mu>1 ? Math.sqrt((mu-1)/mu) : 0;
    // Quick numerical: 400 steps dt=0.1 from x0=[0.5,0,0]
    const p={...params,mu};
    const traj=rk4NL(p,[0.5,0,0],()=>0,0.1,400);
    const last=traj.slice(-30);
    const rNum=Math.sqrt(Math.max(0,last.reduce((s,d)=>s+d.r2,0)/last.length));
    rows.push({mu,rAnal,rNum});
  }
  return rows;
}

// Nyquist data
function calcNyquist(sys, N=600) {
  return Array.from({length:N},(_,i)=>{
    const t=(i/(N-1))*0.9999*Math.PI/2, w=Math.tan(t);
    return {Hy:Hjw(w,sys), Hx:HxJw(w,sys)};
  });
}

// ── Linear-algebra helpers for control design ──────────────────────
function eigs2x2(A) {
  const tr=A[0][0]+A[1][1], dt=A[0][0]*A[1][1]-A[0][1]*A[1][0];
  const disc=tr*tr-4*dt;
  if(disc>=0){const s=Math.sqrt(disc);return[{re:(tr+s)/2,im:0},{re:(tr-s)/2,im:0}];}
  const wd2=Math.sqrt(-disc)/2;
  return[{re:tr/2,im:wd2},{re:tr/2,im:-wd2}];
}
function solveCARE(A,B,Q,R,maxIter=60){
  let P=[[Q[0][0],Q[0][1]],[Q[1][0],Q[1][1]]];
  for(let k=0;k<maxIter;k++){
    const BRBt=[[B[0]*B[0]/R,B[0]*B[1]/R],[B[1]*B[0]/R,B[1]*B[1]/R]];
    const n00=A[0][0]*P[0][0]+A[1][0]*P[0][1]+(A[0][0]*P[0][0]+A[0][1]*P[1][0]);
    // Full: A'P + PA - PBR-1B'P + Q = 0
    const Ap=[[A[0][0]*P[0][0]+A[1][0]*P[0][1],A[0][0]*P[0][1]+A[1][0]*P[1][1]],
              [A[0][1]*P[0][0]+A[1][1]*P[1][0],A[0][1]*P[0][1]+A[1][1]*P[1][1]]];
    const AtP=[[Ap[0][0],Ap[1][0]],[Ap[0][1],Ap[1][1]]];
    const PBRBtP=[[0,0],[0,0]];
    const PB=[P[0][0]*B[0]+P[0][1]*B[1], P[1][0]*B[0]+P[1][1]*B[1]];
    PBRBtP[0][0]=PB[0]*PB[0]/R; PBRBtP[0][1]=PB[0]*PB[1]/R;
    PBRBtP[1][0]=PB[1]*PB[0]/R; PBRBtP[1][1]=PB[1]*PB[1]/R;
    const dP=[
      [AtP[0][0]+Ap[0][0]-PBRBtP[0][0]+Q[0][0], AtP[0][1]+Ap[0][1]-PBRBtP[0][1]+Q[0][1]],
      [AtP[1][0]+Ap[1][0]-PBRBtP[1][0]+Q[1][0], AtP[1][1]+Ap[1][1]-PBRBtP[1][1]+Q[1][1]],
    ];
    const step=0.01;
    P=[[P[0][0]+step*dP[0][0],P[0][1]+step*dP[0][1]],[P[1][0]+step*dP[1][0],P[1][1]+step*dP[1][1]]];
    P[0][1]=P[1][0]=(P[0][1]+P[1][0])/2;
  }
  return P;
}
// Observer pole placement (Ackermann on dual)
function placeObsPoles(A2,C2,al1,al0){
  // e2' * Mo^{-1} * p_cl(A2')  where C2=[0,1] picks x row
  const At=[[A2[0][0],A2[1][0]],[A2[0][1],A2[1][1]]];
  const Ct=[C2[0],C2[1]];   // C2' as column vector
  const AtCt=[At[0][0]*Ct[0]+At[0][1]*Ct[1], At[1][0]*Ct[0]+At[1][1]*Ct[1]];
  const detMo=Ct[0]*AtCt[1]-Ct[1]*AtCt[0];
  if(Math.abs(detMo)<1e-12) return [0,0];
  const McInv=[[AtCt[1]/detMo,-AtCt[0]/detMo],[-Ct[1]/detMo,Ct[0]/detMo]];
  const Atsq=[[At[0][0]**2+At[0][1]*At[1][0],At[0][0]*At[0][1]+At[0][1]*At[1][1]],
              [At[1][0]*At[0][0]+At[1][1]*At[1][0],At[1][0]*At[0][1]+At[1][1]**2]];
  const pAt=[[Atsq[0][0]+al1*At[0][0]+al0,Atsq[0][1]+al1*At[0][1]],
             [Atsq[1][0]+al1*At[1][0],Atsq[1][1]+al1*At[1][1]+al0]];
  const r2=[McInv[1][0],McInv[1][1]];
  // L = p_cl(A') * Mc'^{-1} * e2  →  L col vector [l1,l2]
  return [r2[0]*pAt[0][0]+r2[1]*pAt[1][0], r2[0]*pAt[0][1]+r2[1]*pAt[1][1]];
}
// Filter CARE: A*S + S*A' - S*C'*Rn^{-1}*C*S + Qn = 0
function solveFilterCARE(A,C,Qn,Rn,maxIter=60){
  let S=[[Qn[0][0],Qn[0][1]],[Qn[1][0],Qn[1][1]]];
  for(let k=0;k<maxIter;k++){
    const SC=[S[0][0]*C[0]+S[0][1]*C[1], S[1][0]*C[0]+S[1][1]*C[1]];
    const SCRnCS=[[SC[0]*SC[0]/Rn,SC[0]*SC[1]/Rn],[SC[1]*SC[0]/Rn,SC[1]*SC[1]/Rn]];
    const AS=[[A[0][0]*S[0][0]+A[0][1]*S[1][0],A[0][0]*S[0][1]+A[0][1]*S[1][1]],
              [A[1][0]*S[0][0]+A[1][1]*S[1][0],A[1][0]*S[0][1]+A[1][1]*S[1][1]]];
    const SAt=[[AS[0][0],AS[1][0]],[AS[0][1],AS[1][1]]];
    const dS=[[AS[0][0]+SAt[0][0]-SCRnCS[0][0]+Qn[0][0],AS[0][1]+SAt[0][1]-SCRnCS[0][1]+Qn[0][1]],
              [AS[1][0]+SAt[1][0]-SCRnCS[1][0]+Qn[1][0],AS[1][1]+SAt[1][1]-SCRnCS[1][1]+Qn[1][1]]];
    const step=0.01;
    S=[[S[0][0]+step*dS[0][0],S[0][1]+step*dS[0][1]],[S[1][0]+step*dS[1][0],S[1][1]+step*dS[1][1]]];
    S[0][1]=S[1][0]=(S[0][1]+S[1][0])/2;
  }
  return S;
}

function placeCtrlPoles(A2,p,al1,al0){
  // Ackermann on 2x2: K = e2' * Mc^{-1} * p_cl(A2)
  const {a,b,d,f}=p;
  const B2=[1/f,0];
  const A2B2=[A2[0][0]*B2[0]+A2[0][1]*B2[1], A2[1][0]*B2[0]+A2[1][1]*B2[1]];
  const detMc=B2[0]*A2B2[1]-B2[1]*A2B2[0];
  const McInv=[[ A2B2[1]/detMc,-A2B2[0]/detMc],[-B2[1]/detMc,B2[0]/detMc]];
  const A2sq=[[A2[0][0]**2+A2[0][1]*A2[1][0],A2[0][0]*A2[0][1]+A2[0][1]*A2[1][1]],
              [A2[1][0]*A2[0][0]+A2[1][1]*A2[1][0],A2[1][0]*A2[0][1]+A2[1][1]**2]];
  const pA2=[[A2sq[0][0]+al1*A2[0][0]+al0,A2sq[0][1]+al1*A2[0][1]],
             [A2sq[1][0]+al1*A2[1][0],A2sq[1][1]+al1*A2[1][1]+al0]];
  const r2=[McInv[1][0],McInv[1][1]];
  return [r2[0]*pA2[0][0]+r2[1]*pA2[1][0], r2[0]*pA2[0][1]+r2[1]*pA2[1][1]];
}

// SVG helpers
const lin=(v,d0,d1,r0,r1)=>r0+(v-d0)/(d1-d0)*(r1-r0);
function svgPath(data,xFn,yFn,clip){
  const[lo,hi]=clip||[-1e9,1e9];
  let d="",on=false;
  for(const pt of data){
    const x=xFn(pt),y=yFn(pt);
    if(!isFinite(x)||!isFinite(y)||y<lo-6||y>hi+6){on=false;continue;}
    d+=on?`L${x.toFixed(1)} ${y.toFixed(1)}`:`M${x.toFixed(1)} ${y.toFixed(1)}`;
    on=true;
  }
  return d||null;
}
function niceStep(r){const p=10**Math.floor(Math.log10(Math.abs(r)||1));const m=r/p;return m<2?p:m<5?2*p:5*p;}
const f3=v=>(!isFinite(v)||isNaN(v)?"—":v.toFixed(3));
const fmtPole=p=>p.im===0?f3(p.re):`${f3(p.re)} ${p.im>=0?"+":"−"} j${f3(Math.abs(p.im))}`;
const fp=v=>(v>=0?"+":"-")+Math.abs(v).toFixed(4);

// ═══════════════════════════════════════════════════════════════════
//  STATICS
// ═══════════════════════════════════════════════════════════════════
const PARAMS = [
  {k:"a",  label:"a",  desc:"x,y damping", min:0.1, max:4,  step:0.05, col:K.red   },
  {k:"b",  label:"b",  desc:"coupling",    min:0.01,max:3,  step:0.05, col:K.amber },
  {k:"c",  label:"c",  desc:"z damping",   min:0.1, max:5,  step:0.05, col:K.green },
  {k:"d",  label:"d",  desc:"y inertia",   min:0.1, max:4,  step:0.05, col:K.blue  },
  {k:"e",  label:"e",  desc:"z inertia",   min:0.1, max:2,  step:0.05, col:K.purple},
  {k:"f",  label:"f",  desc:"x inertia",   min:0.1, max:4,  step:0.05, col:K.orange},
  {k:"mu", label:"μ",  desc:"nonlinearity",min:0,   max:4,  step:0.05, col:K.teal  },
];

const TABS=[
  {id:"phase",  label:"Phase Portrait",  glyph:"◐"},
  {id:"time",   label:"Time Domain",     glyph:"∿"},
  {id:"bode",   label:"Bode Plot",       glyph:"〜"},
  {id:"nyq",    label:"Nyquist",         glyph:"○"},
  {id:"lin",    label:"Pole-Zero",       glyph:"×"},
  {id:"bifurc", label:"Bifurcation",     glyph:"⊕"},
  {id:"sys",    label:"System",          glyph:"Σ"},
  {id:"ctl",    label:"Control",         glyph:"⚙"},
  {id:"theory", label:"Theory",          glyph:"∂"},
];

// ═══════════════════════════════════════════════════════════════════
//  ROOT
// ═══════════════════════════════════════════════════════════════════
export default function App() {
  const [params,  setParams] = useState({a:1,b:0.5,c:2,d:1,e:0.5,f:2,mu:0});
  const [tdMode,  setTdMode] = useState("free");
  const [tab,     setTab]    = useState("phase");

  const sys    = useMemo(()=>buildSys(params),   [params]);
  const bode   = useMemo(()=>calcBode(sys),      [sys]);
  const bode0  = useMemo(()=>calcBode(buildSys({...params,mu:0})), [params]);
  const phase  = useMemo(()=>calcPhase(params),  [params]);
  const bifurc = useMemo(()=>calcBifurc(params), [params]);
  const td     = useMemo(()=>{
    const u = tdMode==="step" ? ()=>1 : ()=>0;
    const x0= tdMode==="free" ? [1,0,0.5] : tdMode==="step" ? [0,0,0] : [1/params.f,0,0];
    return rk4NL(params, x0, u);
  },[params,tdMode]);
  const tdLin  = useMemo(()=>{
    const u = tdMode==="step" ? ()=>1 : ()=>0;
    const x0= tdMode==="free" ? [1,0,0.5] : tdMode==="step" ? [0,0,0] : [1/params.f,0,0];
    return rk4NL({...params,mu:0}, x0, u);
  },[params,tdMode]);

  const nyq    = useMemo(()=>calcNyquist(sys),                       [sys]);
  const nyq0   = useMemo(()=>calcNyquist(buildSys({...params,mu:0})),[params]);
  const setP = useCallback((k,v)=>setParams(p=>({...p,[k]:+v})),[]);

  return (
    <div style={{background:K.bg,height:"100vh",display:"flex",flexDirection:"column",
      color:K.text,overflow:"hidden",fontFamily:"'IBM Plex Mono','Fira Code',Consolas,monospace"}}>

      {/* HEADER */}
      <div style={{background:K.surf,borderBottom:`1px solid ${K.border}`,
        padding:"10px 20px",display:"flex",alignItems:"center",gap:12,flexWrap:"wrap",flexShrink:0}}>
        <div>
          <div style={{fontSize:9,letterSpacing:"0.2em",textTransform:"uppercase",color:K.teal,marginBottom:2}}>
            Nonlinear DAE · Model3NL
          </div>
          <div style={{fontSize:"1.05rem",color:K.white,fontWeight:700,fontFamily:"Georgia,serif"}}>
            Van der Pol / Stuart-Landau Oscillator
          </div>
        </div>
        <div style={{marginLeft:"auto",display:"flex",gap:6,flexWrap:"wrap"}}>
          {[
            {l:`μ = ${f3(params.mu)}`,                  c:K.teal},
            {l:params.mu<1?"Origin stable":params.mu===1?"Hopf point":"Limit cycle", c:sys.stable?K.green:K.red},
            {l:`λ₁ = ${fmtPole(sys.poles[0])}`,         c:sys.poles[0].re<0?K.blue:K.red},
            {l:`λ₂ = ${fmtPole(sys.poles[1])}`,         c:sys.poles[1].re<0?K.blue:K.red},
            {l:`λ₃ = ${f3(sys.poles[2].re)}`,           c:K.green},
            {l:sys.hopf?`r_LC≈${f3(sys.lcR)}`:`ωₙ=${f3(sys.wn)}`, c:K.amber},
            {l:sys.hopf?`z_LC=${f3(sys.lcZ)}`:`ζ=${f3(sys.wn>0?Math.abs(sys.a1)/(2*sys.wn):0)}`, c:K.amber},
          ].map(({l,c},i)=>(
            <span key={i} style={{background:K.card,border:`1px solid ${c}33`,color:c,
              padding:"3px 9px",borderRadius:4,fontSize:10.5,whiteSpace:"nowrap"}}>{l}</span>
          ))}
        </div>
      </div>

      {/* SLIDERS */}
      <div style={{background:K.surf,borderBottom:`1px solid ${K.border}`,
        padding:"8px 20px",display:"grid",gridTemplateColumns:"repeat(7,1fr)",gap:8,flexShrink:0}}>
        {PARAMS.map(({k,label,desc,min,max,step,col})=>(
          <div key={k} style={{background:K.card,
            border:`1px solid ${k==="mu"?`${K.teal}88`:K.border}`,
            borderRadius:6,padding:"7px 10px"}}>
            <div style={{display:"flex",justifyContent:"space-between",marginBottom:2}}>
              <span style={{color:col,fontWeight:700,fontSize:15}}>{label}</span>
              <span style={{color:K.white,fontSize:13}}>{params[k].toFixed(2)}</span>
            </div>
            <div style={{fontSize:8,color:K.muted,marginBottom:4,
              letterSpacing:"0.12em",textTransform:"uppercase"}}>{desc}</div>
            <input type="range" min={min} max={max} step={step} value={params[k]}
              onChange={e=>setP(k,e.target.value)}
              style={{width:"100%",accentColor:col,cursor:"pointer"}}/>
            <div style={{display:"flex",justifyContent:"space-between",fontSize:8,color:K.muted,marginTop:1}}>
              <span>{min}</span><span>{max}</span>
            </div>
          </div>
        ))}
      </div>

      {/* TAB BAR */}
      <div style={{background:K.surf,borderBottom:`1px solid ${K.border}`,
        display:"flex",flexShrink:0,paddingLeft:4}}>
        {TABS.map(({id,label,glyph})=>{
          const on=tab===id;
          return(
            <button key={id} onClick={()=>setTab(id)} style={{
              position:"relative",padding:"10px 22px",background:on?K.bg:"transparent",
              border:"none",borderRight:`1px solid ${K.border}`,
              color:on?K.white:K.muted,cursor:"pointer",fontFamily:"inherit",fontSize:12,
              display:"flex",alignItems:"center",gap:7,
            }}>
              <span style={{opacity:on?1:0.45,fontSize:13}}>{glyph}</span>{label}
              {on&&<span style={{position:"absolute",bottom:0,left:0,right:0,
                height:2,background:K.teal,borderRadius:"1px 1px 0 0"}}/>}
            </button>
          );
        })}
        {/* Hopf indicator */}
        <div style={{marginLeft:"auto",padding:"10px 18px",fontSize:11,color:K.muted,
          display:"flex",alignItems:"center",gap:8}}>
          {params.mu<1&&<span>μ &lt; 1 · stable origin</span>}
          {Math.abs(params.mu-1)<0.06&&<span style={{color:K.amber}}>≈ Hopf bifurcation  μ=1</span>}
          {params.mu>1&&<span style={{color:K.teal}}>μ &gt; 1 · limit cycle active</span>}
        </div>
      </div>

      {/* CONTENT */}
      <div style={{flex:1,overflow:"hidden"}}>
        {tab==="phase"  && <PhaseTab  phase={phase} params={params} sys={sys}/>}
        {tab==="time"   && <TimeTab   td={td} tdLin={tdLin} mode={tdMode} setMode={setTdMode} params={params} sys={sys}/>}
        {tab==="bode"   && <BodeTabNL bode={bode} bode0={bode0} sys={sys} params={params}/>}
        {tab==="nyq"    && <NyqTabNL  nyq={nyq} nyq0={nyq0} sys={sys} params={params}/>}
        {tab==="lin"    && <LinTab    bode={bode} bode0={bode0} sys={sys} params={params}/>}
        {tab==="bifurc" && <BifurcTab bifurc={bifurc} params={params} sys={sys}/>}
        {tab==="sys"    && <SysTab    params={params} sys={sys}/>}
        {tab==="ctl"    && <ControlTabNL params={params} sys={sys}/>}
        {tab==="theory" && <TheoryTab    params={params} sys={sys}/>}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  PHASE PORTRAIT
// ═══════════════════════════════════════════════════════════════════
function PhaseTab({ phase, params, sys }) {
  const W=880, H=500;
  const ml=52, mr=20, mt=20, mb=28;
  const iW=W-ml-mr, iH=H-mt-mb;
  const {a,b,d,f,mu}=params;

  // Physical range [-2.2, 2.2]
  const rng=2.2;
  const Px=x=>lin(x,-rng,rng,ml,W-mr);
  const Py=y=>lin(y, rng,-rng,mt,H-mb);

  // Vector field grid
  const vfStep=0.44;
  const vf=[];
  for(let xi=-rng;xi<=rng+0.01;xi+=vfStep)
    for(let yi=-rng;yi<=rng+0.01;yi+=vfStep){
      const r2=xi*xi+yi*yi;
      const vx=(-a*xi+mu*a*(1-r2)*xi+b*yi)/f;
      const vy=(-b*xi-a*yi+mu*a*(1-r2)*yi)/d;
      vf.push({xi,yi,vx,vy});
    }
  const vfMax=Math.max(...vf.map(v=>Math.hypot(v.vx,v.vy)),0.01);
  const arrowScale=vfStep*0.38/vfMax;

  // Limit cycle circle (analytical for f≈d, shown as reference)
  const lcPts=sys.hopf ? Array.from({length:61},(_,i)=>{
    const th=i*2*Math.PI/60, r=sys.lcR;
    return {x:r*Math.cos(th), y:r*Math.sin(th)};
  }) : [];
  const lcPath = lcPts.length>1
    ? lcPts.map((p,i)=>`${i===0?"M":"L"}${Px(p.x).toFixed(1)} ${Py(p.y).toFixed(1)}`).join(" ")+"Z"
    : null;

  const gridVals=[-2,-1,0,1,2];

  return(
    <svg viewBox={`0 0 ${W} ${H}`} style={{width:"100%",height:"100%",display:"block"}}>
      {/* Grid */}
      {gridVals.map(v=>{
        const x=Px(v), y=Py(v);
        return(<g key={v}>
          {x>=ml&&x<=W-mr&&<line x1={x} y1={mt} x2={x} y2={H-mb} stroke={K.grid} strokeWidth={0.8}/>}
          {y>=mt&&y<=H-mb&&<line x1={ml} y1={y} x2={W-mr} y2={y} stroke={K.grid} strokeWidth={0.8}/>}
        </g>);
      })}
      {/* Axes */}
      <line x1={Px(0)} y1={mt} x2={Px(0)} y2={H-mb} stroke={K.muted} strokeWidth={1} strokeDasharray="4,3"/>
      <line x1={ml} y1={Py(0)} x2={W-mr} y2={Py(0)} stroke={K.muted} strokeWidth={1}/>

      {/* Vector field arrows */}
      {vf.map((v,i)=>{
        const mx=Px(v.xi), my=Py(v.yi);
        if(mx<ml||mx>W-mr||my<mt||my>H-mb) return null;
        const len=Math.hypot(v.vx,v.vy);
        if(len<1e-8) return null;
        const dx=v.vx*arrowScale*(W-ml-mr)/(2*rng);
        const dy=-v.vy*arrowScale*(H-mt-mb)/(2*rng);
        const ex=mx+dx, ey=my+dy;
        const col=len/vfMax;
        const r=Math.round(91+col*100), g=Math.round(115+col*50), bv=Math.round(150+col*50);
        return(
          <g key={i} opacity={0.45}>
            <line x1={mx} y1={my} x2={ex} y2={ey}
              stroke={`rgb(${r},${g},${bv})`} strokeWidth={1}/>
          </g>
        );
      })}

      {/* Limit cycle (analytical) */}
      {lcPath&&<path d={lcPath} fill="none" stroke={K.teal} strokeWidth={2}
        strokeDasharray="6,3" opacity={0.8}/>}

      {/* Trajectories */}
      {phase.map(({col,pts},i)=>{
        const d=pts.map((p,j)=>`${j===0?"M":"L"}${Px(p.x).toFixed(1)} ${Py(p.y).toFixed(1)}`).join(" ");
        return(<g key={i}>
          <path d={d} fill="none" stroke={col} strokeWidth={1.8} opacity={0.85}/>
          {/* Start dot */}
          <circle cx={Px(pts[0].x)} cy={Py(pts[0].y)} r={4} fill={col} opacity={0.9}/>
          {/* End arrowhead */}
          {pts.length>3&&(()=>{
            const n=pts.length-1, p0=pts[n-2], p1=pts[n];
            const ax=Px(p1.x)-Px(p0.x), ay=Py(p1.y)-Py(p0.y);
            const l=Math.hypot(ax,ay);
            if(l<0.5) return null;
            const nx=ax/l*8, ny=ay/l*8;
            const ex=Px(p1.x), ey=Py(p1.y);
            return<polygon points={`${ex+nx},${ey+ny} ${ex-ny*.5-nx*.7},${ey+nx*.5-ny*.7} ${ex+ny*.5-nx*.7},${ey-nx*.5-ny*.7}`} fill={col}/>;
          })()}
        </g>);
      })}

      {/* Origin marker */}
      {sys.hopf
        ? <circle cx={Px(0)} cy={Py(0)} r={5} fill="none" stroke={K.red} strokeWidth={2}/>
        : <circle cx={Px(0)} cy={Py(0)} r={5} fill={K.blue}/>}

      {/* Axis tick labels */}
      {gridVals.filter(v=>v!==0).map(v=>(
        <g key={v}>
          <text x={Px(v)} y={H-mb+14} textAnchor="middle" fill={K.muted} fontSize={9}>{v}</text>
          <text x={ml-6}  y={Py(v)+3} textAnchor="end"    fill={K.muted} fontSize={9}>{v}</text>
        </g>
      ))}
      <text x={(ml+W-mr)/2} y={H-4} textAnchor="middle" fill={K.muted} fontSize={9.5}>x</text>
      <text x={12} y={(mt+H-mb)/2} fill={K.muted} fontSize={9.5}
        transform={`rotate(-90,12,${(mt+H-mb)/2})`} textAnchor="middle">y</text>

      {/* Annotations */}
      <text x={ml+8} y={mt+14} fill={K.teal} fontSize={9.5} fontWeight="bold">Phase Portrait  x–y</text>
      {sys.hopf&&<>
        <line x1={W-mr-180} y1={mt+10} x2={W-mr-165} y2={mt+10} stroke={K.teal} strokeWidth={2} strokeDasharray="5,3"/>
        <text x={W-mr-160} y={mt+14} fill={K.teal} fontSize={9}>LC r≈{f3(sys.lcR)} (f=d)</text>
      </>}
      <circle cx={W-mr-170} cy={mt+26} r={4} fill={sys.hopf?K.red:K.blue}/>
      <text x={W-mr-162} y={mt+30} fill={K.muted} fontSize={9}>
        {sys.hopf?"origin (unstable)":"origin (stable)"}
      </text>
    </svg>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  TIME DOMAIN  (nonlinear solid, μ=0 linear dashed)
// ═══════════════════════════════════════════════════════════════════
function TimeTab({ td, tdLin, mode, setMode, params, sys }) {
  const W=880, H=430;
  const ml=62, mr=22, mt=16, mb=26;

  const allY=td.flatMap(d=>[d.xi,d.y,d.pout,d.z,Math.sqrt(d.r2)]).filter(isFinite);
  const allYL=tdLin.flatMap(d=>[d.xi,d.y]).filter(isFinite);
  const rawMin=Math.min(...allY,...allYL,0), rawMax=Math.max(...allY,...allYL,0);
  const pad=(rawMax-rawMin)*0.12||0.3;
  const yMin=rawMin-pad, yMax=rawMax+pad;
  const tMax=td.length>0?td[td.length-1].t:25;
  const Xt=t=>lin(t,0,tMax,ml,W-mr), Yv=v=>lin(v,yMax,yMin,mt,H-mb);

  const yPath =svgPath(td,d=>Xt(d.t),d=>Yv(d.y),   [mt-3,H-mb+3]);
  const xPath =svgPath(td,d=>Xt(d.t),d=>Yv(d.xi),  [mt-3,H-mb+3]);
  const zPath =svgPath(td,d=>Xt(d.t),d=>Yv(d.z),   [mt-3,H-mb+3]);
  const rPath =svgPath(td,d=>Xt(d.t),d=>Yv(Math.sqrt(d.r2)),[mt-3,H-mb+3]);
  const yLinP =svgPath(tdLin,d=>Xt(d.t),d=>Yv(d.y),[mt-3,H-mb+3]);

  const tStep=niceStep(tMax/6), yStep=niceStep((yMax-yMin)/6);
  const tGrid=[], yGrid=[];
  for(let t=0;t<=tMax+tStep*.01;t+=tStep) tGrid.push(+t.toFixed(5));
  for(let v=Math.floor(yMin/yStep)*yStep;v<=yMax+yStep*.01;v+=yStep) yGrid.push(+v.toFixed(7));

  const modeInfo={free:"Free  x₀=[1,0,0.5]",step:"Unit step  u=1",impulse:"Impulse  x₀=B"};
  const lcLevelY=sys.hopf?Yv(sys.lcR):null;

  return(
    <div style={{width:"100%",height:"100%",display:"flex",flexDirection:"column"}}>
      <div style={{display:"flex",alignItems:"center",gap:8,padding:"7px 18px",
        borderBottom:`1px solid ${K.border}`,background:K.surf,flexShrink:0}}>
        {["free","step","impulse"].map(m=>(
          <button key={m} onClick={()=>setMode(m)} style={{
            padding:"4px 14px",borderRadius:4,cursor:"pointer",fontFamily:"inherit",fontSize:11,
            border:`1px solid ${mode===m?K.teal:K.border}`,
            background:mode===m?`${K.teal}1a`:K.card,
            color:mode===m?K.teal:K.muted,transition:"all 0.15s",
          }}>{m}</button>
        ))}
        <span style={{color:K.muted,fontSize:10,marginLeft:8}}>{modeInfo[mode]}</span>
        <span style={{marginLeft:"auto",fontSize:10,display:"flex",gap:14}}>
          <span><span style={{color:K.teal}}>──</span> x(t)</span>
          <span><span style={{color:K.blue}}>──</span> y(t)</span>
          <span><span style={{color:K.green}}>──</span> r(t)=|x,y|</span>
          <span><span style={{color:K.amber}}>╌ ╌</span> z(t)</span>
          <span><span style={{color:K.muted}}>···</span> y_lin(μ=0)</span>
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{width:"100%",flex:1,display:"block"}}>
        {tGrid.map(t=>{const x=Xt(t);return x>=ml&&x<=W-mr?<line key={t} x1={x} y1={mt} x2={x} y2={H-mb} stroke={K.grid} strokeWidth={0.8}/>:null;})}
        {yGrid.map(v=>{const y=Yv(v);return y>=mt&&y<=H-mb?(<g key={v}>
          <line x1={ml} y1={y} x2={W-mr} y2={y} stroke={v===0?K.dim:K.grid}
            strokeWidth={v===0?1.2:0.8} strokeDasharray={v===0?"5,3":""}/>
          <text x={ml-6} y={y+3.5} textAnchor="end" fill={K.muted} fontSize={9}>
            {Math.abs(v)<0.01?v.toFixed(3):v.toFixed(2)}
          </text>
        </g>):null;})}

        {/* Limit cycle level line */}
        {lcLevelY&&lcLevelY>=mt&&lcLevelY<=H-mb&&(
          <line x1={ml} y1={lcLevelY} x2={W-mr} y2={lcLevelY}
            stroke={K.teal} strokeWidth={1} strokeDasharray="3,3" opacity={0.6}/>
        )}

        {/* Linear reference */}
        {yLinP&&<path d={yLinP} fill="none" stroke={K.muted} strokeWidth={1.2} strokeDasharray="4,2" opacity={0.55}/>}
        {/* Nonlinear signals */}
        {xPath&&<path d={xPath} fill="none" stroke={K.teal}  strokeWidth={2.2}/>}
        {yPath&&<path d={yPath} fill="none" stroke={K.blue}  strokeWidth={2.2}/>}
        {rPath&&<path d={rPath} fill="none" stroke={K.green} strokeWidth={2} strokeDasharray="8,2"/>}
        {zPath&&<path d={zPath} fill="none" stroke={K.amber} strokeWidth={1.8} strokeDasharray="6,3"/>}

        {tGrid.map(t=>{const x=Xt(t);return x>=ml&&x<=W-mr?<text key={t} x={x} y={H-mb+16} textAnchor="middle" fill={K.muted} fontSize={9.5}>{t.toFixed(1)}s</text>:null;})}
        <text x={(ml+W-mr)/2} y={H-4} textAnchor="middle" fill={K.muted} fontSize={9.5}>t (seconds)</text>
        <text x={12} y={(mt+H-mb)/2} fill={K.muted} fontSize={9}
          transform={`rotate(-90,12,${(mt+H-mb)/2})`} textAnchor="middle">amplitude</text>
        {lcLevelY&&<text x={W-mr-4} y={lcLevelY-4} textAnchor="end" fill={K.teal} fontSize={8.5}>r_LC≈{f3(sys.lcR)}</text>}
      </svg>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  LINEARISATION  —  Bode (μ-dependent) + pole locus
// ═══════════════════════════════════════════════════════════════════
function LinTab({ bode, bode0, sys, params }) {
  const W=880, H=500;
  const ml=54, mr=20, mt=16, mb=24;
  const mid=mt+(H-mt-mb)/2, magB=mid-8, phT=mid+8;

  const Xlw=lw=>lin(lw,-2,2,ml,W-mr);
  const Ymag=db=>lin(db,40,-90,mt,magB);
  const Yph=ph=>lin(ph,200,-200,phT,H-mb);

  const mPath=svgPath(bode, d=>Xlw(d.lw),d=>Ymag(d.db),   [mt-2,magB+2]);
  const pPath=svgPath(bode, d=>Xlw(d.lw),d=>Yph(d.ph),    [phT-2,H-mb+2]);
  const mXPath=svgPath(bode,d=>Xlw(d.lw),d=>Ymag(d.dbX),  [mt-2,magB+2]);
  const m0Path=svgPath(bode0,d=>Xlw(d.lw),d=>Ymag(d.db),  [mt-2,magB+2]);
  const wnX=sys.wn>0?Xlw(Math.log10(sys.wn)):null;

  const fTicks=[{lw:-2,w:".01"},{lw:-1,w:".1"},{lw:0,w:"1"},{lw:1,w:"10"},{lw:2,w:"100"}];
  const dbTicks=[-80,-60,-40,-20,0,20,40];
  const phTicks=[-180,-90,0,90,180];

  // Pole locus: poles at current μ
  const pW=260, pH=H;
  const pml=38,pmr=10,pmt=20,pmb=26;
  const piW=pW-pml-pmr, piH=pH-pmt-pmb;
  const poles=sys.poles;
  const maxR=Math.max(Math.abs(poles[0].re)*1.6,Math.abs(poles[0].im)*1.6,1.2);
  const pcx=pml+piW*0.55, pcy=pmt+piH/2;
  const psc=Math.min(piW/(maxR*2.4),piH/(maxR*2.4));
  const PPx=re=>pcx+re*psc, PPy=im=>pcy-im*psc;
  const poleCol=[K.blue,K.blue,K.green];

  return(
    <div style={{display:"flex",height:"100%"}}>
      {/* Bode */}
      <svg viewBox={`0 0 ${W} ${H}`} style={{flex:1,height:"100%",display:"block"}}>
        {fTicks.map(({lw})=><line key={lw} x1={Xlw(lw)} y1={mt} x2={Xlw(lw)} y2={H-mb} stroke={K.grid} strokeWidth={0.8}/>)}
        {dbTicks.map(db=>{const y=Ymag(db);return y>=mt&&y<=magB?(<g key={db}>
          <line x1={ml} y1={y} x2={W-mr} y2={y} stroke={db===0?K.dim:K.grid}
            strokeWidth={db===0?1.2:0.8} strokeDasharray={db===0?"5,3":""}/>
          <text x={ml-5} y={y+3.5} textAnchor="end" fill={K.muted} fontSize={9}>{db}</text>
        </g>):null;})}
        {phTicks.map(ph=>{const y=Yph(ph);return y>=phT&&y<=H-mb?(<g key={ph}>
          <line x1={ml} y1={y} x2={W-mr} y2={y} stroke={K.grid} strokeWidth={0.8}/>
          <text x={ml-5} y={y+3.5} textAnchor="end" fill={K.muted} fontSize={9}>{ph}°</text>
        </g>):null;})}
        <line x1={ml} y1={mid} x2={W-mr} y2={mid} stroke={K.border} strokeWidth={1.5}/>
        {wnX&&wnX>ml&&wnX<W-mr&&(
          <g>
            <line x1={wnX} y1={mt} x2={wnX} y2={H-mb} stroke={K.amber} strokeWidth={1.2} strokeDasharray="5,3" opacity={0.65}/>
            <text x={wnX+4} y={mt+12} fill={K.amber} fontSize={8.5}>ωₙ={f3(sys.wn)}</text>
          </g>
        )}
        {/* μ=0 reference (gray dashed) */}
        {m0Path&&<path d={m0Path} fill="none" stroke={K.muted} strokeWidth={1.5} strokeDasharray="5,3" opacity={0.5}/>}
        {/* Current μ curves */}
        {mPath&&<path d={mPath}  fill="none" stroke={sys.stable?K.blue:K.red} strokeWidth={2.5}/>}
        {pPath&&<path d={pPath}  fill="none" stroke={K.amber}   strokeWidth={2.5}/>}
        {mXPath&&<path d={mXPath} fill="none" stroke={K.teal}   strokeWidth={2} strokeDasharray="8,3"/>}

        {fTicks.map(({lw,w})=><text key={lw} x={Xlw(lw)} y={H-mb+14} textAnchor="middle" fill={K.muted} fontSize={9.5}>{w}</text>)}
        <text x={(ml+W-mr)/2} y={H-4} textAnchor="middle" fill={K.muted} fontSize={9.5}>ω (rad/s)</text>

        {/* Legend */}
        <line x1={W-mr-195} y1={mt+10} x2={W-mr-180} y2={mt+10} stroke={K.muted} strokeWidth={1.5} strokeDasharray="5,3" opacity={0.5}/>
        <text x={W-mr-176} y={mt+14} fill={K.muted} fontSize={8.5}>μ=0 reference</text>
        <line x1={W-mr-195} y1={mt+24} x2={W-mr-180} y2={mt+24} stroke={sys.stable?K.blue:K.red} strokeWidth={2}/>
        <text x={W-mr-176} y={mt+28} fill={sys.stable?K.blue:K.red} fontSize={8.5}>|H_y|  μ={params.mu.toFixed(2)}</text>
        <line x1={W-mr-195} y1={mt+38} x2={W-mr-180} y2={mt+38} stroke={K.teal} strokeWidth={2} strokeDasharray="6,3"/>
        <text x={W-mr-176} y={mt+42} fill={K.teal} fontSize={8.5}>|H_x|  μ={params.mu.toFixed(2)}</text>

        <text x={ml+8} y={mt+14} fill={K.blue}  fontSize={10} fontWeight="bold">Magnitude</text>
        <text x={ml+8} y={phT+15} fill={K.amber} fontSize={10} fontWeight="bold">Phase</text>
        {!sys.stable&&<text x={(ml+W-mr)/2} y={mid-2} textAnchor="middle" fill={K.red} fontSize={9}>
          Origin unstable (μ&gt;1): linearisation invalid for large amplitudes
        </text>}
      </svg>

      {/* Pole-zero panel */}
      <div style={{width:pW,borderLeft:`1px solid ${K.border}`,flexShrink:0,background:K.surf}}>
        <div style={{padding:"8px 12px",borderBottom:`1px solid ${K.border}`,fontSize:9,
          color:K.amber,letterSpacing:"0.12em",textTransform:"uppercase"}}>Poles at μ={params.mu.toFixed(2)}</div>
        <svg viewBox={`0 0 ${pW} ${pH-34}`} style={{width:"100%",display:"block"}}>
          <rect x={pml} y={pmt} width={pcx-pml} height={piH} fill={`${K.green}07`}/>
          {[-2,-1,0,1].map(v=>{
            const x=PPx(v),y=PPy(v);
            return(<g key={v}>
              {x>=pml&&x<=pW-pmr&&<line x1={x} y1={pmt} x2={x} y2={pH-pmb-34} stroke={K.grid} strokeWidth={0.8}/>}
              {y>=pmt&&y<=pH-pmb-34&&<line x1={pml} y1={y} x2={pW-pmr} y2={y} stroke={K.grid} strokeWidth={0.8}/>}
            </g>);
          })}
          <line x1={pcx} y1={pmt} x2={pcx} y2={pH-pmb-34} stroke={K.muted} strokeWidth={1.5} strokeDasharray="4,3"/>
          <line x1={pml} y1={pcy} x2={pW-pmr} y2={pcy} stroke={K.muted} strokeWidth={1}/>
          {poles.map((p,i)=>{
            const x=PPx(p.re),y=PPy(p.im);
            const col=p.re>=0?K.red:poleCol[i];
            return(<g key={i}>
              <line x1={x-6} y1={y-6} x2={x+6} y2={y+6} stroke={col} strokeWidth={2.5}/>
              <line x1={x+6} y1={y-6} x2={x-6} y2={y+6} stroke={col} strokeWidth={2.5}/>
              <text x={x+8} y={y-3} fill={col} fontSize={8.5}>λ{i+1}</text>
              <text x={x+8} y={y+8} fill={col} fontSize={7.5}>{fmtPole(p)}</text>
            </g>);
          })}
          {[-1,0,1].map(v=>{
            const x=PPx(v);
            return x>=pml&&x<=pW-pmr?<text key={v} x={x} y={pH-pmb-34+14} textAnchor="middle" fill={K.muted} fontSize={8}>{v}</text>:null;
          })}
          <text x={(pml+pW-pmr)/2} y={pH-pmb-34+25} textAnchor="middle" fill={K.muted} fontSize={8}>σ</text>
          <text x={pml+4} y={pmt+12} fill={K.green} fontSize={7.5} opacity={0.6}>← stable</text>
        </svg>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  BIFURCATION DIAGRAM
// ═══════════════════════════════════════════════════════════════════
function BifurcTab({ bifurc, params, sys }) {
  const W=880, H=500;
  const ml=62, mr=22, mt=30, mb=40;
  const muMax=4;

  const Xmu=mu=>lin(mu,0,muMax,ml,W-mr);
  const Yr =r =>lin(r,1.15,0,mt,H-mb);

  const analPath=bifurc.map((d,i)=>`${i===0?"M":"L"}${Xmu(d.mu).toFixed(1)} ${Yr(d.rAnal).toFixed(1)}`).join(" ");
  const numPath =bifurc.map((d,i)=>`${i===0?"M":"L"}${Xmu(d.mu).toFixed(1)} ${Yr(d.rNum).toFixed(1)}`).join(" ");

  const muGrid=[0,0.5,1,1.5,2,2.5,3,3.5,4];
  const rGrid=[0,0.2,0.4,0.6,0.8,1.0];
  const hopfX=Xmu(1);
  const curX=Xmu(params.mu);

  return(
    <svg viewBox={`0 0 ${W} ${H}`} style={{width:"100%",height:"100%",display:"block"}}>
      {/* Grid */}
      {muGrid.map(v=>{const x=Xmu(v);return<line key={v} x1={x} y1={mt} x2={x} y2={H-mb} stroke={K.grid} strokeWidth={0.8}/>;} )}
      {rGrid.map(v=>{const y=Yr(v);return(<g key={v}>
        <line x1={ml} y1={y} x2={W-mr} y2={y} stroke={K.grid} strokeWidth={0.8}/>
        <text x={ml-6} y={y+3.5} textAnchor="end" fill={K.muted} fontSize={9.5}>{v.toFixed(1)}</text>
      </g>);})}

      {/* Stable/unstable regions */}
      <rect x={ml} y={mt} width={hopfX-ml} height={H-mt-mb} fill={`${K.blue}08`}/>
      <rect x={hopfX} y={mt} width={W-mr-hopfX} height={H-mt-mb} fill={`${K.teal}06`}/>

      {/* Hopf line */}
      <line x1={hopfX} y1={mt} x2={hopfX} y2={H-mb} stroke={K.amber} strokeWidth={1.8} strokeDasharray="6,3"/>
      <text x={hopfX+6} y={mt+16} fill={K.amber} fontSize={10} fontWeight="bold">Hopf  μ=1</text>

      {/* Analytical curve */}
      <path d={analPath} fill="none" stroke={K.teal} strokeWidth={2.5}/>
      {/* Numerical curve */}
      <path d={numPath}  fill="none" stroke={K.green} strokeWidth={2} strokeDasharray="7,3"/>

      {/* Current μ marker */}
      {curX>=ml&&curX<=W-mr&&(
        <g>
          <line x1={curX} y1={mt} x2={curX} y2={H-mb} stroke={K.orange} strokeWidth={1.5} opacity={0.8}/>
          <circle cx={curX} cy={Yr(sys.lcR)} r={6} fill={K.orange}/>
          <text x={curX+8} y={Yr(sys.lcR)+4} fill={K.orange} fontSize={9.5}>μ={params.mu.toFixed(2)}</text>
        </g>
      )}

      {/* Origin branch */}
      <line x1={ml} y1={Yr(0)} x2={hopfX} y2={Yr(0)} stroke={K.blue} strokeWidth={2.5}/>
      <line x1={hopfX} y1={Yr(0)} x2={W-mr} y2={Yr(0)} stroke={K.red} strokeWidth={2} strokeDasharray="5,3"/>

      {/* Labels */}
      {muGrid.map(v=><text key={v} x={Xmu(v)} y={H-mb+16} textAnchor="middle" fill={K.muted} fontSize={9.5}>{v}</text>)}
      <text x={(ml+W-mr)/2} y={H-8} textAnchor="middle" fill={K.muted} fontSize={10}>μ  (nonlinearity parameter)</text>
      <text x={12} y={(mt+H-mb)/2} fill={K.muted} fontSize={10}
        transform={`rotate(-90,12,${(mt+H-mb)/2})`} textAnchor="middle">steady-state r = √(x²+y²)</text>

      {/* Title */}
      <text x={ml+10} y={mt+16} fill={K.white} fontSize={11} fontWeight="bold">Bifurcation Diagram  ·  r_∞ vs μ</text>

      {/* Legend */}
      <line x1={W-mr-220} y1={mt+10} x2={W-mr-205} y2={mt+10} stroke={K.teal} strokeWidth={2.5}/>
      <text x={W-mr-200} y={mt+14} fill={K.teal} fontSize={9}>analytical  r=√((μ-1)/μ)  [f=d]</text>
      <line x1={W-mr-220} y1={mt+25} x2={W-mr-205} y2={mt+25} stroke={K.green} strokeWidth={2} strokeDasharray="6,3"/>
      <text x={W-mr-200} y={mt+29} fill={K.green} fontSize={9}>numerical  (actual params)</text>
      <line x1={W-mr-220} y1={mt+40} x2={W-mr-205} y2={mt+40} stroke={K.blue} strokeWidth={2.5}/>
      <text x={W-mr-200} y={mt+44} fill={K.blue} fontSize={9}>r=0 (stable origin)</text>
      <line x1={W-mr-220} y1={mt+55} x2={W-mr-205} y2={mt+55} stroke={K.red} strokeWidth={2} strokeDasharray="5,3"/>
      <text x={W-mr-200} y={mt+59} fill={K.red} fontSize={9}>r=0 (unstable origin)</text>

      {/* Annotation */}
      <text x={(ml+hopfX)/2} y={H-mb-12} textAnchor="middle" fill={K.blue} fontSize={9}>stable origin</text>
      <text x={(hopfX+W-mr)/2} y={H-mb-12} textAnchor="middle" fill={K.teal} fontSize={9}>limit cycle</text>
    </svg>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  SYSTEM ANALYSIS
// ═══════════════════════════════════════════════════════════════════
function MatGrid({ label, data, color }) {
  const col = color || K.text;
  return (
    <div style={{ marginBottom: 8 }}>
      {label && <div style={{ fontSize: 9, color: K.muted, marginBottom: 3 }}>{label}</div>}
      <div style={{ display: "inline-block", background: K.bg, borderRadius: 5,
        padding: "6px 10px", fontFamily: "monospace", fontSize: 10.5, lineHeight: 1.9 }}>
        {data.map((row, i) => (
          <div key={i}>
            [ {row.map((v, j) => (
              <span key={j} style={{ color: col, minWidth: 62, display: "inline-block",
                textAlign: "right", marginRight: 6, fontVariantNumeric: "tabular-nums" }}>{v}</span>
            ))} ]
          </div>
        ))}
      </div>
    </div>
  );
}

function SysTab({ params, sys }) {
  const { a, b, c, d, e, f, mu } = params;
  const { n0, a1, a0, sigma, wd, wn, dc, nx0, nx1, dcX, poles, hopf, lcR, lcZ, stable, disc } = sys;
  const ae  = a * (mu - 1);
  const p3  = -c / e;
  const complex = disc < 0;
  const zeta = wn > 0 ? Math.abs(a1) / (2 * wn) : 0;

  const fv = v => (!isFinite(v) ? "—" : v.toFixed(4));
  const fp2 = v => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(4);

  const Row = ({ label, value, color, sub }) => (
    <div style={{ padding: "3px 0", borderBottom: `1px solid ${K.border}` }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
        <span style={{ color: K.muted, fontSize: 10.5 }}>{label}</span>
        <span style={{ color: color || K.text, fontSize: 11, fontVariantNumeric: "tabular-nums" }}>{value}</span>
      </div>
      {sub && <div style={{ color: K.muted, fontSize: 9, marginTop: 1 }}>{sub}</div>}
    </div>
  );

  const Sec = ({ title, col, wide, children }) => (
    <div style={{ background: K.card, border: `1px solid ${K.border}`, borderRadius: 8,
      padding: "12px 14px", gridColumn: wide ? "1 / -1" : undefined }}>
      <div style={{ fontSize: 9, letterSpacing: "0.15em", textTransform: "uppercase",
        color: col || K.amber, marginBottom: 10 }}>{title}</div>
      {children}
    </div>
  );

  // ── Linearised A,B,C,D matrices ─────────────────────────────────
  const Amat = [[fv(ae/f), fv(b/f), fv(0)],
                [fv(-b/d), fv(ae/d),fv(0)],
                [fv(0),    fv(0),   fv(p3)]];
  const Bmat = [[fv(1/f)],[fv(0)],[fv(0)]];
  const Cmat = [[fv(0),fv(1),fv(0)],
                [fv(0),fv(b),fv(0)],
                [fv(1),fv(0),fv(0)]];
  const Dmat = [[fv(0)],[fv(0)],[fv(0)]];

  // ── Controllability Mc = [B | AB | A²B] ────────────────────────
  const AB = [ae/f * (1/f), 0, 0];  // A*B col
  const A2B = [(ae/f)*(ae/f)*(1/f) + (b/f)*(-b/d)*(1/f), 0, 0];
  const Mc = [[fv(1/f), fv(ae/(f*f)),     fv((ae*ae)/(f*f*f) - b*b/(d*f*f))],
              [fv(0),   fv(-b/(d*f)),      fv(-b*ae/(d*d*f))],
              [fv(0),   fv(0),             fv(0)]];
  const detMc22 = (1/f)*(-b/(d*f)) - 0;
  const rankMc  = Math.abs(detMc22) > 1e-10 ? 2 : 1;

  // ── Observability Oc = [C; CA; CA²] ────────────────────────────
  // C row for y: [0,1,0], CA row: [0,1,0]*A = [-b/d, ae/d, 0]
  const CA_y  = [-b/d, ae/d, 0];
  const CA2_y = [CA_y[0]*ae/f + CA_y[1]*(-b/d), CA_y[0]*b/f + CA_y[1]*ae/d, 0];
  const Oc = [[fv(0),      fv(1),       fv(0)],
              [fv(-b/d),   fv(ae/d),    fv(0)],
              [fv(CA2_y[0]),fv(CA2_y[1]),fv(0)]];
  const detOc22 = (1)*ae/d - (-b/d)*0;
  const rankOc  = Math.abs(b/d) > 1e-10 ? 2 : 1;

  // ── Eigenvectors (right) ─────────────────────────────────────────
  // For 2×2 sub-block A2 = [[ae/f, b/f],[-b/d, ae/d]], complex eigenvalue σ±jωd
  // right eigenvector v1: (A2 - λ1*I)*v1 = 0
  // Row 1: (ae/f - σ - jωd)*v1x + (b/f)*v1y = 0  => v1y/v1x = -(ae/f - σ - jωd)*f/b
  // σ = ae*(d+f)/(2df) · if complex: v1x=1, v1y = -(−jωd)*f/b = jωd*f/b
  const v1xRe = 1, v1xIm = 0;
  const v1yRe = 0, v1yIm = wd * f / b;  // simplified for complex case
  // left eigenvector w1: w1*(A2-λ1*I)=0 → w1y/w1x = -(ae/d-σ-jωd)*d/b = jωd*d/b
  const w1xRe = 1, w1xIm = 0;
  const w1yRe = 0, w1yIm = wd * d / b;

  // ── Residues ─────────────────────────────────────────────────────
  // H_y(s) = n0 / ((s-λ1)(s-λ2))
  // R1 = n0/(λ1-λ2) = n0/(2jωd)  → purely imaginary for complex poles
  const R1re = complex ? 0 : 0;
  const R1im = complex ? n0 / (2 * wd) : 0;

  // ── Eigenvalue sensitivity ─────────────────────────────────────
  // dλ/da = d/da[ae/f + ae/d]/2 = (mu-1)/2*(1/f+1/d)  [Re part only]
  const sens = {
    a: Math.abs((mu-1)*(1/f+1/d)/2),
    b: Math.abs(b*(1/f+1/d)/(2*wn||1)),
    c: 0, d: Math.abs(ae/(2*d*d)), e: 0, f: Math.abs(ae/(2*f*f)),
  };

  // ── Gramians (2×2 controllability and observability) ──────────────
  // Wc: A*Wc + Wc*A' + B*B' = 0  (only for stable, ae<0)
  const A2 = [[ae/f, b/f],[-b/d, ae/d]];
  const BB = [[1/(f*f), 0],[0, 0]];
  let Wc = [[0,0],[0,0]], Wo = [[0,0],[0,0]];
  if (stable) {
    // Lyapunov analytical for 2x2: solve 3 equations
    const tr = A2[0][0]+A2[1][1], dt = A2[0][0]*A2[1][1]-A2[0][1]*A2[1][0];
    // Wc from A*Wc + Wc*A' + B*B' = 0
    const p11 = BB[0][0], p12 = BB[0][1]||0, p22 = BB[1][1];
    const wc11 = -( p11*(A2[1][1]*A2[1][1]+dt) + p12*2*A2[1][0]*(-A2[1][1]) + p22*A2[1][0]*A2[1][0] ) / (tr*(A2[0][0]*A2[1][1]-A2[0][1]*A2[1][0])*2 + (A2[0][0]+A2[1][1])*(A2[0][0]*A2[1][1]-A2[0][1]*A2[1][0]));
    // Simple closed-form for this specific BB:
    // A2*Wc + Wc*A2' = -BB
    // 2*ae/f * Wc[0][0] + 2*b/f * Wc[0][1] = -1/f^2
    // (ae/f+ae/d)*Wc[0][1] + (b/f)*Wc[1][1] + (-b/d)*Wc[0][0] = 0
    // 2*ae/d * Wc[1][1] + 2*(-b/d)*Wc[0][1] = 0
    const alpha = ae/f, beta = b/f, gamma = -b/d, delta = ae/d;
    // From row 3: Wc[1][1] = (b/d)*Wc[0][1]/(ae/d) if ae≠0
    // From row 1: Wc[0][0] in terms of Wc[0][1]
    // Solve: Wc[1][1] = gamma*Wc[0][1]/(delta) [from eqn3 if stable]
    // eqn3: 2*delta*Wc[1][1] - 2*(b/d)*Wc[0][1]=0 => Wc[1][1] = (b/d)/delta * Wc[0][1]
    // but gamma=-b/d so Wc[1][1] = -(gamma/delta)*Wc[0][1] = (b/d)/(ae/d)*Wc[0][1]
    const byd = b/d, aed = ae/d;
    if (Math.abs(aed) > 1e-10) {
      // eqn2: (alpha+delta)*Wc[0][1] + beta*Wc[1][1] + gamma*Wc[0][0] = 0
      // eqn3: Wc[1][1] = (byd/aed)*Wc[0][1]
      // eqn1: 2*alpha*Wc[0][0] + 2*beta*Wc[0][1] = -1/f^2
      const r = byd / aed;
      // eqn2: (alpha+delta+beta*r)*Wc[0][1] + gamma*Wc[0][0] = 0
      //        => Wc[0][1] = -gamma*Wc[0][0] / (alpha+delta+beta*r)
      const denom12 = alpha + delta + beta * r;
      // sub into eqn1: 2*alpha*Wc[0][0] + 2*beta*(-gamma*Wc[0][0]/denom12) = -1/f^2
      const k = -gamma / denom12;
      const wc00 = (-1/(f*f)) / (2*alpha + 2*beta*k);
      const wc01 = k * wc00;
      const wc11 = r * wc01;
      Wc = [[wc00, wc01],[wc01, wc11]];
    }
    // Wo: A'*Wo + Wo*A + C'*C = 0, C=[0,1] for y-output
    // CC' = [[0,0],[0,1]]
    const CC = [[0,0],[0,1]];
    const a2t = [[A2[0][0],A2[1][0]],[A2[0][1],A2[1][1]]];
    if (Math.abs(aed) > 1e-10) {
      const r2 = byd / aed;
      const al2 = a2t[0][0], be2 = a2t[0][1], ga2 = a2t[1][0], de2 = a2t[1][1];
      const rw = -ga2 / (al2+de2+be2*(-ga2/(al2+de2+be2*(-ga2/(al2+de2)))));
      // Solve numerically with simple iteration for Wo
      let wo = [[1,0],[0,1]];
      for (let iter=0;iter<200;iter++){
        const dW = [[a2t[0][0]*wo[0][0]+a2t[1][0]*wo[0][1]+wo[0][0]*A2[0][0]+wo[0][1]*A2[1][0]+CC[0][0],
                     a2t[0][0]*wo[0][1]+a2t[1][0]*wo[1][1]+wo[0][0]*A2[0][1]+wo[0][1]*A2[1][1]+CC[0][1]],
                    [a2t[0][1]*wo[0][0]+a2t[1][1]*wo[1][0]+wo[1][0]*A2[0][0]+wo[1][1]*A2[1][0]+CC[1][0],
                     a2t[0][1]*wo[0][1]+a2t[1][1]*wo[1][1]+wo[1][0]*A2[0][1]+wo[1][1]*A2[1][1]+CC[1][1]]];
        wo = [[wo[0][0]-0.05*dW[0][0],wo[0][1]-0.05*dW[0][1]],
              [wo[1][0]-0.05*dW[1][0],wo[1][1]-0.05*dW[1][1]]];
        wo[0][1]=wo[1][0]=(wo[0][1]+wo[1][0])/2;
      }
      Wo = wo;
    }
  }
  const H2sq = stable && Math.abs(a1)>1e-12 && Math.abs(a0)>1e-12 ? n0*n0/(2*a1*a0) : 0;

  return (
    <div style={{ overflow: "auto", height: "100%", padding: "14px 18px 28px" }}>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12, maxWidth: 1300 }}>

        {/* ── Nonlinear Model ── */}
        <Sec title="Nonlinear Model Equations">
          <div style={{background:K.bg,borderRadius:6,padding:"10px 12px",fontSize:11,lineHeight:2.0,color:K.muted}}>
            <span style={{color:K.orange}}>f</span>·ẋ = −<span style={{color:K.red}}>a</span>·x + <span style={{color:K.teal}}>μ</span>·<span style={{color:K.red}}>a</span>·(1−r²)·x + <span style={{color:K.amber}}>b</span>·y + u<br/>
            <span style={{color:K.orange}}>d</span>·ẏ = −<span style={{color:K.amber}}>b</span>·x − <span style={{color:K.red}}>a</span>·y + <span style={{color:K.teal}}>μ</span>·<span style={{color:K.red}}>a</span>·(1−r²)·y<br/>
            <span style={{color:K.orange}}>e</span>·ż = −<span style={{color:K.green}}>c</span>·z + <span style={{color:K.teal}}>μ</span>·<span style={{color:K.green}}>c</span>·r²<br/>
            <span style={{color:K.muted,fontSize:9}}>r²=x²+y², Algebraics: p=by, q=−bx, r_alg=μc·r²</span>
          </div>
          <div style={{marginTop:8,fontSize:10,color:K.muted,lineHeight:1.7}}>
            <span style={{color:K.teal}}>μ=0:</span> exact original linear model ✓<br/>
            <span style={{color:K.teal}}>0&lt;μ&lt;1:</span> stable origin, reduced damping<br/>
            <span style={{color:K.amber}}>μ=1:</span> Hopf bifurcation point<br/>
            <span style={{color:K.green}}>μ&gt;1:</span> unstable origin + stable limit cycle
          </div>
        </Sec>

        {/* ── State Space Matrices ── */}
        <Sec title="State Space Matrices  (linearised at origin)">
          <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:10}}>
            <div>
              <MatGrid label="A  (3×3)" data={Amat} color={hopf?K.red:K.blue}/>
              <div style={{fontSize:9,color:K.muted,marginTop:2}}>diagonal = a(μ−1)/f, a(μ−1)/d, −c/e</div>
            </div>
            <div>
              <MatGrid label="B  (3×1)" data={Bmat} color={K.green}/>
              <MatGrid label="D  (3×1)" data={Dmat} color={K.muted}/>
            </div>
            <div style={{gridColumn:"1/-1"}}>
              <MatGrid label="C  (3×3)  rows: y, p=by, x" data={Cmat} color={K.amber}/>
            </div>
          </div>
        </Sec>

        {/* ── Transfer Functions ── */}
        <Sec title="Transfer Functions  (μ-dependent)">
          <div style={{background:K.bg,borderRadius:6,padding:"10px 12px",fontSize:11,lineHeight:2,color:K.muted}}>
            <span style={{color:K.blue}}>H_y</span>(s) = <span style={{color:K.green}}>{n0.toFixed(4)}</span>
            &nbsp;/&nbsp;(s² <span style={{color:K.blue}}>{fp2(a1)}</span>s <span style={{color:K.blue}}>{fp2(a0)}</span>)<br/>
            <span style={{color:K.teal}}>H_x</span>(s) = <span style={{color:K.teal}}>({nx1.toFixed(4)}·s {fp2(nx0)})</span>
            &nbsp;/&nbsp;(s² <span style={{color:K.blue}}>{fp2(a1)}</span>s <span style={{color:K.blue}}>{fp2(a0)}</span>)
          </div>
          <Row label="H_y(0) = n₀/a₀"             value={f3(dc)}    color={K.blue}/>
          <Row label="H_x(0) = a(μ−1)/(ae²+b²)"   value={f3(dcX)}   color={K.teal}/>
          <Row label="H_x zero = −a(μ−1)/d"        value={f3(-ae/d)} color={K.teal}
            sub="crosses RHP at μ=1, enters RHP for μ>1"/>
          <Row label="‖H_y‖₂ = √(n₀²/2a₁a₀)"      value={stable?Math.sqrt(Math.max(0,H2sq)).toFixed(6):"unstable"} color={K.green}/>
          <Row label="Relative degree H_y"          value="2"         color={K.muted}/>
          <Row label="Relative degree H_x"          value="1"         color={K.muted}/>
        </Sec>

        {/* ── Characteristic Polynomial ── */}
        <Sec title="Characteristic Polynomial">
          <div style={{background:K.bg,borderRadius:6,padding:"10px 12px",fontSize:11,lineHeight:2,color:K.muted}}>
            det(sI−A) = (s−λ₃)·(s² <span style={{color:K.blue}}>{fp2(a1)}</span>s <span style={{color:K.blue}}>{fp2(a0)}</span>)<br/>
            = (s <span style={{color:K.green}}>{fp2(-p3)}</span>)·(s² <span style={{color:K.blue}}>{fp2(a1)}</span>s <span style={{color:K.blue}}>{fp2(a0)}</span>)
          </div>
          <Row label="a₁ = −a(μ−1)(d+f)/(df)" value={a1.toFixed(6)} color={K.blue}
            sub={a1<0?"negative → unstable (μ>1)":"positive → stable contribution"}/>
          <Row label="a₀ = (a²(μ−1)²+b²)/(df)" value={a0.toFixed(6)} color={K.blue}/>
          <Row label="λ₃ = −c/e"               value={f3(p3)}        color={K.green}/>
          <Row label="Discriminant a₁²−4a₀"     value={(a1*a1-4*a0).toFixed(6)}
            color={disc<0?K.blue:K.amber} sub={disc<0?"complex poles":"real poles"}/>
        </Sec>

        {/* ── Eigenvalue Analysis ── */}
        <Sec title="Eigenvalue Analysis  (μ-aware)">
          <Row label="λ₁"      value={fmtPole(poles[0])} color={poles[0].re<0?K.blue:K.red}/>
          <Row label="λ₂"      value={fmtPole(poles[1])} color={poles[1].re<0?K.blue:K.red}/>
          <Row label="λ₃"      value={f3(p3)}            color={K.green}/>
          <Row label="σ = Re(λ₁)" value={f3(sigma)}      color={poles[0].re<0?K.blue:K.red}
            sub="a(μ−1)(d+f)/(2df) — changes sign at μ=1"/>
          <Row label="ωd = Im(λ₁)" value={complex?f3(wd):"0 (real poles)"} color={K.blue}/>
          <Row label="ωₙ = √a₀"    value={f3(wn)+" r/s"}  color={K.amber}/>
          <Row label="ζ = a₁/(2ωₙ)" value={f3(zeta)}      color={zeta<1?K.amber:K.green}
            sub={zeta<0?"unstable (μ>1)":zeta<1?"underdamped":"overdamped"}/>
          <Row label="ωH (Hopf)"   value={f3(b/Math.sqrt(d*f))+" r/s"} color={K.teal}
            sub="b/√(df) — oscillation freq at μ=1"/>
          <Row label="Origin"      value={stable?"stable":"UNSTABLE"} color={stable?K.green:K.red}/>
        </Sec>

        {/* ── Eigenvectors ── */}
        <Sec title="Eigenvectors  (right & left, 2×2 sub-block)">
          {complex ? (<>
            <div style={{fontSize:10.5,color:K.muted,marginBottom:8,lineHeight:1.7}}>
              A₂·v₁ = λ₁·v₁  where λ₁ = {f3(sigma)} + j{f3(wd)}
            </div>
            <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:10}}>
              <div>
                <div style={{fontSize:9,color:K.blue,marginBottom:4}}>Right v₁ = [v_x, v_y]ᵀ</div>
                <div style={{background:K.bg,borderRadius:5,padding:"7px 10px",
                  fontFamily:"monospace",fontSize:10.5,color:K.text,lineHeight:1.9}}>
                  v_x = {fv(v1xRe)} + j·{fv(v1xIm)}<br/>
                  v_y = {fv(v1yRe)} + j·{fv(v1yIm)}
                </div>
                <div style={{fontSize:9,color:K.muted,marginTop:3}}>v_y/v_x = j·ωd·f/b</div>
              </div>
              <div>
                <div style={{fontSize:9,color:K.purple,marginBottom:4}}>Left w₁ᴴ·A₂ = λ₁·w₁ᴴ</div>
                <div style={{background:K.bg,borderRadius:5,padding:"7px 10px",
                  fontFamily:"monospace",fontSize:10.5,color:K.text,lineHeight:1.9}}>
                  w_x = {fv(w1xRe)} + j·{fv(w1xIm)}<br/>
                  w_y = {fv(w1yRe)} + j·{fv(w1yIm)}
                </div>
                <div style={{fontSize:9,color:K.muted,marginTop:3}}>w_y/w_x = j·ωd·d/b</div>
              </div>
            </div>
            <div style={{marginTop:8,padding:"6px 8px",background:K.bg,borderRadius:5,
              fontSize:10,color:K.muted,lineHeight:1.6}}>
              Residue purely imaginary iff v_y·w_x product is purely imaginary.<br/>
              Im(v_y)·Re(w_x) = {fv(v1yIm*w1xRe)} → R₁ = j·{fv(R1im)}
            </div>
          </>) : (
            <div style={{color:K.muted,fontSize:11}}>Real poles — eigenvectors are real vectors. Increase b to get complex pair.</div>
          )}
        </Sec>

        {/* ── Residues ── */}
        <Sec title="Residues — Partial Fraction Expansion">
          <div style={{background:K.bg,borderRadius:6,padding:"10px 12px",fontSize:11,lineHeight:2,color:K.muted}}>
            H_y(s) = <span style={{color:K.blue}}>R₁/(s−λ₁)</span> + <span style={{color:K.blue}}>R₂/(s−λ₂)</span> + <span style={{color:K.green}}>R₃/(s−λ₃)</span>
          </div>
          <Row label="R₁ = n₀/(λ₁−λ₂)"
            value={complex ? `j·${fv(R1im)}` : "real"}
            color={K.blue} sub={complex?"purely imaginary — input drives sin, output reads cos":"real residues for overdamped system"}/>
          <Row label="R₂ = conj(R₁)"
            value={complex ? `−j·${fv(R1im)}` : "real"}
            color={K.blue}/>
          <Row label="R₃ = n₀/((λ₃−λ₁)(λ₃−λ₂))" value="0"
            color={K.green} sub="zero because B[z-row]=0 → z uncontrollable"/>
          <Row label="2·|R₁| = n₀/ωd" value={complex?fv(Math.abs(n0)/wd):"—"} color={K.amber}/>
        </Sec>

        {/* ── Controllability ── */}
        <Sec title="Controllability  Mc = [ B | AB | A²B ]">
          <MatGrid label="Mc  (3×3)" data={Mc}/>
          <Row label="rank(Mc)" value={`${rankMc} / 3`} color={rankMc<3?K.red:K.green}
            sub="z-row is identically 0 → z uncontrollable for all μ"/>
          <Row label="Uncontrollable mode" value={`λ₃ = ${f3(p3)}`} color={K.green}
            sub="u enters only through x equation — cannot excite z directly"/>
          <Row label="2×2 sub-system" value="fully controllable" color={K.green}
            sub="det([B₂|A₂B₂]) ≠ 0"/>
        </Sec>

        {/* ── Observability ── */}
        <Sec title="Observability  Oc = [ C ; CA ; CA² ]  (y-output)">
          <MatGrid label="Oc  (first 3 rows)" data={Oc}/>
          <Row label="rank(Oc) at μ=0"
            value="2 / 3"
            color={K.amber} sub="z unobservable when μ=0 (column 3 = 0)"/>
          <Row label="rank(Oc) at μ>0"
            value={mu>0?"3 / 3 (z now observable)":"2 / 3 (z still unobservable)"}
            color={mu>0?K.green:K.amber}/>
          <Row label="μ=0 unobservable mode" value={`λ₃ = ${f3(p3)}`} color={K.green}
            sub="z decoupled → never appears in y output"/>
          <Row label="μ>0 z observability" value={mu>0?"✓ driven by r²=x²+y²":"✗ requires μ>0"}
            color={mu>0?K.green:K.muted}/>
        </Sec>

        {/* ── Eigenvalue Sensitivity ── */}
        <Sec title="Eigenvalue Sensitivity  |∂λ/∂π|">
          <div style={{fontSize:10.5,color:K.muted,marginBottom:8}}>
            How much do eigenvalues shift per unit change in each parameter?
          </div>
          {[["a",K.red],["b",K.amber],["c",K.green],["d",K.blue],["e",K.purple],["f",K.orange]].map(([k,col])=>{
            const s = sens[k] || 0;
            const barW = Math.min(s / (Math.max(...Object.values(sens))||1) * 140, 140);
            return(
              <div key={k} style={{display:"flex",alignItems:"center",gap:8,padding:"3px 0",
                borderBottom:`1px solid ${K.border}`}}>
                <span style={{color:col,fontWeight:700,fontSize:14,width:14}}>{k}</span>
                <div style={{flex:1,height:10,background:K.bg,borderRadius:3,overflow:"hidden"}}>
                  <div style={{width:barW,height:"100%",background:col,borderRadius:3,opacity:0.7}}/>
                </div>
                <span style={{color:K.text,fontSize:10.5,fontVariantNumeric:"tabular-nums",
                  width:70,textAlign:"right"}}>{s.toFixed(4)}</span>
                <span style={{color:K.muted,fontSize:9,width:100}}>
                  {k==="a"?"∂Re(λ)/∂a":k==="b"?"∂Im(λ)/∂b":k==="c"?"∂λ₃/∂c":
                   k==="d"?"∂Re(λ)/∂d":k==="e"?"∂λ₃/∂e":"∂Re(λ)/∂f"}
                </span>
              </div>
            );
          })}
          <div style={{marginTop:8,fontSize:10,color:K.muted,lineHeight:1.7}}>
            <span style={{color:K.teal}}>μ-effect: </span>
            sens(a) = |μ−1|·(1/f+1/d)/2 — <strong style={{color:K.white}}>goes to 0 at μ=1</strong> (Hopf), maximum when μ=0 or large.
          </div>
        </Sec>

        {/* ── Gramians & H2 ── */}
        <Sec title="Gramians  (2×2 controllable subsystem)">
          {stable ? (<>
            <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:10,marginBottom:10}}>
              <MatGrid label="Wc  (controllability)" data={Wc.map(r=>r.map(fv))} color={K.blue}/>
              <MatGrid label="Wo  (observability)"   data={Wo.map(r=>r.map(fv))} color={K.purple}/>
            </div>
            <Row label="‖H_y‖₂² = n₀²/(2a₁a₀)" value={H2sq.toFixed(6)} color={K.green}/>
            <Row label="‖H_y‖₂ (Parseval)"       value={Math.sqrt(H2sq).toFixed(6)} color={K.green}/>
            <Row label="min energy to reach [1,0]" value={Math.abs(Wc[0][0])>1e-10?(Wc[1][1]/(Wc[0][0]*Wc[1][1]-Wc[0][1]*Wc[1][0])).toFixed(4):"—"} color={K.blue} sub="Wc⁻¹[0,0]"/>
            <Row label="min energy to reach [0,1]" value={Math.abs(Wc[0][0])>1e-10?(Wc[0][0]/(Wc[0][0]*Wc[1][1]-Wc[0][1]*Wc[1][0])).toFixed(4):"—"} color={K.blue} sub="Wc⁻¹[1,1]"/>
          </>) : (
            <div style={{color:K.red,fontSize:11}}>Origin unstable (μ&gt;1) — Gramians undefined. Reduce μ below 1.</div>
          )}
        </Sec>

        {/* ── PBH Test ── */}
        <Sec title="PBH Test  — Uncontrollable / Unobservable λ₃" wide>
          <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:14}}>
            <div>
              <div style={{fontSize:10,color:K.blue,marginBottom:6,fontWeight:700}}>PBH Controllability: rank[λ₃I−A | B] &lt; 3</div>
              <MatGrid label="" data={[
                [fv(p3-ae/f), fv(-b/f),    fv(0), fv(1/f)],
                [fv(b/d),     fv(p3-ae/d), fv(0), fv(0)  ],
                [fv(0),       fv(0),        fv(0), fv(0)  ],
              ]}/>
              <div style={{padding:"5px 7px",background:K.bg,borderRadius:4,fontSize:10,color:K.red,marginTop:5}}>
                Row 3 = [0,0,0,0] → rank = 2 &lt; 3 → λ₃ uncontrollable ✓
              </div>
            </div>
            <div>
              <div style={{fontSize:10,color:K.purple,marginBottom:6,fontWeight:700}}>PBH Observability: rank[λ₃I−A; C_y] &lt; 3</div>
              <MatGrid label="" data={[
                [fv(p3-ae/f), fv(-b/f),    fv(0)],
                [fv(b/d),     fv(p3-ae/d), fv(0)],
                [fv(0),       fv(1),        fv(0)],
                [fv(0),       fv(b),        fv(0)],
              ]}/>
              <div style={{padding:"5px 7px",background:K.bg,borderRadius:4,fontSize:10,color:mu>0?K.amber:K.red,marginTop:5}}>
                {mu===0
                  ? "Column 3 = 0 → rank = 2 < 3 → λ₃ unobservable at μ=0 ✓"
                  : "Column 3 ≠ 0 for μ>0 → rank = 3 → λ₃ observable ✓"}
              </div>
            </div>
          </div>
        </Sec>

        {/* ── Minimal Realization ── */}
        <Sec title="Minimal Realization  (μ=0: 2nd order  ·  μ>0: 3rd order)" wide>
          <div style={{display:"grid",gridTemplateColumns:"1fr 1fr 1fr",gap:12}}>
            <div>
              <MatGrid label="A_min" data={[[fv(ae/f),fv(b/f)],[fv(-b/d),fv(ae/d)]]}
                color={hopf?K.red:K.blue}/>
              <div style={{fontSize:9,color:K.muted,marginTop:3}}>2×2 (always)</div>
            </div>
            <div>
              <MatGrid label="B_min" data={[[fv(1/f)],[fv(0)]]}/>
              <MatGrid label="C_min" data={[[fv(0),fv(1)],[fv(0),fv(b)],[fv(1),fv(0)]]}
                color={K.amber}/>
            </div>
            <div style={{background:K.bg,borderRadius:6,padding:"10px 12px",fontSize:11,lineHeight:1.9}}>
              <div style={{color:K.amber,fontSize:9,letterSpacing:"0.1em",
                textTransform:"uppercase",marginBottom:5}}>Kalman Decomposition</div>
              <div style={{color:K.muted}}>
                μ=0:<br/>
                &nbsp;Ctrl+Obs: <span style={{color:K.green}}>x, y (n=2)</span><br/>
                &nbsp;Unctrl+Unobs: <span style={{color:K.muted}}>z (n=1)</span><br/>
                μ&gt;0:<br/>
                &nbsp;z now observable<br/>
                &nbsp;Minimal order: <span style={{color:K.blue}}>{mu>0?"3":"2"}</span>
              </div>
            </div>
          </div>
          <div style={{marginTop:10,padding:"7px 10px",background:K.bg,borderRadius:5,
            fontSize:10.5,color:K.muted,lineHeight:1.7}}>
            <span style={{color:K.amber}}>Verification: </span>
            H_y(s)|_full = H_y(s)|_min = <span style={{color:K.green}}>{n0.toFixed(4)}</span>
            &nbsp;/ (s² {fp2(a1)}s {fp2(a0)}) — identical for both orders.
            The z-state adds observability for μ&gt;0 but does not change H_y or H_x.
          </div>
        </Sec>

        {/* ── Real Modal Form ── */}
        <Sec title="Real Modal  (Block-Diagonal) Representation">
          {complex ? (<>
            <div style={{fontSize:10.5,color:K.muted,marginBottom:8,lineHeight:1.7}}>
              Transform x=T·q where T=[Re(v₁), Im(v₁), e₃]. Decouples into oscillator block + scalar z.
            </div>
            <div style={{background:K.bg,borderRadius:5,padding:"8px 10px",fontFamily:"monospace",
              fontSize:10.5,color:K.text,lineHeight:1.9}}>
              A_r = [[ {fv(sigma)},  {fv(-wd)},   0 ],<br/>
              &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[ {fv(wd)},  {fv(sigma)},  0 ],<br/>
              &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[ 0,          0,         {fv(p3)} ]]
            </div>
            <div style={{marginTop:8,fontSize:10.5,color:K.muted,lineHeight:1.7}}>
              B_r[2] = −b/(f·ωd·d) = <span style={{color:K.green}}>{fv(-b/(f*(wd||1)*d))}</span>
              &nbsp;— only imaginary (sin) coordinate is excited.<br/>
              C_r row y = [1, 0, 0] — only real (cos) coordinate appears in output.<br/>
              <span style={{color:K.teal}}>Same insight as linear page: input drives sin, output reads cos → purely imaginary residues.</span>
            </div>
          </>) : (
            <div style={{color:K.muted,fontSize:11}}>Real poles at current μ — no oscillator block. Increase b or decrease μ·a to get complex pair.</div>
          )}
        </Sec>

        {/* ── Modal IC Decomposition ── */}
        <Sec title="Modal Decomposition  x₀ = [1, 0, 0.5]">
          {complex ? (<>
            <Row label="α₁ = j·b/(2·ωd·d)" value={`j·${fv(b/(2*wd*d))}`} color={K.blue}
              sub="coefficient on v₁ (complex eigenvector)"/>
            <Row label="α₂ = conj(α₁)"    value={`−j·${fv(b/(2*wd*d))}`} color={K.blue}/>
            <Row label="α₃ = 0.5"          value="0.5000"   color={K.green}
              sub="z-component of x₀"/>
            <div style={{marginTop:8,padding:"7px",background:K.bg,borderRadius:5,fontSize:10.5,color:K.muted,lineHeight:1.8}}>
              y(t) = <span style={{color:K.green}}>{fv(-b/(wd*d))}</span>·e<sup style={{fontSize:9}}>{f3(sigma)}t</sup>·sin({f3(wd)}t)<br/>
              x(t) = e<sup style={{fontSize:9}}>{f3(sigma)}t</sup>·[cos({f3(wd)}t) + {fv(-sigma/(wd||1))}·sin({f3(wd)}t)]<br/>
              z(t) = 0.5·e<sup style={{fontSize:9}}>{f3(p3)}t</sup>&nbsp; (decoupled)
            </div>
          </>) : (
            <div style={{color:K.muted,fontSize:11}}>Real poles — modal coefficients are real scalars.</div>
          )}
        </Sec>

        {/* ── Limit Cycle Analysis ── */}
        <Sec title="Limit Cycle Analysis  (μ > 1)">
          {hopf ? (<>
            <div style={{fontSize:10.5,color:K.muted,marginBottom:8,lineHeight:1.8}}>
              Polar dynamics (f=d): ṙ = r·a·(μ−1−μr²)/f<br/>
              Fixed points: r=0 (unstable) and r_LC=√((μ−1)/μ)
            </div>
            <Row label="r_LC = √((μ−1)/μ)"  value={f3(lcR)} color={K.teal} sub="analytical (f=d)"/>
            <Row label="z_LC = μ−1"          value={f3(lcZ)} color={K.amber} sub="z tracks r² energy on limit cycle"/>
            <Row label="ωH = b/√(df)"        value={f3(b/Math.sqrt(d*f))+" r/s"} color={K.green}/>
            <Row label="Radial eigenvalue"    value={fv(-2*ae/f)} color={K.green}
              sub="−2a(μ−1)/f < 0 → LC is attracting"/>
          </>) : (
            <div style={{color:K.muted,fontSize:11,lineHeight:1.8}}>
              No limit cycle (μ≤1).<br/>
              <span style={{color:K.amber}}>Hopf at μ=1,  ωH = {f3(b/Math.sqrt(d*f))} r/s</span>
            </div>
          )}
        </Sec>

        {/* ── z-State ── */}
        <Sec title="z-State Interpretation" col={K.green}>
          <div style={{fontSize:10.5,color:K.muted,lineHeight:1.8}}>
            e·ż = −c·z + μ·c·(x²+y²)<br/>
            Steady state: z_ss = μ·r²
          </div>
          <Row label="z observable?"         value={mu>0?"Yes (μ>0)":"No (μ=0)"} color={mu>0?K.green:K.muted}/>
          <Row label="z controllable?"        value="No" color={K.muted} sub="B[z-row]=0 always"/>
          <Row label="z_ss (current μ, r_LC)" value={hopf?f3(lcZ):"→ 0"} color={K.green}/>
        </Sec>

        {/* ── Complete Summary ── */}
        <Sec title="Complete Analysis Summary" wide>
          <table style={{width:"100%",borderCollapse:"collapse",fontSize:11}}>
            <thead><tr>
              {["Analysis","Result","Value/Note"].map(h=>(
                <th key={h} style={{padding:"5px 10px",textAlign:"left",color:K.amber,
                  fontSize:9,letterSpacing:"0.1em",textTransform:"uppercase",
                  borderBottom:`1px solid ${K.border}`,fontWeight:400}}>{h}</th>
              ))}
            </tr></thead>
            <tbody>
              {[
                ["System order",         "n=3 (min: "+(mu>0?"3":"2")+")",      "Minimal order increases at μ>0"],
                ["Stability",            stable?"Asymp. stable":"UNSTABLE",    stable?"All Re(λ)<0":"Re(λ₁,₂)>0 for μ>1"],
                ["λ₁,₂",               fmtPole(poles[0]),                     complex?"Complex conjugate pair":"Real (overdamped)"],
                ["λ₃",                  f3(p3),                               "Autonomous z-mode = −c/e"],
                ["ωₙ",                  f3(wn)+" r/s",                        "√(a₀) from linearised char. poly"],
                ["ζ",                   f3(zeta),                             zeta<0?"unstable":zeta<1?"underdamped":"overdamped"],
                ["H_y DC gain",         f3(dc),                               "−b/(ae²+b²) = n₀/a₀"],
                ["H_x DC gain",         f3(dcX),                              "a(μ−1)/(ae²+b²); =0 at μ=1"],
                ["H_x zero",            f3(-ae/d)+" (moves with μ)",          "Enters RHP at μ=1"],
                ["‖H_y‖₂",             stable?Math.sqrt(H2sq).toFixed(6):"—","Valid only for μ<1"],
                ["Controllability",     "rank=2/3",                           "z uncontrollable (all μ)"],
                ["Observability",       mu>0?"rank=3/3":"rank=2/3",           mu>0?"z observable (μ>0)":"z unobservable (μ=0)"],
                ["Minimal order",       mu>0?"3":"2",                         mu>0?"z contributes for μ>0":"z trivially decoupled"],
                ["Hopf bifurcation",    "μ=1",                                `ωH = ${f3(b/Math.sqrt(d*f))} r/s`],
                ["Limit cycle",         hopf?`r_LC = ${f3(lcR)}, z_LC = ${f3(lcZ)}`:"none",  "f=d analytical formula"],
                ["EKF needed?",         mu>1?"Yes (μ>1)":"No",               "Standard KF only valid near origin for μ>1"],
              ].map(([analysis,result,note],i)=>(
                <tr key={i} style={{borderBottom:`1px solid ${K.border}`}}>
                  <td style={{padding:"5px 10px",color:K.amber,fontSize:10.5,fontWeight:600}}>{analysis}</td>
                  <td style={{padding:"5px 10px",color:K.text,fontVariantNumeric:"tabular-nums",fontSize:10.5}}>{result}</td>
                  <td style={{padding:"5px 10px",color:K.muted,fontSize:10}}>{note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Sec>

        {/* ── Parameter Influence Map ── */}
        <Sec title="Parameter Influence Map" wide>
          <table style={{width:"100%",borderCollapse:"collapse",fontSize:11}}>
            <thead><tr>
              {["Param","Value","Affects λ₁,₂?","Mechanism","Affects λ₃?","Affects Hopf?"].map(h=>(
                <th key={h} style={{padding:"4px 10px",textAlign:"left",color:K.amber,
                  fontSize:9,letterSpacing:"0.1em",textTransform:"uppercase",
                  borderBottom:`1px solid ${K.border}`,fontWeight:400}}>{h}</th>
              ))}
            </tr></thead>
            <tbody>
              {[
                {k:"a",col:K.red,   val:a.toFixed(2),aff1:"Yes",mech1:"shifts Re(λ) via a(μ−1)/f,d",  aff3:"No", hopf:"Yes — μ·a sets limit cycle growth rate"},
                {k:"b",col:K.amber, val:b.toFixed(2),aff1:"Yes",mech1:"sets Im(λ)=ωd, ωH=b/√(df)",   aff3:"No", hopf:"Yes — ωH∝b"},
                {k:"c",col:K.green, val:c.toFixed(2),aff1:"No", mech1:"decoupled x-y block",           aff3:"Yes",hopf:"No"},
                {k:"d",col:K.blue,  val:d.toFixed(2),aff1:"Yes",mech1:"scales a/d, b/d terms",        aff3:"No", hopf:"Yes — ωH∝1/√d"},
                {k:"e",col:K.purple,val:e.toFixed(2),aff1:"No", mech1:"decoupled x-y block",           aff3:"Yes",hopf:"No"},
                {k:"f",col:K.orange,val:f.toFixed(2),aff1:"Yes",mech1:"scales a/f, b/f terms",        aff3:"No", hopf:"Yes — ωH∝1/√f"},
                {k:"μ",col:K.teal,  val:mu.toFixed(2),aff1:"Yes",mech1:"diagonal shifts: a(μ−1)→ Re(λ) sign flip at μ=1",aff3:"Yes",hopf:"Yes — μ IS the bifurcation parameter"},
              ].map(({k,col,val,aff1,mech1,aff3,hopf:h})=>(
                <tr key={k} style={{borderBottom:`1px solid ${K.border}`}}>
                  <td style={{padding:"4px 10px",color:col,fontWeight:700,fontSize:14}}>{k}</td>
                  <td style={{padding:"4px 10px",color:K.text,fontVariantNumeric:"tabular-nums"}}>{val}</td>
                  <td style={{padding:"4px 10px",color:aff1==="Yes"?K.blue:K.muted}}>{aff1}</td>
                  <td style={{padding:"4px 10px",color:K.muted,fontSize:10}}>{mech1}</td>
                  <td style={{padding:"4px 10px",color:aff3==="Yes"?K.green:K.muted}}>{aff3}</td>
                  <td style={{padding:"4px 10px",color:K.teal,fontSize:10}}>{h}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div style={{marginTop:8,padding:"7px 10px",background:K.bg,borderRadius:5,fontSize:10.5,color:K.muted,lineHeight:1.7}}>
            <span style={{color:K.teal}}>Key nonlinear insight: </span>
            μ is the only parameter that crosses a qualitative boundary (Hopf at μ=1).
            All other parameters change quantitative properties (frequencies, damping) but not the system's topological behaviour.
            Setting μ=0 recovers the exact original linear model for any values of a,b,c,d,e,f.
          </div>
        </Sec>

        {/* ── Comparison Table ── */}
        <Sec title="Comparison: Linear vs Nonlinear" wide>
          <table style={{width:"100%",borderCollapse:"collapse",fontSize:11}}>
            <thead><tr>
              {["Property","Linear (μ=0)","Nonlinear (current μ)","Changes with μ?"].map(h=>(
                <th key={h} style={{padding:"4px 8px",textAlign:"left",color:K.amber,fontSize:8.5,
                  letterSpacing:"0.1em",textTransform:"uppercase",
                  borderBottom:`1px solid ${K.border}`,fontWeight:400}}>{h}</th>
              ))}
            </tr></thead>
            <tbody>
              {[
                ["Origin stability", "asymp. stable",        stable?"stable":"UNSTABLE",         "Yes — unstable for μ>1"],
                ["Attractor",        "origin only",           hopf?"limit cycle":"origin",        "Yes — LC appears at μ=1"],
                ["z coupling",       "none (decoupled)",      mu>0?"driven by r²":"none",         "Yes"],
                ["z observable",     "no",                    mu>0?"yes":"no",                    "Yes"],
                ["Minimal order",    "2",                     mu>0?"3":"2",                       "Yes"],
                ["Char poly denom",  `s²+${f3(-2*Math.min(0,a/2*(1/f+1/d)))}s+${f3((a*a+b*b)/(d*f))}`,
                                     `s²${fp2(a1)}s${fp2(a0)}`,                                  "Yes — a₁ sign flips"],
                ["λ₁,₂ real part",  f3(-a*(1/f+1/d)/2),     f3(sigma),                         "Yes — σ=a(μ−1)(d+f)/(2df)"],
                ["H_x zero",        f3(-a/d),                f3(-ae/d),                         "Yes — crosses 0 at μ=1"],
                ["H₂ norm",          Math.sqrt((n0*n0)/(2*(-2*a*(d+f)/(2*d*f))*((a*a+b*b)/(d*f)))||0).toFixed(4),
                                     stable?Math.sqrt(H2sq).toFixed(4):"undefined",               "Yes"],
              ].map(([p,l,n,ch],i)=>(
                <tr key={i} style={{borderBottom:`1px solid ${K.border}`}}>
                  <td style={{padding:"4px 8px",color:K.amber,fontSize:10.5}}>{p}</td>
                  <td style={{padding:"4px 8px",color:K.muted,fontSize:10}}>{l}</td>
                  <td style={{padding:"4px 8px",color:K.text,fontSize:10}}>{n}</td>
                  <td style={{padding:"4px 8px",color:K.teal,fontSize:9.5}}>{ch}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Sec>

      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  BODE PLOT (μ-dependent, H_y + H_x, with data table)
// ═══════════════════════════════════════════════════════════════════
function BodeTabNL({ bode, bode0, sys, params }) {
  const W=880, H=390;
  const ml=56, mr=22, mt=18, mb=26;
  const mid=mt+(H-mt-mb)/2, magB=mid-8, phT=mid+8;

  const Xlw=lw=>lin(lw,-2,2,ml,W-mr);
  const Ymag=db=>lin(db,40,-90,mt,magB);
  const Yph=ph=>lin(ph,200,-200,phT,H-mb);

  const mPath  = svgPath(bode, d=>Xlw(d.lw),d=>Ymag(d.db),  [mt-2,magB+2]);
  const pPath  = svgPath(bode, d=>Xlw(d.lw),d=>Yph(d.ph),   [phT-2,H-mb+2]);
  const mXPath = svgPath(bode, d=>Xlw(d.lw),d=>Ymag(d.dbX), [mt-2,magB+2]);
  const pXPath = svgPath(bode, d=>Xlw(d.lw),d=>Yph(d.phX),  [phT-2,H-mb+2]);
  const m0Path = svgPath(bode0,d=>Xlw(d.lw),d=>Ymag(d.db),  [mt-2,magB+2]);
  const wnX    = sys.wn>0 ? Xlw(Math.log10(sys.wn)) : null;
  const zeroFreq = Math.abs(sys.nx1)>1e-12 ? Math.abs(sys.nx0/sys.nx1) : 0;
  const zeroX  = zeroFreq>0 ? Xlw(Math.log10(zeroFreq)) : null;

  const fTicks=[{lw:-2,w:".01"},{lw:-1,w:".1"},{lw:0,w:"1"},{lw:1,w:"10"},{lw:2,w:"100"}];
  const dbTicks=[-80,-60,-40,-20,0,20,40];
  const phTicks=[-180,-90,0,90,180];

  // Data table
  const tableFreqs=[0.01,0.1,0.25,0.5,sys.wn,1.0,1.5,2.0,5.0,10.0];
  const tableData=tableFreqs.map(w=>{
    const Hy2=Hjw(w,sys),my=Math.hypot(Hy2.re,Hy2.im);
    const Hx2=HxJw(w,sys),mx=Math.hypot(Hx2.re,Hx2.im);
    return{wLabel:w===sys.wn?"ωₙ "+w.toFixed(4):w.toFixed(4),
      mag:my.toFixed(5),db:(20*Math.log10(my)).toFixed(3),
      ph:(Math.atan2(Hy2.im,Hy2.re)*180/Math.PI).toFixed(2),
      magX:mx.toFixed(5),dbX:(20*Math.log10(mx)).toFixed(3),
      phX:(Math.atan2(Hx2.im,Hx2.re)*180/Math.PI).toFixed(2)};
  });

  const hyCurveCol = sys.stable ? K.blue : K.red;

  return(
    <div style={{width:"100%",height:"100%",display:"flex",flexDirection:"column"}}>
    <svg viewBox={`0 0 ${W} ${H}`} style={{width:"100%",flex:1,minHeight:0,display:"block"}}>
      {fTicks.map(({lw})=><line key={lw} x1={Xlw(lw)} y1={mt} x2={Xlw(lw)} y2={H-mb} stroke={K.grid} strokeWidth={0.8}/>)}
      {dbTicks.map(db=>{const y=Ymag(db);return y>=mt&&y<=magB?(<g key={db}>
        <line x1={ml} y1={y} x2={W-mr} y2={y} stroke={db===0?K.dim:K.grid}
          strokeWidth={db===0?1.2:0.8} strokeDasharray={db===0?"5,3":""}/>
        <text x={ml-5} y={y+3.5} textAnchor="end" fill={K.muted} fontSize={9}>{db}</text>
      </g>):null;})}
      {phTicks.map(ph=>{const y=Yph(ph);return y>=phT&&y<=H-mb?(<g key={ph}>
        <line x1={ml} y1={y} x2={W-mr} y2={y} stroke={K.grid} strokeWidth={0.8}/>
        <text x={ml-5} y={y+3.5} textAnchor="end" fill={K.muted} fontSize={9}>{ph}°</text>
      </g>):null;})}
      <line x1={ml} y1={mid} x2={W-mr} y2={mid} stroke={K.border} strokeWidth={1.5}/>

      {/* ωₙ marker */}
      {wnX&&wnX>ml&&wnX<W-mr&&(<g>
        <line x1={wnX} y1={mt} x2={wnX} y2={H-mb} stroke={K.amber} strokeWidth={1.2} strokeDasharray="5,3" opacity={0.65}/>
        <text x={wnX+4} y={mt+12} fill={K.amber} fontSize={8.5}>ωₙ={f3(sys.wn)}</text>
      </g>)}
      {/* H_x zero marker */}
      {zeroX&&zeroX>ml&&zeroX<W-mr&&zeroFreq>0&&(<g>
        <line x1={zeroX} y1={mt} x2={zeroX} y2={magB} stroke={K.teal} strokeWidth={1} strokeDasharray="3,3" opacity={0.5}/>
        <text x={zeroX+3} y={magB-4} fill={K.teal} fontSize={8}>zero={f3(zeroFreq)}</text>
      </g>)}

      {/* μ=0 reference */}
      {m0Path&&<path d={m0Path} fill="none" stroke={K.muted} strokeWidth={1.5} strokeDasharray="5,3" opacity={0.45}/>}
      {/* H_y curves */}
      {mPath&&<path d={mPath}  fill="none" stroke={hyCurveCol} strokeWidth={2.5}/>}
      {pPath&&<path d={pPath}  fill="none" stroke={K.amber} strokeWidth={2.5}/>}
      {/* H_x curves */}
      {mXPath&&<path d={mXPath} fill="none" stroke={K.teal} strokeWidth={2.5} strokeDasharray="9,4" strokeLinecap="round"/>}
      {pXPath&&<path d={pXPath} fill="none" stroke={K.orange} strokeWidth={2.5} strokeDasharray="9,4" strokeLinecap="round"/>}

      {/* DC dots */}
      {(()=>{const y=Ymag(20*Math.log10(Math.abs(sys.dc)));return y>=mt&&y<=magB?(
        <g><circle cx={ml+8} cy={y} r={5} fill={hyCurveCol}/>
          <text x={ml+17} y={y+4} fill={hyCurveCol} fontSize={9}>H_y(0)={f3(sys.dc)}</text></g>
      ):null;})()}
      {(()=>{const y=Ymag(20*Math.log10(Math.abs(sys.dcX||0.001)));return y>=mt&&y<=magB?(
        <g><circle cx={ml+8} cy={y} r={4} fill={K.teal}/>
          <text x={ml+17} y={y+4} fill={K.teal} fontSize={9}>H_x(0)={f3(sys.dcX)}</text></g>
      ):null;})()}

      {/* Stability warning */}
      {!sys.stable&&<text x={(ml+W-mr)/2} y={mid-2} textAnchor="middle" fill={K.red} fontSize={9}>
        ⚠ μ&gt;1 origin unstable — linearisation invalid for large amplitudes
      </text>}

      {fTicks.map(({lw,w})=><text key={lw} x={Xlw(lw)} y={H-mb+14} textAnchor="middle" fill={K.muted} fontSize={9.5}>{w}</text>)}
      <text x={(ml+W-mr)/2} y={H-4} textAnchor="middle" fill={K.muted} fontSize={9.5}>ω (rad/s)</text>
      <text x={12} y={(mt+magB)/2} fill={hyCurveCol} fontSize={9}
        transform={`rotate(-90,12,${(mt+magB)/2})`} textAnchor="middle">Magnitude (dB)</text>
      <text x={12} y={(phT+H-mb)/2} fill={K.amber} fontSize={9}
        transform={`rotate(-90,12,${(phT+H-mb)/2})`} textAnchor="middle">Phase (°)</text>
      <text x={ml+8} y={mt+14} fill={hyCurveCol} fontSize={10} fontWeight="bold">Magnitude</text>
      <text x={ml+8} y={phT+15} fill={K.amber} fontSize={10} fontWeight="bold">Phase</text>

      {/* Legend */}
      <line x1={W-mr-200} y1={mt+10} x2={W-mr-185} y2={mt+10} stroke={K.muted} strokeWidth={1.5} strokeDasharray="5,3" opacity={0.5}/>
      <text x={W-mr-180} y={mt+14} fill={K.muted} fontSize={8.5}>μ=0 reference</text>
      <line x1={W-mr-200} y1={mt+24} x2={W-mr-185} y2={mt+24} stroke={hyCurveCol} strokeWidth={2.5}/>
      <text x={W-mr-180} y={mt+28} fill={hyCurveCol} fontSize={8.5}>|H_y|  μ={params.mu.toFixed(2)}</text>
      <line x1={W-mr-200} y1={mt+38} x2={W-mr-185} y2={mt+38} stroke={K.teal} strokeWidth={2.5} strokeDasharray="8,3"/>
      <text x={W-mr-180} y={mt+42} fill={K.teal} fontSize={8.5}>|H_x|  μ={params.mu.toFixed(2)}</text>
      <line x1={W-mr-200} y1={phT+10} x2={W-mr-185} y2={phT+10} stroke={K.amber} strokeWidth={2.5}/>
      <text x={W-mr-180} y={phT+14} fill={K.amber} fontSize={8.5}>∠H_y</text>
      <line x1={W-mr-200} y1={phT+24} x2={W-mr-185} y2={phT+24} stroke={K.orange} strokeWidth={2.5} strokeDasharray="8,3"/>
      <text x={W-mr-180} y={phT+28} fill={K.orange} fontSize={8.5}>∠H_x</text>
    </svg>

    {/* Frequency response table */}
    <div style={{overflowX:"auto",flexShrink:0,borderTop:`1px solid ${K.border}`,background:K.bg,padding:"0 4px"}}>
      <table style={{width:"100%",borderCollapse:"collapse",fontFamily:"inherit",fontSize:10.5}}>
        <thead><tr style={{background:K.card}}>
          {["ω (rad/s)","|H_y|","H_y dB","∠H_y","|H_x|","H_x dB","∠H_x"].map(h=>(
            <th key={h} style={{padding:"3px 10px",textAlign:"left",color:K.amber,fontSize:8.5,
              letterSpacing:"0.08em",textTransform:"uppercase",
              borderBottom:`1px solid ${K.border}`,fontWeight:400,whiteSpace:"nowrap"}}>{h}</th>
          ))}
        </tr></thead>
        <tbody>
          {tableData.map((r,i)=>(
            <tr key={i} style={{borderBottom:`1px solid ${K.border}`}}>
              <td style={{padding:"3px 10px",color:K.amber,fontVariantNumeric:"tabular-nums",fontSize:10,whiteSpace:"nowrap"}}>{r.wLabel}</td>
              <td style={{padding:"3px 10px",color:hyCurveCol,fontVariantNumeric:"tabular-nums",fontSize:10}}>{r.mag}</td>
              <td style={{padding:"3px 10px",color:K.text,fontVariantNumeric:"tabular-nums",fontSize:10}}>{r.db}</td>
              <td style={{padding:"3px 10px",color:K.muted,fontVariantNumeric:"tabular-nums",fontSize:10}}>{r.ph}°</td>
              <td style={{padding:"3px 10px",color:K.teal,fontVariantNumeric:"tabular-nums",fontSize:10}}>{r.magX}</td>
              <td style={{padding:"3px 10px",color:K.text,fontVariantNumeric:"tabular-nums",fontSize:10}}>{r.dbX}</td>
              <td style={{padding:"3px 10px",color:K.muted,fontVariantNumeric:"tabular-nums",fontSize:10}}>{r.phX}°</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  NYQUIST  (H_y + H_x, with μ=0 reference)
// ═══════════════════════════════════════════════════════════════════
function NyqTabNL({ nyq, nyq0, sys, params }) {
  const W=880, H=500;
  const ml=62, mr=22, mt=24, mb=30;
  const iW=W-ml-mr, iH=H-mt-mb;

  const allRe=nyq.flatMap(p=>[p.Hy.re,p.Hx.re]).filter(isFinite);
  const allIm=nyq.flatMap(p=>[Math.abs(p.Hy.im),Math.abs(p.Hx.im)]).filter(isFinite);
  const rSpan=Math.max(Math.abs(sys.dc)*1.5,Math.abs(sys.dcX||0.1)*1.5,
    Math.max(...allRe.map(Math.abs))*1.25,0.6);
  const iSpan=Math.max(Math.max(...allIm)*1.5,rSpan*0.4,0.2);

  const ox=ml+iW*0.55, oy=mt+iH/2;
  const sc=Math.min(iW/(rSpan*2.4),iH/(iSpan*2.4));
  const Px=re=>ox+re*sc, Py=im=>oy-im*sc;

  const posPathY=svgPath(nyq, d=>Px(d.Hy.re),d=>Py(d.Hy.im),  [mt-4,H-mb+4]);
  const negPathY=svgPath(nyq, d=>Px(d.Hy.re),d=>Py(-d.Hy.im), [mt-4,H-mb+4]);
  const posPathX=svgPath(nyq, d=>Px(d.Hx.re),d=>Py(d.Hx.im),  [mt-4,H-mb+4]);
  const negPathX=svgPath(nyq, d=>Px(d.Hx.re),d=>Py(-d.Hx.im), [mt-4,H-mb+4]);
  const ref0Path=svgPath(nyq0,d=>Px(d.Hy.re),d=>Py(d.Hy.im),  [mt-4,H-mb+4]);

  // Direction arrow on H_y positive branch
  const ai=Math.floor(nyq.length/5);
  const ap=nyq[ai], an=nyq[Math.min(ai+4,nyq.length-1)];
  let arrow=null;
  if(ap&&an){
    const ax=Px(an.Hy.re)-Px(ap.Hy.re), ay=Py(an.Hy.im)-Py(ap.Hy.im);
    const len=Math.hypot(ax,ay);
    if(len>0.5){
      const nx=ax/len*11, ny=ay/len*11;
      const mx=Px(ap.Hy.re), my=Py(ap.Hy.im);
      arrow=<polygon points={`${mx+nx},${my+ny} ${mx-ny*.5-nx*.7},${my+nx*.5-ny*.7} ${mx+ny*.5-nx*.7},${my-nx*.5-ny*.7}`} fill={sys.stable?K.blue:K.red}/>;
    }
  }

  const critX=Px(-1), critY=Py(0);
  const dcYX=Px(sys.dc), dcYY=Py(0);
  const dcXX=Px(sys.dcX||0), dcXY=Py(0);
  const stable=Math.abs(sys.dc)<1;

  const reStep=niceStep(rSpan/3), imStep=niceStep(iSpan/3);
  const reGrid=[], imGrid=[];
  for(let v=-rSpan*1.2;v<=rSpan*1.2;v+=reStep) reGrid.push(+v.toFixed(8));
  for(let v=-iSpan*1.2;v<=iSpan*1.2;v+=imStep) imGrid.push(+v.toFixed(8));

  const hyCurveCol=sys.stable?K.blue:K.red;

  return(
    <svg viewBox={`0 0 ${W} ${H}`} style={{width:"100%",height:"100%",display:"block"}}>
      {/* Grid */}
      {reGrid.map(v=>{const x=Px(v);return x>=ml&&x<=W-mr?<line key={v} x1={x} y1={mt} x2={x} y2={H-mb} stroke={K.grid} strokeWidth={0.8}/>:null;})}
      {imGrid.map(v=>{const y=Py(v);return y>=mt&&y<=H-mb?<line key={v} x1={ml} y1={y} x2={W-mr} y2={y} stroke={K.grid} strokeWidth={0.8}/>:null;})}
      <line x1={ml} y1={oy} x2={W-mr} y2={oy} stroke={K.muted} strokeWidth={1}/>
      <line x1={Px(0)} y1={mt} x2={Px(0)} y2={H-mb} stroke={K.muted} strokeWidth={1} strokeDasharray="4,3"/>

      {/* μ=0 reference (H_y only) */}
      {ref0Path&&<path d={ref0Path} fill="none" stroke={K.muted} strokeWidth={1.2} strokeDasharray="5,3" opacity={0.4}/>}

      {/* H_x curves */}
      {posPathX&&<path d={posPathX} fill="none" stroke={K.teal} strokeWidth={2}/>}
      {negPathX&&<path d={negPathX} fill="none" stroke={K.teal} strokeWidth={1.5} strokeDasharray="5,3" opacity={0.6}/>}
      {/* H_y curves */}
      {posPathY&&<path d={posPathY} fill="none" stroke={hyCurveCol} strokeWidth={2.5}/>}
      {negPathY&&<path d={negPathY} fill="none" stroke={hyCurveCol} strokeWidth={1.8} strokeDasharray="6,3" opacity={0.6}/>}
      {arrow}

      {/* Critical point */}
      {critX>=ml&&critX<=W-mr&&(<g>
        <circle cx={critX} cy={critY} r={8} fill="none" stroke={K.red} strokeWidth={2.2}/>
        <line x1={critX-5} y1={critY} x2={critX+5} y2={critY} stroke={K.red} strokeWidth={2.5}/>
        <text x={critX} y={critY-13} textAnchor="middle" fill={K.red} fontSize={11} fontWeight="bold">−1</text>
      </g>)}

      {/* ω=0 dots */}
      <circle cx={dcYX} cy={dcYY} r={6} fill={hyCurveCol}/>
      <text x={dcYX+10} y={dcYY-6} fill={hyCurveCol} fontSize={9.5}>H_y(0)={f3(sys.dc)}</text>
      <circle cx={dcXX} cy={dcXY} r={5} fill={K.teal}/>
      <text x={dcXX+9} y={dcXY+14} fill={K.teal} fontSize={9.5}>H_x(0)={f3(sys.dcX)}</text>

      {/* Stability badge */}
      <rect x={W-mr-200} y={mt+6} width={196} height={20} rx={5}
        fill={`${stable?K.green:K.red}18`} stroke={stable?K.green:K.red} strokeWidth={0.8}/>
      <text x={W-mr-102} y={mt+20} textAnchor="middle" fill={stable?K.green:K.red} fontSize={10}>
        {sys.stable?"PM=∞  GM=∞  (linearisation stable)":"⚠ μ>1 linearisation unstable"}
      </text>

      {/* Axis ticks */}
      {reGrid.filter(v=>Math.abs(v)>reStep*0.4).map(v=>{const x=Px(v);return x>=ml&&x<=W-mr?<text key={v} x={x} y={H-mb+16} textAnchor="middle" fill={K.muted} fontSize={9.5}>{v.toFixed(2)}</text>:null;})}
      {imGrid.filter(v=>Math.abs(v)>imStep*0.4).map(v=>{const y=Py(v);return y>=mt&&y<=H-mb?<text key={v} x={ml-6} y={y+3.5} textAnchor="end" fill={K.muted} fontSize={9.5}>{v.toFixed(2)}</text>:null;})}
      <text x={(ml+W-mr)/2} y={H-4} textAnchor="middle" fill={K.muted} fontSize={10}>Re  H(jω)</text>
      <text x={12} y={(mt+H-mb)/2} fill={K.muted} fontSize={10}
        transform={`rotate(-90,12,${(mt+H-mb)/2})`} textAnchor="middle">Im  H(jω)</text>

      {/* Legend */}
      <line x1={ml+10} y1={mt+12} x2={ml+28} y2={mt+12} stroke={K.muted} strokeWidth={1.2} strokeDasharray="5,3" opacity={0.5}/>
      <text x={ml+32} y={mt+16} fill={K.muted} fontSize={9}>H_y μ=0</text>
      <line x1={ml+10} y1={mt+26} x2={ml+28} y2={mt+26} stroke={hyCurveCol} strokeWidth={2.5}/>
      <text x={ml+32} y={mt+30} fill={hyCurveCol} fontSize={9}>H_y μ={params.mu.toFixed(2)}</text>
      <line x1={ml+10} y1={mt+40} x2={ml+28} y2={mt+40} stroke={K.teal} strokeWidth={2}/>
      <text x={ml+32} y={mt+44} fill={K.teal} fontSize={9}>H_x μ={params.mu.toFixed(2)}</text>
      <line x1={ml+10} y1={mt+54} x2={ml+28} y2={mt+54} stroke={hyCurveCol} strokeWidth={1.5} strokeDasharray="5,3" opacity={0.6}/>
      <text x={ml+32} y={mt+58} fill={K.muted} fontSize={9}>conjugate (ω&lt;0)</text>
    </svg>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  CONTROL  (LQR + Pole Placement on linearised 2×2 model)
// ═══════════════════════════════════════════════════════════════════
function ControlTabNL({ params, sys }) {
  const [sub, setSub] = useState("pp");
  const SUBS=[
    {id:"pp",   label:"Pole Placement", glyph:"⊕"},
    {id:"lqr",  label:"LQR",            glyph:"◎"},
    {id:"obs",  label:"Luenberger",     glyph:"◈"},
    {id:"kf",   label:"Kalman Filter",  glyph:"◇"},
    {id:"lqg",  label:"LQG + Sep.",     glyph:"◉"},
    {id:"stab", label:"Stability",      glyph:"⊡"},
    {id:"notes",label:"Notes",          glyph:"ℹ"},
  ];
  return(
    <div style={{height:"100%",display:"flex",flexDirection:"column"}}>
      <div style={{display:"flex",borderBottom:`1px solid ${K.border}`,
        background:K.surf,flexShrink:0}}>
        {SUBS.map(({id,label,glyph})=>{
          const on=sub===id;
          return(<button key={id} onClick={()=>setSub(id)} style={{
            padding:"8px 20px",background:on?K.bg:"transparent",border:"none",
            borderRight:`1px solid ${K.border}`,color:on?K.white:K.muted,
            cursor:"pointer",fontFamily:"inherit",fontSize:11.5,
            display:"flex",alignItems:"center",gap:6,
          }}>
            <span style={{opacity:on?1:0.5}}>{glyph}</span>{label}
          </button>);
        })}
        <div style={{padding:"8px 16px",marginLeft:"auto",fontSize:10,color:K.muted,
          display:"flex",alignItems:"center"}}>
          Design on 2×2 linearisation at origin · valid for μ &lt; 1 or small perturbations
        </div>
      </div>
      <div style={{flex:1,overflow:"auto"}}>
        {sub==="pp"    && <PPPanelNL   params={params} sys={sys}/>}
        {sub==="lqr"   && <LQRPanelNL  params={params} sys={sys}/>}
        {sub==="obs"   && <ObsPanelNL  params={params} sys={sys}/>}
        {sub==="kf"    && <KFPanelNL   params={params} sys={sys}/>}
        {sub==="lqg"   && <LQGPanelNL  params={params} sys={sys}/>}
        {sub==="stab"  && <StabPanelNL params={params} sys={sys}/>}
        {sub==="notes" && <NotesPanel  params={params} sys={sys}/>}
      </div>
    </div>
  );
}

function PPPanelNL({ params, sys }) {
  const [clRe, setClRe] = useState(-2.0);
  const [clIm, setClIm] = useState(2.0);
  const {a,b,d,f,mu}=params;
  const ae=a*(mu-1);
  const A2=[[ae/f, b/f],[-b/d, ae/d]];
  const B2=[1/f, 0];
  const pRe=Math.min(clRe,-0.01);
  const al1=-2*pRe, al0=pRe*pRe+clIm*clIm;
  const [k1,k2]=placeCtrlPoles(A2,params,al1,al0);
  const Acl=[[A2[0][0]-B2[0]*k1,A2[0][1]-B2[0]*k2],[A2[1][0]-B2[1]*k1,A2[1][1]-B2[1]*k2]];
  const clPoles=eigs2x2(Acl);
  const detAcl=Acl[0][0]*Acl[1][1]-Acl[0][1]*Acl[1][0];
  const AclInvB=[(Acl[1][1]*B2[0]-Acl[0][1]*B2[1])/detAcl,(-Acl[1][0]*B2[0]+Acl[0][0]*B2[1])/detAcl];
  const N=Math.abs(AclInvB[1])>1e-12?-1/AclInvB[1]:0;

  const CtrlRow=({label,value,color,sub})=>(
    <div style={{padding:"3px 0",borderBottom:`1px solid ${K.border}`}}>
      <div style={{display:"flex",justifyContent:"space-between",alignItems:"baseline"}}>
        <span style={{color:K.muted,fontSize:10.5}}>{label}</span>
        <span style={{color:color||K.text,fontSize:11,fontVariantNumeric:"tabular-nums"}}>{value}</span>
      </div>
      {sub&&<div style={{color:K.muted,fontSize:9}}>{sub}</div>}
    </div>
  );
  const CtrlSlider=({label,value,min,max,step,onChange,color})=>(
    <div style={{marginBottom:8}}>
      <div style={{display:"flex",justifyContent:"space-between",fontSize:10,marginBottom:2}}>
        <span style={{color:K.muted}}>{label}</span>
        <span style={{color:color||K.amber}}>{value.toFixed(2)}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={e=>onChange(+e.target.value)} style={{width:"100%",accentColor:color||K.amber}}/>
    </div>
  );

  return(
    <div style={{padding:"16px 20px",display:"grid",gridTemplateColumns:"240px 1fr",gap:16,alignItems:"start"}}>
      <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
        <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.orange,marginBottom:12}}>Desired CL Poles</div>
        <CtrlSlider label="σ (real)" value={clRe} min={-12} max={-0.1} step={0.05} onChange={setClRe} color={K.red}/>
        <CtrlSlider label="ω (imaginary)" value={clIm} min={0} max={12} step={0.05} onChange={setClIm} color={K.blue}/>
        <CtrlRow label="Desired μ₁,₂"  value={`${clRe.toFixed(3)} ± j${clIm.toFixed(3)}`} color={K.orange}/>
        <CtrlRow label="α₁ = 2|σ|"     value={al1.toFixed(4)} color={K.text}/>
        <CtrlRow label="α₀ = σ²+ω²"    value={al0.toFixed(4)} color={K.text}/>
        <div style={{marginTop:10,padding:"8px",background:K.bg,borderRadius:5,fontSize:10,color:K.muted,lineHeight:1.6}}>
          <span style={{color:K.amber}}>OL poles (μ={params.mu.toFixed(2)}):</span><br/>
          {fmtPole(sys.poles[0])}<br/>{fmtPole(sys.poles[1])}
        </div>
      </div>
      <div>
        <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px",marginBottom:14}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.orange,marginBottom:10}}>
            Ackermann Result  (2×2 linearised at origin)
          </div>
          <CtrlRow label="K = [k₁, k₂]"        value={`[${k1.toFixed(4)},  ${k2.toFixed(4)}]`} color={K.orange}/>
          <CtrlRow label="N (pre-compensator)"  value={N.toFixed(4)} color={K.blue} sub="unit DC gain → N = −1/(Cy·Acl⁻¹·B)"/>
          <CtrlRow label="CL λ₁ (achieved)"     value={fmtPole(clPoles[0])} color={K.green}/>
          <CtrlRow label="CL λ₂ (achieved)"     value={fmtPole(clPoles[1])} color={K.green}/>
          <CtrlRow label="CL ωₙ"                value={f3(Math.sqrt(al0))} color={K.amber}/>
          <CtrlRow label="CL ζ"                 value={f3(al1/(2*Math.sqrt(al0)))} color={K.amber}/>
          <CtrlRow label="CL DC (N applied)"    value={f3(N*(-b/(d*f))/al0)} color={K.blue}/>
        </div>
        <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.teal,marginBottom:8}}>
            Nonlinear validity
          </div>
          <div style={{fontSize:10.5,color:K.muted,lineHeight:1.8}}>
            {params.mu<1
              ? <><span style={{color:K.green}}>μ&lt;1 ✓</span>  Origin is stable — this controller stabilises the origin globally (within basin).</>
              : <><span style={{color:K.red}}>μ&gt;1 ⚠</span>  Origin is open-loop unstable. State feedback K can still stabilise the origin, but large perturbations will be attracted to the limit cycle instead. The domain of attraction shrinks as μ increases.</>
            }
          </div>
        </div>
      </div>
    </div>
  );
}

function LQRPanelNL({ params, sys }) {
  const [qv, setQv] = useState(1.0);
  const [rv, setRv] = useState(1.0);
  const {a,b,d,f,mu}=params;
  const ae=a*(mu-1);
  const A2=[[ae/f, b/f],[-b/d, ae/d]];
  const B2=[1/f, 0];
  const Q=[[qv,0],[0,qv]], R=rv;
  const P=solveCARE(A2,B2,Q,R);
  const k1=P[0][0]*B2[0]/R+P[1][0]*B2[1]/R;
  const k2=P[0][1]*B2[0]/R+P[1][1]*B2[1]/R;
  const Acl=[[A2[0][0]-B2[0]*k1,A2[0][1]-B2[0]*k2],[A2[1][0]-B2[1]*k1,A2[1][1]-B2[1]*k2]];
  const clPoles=eigs2x2(Acl);

  const CtrlRow=({label,value,color,sub})=>(
    <div style={{padding:"3px 0",borderBottom:`1px solid ${K.border}`}}>
      <div style={{display:"flex",justifyContent:"space-between",alignItems:"baseline"}}>
        <span style={{color:K.muted,fontSize:10.5}}>{label}</span>
        <span style={{color:color||K.text,fontSize:11,fontVariantNumeric:"tabular-nums"}}>{value}</span>
      </div>
      {sub&&<div style={{color:K.muted,fontSize:9}}>{sub}</div>}
    </div>
  );

  return(
    <div style={{padding:"16px 20px",display:"grid",gridTemplateColumns:"240px 1fr",gap:16,alignItems:"start"}}>
      <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
        <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.green,marginBottom:12}}>LQR Weights</div>
        <div style={{marginBottom:8}}>
          <div style={{display:"flex",justifyContent:"space-between",fontSize:10,marginBottom:2}}>
            <span style={{color:K.muted}}>Q (state cost)</span>
            <span style={{color:K.amber}}>{qv.toFixed(2)}</span>
          </div>
          <input type="range" min={0.01} max={10} step={0.05} value={qv}
            onChange={e=>setQv(+e.target.value)} style={{width:"100%",accentColor:K.amber}}/>
        </div>
        <div style={{marginBottom:12}}>
          <div style={{display:"flex",justifyContent:"space-between",fontSize:10,marginBottom:2}}>
            <span style={{color:K.muted}}>R (input cost)</span>
            <span style={{color:K.orange}}>{rv.toFixed(2)}</span>
          </div>
          <input type="range" min={0.01} max={10} step={0.05} value={rv}
            onChange={e=>setRv(+e.target.value)} style={{width:"100%",accentColor:K.orange}}/>
        </div>
        <CtrlRow label="Q/R ratio" value={(qv/rv).toFixed(3)} color={K.text}
          sub="↑ favours state tracking · ↓ saves input energy"/>
      </div>
      <div>
        <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px",marginBottom:14}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.green,marginBottom:10}}>
            CARE Solution  A'P+PA−PBR⁻¹B'P+Q=0
          </div>
          <div style={{background:K.bg,borderRadius:6,padding:"8px 10px",fontFamily:"monospace",fontSize:11,color:K.text,lineHeight:1.8,marginBottom:8}}>
            P = [[{P[0][0].toFixed(4)}, {P[0][1].toFixed(4)}],<br/>
            &nbsp;&nbsp;&nbsp;&nbsp;[{P[1][0].toFixed(4)}, {P[1][1].toFixed(4)}]]
          </div>
          <CtrlRow label="K = [k₁, k₂]"      value={`[${k1.toFixed(4)},  ${k2.toFixed(4)}]`} color={K.green}/>
          <CtrlRow label="CL λ₁"             value={fmtPole(clPoles[0])} color={K.blue}/>
          <CtrlRow label="CL λ₂"             value={fmtPole(clPoles[1])} color={K.blue}/>
          <CtrlRow label="CL ωₙ"             value={f3(Math.sqrt(clPoles[0].re**2+clPoles[0].im**2))} color={K.amber}/>
          <CtrlRow label="OL cost J=x'Px"    value={f3(P[0][0])} color={K.muted} sub="P[0,0] ≈ cost from x₀=[1,0]"/>
        </div>
        <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.teal,marginBottom:8}}>
            Physical interpretation
          </div>
          <div style={{fontSize:10.5,color:K.muted,lineHeight:1.9}}>
            <span style={{color:K.green}}>LQR minimises:</span>  J = ∫₀^∞ (Q·‖x‖² + R·u²) dt<br/>
            Optimal feedback: u = −Kx,&nbsp; K = R⁻¹B'P<br/>
            <span style={{color:K.amber}}>Interpretation: </span>
            {qv>rv
              ?"High Q/R → aggressive control, fast poles, high gain"
              :qv<rv
              ?"High R/Q → gentle control, slow poles, low gain"
              :"Balanced Q=R → moderate pole placement"}
            <br/>
            <span style={{color:params.mu>1?K.red:K.green}}>
              {params.mu>1?"μ>1: LQR stabilises origin but LC is a competing attractor. Large ICs escape control.":"μ<1: LQR globally stabilises linearised model. Nonlinear correction is small."}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}

function NotesPanel({ params, sys }) {
  const {mu}=params;
  return(
    <div style={{padding:"20px 24px",maxWidth:880}}>
      <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:16}}>
        {[
          {title:"Control validity regions",col:K.amber,body:[
            ["μ=0","Exact linear model. Any linear controller works perfectly globally."],
            ["0<μ<1","Stable origin. Linear control valid in a large neighbourhood. Nonlinear correction is O(μ·r²)."],
            ["μ=1","Hopf point. Linear feedback can still stabilise (gain determines basin of attraction size)."],
            ["μ>1","Origin unstable. Linear controller stabilises near origin, but limit cycle is a competing attractor. Feedback gain K must be large enough to shrink the basin of the LC."],
          ]},
          {title:"Why the LC competes with stabilisation",col:K.teal,body:[
            ["Radial dynamics","ṙ = r·a·(μ−1−μr²)/f. Two fixed points: r=0 and r_LC."],
            ["With feedback","u=−Kx modifies effective damping near origin but not far from it."],
            ["Tradeoff","Large K → small domain of attraction for origin. Small K → origin may not be stabilised."],
            ["Practical","For μ>1, robust nonlinear control (e.g. CLF/sliding) is needed for global stability."],
          ]},
          {title:"Transfer function changes with μ",col:K.blue,body:[
            ["a₁ = a(1−μ)(d+f)/(df)","Damping term → 0 at μ=1 (undamped), negative for μ>1"],
            ["H_x zero = −a(μ−1)/d","Moves from −a/d (left) through 0 at μ=1 to positive RHP for μ>1"],
            ["Resonance peak","Grows as μ→1 (Q→∞), then curve interpretation changes for μ>1"],
            ["Nyquist","For μ>1 the linearisation encircles −1 → unstable"],
          ]},
          {title:"z-state and control",col:K.green,body:[
            ["μ=0","z decoupled, unobservable, uncontrollable"],
            ["μ>0","z driven by r². Observable from x,y measurements."],
            ["On limit cycle","z_ss=μ−1. A z measurement reveals current μ."],
            ["Estimation","An observer on z can estimate μ from measurements. Useful for adaptive control."],
          ]},
        ].map(({title,col,body},i)=>(
          <div key={i} style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
            <div style={{fontSize:9,letterSpacing:"0.15em",textTransform:"uppercase",color:col,marginBottom:10}}>{title}</div>
            <table style={{width:"100%",borderCollapse:"collapse",fontSize:10.5}}>
              <tbody>
                {body.map(([k,v],j)=>(
                  <tr key={j} style={{borderBottom:`1px solid ${K.border}`}}>
                    <td style={{padding:"4px 8px",color:col,fontWeight:600,whiteSpace:"nowrap",verticalAlign:"top"}}>{k}</td>
                    <td style={{padding:"4px 8px",color:K.muted}}>{v}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ))}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  LUENBERGER OBSERVER PANEL
// ═══════════════════════════════════════════════════════════════════
function ObsPanelNL({ params, sys }) {
  const [obRe, setObRe] = useState(-4.0);
  const [obIm, setObIm] = useState(4.0);
  const {a,b,c,d,e,f,mu} = params;
  const ae = a*(mu-1);

  // Full 3×3 system matrices (observable for μ>0 since z is driven)
  // A3 linearised at origin
  const A3 = [[ae/f,  b/f,  0],
              [-b/d, ae/d,  0],
              [0,     0,  -c/e]];
  // C3: outputs y and x  (rows: [0,1,0], [1,0,0])
  // For observer we use y-output only (1 output)
  const Cy = [0, 1, 0];  // y = x[1]

  // 2×2 observer (minimal, z dropped for μ=0 case, but shown for μ>0)
  const A2 = [[ae/f, b/f],[-b/d, ae/d]];
  const C2y = [0, 1];  // y-output on 2×2 subsystem
  const C2x = [1, 0];  // x-output

  const pRe = Math.min(obRe, -0.01);
  const al1 = -2*pRe;
  const al0 = pRe*pRe + obIm*obIm;

  // Luenberger gains via Ackermann on dual (y-output)
  const [l1y,l2y] = placeObsPoles(A2, C2y, al1, al0);
  // Also compute with x-output
  const [l1x,l2x] = placeObsPoles(A2, C2x, al1, al0);

  // Observer error dynamics A - L*C
  const AoY = [[A2[0][0]-l1y*C2y[0], A2[0][1]-l1y*C2y[1]],
               [A2[1][0]-l2y*C2y[0], A2[1][1]-l2y*C2y[1]]];
  const AoX = [[A2[0][0]-l1x*C2x[0], A2[0][1]-l1x*C2x[1]],
               [A2[1][0]-l2x*C2x[0], A2[1][1]-l2x*C2x[1]]];
  const obPolesY = eigs2x2(AoY);
  const obPolesX = eigs2x2(AoX);

  // z-observer (scalar, observable for μ>0)
  // ż_est = (-c/e)*z_est + (μ*c/e)*(x_est²+y_est²) + lz*(z_meas - z_est)
  // z is not directly measured — but since z_ss → μ*r², we can observe it from x,y
  // Simple: use output injection with lz = (desired z-pole) - (-c/e)
  const zPoleDes = obRe - 1;  // place z-observer pole 1 unit further left
  const lz = zPoleDes - (-c/e);  // scalar observer gain for z

  const CtrlRow = ({label,value,color,sub}) => (
    <div style={{padding:"3px 0",borderBottom:`1px solid ${K.border}`}}>
      <div style={{display:"flex",justifyContent:"space-between",alignItems:"baseline"}}>
        <span style={{color:K.muted,fontSize:10.5}}>{label}</span>
        <span style={{color:color||K.text,fontSize:11,fontVariantNumeric:"tabular-nums"}}>{value}</span>
      </div>
      {sub&&<div style={{color:K.muted,fontSize:9,marginTop:1}}>{sub}</div>}
    </div>
  );

  return (
    <div style={{height:"100%",overflow:"auto",padding:"16px 20px"}}>
      <div style={{display:"grid",gridTemplateColumns:"240px 1fr 1fr",gap:14,alignItems:"start"}}>

        {/* Sliders */}
        <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.purple,marginBottom:12}}>
            Desired Observer Poles
          </div>
          <div style={{fontSize:10,color:K.muted,marginBottom:10,lineHeight:1.6}}>
            μ_obs = σ_obs ± j·ω_obs<br/>
            Rule: place 2–4× further left than CL poles
          </div>
          <div style={{marginBottom:8}}>
            <div style={{display:"flex",justifyContent:"space-between",fontSize:10,marginBottom:2}}>
              <span style={{color:K.muted}}>σ_obs (real)</span>
              <span style={{color:K.red}}>{obRe.toFixed(2)}</span>
            </div>
            <input type="range" min={-20} max={-0.1} step={0.1} value={obRe}
              onChange={e=>setObRe(+e.target.value)} style={{width:"100%",accentColor:K.red}}/>
          </div>
          <div style={{marginBottom:12}}>
            <div style={{display:"flex",justifyContent:"space-between",fontSize:10,marginBottom:2}}>
              <span style={{color:K.muted}}>ω_obs (imaginary)</span>
              <span style={{color:K.blue}}>{obIm.toFixed(2)}</span>
            </div>
            <input type="range" min={0} max={20} step={0.1} value={obIm}
              onChange={e=>setObIm(+e.target.value)} style={{width:"100%",accentColor:K.blue}}/>
          </div>
          <CtrlRow label="Desired μ₁,₂" value={`${pRe.toFixed(3)} ± j${obIm.toFixed(3)}`} color={K.purple}/>
          <CtrlRow label="OL poles λ₁,₂" value={fmtPole(sys.poles[0])} color={sys.stable?K.blue:K.red}/>
          <CtrlRow label="OL pole λ₃" value={f3(sys.poles[2].re)} color={K.green}/>
          <div style={{marginTop:10,padding:"7px",background:K.bg,borderRadius:5,fontSize:9.5,color:K.muted,lineHeight:1.6}}>
            z-observer pole auto-placed at {zPoleDes.toFixed(2)}<br/>
            (σ_obs − 1 = {zPoleDes.toFixed(2)})
          </div>
        </div>

        {/* y-output observer */}
        <div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px",marginBottom:12}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.purple,marginBottom:10}}>
              Observer from y-output  (C=[0,1])
            </div>
            <div style={{background:K.bg,borderRadius:5,padding:"8px 10px",fontFamily:"monospace",
              fontSize:11,color:K.text,lineHeight:1.9,marginBottom:8}}>
              ẋ̂ = A·x̂ + B·u + <span style={{color:K.purple}}>L</span>·(y − C·x̂)<br/>
              <span style={{color:K.purple}}>L_y</span> = [{l1y.toFixed(4)}, {l2y.toFixed(4)}]'
            </div>
            <CtrlRow label="l₁ (into ẋ equation)" value={l1y.toFixed(6)} color={K.purple}/>
            <CtrlRow label="l₂ (into ẏ equation)" value={l2y.toFixed(6)} color={K.purple}/>
            <CtrlRow label="Observer λ₁ (achieved)" value={fmtPole(obPolesY[0])} color={K.green}
              sub="eigenvalue of (A−L·C)"/>
            <CtrlRow label="Observer λ₂ (achieved)" value={fmtPole(obPolesY[1])} color={K.green}/>
            <CtrlRow label="Error decay τ" value={`${(-1/pRe).toFixed(3)} s`} color={K.amber}
              sub="time constant = −1/σ_obs"/>
          </div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.teal,marginBottom:8}}>
              z-State Observer  (μ &gt; 0)
            </div>
            <div style={{background:K.bg,borderRadius:5,padding:"8px 10px",fontSize:11,color:K.muted,lineHeight:1.8}}>
              ż̂ = (−c/e)·ẑ + μ·c·(x̂²+ŷ²) + <span style={{color:K.teal}}>lz</span>·(ẑ_pred − ẑ)<br/>
              where ẑ_pred = μ·(x̂²+ŷ²)  [from known model]
            </div>
            <CtrlRow label="z OL pole (−c/e)" value={f3(-c/e)} color={K.green}/>
            <CtrlRow label="lz (injection gain)" value={lz.toFixed(4)} color={K.teal}
              sub="places z-observer pole at σ_obs−1"/>
            <CtrlRow label="z observable?" value={mu>0?"Yes (driven by r²)":"No (μ=0, decoupled)"}
              color={mu>0?K.green:K.muted}/>
            {mu===0&&<div style={{marginTop:6,padding:"5px 7px",background:K.bg,borderRadius:4,
              fontSize:9.5,color:K.red}}>
              μ=0: z is unobservable. Set μ&gt;0 to observe z.
            </div>}
          </div>
        </div>

        {/* x-output observer + separation principle */}
        <div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px",marginBottom:12}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.orange,marginBottom:10}}>
              Observer from x-output  (C=[1,0])
            </div>
            <div style={{background:K.bg,borderRadius:5,padding:"8px 10px",fontFamily:"monospace",
              fontSize:11,color:K.text,lineHeight:1.9,marginBottom:8}}>
              <span style={{color:K.orange}}>L_x</span> = [{l1x.toFixed(4)}, {l2x.toFixed(4)}]'
            </div>
            <CtrlRow label="l₁ (into ẋ equation)" value={l1x.toFixed(6)} color={K.orange}/>
            <CtrlRow label="l₂ (into ẏ equation)" value={l2x.toFixed(6)} color={K.orange}/>
            <CtrlRow label="Observer λ₁ (achieved)" value={fmtPole(obPolesX[0])} color={K.green}/>
            <CtrlRow label="Observer λ₂ (achieved)" value={fmtPole(obPolesX[1])} color={K.green}/>
          </div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.amber,marginBottom:8}}>
              Separation Principle
            </div>
            <div style={{fontSize:10.5,color:K.muted,lineHeight:1.9}}>
              <span style={{color:K.amber}}>Linear (μ&lt;1): </span>
              CL spectrum = ctrl poles ∪ obs poles. Controller and observer can be designed independently.<br/>
              <span style={{color:K.red}}>Nonlinear (μ&gt;1): </span>
              Separation principle does <em>not</em> hold in general. Observer error ẽ=x−x̂ couples back through the nonlinear term μ·a·(1−r²) evaluated at x̂.<br/>
              <span style={{color:K.teal}}>Practice: </span>
              Place observer poles 3–5× further left than controller poles to minimise coupling effect.
            </div>
            <div style={{marginTop:8,padding:"7px",background:K.bg,borderRadius:5,
              fontSize:10,color:K.muted,lineHeight:1.7}}>
              Observer speed / Controller speed = {Math.abs(pRe/Math.max(sys.poles[0].re,0.01)).toFixed(2)}×
              {Math.abs(pRe) > 3*Math.abs(sys.poles[0].re)
                ? <span style={{color:K.green}}> ✓ fast enough</span>
                : <span style={{color:K.amber}}> ↑ increase observer speed</span>}
            </div>
          </div>
        </div>

      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  KALMAN FILTER PANEL
// ═══════════════════════════════════════════════════════════════════
function KFPanelNL({ params, sys }) {
  const [qn, setQn] = useState(1.0);
  const [rn, setRn] = useState(1.0);
  const {a,b,c,d,e,f,mu} = params;
  const ae = a*(mu-1);

  const A2 = [[ae/f, b/f],[-b/d, ae/d]];
  const Cy = [0, 1];   // y-measurement

  // Filter CARE: A·S + S·A' - S·C'·Rn⁻¹·C·S + Qn·I = 0
  const Qnmat = [[qn,0],[0,qn]];
  const S = solveFilterCARE(A2, Cy, Qnmat, rn);

  // Kalman gain L = S·C'·Rn⁻¹
  const l1 = (S[0][0]*Cy[0]+S[0][1]*Cy[1])/rn;
  const l2 = (S[1][0]*Cy[0]+S[1][1]*Cy[1])/rn;

  // Observer error poles: eigenvalues of (A - L*C)
  const Ao = [[A2[0][0]-l1*Cy[0],A2[0][1]-l1*Cy[1]],
              [A2[1][0]-l2*Cy[0],A2[1][1]-l2*Cy[1]]];
  const obPoles = eigs2x2(Ao);

  // Scalar z-state KF (μ>0): process noise σz, measurement via y
  const zVar = qn / (c/e);   // steady-state z variance ≈ Qn/(2·c/e)
  const lzKF = mu>0 ? zVar/(zVar + rn) : 0;

  // H2 norm of filter (error system)
  const n0f = sys.n0, a1f = sys.a1, a0f = sys.a0;
  const H2sq = Math.abs(a1f)>0&&Math.abs(a0f)>0 ? n0f*n0f/(2*a1f*a0f) : 0;
  const H2 = Math.sqrt(Math.max(0,H2sq));

  const CtrlRow = ({label,value,color,sub}) => (
    <div style={{padding:"3px 0",borderBottom:`1px solid ${K.border}`}}>
      <div style={{display:"flex",justifyContent:"space-between",alignItems:"baseline"}}>
        <span style={{color:K.muted,fontSize:10.5}}>{label}</span>
        <span style={{color:color||K.text,fontSize:11,fontVariantNumeric:"tabular-nums"}}>{value}</span>
      </div>
      {sub&&<div style={{color:K.muted,fontSize:9,marginTop:1}}>{sub}</div>}
    </div>
  );

  return (
    <div style={{height:"100%",overflow:"auto",padding:"16px 20px"}}>
      <div style={{display:"grid",gridTemplateColumns:"220px 1fr 1fr",gap:14,alignItems:"start"}}>

        {/* Noise sliders */}
        <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.purple,marginBottom:12}}>
            Noise Parameters
          </div>
          <div style={{marginBottom:8}}>
            <div style={{display:"flex",justifyContent:"space-between",fontSize:10,marginBottom:2}}>
              <span style={{color:K.muted}}>Qn (process noise)</span>
              <span style={{color:K.amber}}>{qn.toFixed(2)}</span>
            </div>
            <input type="range" min={0.01} max={10} step={0.05} value={qn}
              onChange={e=>setQn(+e.target.value)} style={{width:"100%",accentColor:K.amber}}/>
          </div>
          <div style={{marginBottom:12}}>
            <div style={{display:"flex",justifyContent:"space-between",fontSize:10,marginBottom:2}}>
              <span style={{color:K.muted}}>Rn (meas. noise)</span>
              <span style={{color:K.orange}}>{rn.toFixed(2)}</span>
            </div>
            <input type="range" min={0.01} max={10} step={0.05} value={rn}
              onChange={e=>setRn(+e.target.value)} style={{width:"100%",accentColor:K.orange}}/>
          </div>
          <CtrlRow label="Qn/Rn" value={(qn/rn).toFixed(3)} color={K.text}
            sub="↑ trust model · ↓ trust measurement"/>
          <div style={{marginTop:10,padding:"7px",background:K.bg,borderRadius:5,
            fontSize:9.5,color:K.muted,lineHeight:1.6}}>
            <span style={{color:K.amber}}>High Qn/Rn:</span> KF reacts fast, trusts measurement<br/>
            <span style={{color:K.teal}}>Low Qn/Rn:</span> KF filters heavily, trusts model
          </div>
        </div>

        {/* CARE solution */}
        <div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px",marginBottom:12}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.purple,marginBottom:10}}>
              Filter CARE  ·  A·S+S·A'−S·C'·Rn⁻¹·C·S+Qn=0
            </div>
            <div style={{background:K.bg,borderRadius:5,padding:"8px 10px",fontFamily:"monospace",
              fontSize:11,color:K.text,lineHeight:1.9,marginBottom:8}}>
              S = [[{S[0][0].toFixed(4)}, {S[0][1].toFixed(4)}],<br/>
              &nbsp;&nbsp;&nbsp;&nbsp;[{S[1][0].toFixed(4)}, {S[1][1].toFixed(4)}]]
            </div>
            <CtrlRow label="L = [l₁, l₂]'" value={`[${l1.toFixed(4)},  ${l2.toFixed(4)}]`}
              color={K.purple} sub="Kalman gain = S·C'·Rn⁻¹"/>
            <CtrlRow label="Observer λ₁" value={fmtPole(obPoles[0])} color={K.green}/>
            <CtrlRow label="Observer λ₂" value={fmtPole(obPoles[1])} color={K.green}/>
            <CtrlRow label="Error σ in x" value={Math.sqrt(Math.max(0,S[0][0])).toFixed(4)}
              color={K.teal} sub="√S[0,0] — steady-state std dev of x̃"/>
            <CtrlRow label="Error σ in y" value={Math.sqrt(Math.max(0,S[1][1])).toFixed(4)}
              color={K.teal} sub="√S[1,1] — steady-state std dev of ỹ"/>
          </div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.teal,marginBottom:8}}>
              z-State Kalman  (μ &gt; 0)
            </div>
            <CtrlRow label="z OL pole (−c/e)" value={f3(-c/e)} color={K.green}/>
            <CtrlRow label="z steady-state var" value={zVar.toFixed(4)} color={K.muted}
              sub="≈ Qn / (2·c/e)"/>
            <CtrlRow label="lz (Kalman gain)" value={lzKF.toFixed(4)} color={mu>0?K.purple:K.muted}
              sub="scalar gain for z-state filter"/>
            <CtrlRow label="z observable (μ>0)?" value={mu>0?"Yes":"No — gain is 0"}
              color={mu>0?K.green:K.muted}/>
          </div>
        </div>

        {/* Duality + validity */}
        <div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px",marginBottom:12}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.amber,marginBottom:10}}>
              LQR–Kalman Duality
            </div>
            <div style={{fontSize:10.5,color:K.muted,lineHeight:1.9}}>
              <span style={{color:K.green}}>LQR: </span>A'P+PA−PBR⁻¹B'P+Q=0 &nbsp;→ K=R⁻¹B'P<br/>
              <span style={{color:K.purple}}>KF:  </span>AS+SA'−SC'Rn⁻¹CS+Qn=0 → L=SC'Rn⁻¹<br/>
              Same structure: (A,B,Q,R) ↔ (A',C',Qn,Rn)
            </div>
            <div style={{marginTop:10}}>
              <CtrlRow label="‖H_y‖₂ (Parseval)" value={H2.toFixed(6)} color={K.green}
                sub="√(n₀²/2a₁a₀) — output energy per unit white noise"/>
              <CtrlRow label="H₂ norm²" value={H2sq.toFixed(6)} color={K.muted}/>
              <CtrlRow label="Min obs. noise Rn" value={f3(H2sq)} color={K.muted}
                sub="below this Rn the KF becomes numerically sensitive"/>
            </div>
          </div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.red,marginBottom:8}}>
              Nonlinear validity
            </div>
            <div style={{fontSize:10.5,color:K.muted,lineHeight:1.9}}>
              {mu<1
                ? <><span style={{color:K.green}}>μ&lt;1 ✓ </span>
                    KF is the optimal linear estimator. Estimation error converges globally to S.</>
                : <><span style={{color:K.red}}>μ&gt;1 ⚠ </span>
                    Linearised KF is only locally optimal near the origin.
                    On the limit cycle, r=r_LC≠0 and the true dynamics differ from the A matrix used here.
                    An Extended KF (EKF) would re-linearise around the current state estimate.</>
              }
            </div>
            {mu>1&&<div style={{marginTop:8,padding:"6px 8px",background:K.bg,borderRadius:5,
              fontSize:10,color:K.amber,lineHeight:1.6}}>
              EKF idea: replace A by J(x̂) = ∂f/∂x|_x̂ at each step.<br/>
              Jacobian diagonal: a(μ−1−3μx̂²−μŷ²)/f on x̂,<br/>
              &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;a(μ−1−μx̂²−3μŷ²)/d on ŷ.
            </div>}
          </div>
        </div>

      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  LQG + SEPARATION PRINCIPLE
// ═══════════════════════════════════════════════════════════════════
function LQGPanelNL({ params, sys }) {
  const CtrlRow = ({label,value,color,sub}) => (
    <div style={{padding:"3px 0",borderBottom:`1px solid ${K.border}`}}>
      <div style={{display:"flex",justifyContent:"space-between",alignItems:"baseline"}}>
        <span style={{color:K.muted,fontSize:10.5}}>{label}</span>
        <span style={{color:color||K.text,fontSize:11,fontVariantNumeric:"tabular-nums"}}>{value}</span>
      </div>
      {sub&&<div style={{color:K.muted,fontSize:9,marginTop:1}}>{sub}</div>}
    </div>
  );
  const [qv, setQv] = useState(1.0);
  const [rv, setRv] = useState(1.0);
  const [qn, setQn] = useState(1.0);
  const [rn, setRn] = useState(1.0);
  const { a, b, c, d, e, f, mu } = params;
  const ae = a * (mu - 1);

  const A2 = [[ae/f, b/f], [-b/d, ae/d]];
  const B2 = [1/f, 0];
  const Cy = [0, 1];

  // LQR
  const Q  = [[qv,0],[0,qv]];
  const P  = solveCARE(A2, B2, Q, rv);
  const k1 = (P[0][0]*B2[0] + P[0][1]*B2[1]) / rv;
  const k2 = (P[1][0]*B2[0] + P[1][1]*B2[1]) / rv;
  const Acl = [[A2[0][0]-B2[0]*k1, A2[0][1]-B2[0]*k2],
               [A2[1][0]-B2[1]*k1, A2[1][1]-B2[1]*k2]];
  const clPoles = eigs2x2(Acl);

  // KF
  const Qnm = [[qn,0],[0,qn]];
  const S   = solveFilterCARE(A2, Cy, Qnm, rn);
  const l1  = (S[0][0]*Cy[0] + S[0][1]*Cy[1]) / rn;
  const l2  = (S[1][0]*Cy[0] + S[1][1]*Cy[1]) / rn;
  const Ao  = [[A2[0][0]-l1*Cy[0], A2[0][1]-l1*Cy[1]],
               [A2[1][0]-l2*Cy[0], A2[1][1]-l2*Cy[1]]];
  const obPoles = eigs2x2(Ao);

  // LQG combined poles = ctrl poles ∪ obs poles (separation, linear only)
  const allPoles = [...clPoles, ...obPoles];

  // Closed-loop TF (output feedback): DC gain of LQG system
  // y-to-u: U(s) = -K*(sI - (A-BK-LC))^{-1}*L * Y(s)
  const Alqg = [[Acl[0][0]-l1*Cy[0]-(-l1*Cy[0]), Acl[0][1]-l1*Cy[1]],
                [Acl[1][0]-l2*Cy[0],               Acl[1][1]-l2*Cy[1]]];
  // Simplified: LQG controller poles = observer poles
  // CL system poles under output feedback = ctrl + obs (linear sep.)

  const SliderRow = ({label,value,min,max,step,onChange,color}) => (
    <div style={{marginBottom:8}}>
      <div style={{display:"flex",justifyContent:"space-between",fontSize:10,marginBottom:2}}>
        <span style={{color:K.muted}}>{label}</span>
        <span style={{color:color||K.amber}}>{value.toFixed(2)}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={e=>onChange(+e.target.value)} style={{width:"100%",accentColor:color||K.amber}}/>
    </div>
  );

  const MiniPoles = ({poles:ps, title, color}) => (
    <div style={{background:K.bg,borderRadius:6,padding:"8px 10px",marginTop:6}}>
      <div style={{fontSize:9,color:K.muted,marginBottom:4}}>{title}</div>
      {ps.map((p,i)=>(
        <div key={i} style={{display:"flex",justifyContent:"space-between",fontSize:10.5,
          padding:"2px 0",fontVariantNumeric:"tabular-nums"}}>
          <span style={{color:K.muted}}>μ{i+1}</span>
          <span style={{color:p.re<0?color:K.red}}>{fmtPole(p)}</span>
        </div>
      ))}
    </div>
  );

  return(
    <div style={{height:"100%",overflow:"auto",padding:"16px 20px"}}>
      <div style={{display:"grid",gridTemplateColumns:"200px 200px 1fr 1fr",gap:14,alignItems:"start"}}>

        {/* LQR weights */}
        <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.green,marginBottom:10}}>
            LQR Weights
          </div>
          <SliderRow label="Q (state)" value={qv} min={0.01} max={10} step={0.05}
            onChange={setQv} color={K.amber}/>
          <SliderRow label="R (input)" value={rv} min={0.01} max={10} step={0.05}
            onChange={setRv} color={K.orange}/>
          <CtrlRow label="K = [k₁,k₂]" value={`[${k1.toFixed(3)}, ${k2.toFixed(3)}]`} color={K.green}/>
          <MiniPoles poles={clPoles} title="CL (ctrl) poles" color={K.green}/>
        </div>

        {/* KF weights */}
        <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.purple,marginBottom:10}}>
            Kalman Noise
          </div>
          <SliderRow label="Qn (process)" value={qn} min={0.01} max={10} step={0.05}
            onChange={setQn} color={K.amber}/>
          <SliderRow label="Rn (meas.)"  value={rn}  min={0.01} max={10} step={0.05}
            onChange={setRn} color={K.orange}/>
          <CtrlRow label="L = [l₁,l₂]'" value={`[${l1.toFixed(3)}, ${l2.toFixed(3)}]`} color={K.purple}/>
          <MiniPoles poles={obPoles} title="Observer poles" color={K.purple}/>
        </div>

        {/* Combined system */}
        <div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px",marginBottom:12}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.amber,marginBottom:10}}>
              LQG Combined System  (4×4 state: x, x̂)
            </div>
            <div style={{background:K.bg,borderRadius:5,padding:"8px 10px",fontSize:10.5,color:K.muted,lineHeight:1.9}}>
              Plant: &nbsp;ẋ  = A·x  + B·u + Bw·w<br/>
              &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;y  = C·x + v<br/>
              Filter: ẋ̂ = A·x̂ + B·u + L·(y − C·x̂)<br/>
              Control: u = −K·x̂
            </div>
            <div style={{marginTop:10}}>
              <CtrlRow label="All LQG poles (4 total)" value="" color={K.amber}/>
              {allPoles.map((p,i)=>(
                <div key={i} style={{display:"flex",justifyContent:"space-between",
                  padding:"2px 8px",fontSize:10.5,fontVariantNumeric:"tabular-nums"}}>
                  <span style={{color:K.muted}}>μ{i+1} {i<2?"(ctrl)":"(obs)"}</span>
                  <span style={{color:p.re<0?(i<2?K.green:K.purple):K.red}}>{fmtPole(p)}</span>
                </div>
              ))}
            </div>
          </div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.teal,marginBottom:8}}>
              Block Diagram
            </div>
            <svg viewBox="0 0 360 120" style={{width:"100%",display:"block"}}>
              {/* Plant box */}
              <rect x={130} y={20} width={80} height={36} rx={4}
                fill={K.bg} stroke={sys.stable?K.blue:K.red} strokeWidth={1.5}/>
              <text x={170} y={42} textAnchor="middle" fill={K.text} fontSize={11}>Plant</text>
              <text x={170} y={54} textAnchor="middle" fill={K.muted} fontSize={8}>A,B,C</text>
              {/* Observer box */}
              <rect x={130} y={76} width={80} height={36} rx={4}
                fill={K.bg} stroke={K.purple} strokeWidth={1.5}/>
              <text x={170} y={98} textAnchor="middle" fill={K.text} fontSize={11}>Observer</text>
              <text x={170} y={110} textAnchor="middle" fill={K.muted} fontSize={8}>A,B,L</text>
              {/* Input arrow */}
              <line x1={0} y1={38} x2={130} y2={38} stroke={K.green} strokeWidth={1.5}
                markerEnd="url(#arr)"/>
              <text x={58} y={33} fill={K.green} fontSize={9} textAnchor="middle">u=−Kx̂</text>
              {/* Output arrow */}
              <line x1={210} y1={38} x2={280} y2={38} stroke={K.blue} strokeWidth={1.5}/>
              <line x1={280} y1={38} x2={280} y2={94} stroke={K.blue} strokeWidth={1.5}/>
              <line x1={280} y1={94} x2={210} y2={94} stroke={K.blue} strokeWidth={1.5}
                markerEnd="url(#arr)"/>
              <text x={295} y={70} fill={K.blue} fontSize={9} textAnchor="middle">y</text>
              {/* K block */}
              <rect x={40} y={72} width={50} height={28} rx={3}
                fill={K.bg} stroke={K.green} strokeWidth={1.5}/>
              <text x={65} y={90} textAnchor="middle" fill={K.green} fontSize={11}>−K</text>
              <line x1={90} y1={86} x2={130} y2={86} stroke={K.green} strokeWidth={1.5}
                markerEnd="url(#arr)"/>
              <line x1={65} y1={72} x2={65} y2={44} stroke={K.green} strokeWidth={1.5}/>
              <line x1={65} y1={44} x2={130} y2={44} stroke={K.green} strokeWidth={1.5}
                markerEnd="url(#arr)"/>
              <defs>
                <marker id="arr" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto">
                  <path d="M0,0 L6,3 L0,6 Z" fill={K.muted}/>
                </marker>
              </defs>
            </svg>
          </div>
        </div>

        {/* Separation principle */}
        <div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px",marginBottom:12}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.amber,marginBottom:10}}>
              Separation Principle
            </div>
            <div style={{fontSize:10.5,color:K.muted,lineHeight:1.9}}>
              <span style={{color:K.green}}>Linear (μ&lt;1): </span>
              CL spectrum = ctrl poles ∪ obs poles.<br/>
              Optimal LQR + optimal KF = optimal LQG ✓<br/><br/>
              <span style={{color:K.red}}>Nonlinear (μ&gt;1): </span>
              Separation does NOT hold. The estimation error ẽ = x−x̂ feeds back through
              the nonlinear term μ·a·(1−r²) evaluated at x̂.
              True CL poles ≠ ctrl ∪ obs.
            </div>
            <div style={{marginTop:10,padding:"8px",background:K.bg,borderRadius:5,
              fontSize:10,color:K.muted,lineHeight:1.7}}>
              <span style={{color:K.teal}}>EKF-LQG: </span>
              Replace KF with Extended KF (re-linearise A around x̂ at each step).
              Separation holds approximately when ‖ẽ‖ is small relative to 1/√μ.
            </div>
            <div style={{marginTop:10,padding:"7px 8px",
              background:`${sys.stable?K.green:K.red}14`,
              border:`1px solid ${sys.stable?K.green:K.red}44`,
              borderRadius:5,fontSize:10.5,
              color:sys.stable?K.green:K.red}}>
              {sys.stable
                ?"μ<1 ✓ LQG is globally optimal. Standard separation applies."
                :"μ>1 ⚠ LQG is locally valid only. Use EKF or nonlinear control for large signals."}
            </div>
          </div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.blue,marginBottom:8}}>
              Speed Ratio Check
            </div>
            {[
              {label:"Ctrl ωₙ", val:Math.sqrt(clPoles[0].re**2+clPoles[0].im**2), col:K.green},
              {label:"Obs ωₙ",  val:Math.sqrt(obPoles[0].re**2+obPoles[0].im**2), col:K.purple},
            ].map(({label,val,col})=>(
              <CtrlRow key={label} label={label} value={val.toFixed(4)+" r/s"} color={col}/>
            ))}
            {(()=>{
              const cr = Math.sqrt(clPoles[0].re**2+clPoles[0].im**2);
              const or = Math.sqrt(obPoles[0].re**2+obPoles[0].im**2);
              const ratio = cr>0?or/cr:0;
              return(
                <div style={{marginTop:6,padding:"6px 8px",background:K.bg,borderRadius:4,
                  fontSize:10.5,color:ratio>=3?K.green:K.amber}}>
                  Obs / Ctrl speed = {ratio.toFixed(2)}×
                  {ratio>=3?" ✓ good separation":" ↑ increase observer speed for better separation"}
                </div>
              );
            })()}
          </div>
        </div>

      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  STABILITY  (Root locus + Nyquist-based margins)
// ═══════════════════════════════════════════════════════════════════
function StabPanelNL({ params, sys }) {
  const [kGain, setKGain] = useState(1.0);
  const { a, b, c, d, e, f, mu } = params;
  const ae = a * (mu - 1);
  const { n0, a1, a0, wn, dc } = sys;

  // Root locus: closed-loop poles of G(s)=H_y(s) with unity feedback gain K
  // char poly: s² + a1*s + a0 + K*n0 = 0
  // For K>0: poles at sigma ± j*sqrt(a0 + K*n0 - sigma^2) approximately
  const rlPoints = [];
  for(let i=0;i<=100;i++){
    const K=i*0.2;
    const a1rl=a1, a0rl=a0+K*n0;
    const disc2=a1rl*a1rl-4*a0rl;
    if(disc2<0){
      const wd2=Math.sqrt(-disc2)/2;
      rlPoints.push({K,re:-a1rl/2,im:wd2});
    } else {
      const s=Math.sqrt(Math.max(0,disc2));
      rlPoints.push({K,re1:(-a1rl+s)/2,re2:(-a1rl-s)/2,split:true});
    }
  }

  // At current K: closed-loop poles
  const a0cl = a0 + kGain*n0;
  const disc_cl = a1*a1 - 4*a0cl;
  const clRe = -a1/2;
  const clIm = disc_cl<0 ? Math.sqrt(-disc_cl)/2 : 0;
  const clPole1 = disc_cl<0
    ? {re:clRe,im:clIm}
    : {re:(-a1+Math.sqrt(Math.max(0,disc_cl)))/2,im:0};
  const clPole2 = disc_cl<0
    ? {re:clRe,im:-clIm}
    : {re:(-a1-Math.sqrt(Math.max(0,disc_cl)))/2,im:0};

  // Gain margin: K that makes a0+K*n0=0 → K_crit = -a0/n0 (only if n0<0)
  const Kcrit = n0 < 0 ? -a0/n0 : Infinity;
  // Phase margin: frequency where |H_y(jω)|=1/K, find phase
  // |H_y(jω)|² = n0²/((a0-ω²)²+(a1ω)²) = (1/K)² → solved numerically
  const pmFreqs = [];
  for(let i=1;i<=500;i++){
    const w=i*0.02;
    const Hw=Hjw(w,sys);
    const m=Math.hypot(Hw.re,Hw.im)*kGain;
    if(Math.abs(m-1)<0.015) pmFreqs.push({w,ph:Math.atan2(Hw.im,Hw.re)*180/Math.PI});
  }
  const pm = pmFreqs.length>0 ? pmFreqs[0].ph + 180 : null;

  // SVG root locus plot
  const W=520, H=400, ml=50, mr=20, mt=20, mb=30;
  const iW=W-ml-mr, iH=H-mt-mb;
  const allRe=rlPoints.flatMap(p=>p.split?[p.re1,p.re2]:[p.re]).filter(isFinite);
  const allIm=rlPoints.filter(p=>!p.split).map(p=>Math.abs(p.im)).filter(isFinite);
  const rSpan=Math.max(Math.max(...allRe.map(Math.abs))*1.4,1.5);
  const iSpan=Math.max(Math.max(...allIm)*1.4,rSpan*0.4,0.5);
  const cx=ml+iW*0.6, cy=mt+iH/2;
  const sc=Math.min(iW/(rSpan*2.2),iH/(iSpan*2.2));
  const Px=re=>cx+re*sc, Py=im=>cy-im*sc;

  // Build locus paths (upper branch)
  let upperPath="", lowerPath="";
  for(const p of rlPoints){
    if(p.split) continue;
    const x=Px(p.re), y=Py(p.im);
    upperPath+=upperPath?"L"+x.toFixed(1)+" "+y.toFixed(1):"M"+x.toFixed(1)+" "+y.toFixed(1);
    lowerPath+=lowerPath?"L"+x.toFixed(1)+" "+Py(-p.im).toFixed(1):"M"+x.toFixed(1)+" "+Py(-p.im).toFixed(1);
  }

  const reGrid=[], imGrid=[];
  const rst=niceStep(rSpan/3), ist=niceStep(iSpan/3);
  for(let v=-rSpan*1.2;v<=rSpan*1.2;v+=rst) reGrid.push(+v.toFixed(6));
  for(let v=-iSpan*1.2;v<=iSpan*1.2;v+=ist) imGrid.push(+v.toFixed(6));

  return(
    <div style={{height:"100%",overflow:"auto",padding:"16px 20px"}}>
      <div style={{display:"grid",gridTemplateColumns:"520px 1fr",gap:14,alignItems:"start"}}>

        {/* Root locus SVG */}
        <div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,
            padding:"10px 14px",marginBottom:10}}>
            <div style={{display:"flex",alignItems:"center",gap:12,marginBottom:8}}>
              <span style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.amber}}>
                Unity Feedback Gain
              </span>
              <input type="range" min={0} max={20} step={0.1} value={kGain}
                onChange={e=>setKGain(+e.target.value)}
                style={{flex:1,accentColor:K.orange}}/>
              <span style={{color:K.orange,fontSize:13,fontWeight:700,minWidth:40}}>K={kGain.toFixed(1)}</span>
            </div>
          </div>
          <svg viewBox={`0 0 ${W} ${H}`} style={{width:"100%",display:"block",
            background:K.card,borderRadius:8,border:`1px solid ${K.border}`}}>
            <rect x={ml} y={mt} width={cx-ml} height={iH} fill={`${K.green}07`}/>
            {reGrid.map(v=>{const x=Px(v);return x>=ml&&x<=W-mr?<line key={v} x1={x} y1={mt} x2={x} y2={H-mb} stroke={K.grid} strokeWidth={0.8}/>:null;})}
            {imGrid.map(v=>{const y=Py(v);return y>=mt&&y<=H-mb?<line key={v} x1={ml} y1={y} x2={W-mr} y2={y} stroke={K.grid} strokeWidth={0.8}/>:null;})}
            <line x1={cx} y1={mt} x2={cx} y2={H-mb} stroke={K.muted} strokeWidth={1.5} strokeDasharray="4,3"/>
            <line x1={ml} y1={cy} x2={W-mr} y2={cy} stroke={K.muted} strokeWidth={1}/>

            {/* OL poles */}
            {sys.poles.slice(0,2).map((p,i)=>(
              <g key={i}>
                <line x1={Px(p.re)-6} y1={Py(p.im)-6} x2={Px(p.re)+6} y2={Py(p.im)+6}
                  stroke={p.re<0?K.blue:K.red} strokeWidth={2.5}/>
                <line x1={Px(p.re)+6} y1={Py(p.im)-6} x2={Px(p.re)-6} y2={Py(p.im)+6}
                  stroke={p.re<0?K.blue:K.red} strokeWidth={2.5}/>
              </g>
            ))}

            {/* Locus curves */}
            {upperPath&&<path d={upperPath} fill="none" stroke={K.teal} strokeWidth={2}/>}
            {lowerPath&&<path d={lowerPath} fill="none" stroke={K.teal} strokeWidth={2}/>}

            {/* Current CL poles */}
            <circle cx={Px(clPole1.re)} cy={Py(clPole1.im)} r={5}
              fill={clPole1.re<0?K.orange:K.red}/>
            <circle cx={Px(clPole2.re)} cy={Py(clPole2.im)} r={5}
              fill={clPole2.re<0?K.orange:K.red}/>

            {/* Axis ticks */}
            {reGrid.filter(v=>v!==0).map(v=>{const x=Px(v);return x>=ml&&x<=W-mr?<text key={v} x={x} y={H-mb+14} textAnchor="middle" fill={K.muted} fontSize={8}>{v.toFixed(1)}</text>:null;})}
            {imGrid.filter(v=>v!==0).map(v=>{const y=Py(v);return y>=mt&&y<=H-mb?<text key={v} x={ml-4} y={y+3} textAnchor="end" fill={K.muted} fontSize={8}>{v.toFixed(1)}</text>:null;})}
            <text x={(ml+W-mr)/2} y={H-4} textAnchor="middle" fill={K.muted} fontSize={9}>σ</text>
            <text x={ml+6} y={mt+14} fill={K.amber} fontSize={9.5} fontWeight="bold">Root Locus  K: 0→20</text>
            <line x1={ml+8} y1={mt+24} x2={ml+24} y2={mt+24} stroke={K.teal} strokeWidth={2}/>
            <text x={ml+28} y={mt+28} fill={K.teal} fontSize={8.5}>locus</text>
            <circle cx={ml+8} cy={mt+38} r={4} fill={K.orange}/>
            <text x={ml+16} y={mt+42} fill={K.orange} fontSize={8.5}>CL at K={kGain.toFixed(1)}</text>
            <text x={ml+6} y={H-mb-6} fill={K.green} fontSize={8} opacity={0.7}>← stable</text>
          </svg>
        </div>

        {/* Stability metrics */}
        <div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,
            padding:"14px 16px",marginBottom:12}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",
              color:K.amber,marginBottom:10}}>Closed-Loop at K={kGain.toFixed(2)}</div>
            {[
              {label:"CL λ₁",   val:fmtPole(clPole1), col:clPole1.re<0?K.orange:K.red},
              {label:"CL λ₂",   val:fmtPole(clPole2), col:clPole2.re<0?K.orange:K.red},
              {label:"CL ωₙ",   val:f3(Math.sqrt(Math.max(0,a0cl)))+" r/s", col:K.amber},
              {label:"CL stable?", val:clPole1.re<0&&clPole2.re<0?"Yes":"No",
                col:clPole1.re<0&&clPole2.re<0?K.green:K.red},
            ].map(({label,val,col})=>(
              <div key={label} style={{display:"flex",justifyContent:"space-between",
                padding:"3px 0",borderBottom:`1px solid ${K.border}`}}>
                <span style={{color:K.muted,fontSize:10.5}}>{label}</span>
                <span style={{color:col,fontSize:11,fontVariantNumeric:"tabular-nums"}}>{val}</span>
              </div>
            ))}
          </div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,
            padding:"14px 16px",marginBottom:12}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",
              color:K.blue,marginBottom:10}}>Stability Margins (at K=1)</div>
            {[
              {label:"Gain Margin",   val:isFinite(Kcrit)?Kcrit.toFixed(4)+" (K_crit)":"∞",
                col:isFinite(Kcrit)?K.amber:K.green,
                sub:"K where Re(poles)→0"},
              {label:"Phase Margin",  val:pm!=null?pm.toFixed(2)+"°":"—",
                col:pm!=null&&pm>30?K.green:K.amber,
                sub:"phase at |KG(jω)|=1"},
              {label:"DC loop gain",  val:f3(kGain*Math.abs(dc)),
                col:kGain*Math.abs(dc)<1?K.green:K.amber,
                sub:"|K·H_y(0)| < 1 → stable for K=1"},
            ].map(({label,val,col,sub})=>(
              <div key={label} style={{padding:"3px 0",borderBottom:`1px solid ${K.border}`}}>
                <div style={{display:"flex",justifyContent:"space-between"}}>
                  <span style={{color:K.muted,fontSize:10.5}}>{label}</span>
                  <span style={{color:col,fontSize:11,fontVariantNumeric:"tabular-nums"}}>{val}</span>
                </div>
                {sub&&<div style={{color:K.muted,fontSize:9,marginTop:1}}>{sub}</div>}
              </div>
            ))}
          </div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",
              color:K.teal,marginBottom:8}}>Nonlinear Stability Notes</div>
            <div style={{fontSize:10.5,color:K.muted,lineHeight:1.9}}>
              {sys.stable
                ? <><span style={{color:K.green}}>μ&lt;1 ✓ </span>
                    Root locus applies directly. Linearisation is globally valid near origin.
                    Gain margin and phase margin have their usual interpretation.</>
                : <><span style={{color:K.red}}>μ&gt;1 ⚠ </span>
                    OL system is unstable (Re(λ₁,₂)&gt;0). Root locus begins in RHP.
                    A minimum gain K is required just to stabilise the origin — not merely a small perturbation.</>
              }<br/><br/>
              <span style={{color:K.teal}}>Limit cycle interaction: </span>
              For μ&gt;1, even if K stabilises the linearised origin, the limit cycle
              at r_LC={sys.hopf?f3(sys.lcR):"—"} may still be reachable from large ICs.
              True nonlinear stability requires the control action to exceed the LC growth rate:
              K·|n₀|/a₀ &gt; a(μ−1)/f.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  THEORY PANEL
// ═══════════════════════════════════════════════════════════════════
function TheoryTab({ params, sys }) {
  const [tsub, setTsub] = useState("dae");
  const { a, b, c, d, e, f, mu } = params;
  const { n0, a1, a0, sigma, wd, wn, dc, nx0, nx1, dcX, poles, disc } = sys;
  const ae = a * (mu - 1);
  const zeta = wn > 0 ? Math.abs(a1) / (2 * wn) : 0;
  const complex = disc < 0;
  const fv = v => (!isFinite(v) || isNaN(v) ? "—" : v.toFixed(4));

  const TSUBS = [
    { id:"dae",   label:"DAE → State Space",     glyph:"∂" },
    { id:"eig",   label:"Eigenvalues",            glyph:"λ" },
    { id:"tf",    label:"Transfer Functions",     glyph:"H" },
    { id:"res",   label:"Residues",               glyph:"R" },
    { id:"lqr",   label:"LQR",                    glyph:"◎" },
    { id:"luenb", label:"Luenberger",             glyph:"◈" },
    { id:"kf",    label:"Kalman",                 glyph:"◇" },
    { id:"bode",  label:"Bode",                   glyph:"〜" },
    { id:"nyq",   label:"Nyquist",                glyph:"○" },
  ];

  // ── Shared micro-components ──────────────────────────────────────
  const Box = ({ children, col, title, wide }) => (
    <div style={{ background:K.card, border:`1px solid ${col||K.border}`,
      borderRadius:8, padding:"14px 16px", marginBottom:12,
      gridColumn: wide ? "1/-1" : undefined }}>
      {title && <div style={{ fontSize:9, letterSpacing:"0.15em",
        textTransform:"uppercase", color:col||K.amber, marginBottom:10 }}>{title}</div>}
      {children}
    </div>
  );
  const Eq = ({ children }) => (
    <div style={{ fontFamily:"'IBM Plex Mono','Fira Code',monospace",
      fontSize:12, lineHeight:2.2, color:K.text, background:K.bg,
      borderRadius:5, padding:"8px 14px", marginBottom:8 }}>
      {children}
    </div>
  );
  const Tag  = ({ children, col }) => <span style={{ color:col||K.amber, fontWeight:600 }}>{children}</span>;
  const Muted = ({ children }) => <span style={{ color:K.muted }}>{children}</span>;
  const Row  = ({ label, value, col, sub }) => (
    <div style={{ padding:"3px 0", borderBottom:`1px solid ${K.border}` }}>
      <div style={{ display:"flex", justifyContent:"space-between", alignItems:"baseline" }}>
        <span style={{ color:K.muted, fontSize:10.5 }}>{label}</span>
        <span style={{ color:col||K.text, fontSize:11, fontVariantNumeric:"tabular-nums" }}>{value}</span>
      </div>
      {sub && <div style={{ color:K.muted, fontSize:9, marginTop:1 }}>{sub}</div>}
    </div>
  );
  const Mat = ({ label, rows, colors, note }) => (
    <div style={{ marginBottom:8 }}>
      {label && <div style={{ fontSize:9, color:K.muted, marginBottom:3,
        letterSpacing:"0.08em", textTransform:"uppercase" }}>{label}</div>}
      <div style={{ display:"inline-block", background:K.bg, borderRadius:5,
        padding:"5px 10px", fontFamily:"monospace", fontSize:11, lineHeight:1.9 }}>
        {rows.map((row, i) => (
          <div key={i}>[ {row.map((v,j) => (
            <span key={j} style={{ color:(colors&&colors[i]&&colors[i][j])||K.text,
              minWidth:64, display:"inline-block", textAlign:"right",
              marginRight:4, fontVariantNumeric:"tabular-nums" }}>{v}</span>
          ))} ]</div>
        ))}
      </div>
      {note && <div style={{ fontSize:9, color:K.muted, marginTop:2 }}>{note}</div>}
    </div>
  );

  // ── Live numeric values for this model ───────────────────────────
  const Fs = [[ae,0,0],[0,ae,0],[0,0,-c]];
  const Gs = [[0,-b,0],[b,0,0],[0,0,0]];
  const FmG = Fs.map((row,i)=>row.map((v,j)=>v-Gs[i][j]));
  const Acomp = FmG.map((row,i)=>row.map(v=>v/[f,d,e][i]));
  const HaGs  = [[0,0,0],[Gs[0][0],Gs[0][1],Gs[0][2]],[0,0,0]];
  const Ccomp = [[0,1,0],[0,0,0],[1,0,0]].map((row,i)=>row.map((v,j)=>v-HaGs[i][j]));

  // Partial fraction residues
  const R1im  = complex && Math.abs(wd)>1e-10 ? n0/(2*wd) : 0;
  const v1yIm = b>1e-10 && wd>1e-10 ? wd*f/b : 0;
  const w1yIm = b>1e-10 && wd>1e-10 ? wd*d/b : 0;

  // LQR steady-state for default Q=R=1
  const P_lqr_11 = a1>0 && a0>0 ? Math.sqrt(n0*n0/(a0)) : 0; // rough

  // H2 norm
  const H2sq = a1>0&&a0>0 ? n0*n0/(2*a1*a0) : 0;
  const H2   = Math.sqrt(Math.max(0, H2sq));

  // Gain margin (K_crit where a0 + K*n0 = 0, only if n0 < 0)
  const Kcrit = n0 < 0 ? -a0/n0 : Infinity;
  const PM_approx = 90 - Math.atan2(a1*wn, a0-wn*wn)*180/Math.PI;

  return (
    <div style={{ height:"100%", display:"flex", flexDirection:"column" }}>
      {/* Sub-tab bar */}
      <div style={{ display:"flex", borderBottom:`1px solid ${K.border}`,
        background:K.surf, flexShrink:0, overflowX:"auto" }}>
        {TSUBS.map(({id,label,glyph})=>{
          const on=tsub===id;
          return(
            <button key={id} onClick={()=>setTsub(id)} style={{
              padding:"8px 18px", background:on?K.bg:"transparent", border:"none",
              borderRight:`1px solid ${K.border}`, color:on?K.white:K.muted,
              cursor:"pointer", fontFamily:"inherit", fontSize:11,
              display:"flex", alignItems:"center", gap:6, whiteSpace:"nowrap",
              position:"relative", flexShrink:0,
            }}>
              <span style={{ opacity:on?1:0.5, fontSize:12 }}>{glyph}</span>{label}
              {on&&<span style={{ position:"absolute", bottom:0, left:0, right:0,
                height:2, background:K.teal, borderRadius:"1px 1px 0 0" }}/>}
            </button>
          );
        })}
      </div>

      <div style={{ flex:1, overflow:"auto", padding:"16px 20px 36px",
        fontFamily:"'IBM Plex Mono','Fira Code',Consolas,monospace" }}>
        <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:14, maxWidth:1280 }}>

        {/* ══════════════════════════════════════════════════════ */}
        {tsub === "dae" && <>
          {/* Header */}
          <div style={{ gridColumn:"1/-1", marginBottom:4 }}>
            <div style={{ fontSize:9, letterSpacing:"0.2em", textTransform:"uppercase", color:K.teal, marginBottom:3 }}>General Theory</div>
            <div style={{ fontSize:"1.05rem", color:K.white, fontWeight:700, fontFamily:"Georgia,serif", marginBottom:5 }}>
              DAE with Mass Matrix → State Space Matrices A, B, C, D
            </div>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.7 }}>
              Derivation from a semi-explicit DAE with mass matrix <Tag>M</Tag>.
              States: <Tag col={K.blue}>s</Tag>, algebraic variables: <Tag col={K.orange}>α</Tag>.
            </div>
          </div>

          <Box col={K.blue} title="Step 0 — General DAE Form">
            <Eq>
              <Tag>M</Tag> · <Tag col={K.blue}>ṡ</Tag> = <Tag col={K.green}>F</Tag>(<Tag col={K.blue}>s</Tag>, <Tag col={K.orange}>α</Tag>, u) <Muted>  ← nₛ differential eqs</Muted><br/>
              {'  0  '} = <Tag col={K.red}>G</Tag>(<Tag col={K.blue}>s</Tag>, <Tag col={K.orange}>α</Tag>, u) <Muted>  ← nₐ algebraic constraints</Muted><br/>
              <Tag col={K.amber}>y</Tag>{'   '} = <Tag col={K.purple}>H</Tag>(<Tag col={K.blue}>s</Tag>, <Tag col={K.orange}>α</Tag>, u) <Muted>  ← output equations</Muted>
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              <Tag col={K.teal}>Index-1 condition:</Tag> G_α = ∂G/∂α must be invertible at equilibrium.<br/>
              This allows solving δα = −G_α⁻¹(G_s·δs + G_u·δu) uniquely.<br/>
              <Tag col={K.amber}>Our model:</Tag> G_α = I (identity) → always satisfied ✓
            </div>
          </Box>

          <Box col={K.green} title="Step 1 — Six Jacobians at Equilibrium (s₀,α₀,u₀)">
            <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:8 }}>
              {[
                ["Fs = ∂F/∂s","n×n",K.green,"differential states → differential eqs"],
                ["Fα = ∂F/∂α","n×m",K.green,"algebraic vars → differential eqs"],
                ["Fu = ∂F/∂u","n×p",K.green,"inputs → differential eqs"],
                ["Gs = ∂G/∂s","m×n",K.red,"differential states → algebraic constraints"],
                ["Gα = ∂G/∂α","m×m",K.red,"algebraic vars → algebraic constraints (must be invertible)"],
                ["Gu = ∂G/∂u","m×p",K.red,"inputs → algebraic constraints"],
              ].map(([name,dim,col,desc])=>(
                <div key={name} style={{ display:"flex", gap:8, padding:"3px 0",
                  borderBottom:`1px solid ${K.border}`, alignItems:"baseline" }}>
                  <span style={{ color:col, fontWeight:700, minWidth:90, fontSize:11 }}>{name}</span>
                  <span style={{ color:K.muted, fontSize:9, minWidth:30 }}>{dim}</span>
                  <span style={{ color:K.muted, fontSize:9 }}>{desc}</span>
                </div>
              ))}
            </div>
          </Box>

          <Box col={K.orange} title="Step 2 — Eliminate α">
            <Eq>
              <Tag col={K.orange}>δα</Tag> = −G_α⁻¹ · (G_s·δs + G_u·δu)<br/>
              M·δṡ = <Tag col={K.blue}>(F_s − F_α·G_α⁻¹·G_s)</Tag>·δs + <Tag col={K.green}>(F_u − F_α·G_α⁻¹·G_u)</Tag>·δu
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.7 }}>
              The correction −F_α·G_α⁻¹·G_s adds the <em>indirect</em> coupling path:<br/>
              state j → algebraic α → state i, on top of direct Fs coupling.
            </div>
          </Box>

          <Box col={K.amber} title="Step 3 — State-Space Matrices">
            <Eq>
              <Tag col={K.blue}>A</Tag> = M⁻¹·(F_s − F_α·G_α⁻¹·G_s)<br/>
              <Tag col={K.green}>B</Tag> = M⁻¹·(F_u − F_α·G_α⁻¹·G_u)<br/>
              <Tag col={K.purple}>C</Tag> = H_s − H_α·G_α⁻¹·G_s<br/>
              <Tag col={K.teal}>D</Tag> = H_u − H_α·G_α⁻¹·G_u
            </Eq>
            <div style={{ padding:"6px 10px", background:K.bg, borderRadius:5, fontSize:10, color:K.muted, lineHeight:1.7 }}>
              <Tag col={K.teal}>Special case F_α=G_α=I (our model):</Tag><br/>
              A = M⁻¹·(F_s−G_s),  B = M⁻¹·F_u,  C = H_s−H_α·G_s
            </div>
          </Box>

          <Box col={K.teal} title="Applied to Model3NL (live)" wide>
            <div style={{ display:"grid", gridTemplateColumns:"repeat(4,1fr)", gap:12 }}>
              <div>
                <div style={{ fontSize:9, color:K.muted, marginBottom:5, letterSpacing:"0.08em", textTransform:"uppercase" }}>DAE (not substituted)</div>
                <div style={{ background:K.bg, borderRadius:5, padding:"7px 10px", fontSize:10.5, lineHeight:2, color:K.muted }}>
                  <span style={{color:K.orange}}>f</span>·ẋ = <span style={{color:K.blue}}>{fv(ae)}</span>x + p + u<br/>
                  <span style={{color:K.orange}}>d</span>·ẏ = <span style={{color:K.blue}}>{fv(ae)}</span>y + q<br/>
                  <span style={{color:K.orange}}>e</span>·ż = <span style={{color:K.green}}>{fv(-c)}</span>z + r<br/>
                  0 = p−<span style={{color:K.amber}}>{fv(b)}</span>y<br/>
                  0 = q+<span style={{color:K.amber}}>{fv(b)}</span>x<br/>
                  0 = r−μc·r²
                </div>
              </div>
              <div>
                <Mat label="Fs = ∂F/∂s" rows={Fs.map(r=>r.map(fv))}
                  colors={[[K.blue,K.muted,K.muted],[K.muted,K.blue,K.muted],[K.muted,K.muted,K.green]]}
                  note="diagonal — coupling only via α"/>
                <Mat label="Gs = ∂G/∂s" rows={Gs.map(r=>r.map(fv))}
                  colors={[[K.muted,K.red,K.muted],[K.red,K.muted,K.muted],[K.muted,K.muted,K.muted]]}
                  note="off-diagonal — all coupling lives here"/>
              </div>
              <div>
                <Mat label="Fs − Gs" rows={FmG.map(r=>r.map(fv))}
                  colors={[[K.blue,K.green,K.muted],[K.red,K.blue,K.muted],[K.muted,K.muted,K.green]]}/>
                <Mat label="A = M⁻¹·(Fs−Gs)" rows={Acomp.map(r=>r.map(fv))}
                  colors={[[K.blue,K.green,K.muted],[K.red,K.blue,K.muted],[K.muted,K.muted,K.green]]}/>
              </div>
              <div>
                <div style={{ fontSize:9, color:K.muted, marginBottom:5, letterSpacing:"0.08em", textTransform:"uppercase" }}>C derivation</div>
                <div style={{ background:K.bg, borderRadius:5, padding:"7px 10px", fontSize:10.5, lineHeight:1.9, color:K.muted }}>
                  H_s=[[0,1,0],[0,0,0],[1,0,0]]<br/>
                  H_α=[[0,0,0],[1,0,0],[0,0,0]]<br/>
                  H_α·G_s row1=0, row2=G_s[0], row3=0
                </div>
                <Mat label="C = Hs − Hα·Gs" rows={Ccomp.map(r=>r.map(fv))}
                  colors={[[K.muted,K.blue,K.muted],[K.muted,K.amber,K.muted],[K.teal,K.muted,K.muted]]}/>
              </div>
            </div>
          </Box>
        </>}

        {/* ══════════════════════════════════════════════════════ */}
        {tsub === "eig" && <>
          <div style={{ gridColumn:"1/-1", marginBottom:4 }}>
            <div style={{ fontSize:"1.05rem", color:K.white, fontWeight:700, fontFamily:"Georgia,serif", marginBottom:5 }}>
              Eigenvalue Analysis
            </div>
          </div>

          <Box col={K.blue} title="Characteristic Polynomial">
            <Eq>
              det(λI − A) = 0<br/>
              <Muted>For our 3×3 system (z-mode decoupled):</Muted><br/>
              (λ − λ₃) · (λ² + <Tag col={K.blue}>a₁</Tag>λ + <Tag col={K.blue}>a₀</Tag>) = 0
            </Eq>
            <Row label="a₁ = −a(μ−1)(d+f)/(df)" value={a1.toFixed(6)} col={K.blue} sub="sum of eigenvalues with sign; negative for μ>1"/>
            <Row label="a₀ = (a²(μ−1)²+b²)/(df)" value={a0.toFixed(6)} col={K.blue} sub="product of eigenvalues; always positive"/>
            <Row label="λ₃ = −c/e (decoupled)" value={fv(-c/e)} col={K.green}/>
            <Row label="disc = a₁²−4a₀" value={(a1*a1-4*a0).toFixed(6)} col={disc<0?K.blue:K.amber}
              sub={disc<0?"< 0 → complex conjugate pair":"≥ 0 → real distinct poles"}/>
          </Box>

          <Box col={K.blue} title="Eigenvalue Formulas — 2×2 Block">
            <Eq>
              λ₁,₂ = −a₁/2 ± √(a₁²−4a₀)/2<br/>
              <Muted>For complex case (disc &lt; 0):</Muted><br/>
              <Tag col={K.blue}>σ</Tag> = −a₁/2 = {fv(sigma)}  (decay rate)<br/>
              <Tag col={K.blue}>ωd</Tag> = √(4a₀−a₁²)/2 = {fv(wd)}  (damped freq)<br/>
              <Tag col={K.amber}>ωₙ</Tag> = √a₀ = {fv(wn)}  (natural freq)<br/>
              <Tag col={K.amber}>ζ</Tag>  = a₁/(2ωₙ) = {fv(zeta)}  (damping ratio)
            </Eq>
            <Row label="ωₙ = √a₀" value={fv(wn)+" r/s"} col={K.amber}/>
            <Row label="ζ = a₁/(2ωₙ)" value={fv(zeta)} col={K.amber}
              sub={zeta<0?"unstable (μ>1)":zeta<1?"underdamped":"overdamped"}/>
            <Row label="ωd = ωₙ√(1−ζ²)" value={complex?fv(wd)+" r/s":"0 (real poles)"} col={K.blue}/>
            <Row label="σ = −ζωₙ" value={fv(sigma)} col={K.blue}
              sub="real part of poles; σ<0 ↔ stable"/>
            <Row label="Time constant τ=1/|σ|" value={Math.abs(sigma)>1e-10?fv(1/Math.abs(sigma))+" s":"∞"} col={K.muted}/>
          </Box>

          <Box col={K.purple} title="Right and Left Eigenvectors">
            <Eq>
              <Muted>Right: </Muted> A·v = λ·v<br/>
              <Muted>Left:  </Muted> wᴴ·A = λ·wᴴ  (equivalently Aᵀw̄ = λ̄·w̄)<br/>
              <Muted>Biorthogonality: </Muted> wᵢᴴ·vⱼ = δᵢⱼ  (with normalisation)
            </Eq>
            {complex ? (<>
              <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8, marginBottom:6 }}>
                For our 2×2 sub-block with λ₁=σ+jωd, choosing v₁x=1:<br/>
                Row 1 of (A₂−λ₁I)·v=0 gives v₁y/v₁x = j·ωd·f/b
              </div>
              <Row label="v₁ = [1, j·ωd·f/b]ᵀ" value={`[1,  j·${fv(wd*f/b)}]`} col={K.purple}
                sub="right eigenvector (complex, normalised)"/>
              <Row label="w₁ = [1, j·ωd·d/b]ᵀ" value={`[1,  j·${fv(wd*d/b)}]`} col={K.purple}
                sub="left eigenvector (dual scaling d vs f)"/>
              <div style={{ marginTop:6, padding:"6px 8px", background:K.bg, borderRadius:5,
                fontSize:10, color:K.muted, lineHeight:1.6 }}>
                Key: v₁ has purely imaginary y-component → Im(C·v₁)≠0, Re(C·v₁)=0<br/>
                This directly implies the residues are <Tag col={K.teal}>purely imaginary</Tag>.
              </div>
            </>) : (
              <div style={{ color:K.muted, fontSize:11 }}>Real poles at current parameters — eigenvectors are real vectors.</div>
            )}
          </Box>

          <Box col={K.green} title="Modal Decomposition & Time Response">
            <Eq>
              A = V·Λ·V⁻¹  (eigendecomposition)<br/>
              x(t) = Σᵢ <Tag col={K.blue}>(wᵢᴴ·x₀)</Tag> · e<sup>λᵢt</sup> · vᵢ<br/>
              <Muted>where αᵢ = wᵢᴴ·x₀ is the modal coefficient</Muted>
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              For free response x₀=[1,0,0.5] with complex λ₁,₂=σ±jωd:
            </div>
            <Eq>
              y(t) = <Tag col={K.blue}>2·Im(α₁·C·v₁)</Tag> · e<sup>{fv(sigma)}t</sup> · sin({fv(wd)}t)<br/>
              <Muted>= </Muted>{fv(-b/(wd*d||1))}·e<sup>{fv(sigma)}t</sup>·sin({fv(wd)}t)<br/>
              z(t) = 0.5·e<sup>{fv(-c/e)}t</sup>  <Muted>(decoupled, α₃=0.5)</Muted>
            </Eq>
            <Row label="Modal coeff α₁=w₁ᴴ·x₀" value={complex?`j·${fv(b/(2*(wd||1)*d))}`:"real"} col={K.blue}
              sub="purely imaginary → y(t) is a pure sine"/>
          </Box>
        </>}

        {/* ══════════════════════════════════════════════════════ */}
        {tsub === "tf" && <>
          <div style={{ gridColumn:"1/-1", marginBottom:4 }}>
            <div style={{ fontSize:"1.05rem", color:K.white, fontWeight:700, fontFamily:"Georgia,serif", marginBottom:5 }}>
              Transfer Functions  H(s) = C(sI−A)⁻¹B + D
            </div>
          </div>

          <Box col={K.blue} title="General SISO Transfer Function">
            <Eq>
              H(s) = C(sI−A)⁻¹B + D = <Tag col={K.green}>N(s)</Tag> / <Tag col={K.blue}>D(s)</Tag><br/>
              D(s) = det(sI−A)  <Muted>(characteristic polynomial)</Muted><br/>
              N(s) = C · adj(sI−A) · B  <Muted>(numerator via cofactors)</Muted>
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              <Tag col={K.amber}>Relative degree</Tag> = deg(D) − deg(N) = number of more poles than zeros.<br/>
              For H_y: degree 2, no zeros → relative degree 2 (gain rolls off at −40dB/dec).<br/>
              For H_x: degree 2, one zero → relative degree 1 (gain rolls off at −20dB/dec).
            </div>
          </Box>

          <Box col={K.blue} title="Our Model Transfer Functions (μ-dependent)">
            <Eq>
              <Tag col={K.blue}>H_y</Tag>(s) = <Tag col={K.green}>{fv(n0)}</Tag> / (s² <span style={{color:K.blue}}>{a1>=0?"+":""}{fv(a1)}</span>s <span style={{color:K.blue}}>{a0>=0?"+":""}{fv(a0)}</span>)<br/>
              <Tag col={K.teal}>H_x</Tag>(s) = <Tag col={K.teal}>({fv(nx1)}·s {nx0>=0?"+":""}{fv(nx0)})</Tag> / (s² <span style={{color:K.blue}}>{a1>=0?"+":""}{fv(a1)}</span>s <span style={{color:K.blue}}>{a0>=0?"+":""}{fv(a0)}</span>)
            </Eq>
            <Row label="H_y numerator n₀ = −b/(df)" value={fv(n0)} col={K.blue}/>
            <Row label="H_y DC = n₀/a₀" value={fv(dc)} col={K.blue}/>
            <Row label="H_x zero = −a(μ−1)/d" value={fv(-ae/d)} col={K.teal}
              sub="crosses RHP at μ=1 (non-minimum phase for μ>1)"/>
            <Row label="H_x DC = nx₀/a₀" value={fv(dcX)} col={K.teal}/>
            <Row label="‖H_y‖₂ (Parseval)" value={a1>0&&a0>0?Math.sqrt(H2sq).toFixed(6):"unstable"} col={K.green}
              sub="√(n₀²/2a₁a₀) — only defined for stable system"/>
          </Box>

          <Box col={K.green} title="Derivation via Laplace — 2×2 Subsystem">
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              Take Laplace transform of ẋ=Ax+Bu with x₀=0:
            </div>
            <Eq>
              (sI−A₂)·X(s) = B₂·U(s)<br/>
              X(s) = (sI−A₂)⁻¹·B₂·U(s)<br/>
              Y(s) = C_y·X(s) = <Tag col={K.blue}>C_y·(sI−A₂)⁻¹·B₂</Tag>·U(s)
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              For 2×2: (sI−A₂)⁻¹ = adj(sI−A₂)/det(sI−A₂)<br/>
              det = (s−ae/f)(s−ae/d) − (b/f)(−b/d) = s² + a₁s + a₀<br/>
              C_y=[0,1] picks row 2 of adj → numerator = b/f · (1/f) → n₀ = −b/(df)
            </div>
          </Box>

          <Box col={K.amber} title="H₂ Norm via Parseval's Theorem">
            <Eq>
              {"‖H‖₂² = ∫₀^∞ h(t)² dt ="} <Tag col={K.teal}>(1/2π)∫ |H(jω)|² dω</Tag><br/>
              <Muted>For H_y(s) = n₀/(s²+a₁s+a₀) with h(t) = (n₀/ωd)·e^σt·sin(ωd·t):</Muted><br/>
              {"‖H_y‖₂² = ∫₀^∞ (n₀/ωd)²·e^(2σt)·sin²(ωd·t) dt"}<br/>
              {'       '} = (n₀/ωd)²·½·(1/|2σ| − |2σ|/(4σ²+4ωd²))<br/>
              {'       '} = <Tag col={K.green}>n₀²/(2·a₁·a₀)</Tag>  = {fv(H2sq)}
            </Eq>
            <Row label="n₀²/(2a₁a₀)" value={fv(H2sq)} col={K.green}/>
            <Row label="‖H_y‖₂" value={a1>0?H2.toFixed(6):"unstable"} col={K.green}/>
            <Row label="via trace: trace(BᵀPB)" value="= H₂² for impulse response" col={K.muted}
              sub="where P solves Lyapunov AᵀP+PA+CᵀC=0"/>
          </Box>
        </>}

        {/* ══════════════════════════════════════════════════════ */}
        {tsub === "res" && <>
          <div style={{ gridColumn:"1/-1", marginBottom:4 }}>
            <div style={{ fontSize:"1.05rem", color:K.white, fontWeight:700, fontFamily:"Georgia,serif", marginBottom:5 }}>
              Residues and Partial Fraction Expansion
            </div>
          </div>

          <Box col={K.blue} title="Partial Fraction Expansion — General">
            <Eq>
              H(s) = Σᵢ <Tag col={K.blue}>Rᵢ</Tag>/(s−λᵢ)  <Muted>(for distinct eigenvalues)</Muted><br/>
              <Tag col={K.blue}>Rᵢ</Tag> = lim_{"(s→λᵢ)"} (s−λᵢ)·H(s)<br/>
              {'    '} = C·vᵢ·(wᵢᴴ·B)  <Muted>(modal formula)</Muted>
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              where vᵢ is the <Tag col={K.blue}>right eigenvector</Tag> and wᵢ the <Tag col={K.purple}>left eigenvector</Tag> of A,
              normalised so wᵢᴴvᵢ=1.<br/>
              The residue is a scalar (for SISO) encoding both <em>controllability</em> (wᵢᴴ·B) and <em>observability</em> (C·vᵢ) of mode i.
            </div>
          </Box>

          <Box col={K.blue} title="Residues for Complex Conjugate Pair">
            <Eq>
              λ₁=σ+jωd,  λ₂=σ−jωd=conj(λ₁)<br/>
              R₁=C·v₁·(w₁ᴴ·B),  R₂=conj(R₁)<br/>
              <Muted>H(s) = R₁/(s−λ₁) + R₂/(s−λ₂) + …</Muted><br/>
              {'     '} = 2·Re(R₁·e^{"{λ₁t}"})/( |s−λ₁|² )<br/>
              <Muted>Impulse response:</Muted>  h(t) = 2·Re(R₁·e^{"{λ₁t}"}) = 2|R₁|·e^σt·sin(ωdt+∠R₁)
            </Eq>
          </Box>

          <Box col={K.teal} title="Our Model — Why Residues Are Purely Imaginary">
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8, marginBottom:8 }}>
              For H_y with C_y=[0,1,0] (picks y-state), B=[1/f, 0, 0]ᵀ:
            </div>
            <Eq>
              R₁ = C_y·v₁ · (w₁ᴴ·B)<br/>
              C_y·v₁ = [0,1,0]·[1, j·ωd·f/b, 0]ᵀ = <Tag col={K.blue}>j·ωd·f/b</Tag>  (purely imaginary)<br/>
              w₁ᴴ·B  = [1, j·ωd·d/b, 0]·[1/f, 0, 0]ᵀ = <Tag col={K.blue}>1/f</Tag>  (real)<br/>
              R₁ = (j·ωd·f/b)·(1/f) = <Tag col={K.teal}>j·ωd/b</Tag>  ✓ purely imaginary
            </Eq>
            <Row label="R₁ = j·n₀/(2·ωd)" value={complex?`j·${fv(R1im)}`:"real (overdamped)"} col={K.teal}
              sub="2nd form: R1 = n0/(λ1-λ2) = n0/(2j·ωd) → purely imaginary"/>
            <Row label="R₂ = conj(R₁)" value={complex?`−j·${fv(R1im)}`:"real"} col={K.teal}/>
            <Row label="R₃ = 0 (z uncontrollable)" value="0.0000" col={K.green}
              sub="B[z-row]=0 → w₃ᴴ·B=0 → R₃=0 always"/>
            <div style={{ marginTop:8, padding:"6px 8px", background:K.bg, borderRadius:5,
              fontSize:10.5, color:K.muted, lineHeight:1.7 }}>
              <Tag col={K.amber}>Physical meaning of Im(R₁)≠0, Re(R₁)=0:</Tag><br/>
              Input u drives the x-state (B[0]≠0 → sin coordinate of the oscillator).<br/>
              Output y reads the y-state (cos coordinate).<br/>
              Orthogonality of sin/cos → the impulse response is a pure sine with no cosine term → purely imaginary residue.
            </div>
          </Box>

          <Box col={K.amber} title="Residue → Time Response Connection">
            <Eq>
              H_y(s) = R₁/(s−λ₁) + R₂/(s−λ₂)<br/>
              h(t) = 2·|R₁|·e^σt·sin(ωdt)  <Muted>(since ∠R₁=90°)</Muted><br/>
              {'     '} = <Tag col={K.green}>{complex?fv(Math.abs(2*R1im)*1):fv(0)}</Tag>·e<sup>{fv(sigma)}t</sup>·sin({fv(wd)}t)<br/>
              <Muted>Alternatively: ‖H‖₂² = π·Σᵢ |Rᵢ|²/|Re(λᵢ)| (residue-sum formula)</Muted>
            </Eq>
            <Row label="2|R₁| = |n₀|/ωd" value={complex?fv(Math.abs(n0)/(wd||1)):"—"} col={K.green}
              sub="impulse response amplitude"/>
            <Row label="‖H‖₂² via residues" value={complex&&a1>0?fv(H2sq):"—"} col={K.green}
              sub="π·|R₁|²/|σ| + π·|R₂|²/|σ| = 2π·R1im²/|σ|"/>
          </Box>
        </>}

        {/* ══════════════════════════════════════════════════════ */}
        {tsub === "lqr" && <>
          <div style={{ gridColumn:"1/-1", marginBottom:4 }}>
            <div style={{ fontSize:"1.05rem", color:K.white, fontWeight:700, fontFamily:"Georgia,serif", marginBottom:5 }}>
              Linear Quadratic Regulator (LQR)
            </div>
          </div>

          <Box col={K.green} title="Problem Formulation">
            <Eq>
              min_u J = ∫₀^∞ ( x<sup>T</sup><Tag col={K.amber}>Q</Tag>x + u<sup>T</sup><Tag col={K.orange}>R</Tag>u ) dt<br/>
              subject to: ẋ = Ax + Bu,  x(0) = x₀
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              <Tag col={K.amber}>Q ∈ ℝⁿˣⁿ</Tag>: state cost matrix (Q ≥ 0, symmetric).<br/>
              <Tag col={K.orange}>R ∈ ℝᵖˣᵖ</Tag>: input cost matrix (R &gt; 0, symmetric).<br/>
              Q/R ratio: large → aggressive control; small → gentle, cheap control.
            </div>
          </Box>

          <Box col={K.green} title="Solution via CARE">
            <Eq>
              <Tag col={K.green}>Continuous Algebraic Riccati Equation (CARE):</Tag><br/>
              A<sup>T</sup>P + PA − PBR⁻¹B<sup>T</sup>P + Q = 0<br/>
              <Muted>Optimal gain: </Muted> <Tag col={K.blue}>K = R⁻¹B<sup>T</sup>P</Tag><br/>
              <Muted>Optimal control: </Muted> u* = −<Tag col={K.blue}>K</Tag>·x<br/>
              <Muted>Closed-loop: </Muted> ẋ = (A − B<Tag col={K.blue}>K</Tag>)x
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              P is the unique positive-definite solution when (A,B) is stabilisable and (A,Q^{"{1/2}"}) is detectable.<br/>
              Optimal cost from x₀: J* = x₀ᵀPx₀.<br/>
              P[i,i] gives the marginal cost of initial displacement in state i.
            </div>
          </Box>

          <Box col={K.amber} title="Stability Guarantees">
            <Eq>
              <Muted>All eigenvalues of (A−BK) are in LHP ✓</Muted><br/>
              <Tag col={K.amber}>Infinite gain margin:</Tag> ½ ≤ σ_min(I + K(jωI−A)⁻¹B) for all ω<br/>
              <Tag col={K.amber}>Phase margin ≥ 60°</Tag> for SISO systems<br/>
              <Muted>These hold for any Q≥0, R&gt;0 when (A,B) controllable</Muted>
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              <Tag col={K.red}>Nonlinear caveat (μ&gt;1):</Tag> LQR guarantees apply to the linearisation only.
              For the full nonlinear system the closed-loop may still be attracted to the limit cycle from large ICs.
            </div>
          </Box>

          <Box col={K.blue} title="Interpretation of CARE Solution P">
            <Eq>
              J* = x₀<sup>T</sup>Px₀ = Σᵢⱼ P[i,j]·x₀[i]·x₀[j]<br/>
              P[i,i]: cost of unit displacement in state i<br/>
              P[i,j]: cross-cost between states i and j<br/>
              <Muted>Lyapunov function: V(x) = x<sup>T</sup>Px, V̇ = −(x<sup>T</sup>Qx+u*<sup>T</sup>Ru*) ≤ 0</Muted>
            </Eq>
            <div style={{ padding:"6px 8px", background:K.bg, borderRadius:5,
              fontSize:10, color:K.muted, lineHeight:1.7, marginTop:4 }}>
              <Tag col={K.teal}>Connection to Gramians:</Tag> As R→0, P→∞ (aggressive),
              as Q→0, P→0 (passive). The controllability Gramian Wc is the "B=I, Q=I, R→∞" limit of P⁻¹.
            </div>
          </Box>
        </>}

        {/* ══════════════════════════════════════════════════════ */}
        {tsub === "luenb" && <>
          <div style={{ gridColumn:"1/-1", marginBottom:4 }}>
            <div style={{ fontSize:"1.05rem", color:K.white, fontWeight:700, fontFamily:"Georgia,serif", marginBottom:5 }}>
              Luenberger Observer (State Estimator)
            </div>
          </div>

          <Box col={K.purple} title="Problem Formulation">
            <Eq>
              <Muted>Plant: </Muted> ẋ = Ax + Bu,  y = Cx<br/>
              <Muted>Observer: </Muted> ẋ̂ = Ax̂ + Bu + <Tag col={K.purple}>L</Tag>(y − Cx̂)<br/>
              <Muted>Error:  </Muted> ė = (A − <Tag col={K.purple}>L</Tag>C)e,  e = x − x̂
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              Choose <Tag col={K.purple}>L</Tag> so that eigenvalues of (A−LC) are stable and fast (typically 3–5× faster than controller poles).
              The innovation term L(y−Cx̂) corrects the estimate when it drifts from measurement.
            </div>
          </Box>

          <Box col={K.purple} title="Ackermann's Formula">
            <Eq>
              <Tag col={K.purple}>L</Tag> = p_cl(A) · M_o⁻¹ · eₙ<br/>
              <Muted>where: </Muted>M_o = [C; CA; CA²; …; CAⁿ⁻¹]  (observability matrix)<br/>
              {'       '}p_cl(A) = desired char. poly evaluated at A<br/>
              {'       '}eₙ = last basis vector [0,…,0,1]ᵀ
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              <Tag col={K.amber}>Dual to pole placement:</Tag> observer design on (A,C) is identical to controller design on (Aᵀ, Cᵀ).
              Same Ackermann formula applies with A↔Aᵀ, B↔Cᵀ, e₁↔eₙ.
            </div>
          </Box>

          <Box col={K.amber} title="Separation Principle">
            <Eq>
              <Muted>Combined state: </Muted>[x; e],  e=x−x̂<br/>
              {'  '}[ẋ]   [A−BK  BK] [x]<br/>
              {'  '}[ė] = [  0  A−LC][e]<br/>
              <Muted>Spectrum = eig(A−BK) ∪ eig(A−LC) ✓</Muted>
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              <Tag col={K.green}>Linear systems:</Tag> controller and observer can be designed independently.
              The combined system is stable iff both (A−BK) and (A−LC) are stable.<br/>
              <Tag col={K.red}>Nonlinear (μ&gt;1):</Tag> the error e feeds back through the nonlinear term,
              breaking the triangular structure. The separation principle does not hold exactly.
            </div>
          </Box>

          <Box col={K.teal} title="Observer Conditions">
            <Eq>
              <Muted>Necessary: </Muted>(A, C) must be <Tag col={K.teal}>observable</Tag><br/>
              rank([C; CA; …; CAⁿ⁻¹]) = n<br/>
              <Muted>Equivalent: </Muted> rank([λI−A; C]) = n  ∀ λ ∈ ℂ  (PBH test)<br/>
              <Muted>Our model (μ=0): </Muted>z unobservable → rank=2&lt;3<br/>
              <Muted>Our model (μ&gt;0): </Muted>z observable → rank=3 ✓
            </Eq>
            <Row label="Observer for z (μ>0)" value={mu>0?"lz = desired_pole − (−c/e)":"not observable at μ=0"} col={mu>0?K.green:K.muted}
              sub="z observer uses predicted z_ss = μ·r̂² as internal model"/>
          </Box>
        </>}

        {/* ══════════════════════════════════════════════════════ */}
        {tsub === "kf" && <>
          <div style={{ gridColumn:"1/-1", marginBottom:4 }}>
            <div style={{ fontSize:"1.05rem", color:K.white, fontWeight:700, fontFamily:"Georgia,serif", marginBottom:5 }}>
              Kalman Filter (Optimal State Estimator)
            </div>
          </div>

          <Box col={K.purple} title="Stochastic System Model">
            <Eq>
              ẋ = Ax + Bu + w,  {'  '}<Tag col={K.amber}>w ~ N(0, Qn)</Tag>  (process noise)<br/>
              y = Cx + v,       {'  '}<Tag col={K.orange}>v ~ N(0, Rn)</Tag>  (measurement noise)<br/>
              <Muted>Kalman filter: </Muted>ẋ̂ = Ax̂ + Bu + <Tag col={K.purple}>L</Tag>(y − Cx̂)
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              <Tag col={K.amber}>Qn</Tag>: how much we trust the model (large → model uncertain, trust measurement).<br/>
              <Tag col={K.orange}>Rn</Tag>: how much we trust the measurement (large → noisy sensor, trust model).<br/>
              The Kalman gain L optimally balances these two uncertainties.
            </div>
          </Box>

          <Box col={K.purple} title="Filter CARE and Optimal Gain">
            <Eq>
              <Tag col={K.purple}>Filter CARE:</Tag><br/>
              AS + SAᵀ − SCᵀRn⁻¹CS + Qn = 0<br/>
              <Tag col={K.purple}>L</Tag> = S·Cᵀ·Rn⁻¹<br/>
              <Muted>S = steady-state error covariance: E[(x−x̂)(x−x̂)ᵀ] → S</Muted>
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              S[i,i] is the steady-state variance of the i-th state estimation error.<br/>
              √S[i,i] is the 1-σ estimation accuracy for state i.
            </div>
          </Box>

          <Box col={K.amber} title="LQR–Kalman Duality">
            <Eq>
              <Tag col={K.green}>LQR:</Tag> AᵀP+PA−PBR⁻¹BᵀP+Q=0  →  K=R⁻¹BᵀP<br/>
              <Tag col={K.purple}>KF: </Tag> AS+SAᵀ−SCᵀRn⁻¹CS+Qn=0 →  L=SCᵀRn⁻¹<br/>
              <Tag col={K.teal}>Substitution:</Tag> A↔Aᵀ,  B↔Cᵀ,  Q↔Qn,  R↔Rn
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              The filter CARE is the LQR CARE for the dual system (Aᵀ, Cᵀ, Qn, Rn).
              This allows the same numerical solver to be reused for both problems.
            </div>
          </Box>

          <Box col={K.teal} title="LQG: Combining LQR + KF">
            <Eq>
              u = −K·x̂  (use estimate, not true state)<br/>
              <Muted>Closed-loop (4n×4n system):</Muted><br/>
              [ẋ]   [A−BK   BK  ] [x]<br/>
              [ė] = [ 0    A−LC ] [e]<br/>
              <Muted>Optimal if (A,B) stabilisable and (A,C) detectable</Muted>
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              <Tag col={K.green}>Certainty Equivalence Principle:</Tag> replacing x by x̂ in LQR is optimal for linear systems with Gaussian noise.<br/>
              <Tag col={K.red}>Nonlinear (μ&gt;1):</Tag> CEP does not hold. Use EKF (re-linearise around x̂) or particle filters for global optimality.
            </div>
          </Box>
        </>}

        {/* ══════════════════════════════════════════════════════ */}
        {tsub === "bode" && <>
          <div style={{ gridColumn:"1/-1", marginBottom:4 }}>
            <div style={{ fontSize:"1.05rem", color:K.white, fontWeight:700, fontFamily:"Georgia,serif", marginBottom:5 }}>
              Bode Plot — Frequency Response
            </div>
          </div>

          <Box col={K.blue} title="Definition">
            <Eq>
              H(jω) = H(s)|_{"s=jω"} = Re(H) + j·Im(H)<br/>
              <Tag col={K.blue}>|H(jω)|</Tag> [dB] = 20·log₁₀|H(jω)| = 20·log₁₀√(Re²+Im²)<br/>
              <Tag col={K.amber}>∠H(jω)</Tag> [°]  = atan2(Im, Re) · 180/π
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              The Bode plot shows two separate graphs vs log(ω): magnitude in dB and phase in degrees.
              Logarithmic frequency axis compresses the wide frequency range into a readable linear scale.
            </div>
          </Box>

          <Box col={K.blue} title="For H_y(s) = n₀ / (s²+a₁s+a₀)">
            <Eq>
              H_y(jω) = n₀ / ((a₀−ω²) + j·a₁ω)<br/>
              |H_y|² = n₀² / ((a₀−ω²)² + (a₁ω)²)<br/>
              ∠H_y  = −atan2(a₁ω, a₀−ω²)
            </Eq>
            <Row label="DC gain |H_y(0)| = |n₀/a₀|" value={fv(Math.abs(dc))+" = "+fv(20*Math.log10(Math.abs(dc)))+" dB"} col={K.blue}/>
            <Row label="At ω=ωₙ: |H_y| = |n₀|/(a₁·ωₙ)" value={a1>0?fv(Math.abs(n0)/(a1*wn))+" = "+fv(20*Math.log10(Math.abs(n0)/(a1*(wn||1))))+" dB":"—"} col={K.amber}
              sub="resonance peak = 1/(2ζ) times DC gain"/>
            <Row label="Phase at ω=ωₙ" value="−90° (exactly)" col={K.amber}
              sub="always −90° at natural frequency for 2nd-order system"/>
            <Row label="High-ω slope" value="−40 dB/dec (relative degree 2)" col={K.muted}/>
          </Box>

          <Box col={K.teal} title="Asymptotic (Bode) Approximations">
            <Eq>
              <Muted>Low freq (ω ≪ ωₙ): </Muted>|H_y| ≈ <Tag col={K.blue}>{fv(Math.abs(dc))}</Tag>  (flat, DC gain)<br/>
              <Muted>High freq (ω ≫ ωₙ): </Muted>|H_y| ≈ |n₀|/ω²  (−40 dB/dec)<br/>
              <Muted>Corner at ω = ωₙ = </Muted><Tag col={K.amber}>{fv(wn)}</Tag> r/s<br/>
              <Muted>Phase: </Muted>0° → −90° (at ωₙ) → −180° (high freq)
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              <Tag col={K.teal}>H_x has one zero</Tag> at s=−a(μ−1)/d = {fv(-ae/d)}.<br/>
              For μ&lt;1 this zero is in LHP → minimum phase → phase starts at 0°, ends at −90° (rel. degree 1).<br/>
              For μ&gt;1 this zero enters RHP → non-minimum phase → extra phase lag.
            </div>
          </Box>

          <Box col={K.amber} title="Gain and Phase Margins from Bode">
            <Eq>
              <Tag col={K.green}>Gain Margin (GM):</Tag>  1/|G(jω_pc)|  at phase crossover ω_pc<br/>
              <Muted>(where ∠G(jω_pc) = −180°)</Muted><br/>
              <Tag col={K.blue}>Phase Margin (PM):</Tag>  180° + ∠G(jω_gc)  at gain crossover ω_gc<br/>
              <Muted>(where |G(jω_gc)| = 1)</Muted>
            </Eq>
            <Row label="GM (K_crit = −a₀/n₀)" value={isFinite(Kcrit)?fv(Kcrit):"∞ (stable TF)"} col={K.green}
              sub="gain where Re(poles)→0"/>
            <Row label="PM ≈ 90° − atan2(a₁ωₙ, a₀−ωₙ²)" value={fv(PM_approx)+"°"} col={K.blue}
              sub="rough estimate at ω≈ωₙ"/>
            <Row label="Rule of thumb" value="PM ≥ 30° → acceptable, ≥ 45° → robust" col={K.muted}/>
          </Box>
        </>}

        {/* ══════════════════════════════════════════════════════ */}
        {tsub === "nyq" && <>
          <div style={{ gridColumn:"1/-1", marginBottom:4 }}>
            <div style={{ fontSize:"1.05rem", color:K.white, fontWeight:700, fontFamily:"Georgia,serif", marginBottom:5 }}>
              Nyquist Plot and Stability Criterion
            </div>
          </div>

          <Box col={K.blue} title="Nyquist Contour and Encirclement Theorem">
            <Eq>
              <Tag col={K.blue}>Nyquist criterion:</Tag>  Z = P − N<br/>
              Z: CL RHP poles,  P: OL RHP poles,  N: CW encirclements of −1<br/>
              <Muted>For stable OL (P=0): stable CL ↔ N=0 (no encirclement of −1)</Muted>
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              The Nyquist plot traces H(jω) for ω: −∞→+∞ in the complex plane.
              In practice: plot ω: 0→∞ (positive branch) and its mirror ω: 0→−∞ (conjugate branch).
              The curve starts at H(0) = DC gain and spirals to 0 as ω→∞.
            </div>
          </Box>

          <Box col={K.blue} title="Margins from Nyquist">
            <Eq>
              <Tag col={K.green}>GM</Tag> = distance from real axis crossing to −1<br/>
              {'    '} = 1/|H(jω_pc)|  where  ∠H(jω_pc) = −180°<br/>
              <Tag col={K.blue}>PM</Tag> = angle between unit circle crossing and −180° ray<br/>
              {'    '} = 180° + ∠H(jω_gc)  where  |H(jω_gc)| = 1
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              <Tag col={K.teal}>For our system (μ&lt;1, H_y stable):</Tag> P=0, so no encirclements needed.
              H_y(0)={fv(dc)}, |H_y(0)|&lt;1 → safe margin from −1.
            </div>
            <Row label="H_y(0) = DC gain" value={fv(dc)} col={K.blue}
              sub={Math.abs(dc)<1?"< 1 → Nyquist starts inside unit circle, safe":"≥ 1 → Nyquist starts outside unit circle"}/>
            <Row label="H_x(0) = DC gain (x-output)" value={fv(dcX)} col={K.teal}/>
          </Box>

          <Box col={K.amber} title="Relationship to Bode">
            <Eq>
              <Muted>Bode: separate |H(jω)| and ∠H(jω) vs log(ω)</Muted><br/>
              <Muted>Nyquist: combined Re(H)–Im(H) parametric in ω</Muted><br/>
              <Tag col={K.amber}>Gain margin on Bode: </Tag>|H|_dB at ∠H=−180°<br/>
              <Tag col={K.amber}>Phase margin on Bode: </Tag>180°+∠H at |H|=0dB<br/>
              <Muted>Both read from Bode, visualised geometrically on Nyquist</Muted>
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              Nyquist is more powerful for RHP-pole OL systems (P&gt;0), unstable plants, or systems with transport delay.
              Bode is easier to read and sufficient for most stable OL SISO designs.
            </div>
          </Box>

          <Box col={K.teal} title="Sensitivity and Complementary Sensitivity">
            <Eq>
              <Tag col={K.teal}>S(jω)</Tag> = 1/(1+H(jω))  (sensitivity)<br/>
              <Tag col={K.teal}>T(jω)</Tag> = H(jω)/(1+H(jω))  (complementary sensitivity)<br/>
              S + T = 1  (waterbed identity)<br/>
              |S(jω)|_max ≥ 1/GM,  |T(jω)|_max ≥ 1/PM  (Bode integral constraints)
            </Eq>
            <div style={{ fontSize:10.5, color:K.muted, lineHeight:1.8 }}>
              <Tag col={K.amber}>Waterbed effect:</Tag> you cannot make |S| small at all frequencies simultaneously.
              Suppressing disturbances in one band amplifies them in another.
              The Bode integral ∫₀^∞ log|S(jω)|dω is fixed by the OL RHP poles.
            </div>
          </Box>
        </>}

        </div>
      </div>
    </div>
  );
}
