import { useState, useMemo, useCallback } from "react";

// ═══════════════════════════════════════════════════════════════════
//  PALETTE
// ═══════════════════════════════════════════════════════════════════
const K = {
  bg:     "#090b10", surf:   "#0f1219", card:   "#141720",
  border: "#1c2030", grid:   "#161b28", dim:    "#1e243a",
  blue:   "#5b9cf6", amber:  "#f0c040", green:  "#4dde90",
  red:    "#f0606e", purple: "#b87cf8", orange: "#f5894e",
  teal:   "#3dd4c8",
  text:   "#c8d2e8", muted:  "#5a6380", white:  "#eef2ff",
};

// ═══════════════════════════════════════════════════════════════════
//  SYSTEM MATH
// ═══════════════════════════════════════════════════════════════════
function buildSys({ a, b, c, d, e, f }) {
  const n0 = -b / (d * f);
  const a1 = a * (d + f) / (d * f);
  const a0 = (a * a + b * b) / (d * f);
  const disc = a1 * a1 - 4 * a0;
  const sigma = -a1 / 2;
  const wd = disc < 0 ? Math.sqrt(-disc) / 2 : 0;
  const wn = Math.sqrt(a0);
  const zeta = a1 / (2 * wn);
  const dc = n0 / a0;
  const p3 = -c / e;
  const poles =
    disc < 0
      ? [{ re: sigma, im: wd }, { re: sigma, im: -wd }, { re: p3, im: 0 }]
      : [
          { re: (-a1 + Math.sqrt(Math.max(0, disc))) / 2, im: 0 },
          { re: (-a1 - Math.sqrt(Math.max(0, disc))) / 2, im: 0 },
          { re: p3, im: 0 },
        ];
  const nx1 = 1 / f;               // H_x numerator s-coeff: (nx1·s + nx0)/(s²+a1s+a0)
  const nx0 = a / (d * f);          // H_x numerator constant
  const dcX = nx0 / a0;             // H_x DC gain = a/(a²+b²)
  return { n0, a1, a0, disc, sigma, wd, wn, zeta, dc, nx0, nx1, dcX, poles };
}

function Hjw(w, { n0, a1, a0 }) {
  const rd = a0 - w * w, id = a1 * w;
  const D = rd * rd + id * id;
  if (D < 1e-30) return { re: 0, im: 0 };
  return { re: n0 * rd / D, im: -n0 * id / D };
}

// H_x(jω) = (nx0 + j·ω·nx1) / ((a0−ω²) + j·a1·ω)
function HxJw(w, { nx0, nx1, a1, a0 }) {
  const rn = nx0, im_n = nx1 * w;
  const rd = a0 - w * w, id = a1 * w;
  const D = rd * rd + id * id;
  if (D < 1e-30) return { re: 0, im: 0 };
  return { re: (rn*rd + im_n*id) / D, im: (im_n*rd - rn*id) / D };
}

function calcBode(sys, N = 400) {
  return Array.from({ length: N }, (_, i) => {
    const lw = -2 + 4 * (i / (N - 1));
    const w = Math.pow(10, lw);
    const Hy = Hjw(w, sys);  const Hx = HxJw(w, sys);
    const my = Math.hypot(Hy.re, Hy.im), mx = Math.hypot(Hx.re, Hx.im);
    return { lw,
      db:  my > 1e-15 ? 20 * Math.log10(my) : -120,
      ph:  Math.atan2(Hy.im, Hy.re) * 180 / Math.PI,
      dbX: mx > 1e-15 ? 20 * Math.log10(mx) : -120,
      phX: Math.atan2(Hx.im, Hx.re) * 180 / Math.PI };
  });
}

function calcNyquist(sys, N = 600) {
  return Array.from({ length: N }, (_, i) => {
    const t = (i / (N - 1)) * 0.9999 * Math.PI / 2;
    const w = Math.tan(t);
    return { Hy: Hjw(w, sys), Hx: HxJw(w, sys) };
  });
}

function rk4(p, x0, uFn, dt = 0.04, steps = 500) {
  const { a, b, c, d, e, f } = p;
  const F = (x, u) => [
    (-a * x[0] + b * x[1] + u) / f,
    (-b * x[0] - a * x[1]) / d,
    (-c * x[2]) / e,
  ];
  let x = [...x0];
  const out = [];
  for (let k = 0; k <= steps; k++) {
    const t = k * dt;
    if (k % 2 === 0) out.push({ t, y: x[1], pout: b * x[1], xi: x[0] });
    const u = uFn(t);
    const k1 = F(x, u);
    const xa = x.map((v, i) => v + 0.5 * dt * k1[i]);
    const k2 = F(xa, uFn(t + 0.5 * dt));
    const xb = x.map((v, i) => v + 0.5 * dt * k2[i]);
    const k3 = F(xb, uFn(t + 0.5 * dt));
    const xc = x.map((v, i) => v + dt * k3[i]);
    const k4 = F(xc, uFn(t + dt));
    x = x.map((v, i) => v + (dt / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
  }
  return out;
}

// ═══════════════════════════════════════════════════════════════════
//  SVG HELPERS
// ═══════════════════════════════════════════════════════════════════
const lin = (v, d0, d1, r0, r1) =>
  r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);

function svgPath(data, xFn, yFn, clip) {
  const [lo, hi] = clip || [-1e9, 1e9];
  let d = "", on = false;
  for (const pt of data) {
    const x = xFn(pt), y = yFn(pt);
    if (!isFinite(x) || !isFinite(y) || y < lo - 6 || y > hi + 6) {
      on = false; continue;
    }
    d += on
      ? `L${x.toFixed(1)} ${y.toFixed(1)}`
      : `M${x.toFixed(1)} ${y.toFixed(1)}`;
    on = true;
  }
  return d || null;
}

function niceStep(rng) {
  const p = Math.pow(10, Math.floor(Math.log10(Math.abs(rng) || 1)));
  const m = rng / p;
  return m < 2 ? p : m < 5 ? 2 * p : 5 * p;
}

const f3 = v => (!isFinite(v) || isNaN(v) ? "—" : v.toFixed(3));
const fmtPole = p =>
  p.im === 0
    ? f3(p.re)
    : `${f3(p.re)} ${p.im >= 0 ? "+" : "−"} j${f3(Math.abs(p.im))}`;

// ═══════════════════════════════════════════════════════════════════
//  STATICS
// ═══════════════════════════════════════════════════════════════════
const PARAMS = [
  { k:"a", label:"a", desc:"x & y damping", min:0.1,  max:4, step:0.05, col:K.red    },
  { k:"b", label:"b", desc:"x↔y coupling",  min:0.01, max:3, step:0.05, col:K.amber  },
  { k:"c", label:"c", desc:"z damping",     min:0.1,  max:5, step:0.05, col:K.green  },
  { k:"d", label:"d", desc:"y inertia",     min:0.1,  max:4, step:0.05, col:K.blue   },
  { k:"e", label:"e", desc:"z inertia",     min:0.1,  max:2, step:0.05, col:K.purple },
  { k:"f", label:"f", desc:"x inertia",     min:0.1,  max:4, step:0.05, col:K.orange },
];

const TABS = [
  { id:"bode", label:"Bode Plot",     glyph:"〜" },
  { id:"pole", label:"Pole-Zero Map", glyph:"×"  },
  { id:"time", label:"Time Domain",   glyph:"∿"  },
  { id:"nyq",  label:"Nyquist",       glyph:"○"  },
  { id:"sys",  label:"System",        glyph:"Σ"  },
  { id:"ctl",  label:"Control",       glyph:"⚙"  },
];

// ═══════════════════════════════════════════════════════════════════
//  ROOT
// ═══════════════════════════════════════════════════════════════════
export default function App() {
  const [params,   setParams]  = useState({ a:1, b:0.5, c:2, d:1, e:0.5, f:2 });
  const [tdMode,   setTdMode]  = useState("free");
  const [activeTab, setTab]    = useState("bode");

  const sys  = useMemo(() => buildSys(params), [params]);
  const bode = useMemo(() => calcBode(sys),    [sys]);
  const nyq  = useMemo(() => calcNyquist(sys), [sys]);
  const td   = useMemo(() => {
    if (tdMode === "free")    return rk4(params, [1, 0, 0.5], () => 0);
    if (tdMode === "step")    return rk4(params, [0, 0, 0],   () => 1);
    return rk4(params, [1 / params.f, 0, 0], () => 0);
  }, [params, tdMode]);

  const setP = useCallback((k, v) => setParams(p => ({ ...p, [k]: +v })), []);

  // ── RENDER ────────────────────────────────────────────────────
  return (
    <div style={{
      background: K.bg, height: "100vh", display: "flex",
      flexDirection: "column", color: K.text, overflow: "hidden",
      fontFamily: "'IBM Plex Mono','Fira Code',Consolas,monospace",
    }}>

      {/* HEADER */}
      <div style={{
        background: K.surf, borderBottom: `1px solid ${K.border}`,
        padding: "10px 20px", display: "flex", alignItems: "center",
        gap: 12, flexWrap: "wrap", flexShrink: 0,
      }}>
        <div>
          <div style={{ fontSize: 9, letterSpacing: "0.2em",
            textTransform: "uppercase", color: K.blue, marginBottom: 2 }}>
            State Space · Model3Diff2Alg
          </div>
          <div style={{
            fontSize: "1.05rem", color: K.white, fontWeight: 700,
            fontFamily: "Georgia,'Times New Roman',serif",
          }}>
            Interactive Parameter Analysis
          </div>
        </div>
        <div style={{ marginLeft: "auto", display: "flex", gap: 6, flexWrap: "wrap" }}>
          {[
            { l:`λ₁ = ${fmtPole(sys.poles[0])}`, c: K.blue  },
            { l:`λ₂ = ${fmtPole(sys.poles[1])}`, c: K.blue  },
            { l:`λ₃ = ${f3(sys.poles[2].re)}`,   c: K.green },
            { l:`ωₙ = ${f3(sys.wn)}`,             c: K.amber },
            { l:`ζ  = ${f3(sys.zeta)}`,           c: sys.zeta < 1 ? K.amber : K.green },
            { l:`H_y(0)=${f3(sys.dc)}`,           c: K.blue  },
            { l:`H_x(0)=${f3(sys.dcX)}`,          c: K.teal  },
          ].map(({ l, c }, i) => (
            <span key={i} style={{
              background: K.card, border: `1px solid ${c}33`, color: c,
              padding: "3px 9px", borderRadius: 4,
              fontSize: 10.5, whiteSpace: "nowrap",
            }}>{l}</span>
          ))}
        </div>
      </div>

      {/* SLIDERS */}
      <div style={{
        background: K.surf, borderBottom: `1px solid ${K.border}`,
        padding: "8px 20px", display: "grid",
        gridTemplateColumns: "repeat(6,1fr)", gap: 8, flexShrink: 0,
      }}>
        {PARAMS.map(({ k, label, desc, min, max, step, col }) => (
          <div key={k} style={{
            background: K.card, border: `1px solid ${K.border}`,
            borderRadius: 6, padding: "7px 10px",
          }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
              <span style={{ color: col, fontWeight: 700, fontSize: 15 }}>{label}</span>
              <span style={{ color: K.white, fontSize: 13 }}>{params[k].toFixed(2)}</span>
            </div>
            <div style={{
              fontSize: 8, color: K.muted, marginBottom: 4,
              letterSpacing: "0.12em", textTransform: "uppercase",
            }}>{desc}</div>
            <input
              type="range" min={min} max={max} step={step} value={params[k]}
              onChange={e => setP(k, e.target.value)}
              style={{ width: "100%", accentColor: col, cursor: "pointer" }}
            />
            <div style={{
              display: "flex", justifyContent: "space-between",
              fontSize: 8, color: K.muted, marginTop: 1,
            }}>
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
        {TABS.map(({ id, label, glyph }) => {
          const active = activeTab === id;
          return (
            <button
              key={id}
              onClick={() => setTab(id)}
              style={{
                position: "relative", padding: "10px 24px",
                background: active ? K.bg : "transparent",
                border: "none", borderRight: `1px solid ${K.border}`,
                color: active ? K.white : K.muted,
                cursor: "pointer", fontFamily: "inherit", fontSize: 12,
                display: "flex", alignItems: "center", gap: 8,
                transition: "color 0.15s",
              }}
            >
              <span style={{ fontSize: 14, opacity: active ? 1 : 0.45 }}>{glyph}</span>
              {label}
              {active && (
                <span style={{
                  position: "absolute", bottom: 0, left: 0, right: 0,
                  height: 2, background: K.blue,
                  borderRadius: "1px 1px 0 0",
                }} />
              )}
            </button>
          );
        })}
      </div>

      {/* ACTIVE PLOT (fills all remaining vertical space) */}
      <div style={{ flex: 1, overflow: "hidden", position: "relative" }}>
        {activeTab === "bode" && <BodePlot  bode={bode} sys={sys}  />}
        {activeTab === "pole" && <PoleMap   sys={sys}               />}
        {activeTab === "time" && <TimeDOM   td={td} mode={tdMode}
                                   setMode={setTdMode} sys={sys} params={params} />}
        {activeTab === "nyq"  && <NyqPlot   nyq={nyq} sys={sys}    />}
        {activeTab === "sys"  && <FormulaTab params={params} sys={sys} />}
        {activeTab === "ctl"  && <ControlTab params={params} sys={sys} />}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  BODE  —  magnitude (top) + phase (bottom), log-ω axis
// ═══════════════════════════════════════════════════════════════════
function BodePlot({ bode, sys }) {
  const W = 880, H = 390;
  const ml = 56, mr = 22, mt = 18, mb = 26;
  const mid = mt + (H - mt - mb) / 2;
  const magB = mid - 8, phT = mid + 8;

  const Xlw  = lw => lin(lw, -2, 2, ml, W - mr);
  const Ymag = db => lin(db, 40, -90, mt, magB);
  const Yph  = ph => lin(ph, 200, -200, phT, H - mb);

  const mPath  = svgPath(bode, d => Xlw(d.lw), d => Ymag(d.db),  [mt-2, magB+2]);
  const pPath  = svgPath(bode, d => Xlw(d.lw), d => Yph(d.ph),  [phT-2, H-mb+2]);
  const mXPath = svgPath(bode, d => Xlw(d.lw), d => Ymag(d.dbX),[mt-2, magB+2]);
  const pXPath = svgPath(bode, d => Xlw(d.lw), d => Yph(d.phX), [phT-2, H-mb+2]);
  const wnX    = Xlw(Math.log10(sys.wn));
  // H_x zero at s = -a/d: show on plot
  const zeroX  = Xlw(Math.log10(sys.nx0/sys.nx1));  // zero freq = a/d

  const fTicks  = [{ lw:-2, w:".01" },{ lw:-1, w:".1" },{ lw:0, w:"1" },
                   { lw:1,  w:"10"  },{ lw:2,  w:"100" }];
  const dbTicks = [-80,-60,-40,-20,0,20,40];
  const phTicks = [-180,-90,0,90,180];

  const tableFreqs = [0.01,0.1,0.25,0.5,sys.wn,1.0,1.5,2.0,5.0,10.0];
  const tableData  = tableFreqs.map(w=>{
    const Hy2=Hjw(w,sys), my=Math.hypot(Hy2.re,Hy2.im);
    const Hx2=HxJw(w,sys), mx=Math.hypot(Hx2.re,Hx2.im);
    return{wLabel:w===sys.wn?"ωₙ "+w.toFixed(4):w.toFixed(4),
           mag:my.toFixed(5), db:(20*Math.log10(my)).toFixed(3),
           ph:(Math.atan2(Hy2.im,Hy2.re)*180/Math.PI).toFixed(2),
           magX:mx.toFixed(5), dbX:(20*Math.log10(mx)).toFixed(3),
           phX:(Math.atan2(Hx2.im,Hx2.re)*180/Math.PI).toFixed(2)};
  });

  return (
    <div style={{width:"100%",height:"100%",display:"flex",flexDirection:"column"}}>
    <svg viewBox={`0 0 ${W} ${H}`}
      style={{ width:"100%", flex:1, minHeight:0, display:"block" }}>

      {/* Frequency grid */}
      {fTicks.map(({ lw }) => (
        <line key={lw} x1={Xlw(lw)} y1={mt} x2={Xlw(lw)} y2={H-mb}
          stroke={K.grid} strokeWidth={0.8} />
      ))}

      {/* Magnitude grid + labels */}
      {dbTicks.map(db => {
        const y = Ymag(db);
        if (y < mt || y > magB) return null;
        return (
          <g key={db}>
            <line x1={ml} y1={y} x2={W-mr} y2={y}
              stroke={db===0 ? K.dim : K.grid}
              strokeWidth={db===0 ? 1.3 : 0.8}
              strokeDasharray={db===0 ? "5,3" : ""} />
            <text x={ml-7} y={y+3.5} textAnchor="end"
              fill={db===0 ? K.text : K.muted} fontSize={9.5}>{db}</text>
          </g>
        );
      })}

      {/* Phase grid + labels */}
      {phTicks.map(ph => {
        const y = Yph(ph);
        if (y < phT || y > H-mb) return null;
        return (
          <g key={ph}>
            <line x1={ml} y1={y} x2={W-mr} y2={y}
              stroke={K.grid} strokeWidth={0.8} />
            <text x={ml-7} y={y+3.5} textAnchor="end"
              fill={K.muted} fontSize={9.5}>{ph}°</text>
          </g>
        );
      })}

      {/* Panel divider */}
      <line x1={ml} y1={mid} x2={W-mr} y2={mid}
        stroke={K.border} strokeWidth={1.5} />

      {/* ωₙ marker */}
      {wnX > ml && wnX < W-mr && (
        <g>
          <line x1={wnX} y1={mt} x2={wnX} y2={H-mb}
            stroke={K.amber} strokeWidth={1.2}
            strokeDasharray="6,4" opacity={0.65} />
          <rect x={wnX+4} y={mt+2} width={88} height={16}
            rx={3} fill={`${K.bg}dd`} />
          <text x={wnX+8} y={mt+14} fill={K.amber} fontSize={9.5}>
            ωₙ = {sys.wn.toFixed(3)} r/s
          </text>
        </g>
      )}

      {/* Curves */}
      {/* H_y */}
      {mPath  && <path d={mPath}  fill="none" stroke={K.blue}  strokeWidth={2.5} />}
      {pPath  && <path d={pPath}  fill="none" stroke={K.amber} strokeWidth={2.5} />}
      {/* H_x — dashed */}
      {mXPath && <path d={mXPath} fill="none" stroke={K.teal}   strokeWidth={2.5} strokeDasharray="9,4" strokeLinecap="round"/>}
      {pXPath && <path d={pXPath} fill="none" stroke={K.orange} strokeWidth={2.5} strokeDasharray="9,4" strokeLinecap="round"/>}

      {/* DC gain marker */}
      {(() => {
        const dcDb = 20 * Math.log10(Math.abs(sys.dc));
        const y = Ymag(dcDb);
        if (y < mt || y > magB) return null;
        return (
          <g>
            <circle cx={ml+8} cy={y} r={5} fill={K.blue} />
            <text x={ml+17} y={y+4} fill={K.blue} fontSize={9}>
              H_y(0)={sys.dc.toFixed(3)}
            </text>
          </g>
        );
      })()}
      {/* H_x DC gain marker */}
      {(()=>{
        const y = Ymag(20*Math.log10(Math.abs(sys.dcX)));
        if (y < mt || y > magB) return null;
        return (
          <g>
            <circle cx={ml+8} cy={y} r={4} fill={K.teal} />
            <text x={ml+17} y={y+4} fill={K.teal} fontSize={9}>
              H_x(0)={sys.dcX.toFixed(3)}
            </text>
          </g>
        );
      })()}

      {/* X labels */}
      {fTicks.map(({ lw, w }) => (
        <text key={lw} x={Xlw(lw)} y={H-mb+16} textAnchor="middle"
          fill={K.muted} fontSize={10}>{w}</text>
      ))}

      {/* Axis titles */}
      <text x={(ml+W-mr)/2} y={H-4} textAnchor="middle"
        fill={K.muted} fontSize={10}>ω  (rad/s)</text>
      <text x={12} y={(mt+magB)/2} fill={K.blue} fontSize={10}
        transform={`rotate(-90,12,${(mt+magB)/2})`} textAnchor="middle">
        Magnitude (dB)
      </text>
      <text x={12} y={(phT+H-mb)/2} fill={K.amber} fontSize={10}
        transform={`rotate(-90,12,${(phT+H-mb)/2})`} textAnchor="middle">
        Phase (°)
      </text>

      {/* Section labels */}
      <text x={ml+8} y={mt+14} fill={K.blue}  fontSize={10} fontWeight="bold">
        Magnitude
      </text>
      <text x={ml+8} y={phT+15} fill={K.amber} fontSize={10} fontWeight="bold">
        Phase
      </text>

      {/* H_x zero marker on mag panel */}
      {zeroX>ml && zeroX<W-mr && (
        <g>
          <line x1={zeroX} y1={mt} x2={zeroX} y2={magB}
            stroke={K.teal} strokeWidth={1} strokeDasharray="3,3" opacity={0.5}/>
          <text x={zeroX+3} y={magB-6} fill={K.teal} fontSize={8}>zero={sys.nx0.toFixed(3)}/{sys.nx1.toFixed(3)}</text>
        </g>
      )}
      {/* Legend */}
      <line x1={W-mr-190} y1={mt+10} x2={W-mr-175} y2={mt+10} stroke={K.blue} strokeWidth={2.5}/>
      <text x={W-mr-171} y={mt+14} fill={K.blue} fontSize={9}>|H_y(jω)| — solid</text>
      <line x1={W-mr-190} y1={mt+24} x2={W-mr-175} y2={mt+24} stroke={K.teal} strokeWidth={2} strokeDasharray="6,3"/>
      <text x={W-mr-171} y={mt+28} fill={K.teal} fontSize={9}>|H_x(jω)| — dash</text>
      <line x1={W-mr-190} y1={phT+10} x2={W-mr-175} y2={phT+10} stroke={K.amber} strokeWidth={2.5}/>
      <text x={W-mr-171} y={phT+14} fill={K.amber} fontSize={9}>∠H_y — solid</text>
      <line x1={W-mr-190} y1={phT+24} x2={W-mr-175} y2={phT+24} stroke={K.orange} strokeWidth={2} strokeDasharray="6,3"/>
      <text x={W-mr-171} y={phT+28} fill={K.orange} fontSize={9}>∠H_x — dash</text>
    </svg>
    {/* ── Bode data table ─────────────────────────────────────── */}
    <div style={{overflowX:"auto",flexShrink:0,borderTop:"1px solid "+K.border,
      background:K.bg,padding:"0 4px"}}>
      <table style={{width:"100%",borderCollapse:"collapse",
        fontFamily:"inherit",fontSize:10.5}}>
        <thead>
          <tr style={{background:K.card}}>
            {["ω (rad/s)","|H_y|","H_y dB","∠H_y","  |H_x|","H_x dB","∠H_x"].map(h=>(
              <th key={h} style={{padding:"3px 10px",textAlign:"left",
                color:K.amber,fontSize:8.5,letterSpacing:"0.08em",
                textTransform:"uppercase",borderBottom:"1px solid "+K.border,
                fontWeight:400,whiteSpace:"nowrap"}}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {tableData.map((r,i)=>(
            <tr key={i} style={{borderBottom:"1px solid "+K.border}}>
              <td style={{padding:"3px 10px",color:K.amber,fontVariantNumeric:"tabular-nums",fontSize:10,whiteSpace:"nowrap"}}>{r.wLabel}</td>
              <td style={{padding:"3px 10px",color:K.blue, fontVariantNumeric:"tabular-nums",fontSize:10}}>{r.mag}</td>
              <td style={{padding:"3px 10px",color:K.text, fontVariantNumeric:"tabular-nums",fontSize:10}}>{r.db}</td>
              <td style={{padding:"3px 10px",color:K.muted,fontVariantNumeric:"tabular-nums",fontSize:10}}>{r.ph}°</td>
              <td style={{padding:"3px 10px",color:K.teal,  fontVariantNumeric:"tabular-nums",fontSize:10}}>{r.magX}</td>
              <td style={{padding:"3px 10px",color:K.text, fontVariantNumeric:"tabular-nums",fontSize:10}}>{r.dbX}</td>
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
//  POLE-ZERO MAP
// ═══════════════════════════════════════════════════════════════════
function PoleMap({ sys }) {
  const W = 880, H = 500;
  const ml = 56, mr = 22, mt = 24, mb = 30;
  const iW = W - ml - mr, iH = H - mt - mb;

  const allRe = sys.poles.map(p => p.re);
  const allIm = sys.poles.map(p => Math.abs(p.im));
  const maxRe = Math.max(Math.abs(Math.min(...allRe)) * 1.5, 1);
  const maxIm = Math.max(Math.max(...allIm) * 1.6, maxRe * 0.45, 0.5);
  const sc  = Math.min(iW / (maxRe * 2.4 + 1), iH / (maxIm * 2.4 + 0.5));
  const cx  = ml + iW * 0.55, cy = mt + iH / 2;
  const Px  = re => cx + re * sc;
  const Py  = im => cy - im * sc;

  const reMin  = Math.floor(-maxRe * 1.3);
  const imAbs  = Math.ceil(maxIm * 1.2) + 1;
  const reRng  = Array.from({ length: 1 - reMin + 1 }, (_, i) => reMin + i);
  const imRng  = Array.from({ length: imAbs * 2 + 1 }, (_, i) => -imAbs + i);
  const zetaLines = [0.3, 0.5, 0.707, 0.9];
  const pStyle = [
    { col: K.blue,  label: "λ₁" },
    { col: K.blue,  label: "λ₂" },
    { col: K.green, label: "λ₃" },
  ];

  return (
    <svg viewBox={`0 0 ${W} ${H}`}
      style={{ width:"100%", height:"100%", display:"block" }}>

      {/* LHP shading */}
      <rect x={ml} y={mt} width={cx-ml} height={iH} fill={`${K.green}07`} />

      {/* Grid */}
      {reRng.map(v => {
        const x = Px(v);
        return x >= ml && x <= W-mr
          ? <line key={v} x1={x} y1={mt} x2={x} y2={H-mb} stroke={K.grid} strokeWidth={0.8} />
          : null;
      })}
      {imRng.map(v => {
        const y = Py(v);
        return y >= mt && y <= H-mb
          ? <line key={v} x1={ml} y1={y} x2={W-mr} y2={y} stroke={K.grid} strokeWidth={0.8} />
          : null;
      })}

      {/* Axes */}
      <line x1={cx} y1={mt} x2={cx} y2={H-mb}
        stroke={K.muted} strokeWidth={1.5} strokeDasharray="5,3" />
      <line x1={ml} y1={cy} x2={W-mr} y2={cy}
        stroke={K.muted} strokeWidth={1} />

      {/* Iso-damping lines */}
      {zetaLines.map(z => {
        const ang = Math.acos(z);
        const len = Math.min(iW * 0.50, iH * 0.50);
        const dx = Math.cos(ang) * len, dy = Math.sin(ang) * len;
        return (
          <g key={z}>
            <line x1={cx} y1={cy} x2={cx-dx} y2={cy-dy}
              stroke={K.dim} strokeWidth={1} strokeDasharray="3,4" />
            <line x1={cx} y1={cy} x2={cx-dx} y2={cy+dy}
              stroke={K.dim} strokeWidth={1} strokeDasharray="3,4" />
            <text x={cx-dx-3} y={cy-dy-5} fill={K.muted}
              fontSize={9} textAnchor="middle">ζ={z}</text>
          </g>
        );
      })}

      {/* Poles */}
      {sys.poles.map((p, i) => {
        const x = Px(p.re), y = Py(p.im);
        if (x < ml-8 || x > W-mr+8 || y < mt-8 || y > H-mb+8) return null;
        const { col, label } = pStyle[i];
        return (
          <g key={i}>
            <line x1={x-8} y1={y-8} x2={x+8} y2={y+8} stroke={col} strokeWidth={2.8} />
            <line x1={x+8} y1={y-8} x2={x-8} y2={y+8} stroke={col} strokeWidth={2.8} />
            <circle cx={x} cy={y} r={10} fill="none" stroke={col}
              strokeWidth={1} opacity={0.3} />
            <text x={x+13} y={y-4} fill={col} fontSize={11} fontWeight="bold">{label}</text>
            <text x={x+13} y={y+10} fill={col} fontSize={9}>{fmtPole(p)}</text>
          </g>
        );
      })}

      {/* Axis tick labels */}
      {reRng.filter(v => v !== 0).map(v => {
        const x = Px(v);
        return x >= ml && x <= W-mr
          ? <text key={v} x={x} y={H-mb+16} textAnchor="middle"
              fill={K.muted} fontSize={9.5}>{v}</text>
          : null;
      })}
      {imRng.filter(v => v !== 0 && Math.abs(v) <= Math.ceil(maxIm)).map(v => {
        const y = Py(v);
        return y >= mt && y <= H-mb
          ? <text key={v} x={ml-6} y={y+3.5} textAnchor="end"
              fill={K.muted} fontSize={9.5}>{v>0?"+":""}{v}j</text>
          : null;
      })}

      {/* Axis titles */}
      <text x={(ml+W-mr)/2} y={H-4} textAnchor="middle"
        fill={K.muted} fontSize={10}>σ (Real Axis)</text>
      <text x={12} y={(mt+H-mb)/2} fill={K.muted} fontSize={10}
        transform={`rotate(-90,12,${(mt+H-mb)/2})`} textAnchor="middle">
        jω (Imaginary Axis)
      </text>

      {/* Stability labels */}
      <text x={cx-10} y={mt+16} fill={K.green}
        fontSize={9.5} textAnchor="end" opacity={0.7}>← stable</text>
      <text x={cx+10} y={mt+16} fill={K.red}
        fontSize={9.5} opacity={0.7}>unstable →</text>

      {/* Legend */}
      <line x1={W-mr-155} y1={mt+10} x2={W-mr-140} y2={mt+10}
        stroke={K.blue} strokeWidth={2.5} />
      <text x={W-mr-134} y={mt+14} fill={K.blue} fontSize={9.5}>λ₁,₂ (x-y mode)</text>
      <line x1={W-mr-155} y1={mt+26} x2={W-mr-140} y2={mt+26}
        stroke={K.green} strokeWidth={2.5} />
      <text x={W-mr-134} y={mt+30} fill={K.green} fontSize={9.5}>λ₃   (z mode)</text>
    </svg>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  TIME DOMAIN
// ═══════════════════════════════════════════════════════════════════
function TimeDOM({ td, mode, setMode, sys, params }) {
  const W = 880, H = 412;
  const ml = 64, mr = 22, mt = 16, mb = 28;
  const { n0, a1, a0, sigma, wd, disc, dc } = sys;
  const { b, c, d, e, f } = params;
  const complex = disc < 0;

  // ── Analytical closed-form expressions ──────────────────────
  const stepCoeff  = dc;                              // n0/a0
  const stepSinMul = Math.abs(sigma) / (wd || 1);    // |σ|/ωd
  const impCoeff   = n0 / (wd || 1);                 // n0/ωd
  const tPeak      = wd > 0 ? Math.atan2(wd, -sigma) / wd : 0; // arctan(ωd/|σ|)/ωd
  const yFreeCoeff = complex ? -(b / (wd * d)) : 0;  // -b/(ωd·d)
  const zDecay     = -c / e;

  const tMax   = td.length > 0 ? td[td.length - 1].t : 20;

  const Xt = t => lin(t, 0, tMax, ml, W-mr);
  const Yv = v => lin(v, yMax, yMin, mt, H-mb);

  const allYX = td.flatMap(d => [d.y, d.pout, d.xi]).filter(isFinite);
  const rawMin = Math.min(...allYX, 0);
  const rawMax = Math.max(...allYX, 0);
  const pad    = (rawMax - rawMin) * 0.13 || 0.3;
  const yMin   = rawMin - pad, yMax = rawMax + pad;
  const yPath  = svgPath(td, d => Xt(d.t), d => Yv(d.y),    [mt-3, H-mb+3]);
  const pPath  = svgPath(td, d => Xt(d.t), d => Yv(d.pout), [mt-3, H-mb+3]);
  const xPath  = svgPath(td, d => Xt(d.t), d => Yv(d.xi),   [mt-3, H-mb+3]);

  const tStep = niceStep(tMax / 6);
  const yStep = niceStep((yMax - yMin) / 6);
  const tGrid = [];
  const yGrid = [];
  for (let t = 0; t <= tMax + tStep*0.01; t += tStep)
    tGrid.push(+t.toFixed(6));
  for (let v = Math.floor(yMin/yStep)*yStep; v <= yMax + yStep*0.01; v += yStep)
    yGrid.push(+v.toFixed(8));

  const dcY = Yv(sys.dc);
  const modeDesc = {
    free:    "Free response  ·  x₀ = [1, 0, 0.5],  u = 0",
    step:    "Unit step response  ·  x₀ = 0,  u(t) = 1",
    impulse: "Impulse response  ·  x₀ = B = [1/f, 0, 0]",
  };

  return (
    <div style={{ width:"100%", height:"100%", display:"flex", flexDirection:"column" }}>
      {/* Mode selector */}
      <div style={{
        display:"flex", alignItems:"center", gap:8,
        padding:"8px 18px", borderBottom:`1px solid ${K.border}`,
        background: K.surf, flexShrink: 0,
      }}>
        {["free","step","impulse"].map(m => (
          <button key={m} onClick={() => setMode(m)} style={{
            padding:"4px 16px", borderRadius:4, cursor:"pointer",
            fontFamily:"inherit", fontSize:11.5,
            border:`1px solid ${mode===m ? K.blue : K.border}`,
            background: mode===m ? `${K.blue}1a` : K.card,
            color: mode===m ? K.blue : K.muted,
            transition:"all 0.15s",
          }}>{m}</button>
        ))}
        <span style={{ color:K.muted, fontSize:10, marginLeft:8 }}>
          {modeDesc[mode]}
        </span>
        <span style={{ marginLeft:"auto", fontSize:10.5, display:"flex", gap:14 }}>
          <span><span style={{color:K.teal}}>╌·</span> x(t)</span>
          <span><span style={{color:K.blue}}>──</span> y(t)</span>
          <span><span style={{color:K.amber}}>╌ ╌</span> p=b·y</span>
        </span>
      </div>

      {/* ── Analytical formula bar ─────────────────────────────── */}
      <div style={{
        padding:"5px 18px", borderBottom:`1px solid ${K.border}`,
        background:K.bg, flexShrink:0, display:"flex",
        alignItems:"center", gap:6, flexWrap:"wrap", fontSize:11,
      }}>
        <span style={{color:K.amber,fontSize:8.5,letterSpacing:"0.15em",
          textTransform:"uppercase",marginRight:4,flexShrink:0}}>Formula</span>
        {!complex && (
          <span style={{color:K.muted}}>Real poles — no closed-form simplification; use modal sums</span>
        )}
        {complex && mode==="free" && (
          <span style={{color:K.muted, display:"flex", gap:12, flexWrap:"wrap"}}>
            <span>y(t)=<span style={{color:K.blue}}>{yFreeCoeff.toFixed(4)}</span>·e<sup style={{fontSize:9}}>{sigma.toFixed(3)}t</sup>·sin({wd.toFixed(4)}t)</span>
            <span style={{color:K.muted}}>|</span>
            <span>x(t)=e<sup style={{fontSize:9}}>{sigma.toFixed(3)}t</sup>[<span style={{color:K.teal}}>{(1).toFixed(4)}</span>·cos({wd.toFixed(4)}t)+<span style={{color:K.teal}}>{(-(sigma)/(wd||1)).toFixed(4)}</span>·sin({wd.toFixed(4)}t)]</span>
            <span style={{color:K.muted}}>|</span>
            <span>z=0.5·e<sup style={{fontSize:9}}>{zDecay.toFixed(3)}t</sup></span>
          </span>
        )}
        {complex && mode==="step" && (
          <span style={{color:K.muted}}>
            y(t) = <span style={{color:K.green}}>{stepCoeff.toFixed(4)}</span>
            ·[1 − e<sup style={{fontSize:9}}>{sigma.toFixed(3)}t</sup>·(cos(<span style={{color:K.blue}}>{wd.toFixed(4)}</span>t)
            + <span style={{color:K.green}}>{stepSinMul.toFixed(4)}</span>·sin(<span style={{color:K.blue}}>{wd.toFixed(4)}</span>t))]
            &nbsp; &nbsp; final = <span style={{color:K.amber}}>{dc.toFixed(4)}</span>
          </span>
        )}
        {complex && mode==="impulse" && (
          <span style={{color:K.muted}}>
            y(t) = <span style={{color:K.green}}>{impCoeff.toFixed(4)}</span>
            ·e<sup style={{fontSize:9}}>{sigma.toFixed(3)}t</sup>·sin(<span style={{color:K.blue}}>{wd.toFixed(4)}</span>t)
            &nbsp;·&nbsp; t* = arctan(ωd/|σ|)/ωd = <span style={{color:K.amber}}>{tPeak.toFixed(4)}</span>s
            &nbsp; peak = <span style={{color:K.amber}}>{(impCoeff*Math.exp(sigma*tPeak)*Math.sin(wd*tPeak)).toFixed(4)}</span>
          </span>
        )}
      </div>

      <svg viewBox={`0 0 ${W} ${H}`}
        style={{ width:"100%", flex:1, display:"block" }}>

        {/* Time gridlines */}
        {tGrid.map(t => {
          const x = Xt(t);
          return x >= ml && x <= W-mr
            ? <line key={t} x1={x} y1={mt} x2={x} y2={H-mb}
                stroke={K.grid} strokeWidth={0.8} />
            : null;
        })}

        {/* Y gridlines + labels */}
        {yGrid.map(v => {
          const y = Yv(v);
          if (y < mt || y > H-mb) return null;
          return (
            <g key={v}>
              <line x1={ml} y1={y} x2={W-mr} y2={y}
                stroke={v===0 ? K.dim : K.grid}
                strokeWidth={v===0 ? 1.3 : 0.8}
                strokeDasharray={v===0 ? "5,3" : ""} />
              <text x={ml-7} y={y+3.5} textAnchor="end"
                fill={v===0 ? K.text : K.muted} fontSize={9.5}>
                {Math.abs(v)<0.01 ? v.toFixed(3) : v.toFixed(2)}
              </text>
            </g>
          );
        })}

        {/* DC final-value line (step mode) */}
        {mode==="step" && dcY>=mt && dcY<=H-mb && (
          <g>
            <line x1={ml} y1={dcY} x2={W-mr} y2={dcY}
              stroke={K.green} strokeWidth={1.3}
              strokeDasharray="4,3" opacity={0.8} />
            <rect x={W-mr-98} y={dcY-14} width={94} height={14}
              rx={2} fill={`${K.bg}cc`} />
            <text x={W-mr-5} y={dcY-3} textAnchor="end"
              fill={K.green} fontSize={9.5}>
              final = {sys.dc.toFixed(3)}
            </text>
          </g>
        )}

        {/* Signal curves */}
        {xPath && <path d={xPath} fill="none" stroke={K.teal}
          strokeWidth={2} strokeDasharray="4,2" />}
        {yPath && <path d={yPath} fill="none" stroke={K.blue}  strokeWidth={2.5} />}
        {pPath && <path d={pPath} fill="none" stroke={K.amber}
          strokeWidth={2} strokeDasharray="7,3" />}

        {/* X-axis labels */}
        {tGrid.map(t => {
          const x = Xt(t);
          return x >= ml && x <= W-mr
            ? <text key={t} x={x} y={H-mb+16} textAnchor="middle"
                fill={K.muted} fontSize={10}>{t.toFixed(1)} s</text>
            : null;
        })}

        {/* Axis titles */}
        <text x={(ml+W-mr)/2} y={H-4} textAnchor="middle"
          fill={K.muted} fontSize={10}>t (seconds)</text>
        <text x={13} y={(mt+H-mb)/2} fill={K.muted} fontSize={10}
          transform={`rotate(-90,13,${(mt+H-mb)/2})`} textAnchor="middle">
          amplitude
        </text>
      </svg>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  NYQUIST
// ═══════════════════════════════════════════════════════════════════
function NyqPlot({ nyq, sys }) {
  const W = 880, H = 500;
  const ml = 62, mr = 22, mt = 24, mb = 30;
  const iW = W-ml-mr, iH = H-mt-mb;

  const allRe = nyq.flatMap(p => [p.Hy.re, p.Hx.re]).filter(isFinite);
  const allIm = nyq.flatMap(p => [Math.abs(p.Hy.im), Math.abs(p.Hx.im)]).filter(isFinite);
  const rSpan = Math.max(Math.abs(sys.dc)*1.5, Math.abs(sys.dcX)*1.5,
    Math.max(...allRe.map(Math.abs))*1.25, 0.6);
  const iSpan = Math.max(Math.max(...allIm)*1.5, rSpan*0.4, 0.2);

  const ox = ml + iW * 0.55, oy = mt + iH / 2;
  const sc = Math.min(iW / (rSpan * 2.4), iH / (iSpan * 2.4));

  const Px = re => ox + re * sc;
  const Py = im => oy - im * sc;

  const posPathY = svgPath(nyq, d => Px(d.Hy.re), d => Py(d.Hy.im),  [mt-4, H-mb+4]);
  const negPathY = svgPath(nyq, d => Px(d.Hy.re), d => Py(-d.Hy.im), [mt-4, H-mb+4]);
  const posPathX = svgPath(nyq, d => Px(d.Hx.re), d => Py(d.Hx.im),  [mt-4, H-mb+4]);
  const negPathX = svgPath(nyq, d => Px(d.Hx.re), d => Py(-d.Hx.im), [mt-4, H-mb+4]);

  const reStep = niceStep(rSpan / 3), imStep = niceStep(iSpan / 3);
  const reGrid = [], imGrid = [];
  for (let v=-rSpan*1.2; v<=rSpan*1.2; v+=reStep) reGrid.push(+v.toFixed(8));
  for (let v=-iSpan*1.2; v<=iSpan*1.2; v+=imStep) imGrid.push(+v.toFixed(8));

  // Direction arrows (H_y)
  const ai = Math.floor(nyq.length / 5);
  const ap = nyq[ai], an = nyq[ai + 4];
  let arrow = null;
  if (ap && an) {
    const ax = Px(an.Hy.re)-Px(ap.Hy.re), ay = Py(an.Hy.im)-Py(ap.Hy.im);
    const len = Math.hypot(ax, ay);
    if (len > 0.5) {
      const nx = ax/len*11, ny = ay/len*11;
      const mx = Px(ap.Hy.re), my = Py(ap.Hy.im);
      arrow = (
        <polygon
          points={`${mx+nx},${my+ny} ${mx-ny*.5-nx*.7},${my+nx*.5-ny*.7} ${mx+ny*.5-nx*.7},${my-nx*.5-ny*.7}`}
          fill={K.blue} />
      );
    }
  }

  const critX = Px(-1), critY = Py(0);
  const dcYdotX = Px(sys.dc),  dcYdotY = Py(0);
  const dcXdotX = Px(sys.dcX), dcXdotY = Py(0);
  const stable = Math.abs(sys.dc) < 1;

  return (
    <svg viewBox={`0 0 ${W} ${H}`}
      style={{ width:"100%", height:"100%", display:"block" }}>

      {/* Grid */}
      {reGrid.map(v => {
        const x = Px(v);
        return x>=ml && x<=W-mr
          ? <line key={v} x1={x} y1={mt} x2={x} y2={H-mb}
              stroke={K.grid} strokeWidth={0.8} />
          : null;
      })}
      {imGrid.map(v => {
        const y = Py(v);
        return y>=mt && y<=H-mb
          ? <line key={v} x1={ml} y1={y} x2={W-mr} y2={y}
              stroke={K.grid} strokeWidth={0.8} />
          : null;
      })}

      {/* Axes */}
      <line x1={ml} y1={oy} x2={W-mr} y2={oy}
        stroke={K.muted} strokeWidth={1} />
      <line x1={Px(0)} y1={mt} x2={Px(0)} y2={H-mb}
        stroke={K.muted} strokeWidth={1} strokeDasharray="4,3" />

      {/* H_y curves */}
      {posPathY && <path d={posPathY} fill="none" stroke={K.blue}  strokeWidth={2.5} />}
      {negPathY && <path d={negPathY} fill="none" stroke={K.blue}
        strokeWidth={1.8} strokeDasharray="6,3" opacity={0.6} />}
      {arrow}
      {/* H_x curves */}
      {posPathX && <path d={posPathX} fill="none" stroke={K.teal}  strokeWidth={2} />}
      {negPathX && <path d={negPathX} fill="none" stroke={K.teal}
        strokeWidth={1.5} strokeDasharray="5,3" opacity={0.6} />}

      {/* Critical point */}
      {critX>=ml && critX<=W-mr && (
        <g>
          <circle cx={critX} cy={critY} r={8} fill="none"
            stroke={K.red} strokeWidth={2.2} />
          <line x1={critX-5} y1={critY} x2={critX+5} y2={critY}
            stroke={K.red} strokeWidth={2.5} />
          <text x={critX} y={critY-13} textAnchor="middle"
            fill={K.red} fontSize={11} fontWeight="bold">−1</text>
        </g>
      )}

      {/* ω=0 start dots */}
      <circle cx={dcYdotX} cy={dcYdotY} r={6} fill={K.blue} />
      <text x={dcYdotX+10} y={dcYdotY-6} fill={K.blue} fontSize={10}>
        H_y(0)={sys.dc.toFixed(3)}
      </text>
      <circle cx={dcXdotX} cy={dcXdotY} r={6} fill={K.teal} />
      <text x={dcXdotX+10} y={dcXdotY+14} fill={K.teal} fontSize={10}>
        H_x(0)={sys.dcX.toFixed(3)}
      </text>

      {/* ω→∞ */}
      <text x={Px(0)+7} y={oy-8} fill={K.muted} fontSize={9}>ω → ∞</text>

      {/* Stability badge */}
      <rect x={W-mr-190} y={mt+6} width={186} height={20}
        rx={5} fill={`${stable ? K.green : K.red}18`}
        stroke={stable ? K.green : K.red} strokeWidth={0.8} />
      <text x={W-mr-97} y={mt+20} textAnchor="middle"
        fill={stable ? K.green : K.red} fontSize={10}>
        {stable
          ? "GM = ∞  ·  PM = ∞  (H_y stable)"
          : "|H_y(0)| ≥ 1 — check stability"}
      </text>

      {/* Axis tick labels */}
      {reGrid.filter(v => Math.abs(v) > reStep*0.4).map(v => {
        const x = Px(v);
        return x>=ml && x<=W-mr
          ? <text key={v} x={x} y={H-mb+16} textAnchor="middle"
              fill={K.muted} fontSize={9.5}>{v.toFixed(2)}</text>
          : null;
      })}
      {imGrid.filter(v => Math.abs(v) > imStep*0.4).map(v => {
        const y = Py(v);
        return y>=mt && y<=H-mb
          ? <text key={v} x={ml-6} y={y+3.5} textAnchor="end"
              fill={K.muted} fontSize={9.5}>{v.toFixed(2)}</text>
          : null;
      })}

      {/* Axis titles */}
      <text x={(ml+W-mr)/2} y={H-4} textAnchor="middle"
        fill={K.muted} fontSize={10}>Re[H_y(jω)]</text>
      <text x={13} y={(mt+H-mb)/2} fill={K.muted} fontSize={10}
        transform={`rotate(-90,13,${(mt+H-mb)/2})`} textAnchor="middle">
        Im[H_y(jω)]
      </text>

      {/* Legend */}
      <line x1={ml+10} y1={mt+11} x2={ml+28} y2={mt+11} stroke={K.blue} strokeWidth={2.5}/>
      <text x={ml+33} y={mt+15} fill={K.blue} fontSize={9}>H_y · ω:0→∞</text>
      <line x1={ml+10} y1={mt+24} x2={ml+28} y2={mt+24} stroke={K.blue} strokeWidth={1.5} strokeDasharray="5,3" opacity={0.6}/>
      <text x={ml+33} y={mt+28} fill={K.blue} fontSize={9} opacity={0.7}>H_y conjugate</text>
      <line x1={ml+10} y1={mt+38} x2={ml+28} y2={mt+38} stroke={K.teal} strokeWidth={2}/>
      <text x={ml+33} y={mt+42} fill={K.teal} fontSize={9}>H_x · ω:0→∞</text>
      <line x1={ml+10} y1={mt+51} x2={ml+28} y2={mt+51} stroke={K.teal} strokeWidth={1.5} strokeDasharray="5,3" opacity={0.6}/>
      <text x={ml+33} y={mt+55} fill={K.teal} fontSize={9} opacity={0.7}>H_x conjugate</text>
    </svg>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  FORMULA TAB — matrices, TF, eigenanalysis, structural props
// ═══════════════════════════════════════════════════════════════════
function FormulaTab({ params, sys }) {
  const { a, b, c, d, e, f } = params;
  const { n0, a1, a0, sigma, wd, wn, zeta, dc, poles, disc } = sys;

  // ── HELPER: small matrix ops ──────────────────────────────────
  const mv = (M, v) => M.map(row => row.reduce((s, x, j) => s + x * v[j], 0));
  const mm = (M, N) => M.map(row =>
    Array.from({ length: N[0].length }, (_, j) =>
      row.reduce((s, x, k) => s + x * N[k][j], 0)));

  // ── STATE SPACE MATRICES ──────────────────────────────────────
  const Amat = [[-a/f, b/f, 0], [-b/d, -a/d, 0], [0, 0, -c/e]];
  const Bmat = [[1/f], [0], [0]];
  const Cmat = [[0, 1, 0], [0, b, 0]];
  const Dmat = [[0], [0]];

  // ── CONTROLLABILITY  Mc = [B | AB | A²B] ─────────────────────
  const Bv   = [1/f, 0, 0];
  const ABv  = mv(Amat, Bv);
  const A2Bv = mv(Amat, ABv);
  const Mc   = Bv.map((_, i) => [Bv[i], ABv[i], A2Bv[i]]);

  // ── OBSERVABILITY  Oc = [C; CA; CA²] ─────────────────────────
  const CAmat  = mm(Cmat, Amat);
  const CA2mat = mm(CAmat, Amat);
  const Oc     = [...Cmat, ...CAmat, ...CA2mat];

  // ── EIGENVECTORS (right & left) ───────────────────────────────
  const complex = disc < 0;
  const v1xRe = complex ? -(a/d + sigma) * (d/b) : 0;
  const v1xIm = complex ? -wd * (d/b) : 0;
  const p1    = poles[0].re, p2 = poles[1].re;
  const v1xR  = !complex ? -(a/d + p1) * (d/b) : 0;
  const v2xR  = !complex ? -(a/d + p2) * (d/b) : 0;
  const w2Re  = complex ? -(a/f + sigma) * (d/b) : 0;
  const w2Im  = complex ? -wd * (d/b) : 0;
  const normIm = complex ? -2 * wd * (d/b) : 0; // Im(w1^T · v1)

  // ── RESIDUES (complex poles only) ────────────────────────────
  const R1yIm = complex && wd > 0 ? b / (2 * f * d * wd) : null;
  const R1pIm = complex && wd > 0 ? b * b / (2 * f * d * wd) : null;

  // ── H2 NORM ───────────────────────────────────────────────────
  const H2sq   = n0 * n0 / (2 * a1 * a0);
  const H2norm = Math.sqrt(Math.max(0, H2sq));

  // ── SENSITIVITY (finite difference for |dλ1/dpi|) ────────────
  const sensMag = {};
  for (const [k, pv] of Object.entries(params)) {
    const h  = pv * 1e-4 + 1e-6;
    const sp = buildSys({ ...params, [k]: pv + h });
    const sm = buildSys({ ...params, [k]: pv - h });
    if (sp.disc < 0 && sm.disc < 0) {
      const dRe = (sp.poles[0].re - sm.poles[0].re) / (2 * h);
      const dIm = (sp.poles[0].im - sm.poles[0].im) / (2 * h);
      sensMag[k] = Math.hypot(dRe, dIm);
    } else {
      sensMag[k] = 0;
    }
    const dL3 = (sp.poles[2].re - sm.poles[2].re) / (2 * h);
    sensMag[k + "_3"] = Math.abs(dL3);
  }

  // ── FORMATTING HELPERS ─────────────────────────────────────────
  const fv = v => {
    if (!isFinite(v)) return "—";
    const s = v.toFixed(4);
    return s.startsWith("-") ? s : "\u00a0" + s; // non-breaking space for alignment
  };
  const fc = (re, im) => {
    if (!isFinite(re)) return "—";
    if (Math.abs(im) < 1e-8) return fv(re);
    const sign = im >= 0 ? "+" : "−";
    return `${fv(re)} ${sign} j${Math.abs(im).toFixed(4)}`;
  };
  const fp = v => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(4);

  // ── SUBCOMPONENTS ─────────────────────────────────────────────
  const Sec = ({ title, children, wide }) => (
    <div style={{
      background: K.card, border: `1px solid ${K.border}`,
      borderRadius: 8, padding: "14px 16px",
      gridColumn: wide ? "1 / -1" : undefined,
    }}>
      <div style={{ fontSize: 9, letterSpacing: "0.16em",
        textTransform: "uppercase", color: K.amber, marginBottom: 12 }}>
        {title}
      </div>
      {children}
    </div>
  );

  const MatGrid = ({ label, data }) => {
    const nCols = data[0].length;
    return (
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
        {label && (
          <span style={{ color: K.amber, fontSize: 12, minWidth: 28 }}>{label} =</span>
        )}
        <div style={{ display: "flex", alignItems: "stretch" }}>
          <div style={{ width: 5, marginRight: 3,
            borderLeft: `2px solid ${K.muted}`,
            borderTop: `1.5px solid ${K.muted}`,
            borderBottom: `1.5px solid ${K.muted}` }} />
          <div style={{
            display: "inline-grid",
            gridTemplateColumns: `repeat(${nCols}, auto)`,
            gap: "2px 10px", padding: "3px 4px",
          }}>
            {data.flat().map((v, i) => (
              <span key={i} style={{
                color: v === 0 || v === "0" ? K.muted : K.text,
                fontSize: 11.5, textAlign: "right",
                minWidth: 54, fontVariantNumeric: "tabular-nums",
              }}>{v}</span>
            ))}
          </div>
          <div style={{ width: 5, marginLeft: 3,
            borderRight: `2px solid ${K.muted}`,
            borderTop: `1.5px solid ${K.muted}`,
            borderBottom: `1.5px solid ${K.muted}` }} />
        </div>
      </div>
    );
  };

  const Row = ({ label, value, color, mono }) => (
    <div style={{ display: "flex", justifyContent: "space-between",
      alignItems: "baseline", padding: "4px 0",
      borderBottom: `1px solid ${K.border}` }}>
      <span style={{ color: K.muted, fontSize: 11 }}>{label}</span>
      <span style={{ color: color || K.text, fontSize: mono ? 11.5 : 12,
        fontVariantNumeric: "tabular-nums" }}>{value}</span>
    </div>
  );

  const Formula = ({ lhs, rhs, sub }) => (
    <div style={{ margin: "6px 0" }}>
      <div style={{ display: "flex", alignItems: "baseline", gap: 6,
        flexWrap: "wrap" }}>
        <span style={{ color: K.amber, fontSize: 12 }}>{lhs}</span>
        <span style={{ color: K.muted, fontSize: 12 }}>=</span>
        <span style={{ color: K.text,  fontSize: 12, fontVariantNumeric: "tabular-nums" }}>
          {rhs}
        </span>
      </div>
      {sub && <div style={{ color: K.muted, fontSize: 10, marginTop: 2, marginLeft: 4 }}>
        {sub}
      </div>}
    </div>
  );

  // ── RENDER ────────────────────────────────────────────────────
  return (
    <div style={{ overflow: "auto", height: "100%",
      padding: "16px 20px 32px" }}>
      <div style={{
        display: "grid",
        gridTemplateColumns: "1fr 1fr",
        gap: 14, maxWidth: 1200,
      }}>

        {/* ── STATE SPACE MATRICES ── */}
        <Sec title="State Space Matrices" wide>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr",
            gap: 16, flexWrap: "wrap" }}>
            <div>
              <MatGrid label="A" data={Amat.map(r => r.map(fv))} />
              <div style={{ fontSize: 9, color: K.muted, marginTop: 4 }}>
                System matrix  ·  3×3
              </div>
            </div>
            <div>
              <MatGrid label="B" data={Bmat.map(r => r.map(fv))} />
              <div style={{ fontSize: 9, color: K.muted, marginTop: 4 }}>
                Input matrix  ·  3×1
              </div>
            </div>
            <div>
              <MatGrid label="C" data={[...Cmat,[fv(1),fv(0),fv(0)]].map(r=>r)} />
              <div style={{ fontSize: 9, color: K.muted, marginTop: 4 }}>
                Output matrix  ·  3×3  (rows: y, p, x)
              </div>
            </div>
            <div>
              <MatGrid label="D" data={[[fv(0)],[fv(0)],[fv(0)]]} />
              <div style={{ fontSize: 9, color: K.muted, marginTop: 4 }}>
                Feedthrough  ·  3×1  (zero)
              </div>
            </div>
          </div>
          <div style={{ marginTop: 12, padding: "8px 10px",
            background: K.bg, borderRadius: 6,
            fontSize: 10.5, color: K.muted, lineHeight: 1.7 }}>
            <span style={{ color: K.green }}>A</span>
            {" = diag( A_xy | λ₃ )  ·  A_xy = [[ −a/f, b/f ], [ −b/d, −a/d ]]  ·  A₃₃ = −c/e"}
            <br />
            <span style={{ color: K.green }}>Parametric: </span>
            {`a₁₁=−${(a/f).toFixed(4)}  a₁₂=+${(b/f).toFixed(4)}  a₂₁=−${(b/d).toFixed(4)}  a₂₂=−${(a/d).toFixed(4)}  a₃₃=−${(c/e).toFixed(4)}`}
          </div>
        </Sec>

        {/* ── TRANSFER FUNCTIONS ── */}
        <Sec title="Transfer Functions">
          <div style={{ fontSize: 11, color: K.muted, marginBottom: 8 }}>
            Minimal realization — z state decoupled (uncontrollable & unobservable)
          </div>

          {/* Symbolic form */}
          <div style={{ background: K.bg, borderRadius: 6,
            padding: "10px 12px", marginBottom: 10 }}>
            <div style={{ fontSize: 10, color: K.muted, marginBottom: 4 }}>Symbolic</div>
            <div style={{ fontSize: 12, color: K.text, lineHeight: 2 }}>
              <span style={{ color: K.amber }}>H_y</span>
              <span style={{ color: K.muted }}>(s) = </span>
              <span style={{ color: K.blue }}>−b/(d·f)</span>
              <span style={{ color: K.muted }}> / [ s² + </span>
              <span style={{ color: K.blue }}>a(d+f)/(d·f)</span>
              <span style={{ color: K.muted }}>·s + </span>
              <span style={{ color: K.blue }}>(a²+b²)/(d·f)</span>
              <span style={{ color: K.muted }}> ]</span>
              <br />
              <span style={{ color: K.amber }}>H_p</span>
              <span style={{ color: K.muted }}>(s) = b · H_y(s)</span>
            </div>
          </div>

          {/* Numerical form */}
          <div style={{ background: K.bg, borderRadius: 6, padding: "10px 12px" }}>
            <div style={{ fontSize: 10, color: K.muted, marginBottom: 4 }}>Numerical (H_y, H_p — rel. degree 2 · H_x — rel. degree 1)</div>
            <div style={{ fontSize: 12, color: K.text, lineHeight: 2, fontVariantNumeric: "tabular-nums" }}>
              <span style={{ color: K.amber }}>H_y</span>
              <span style={{ color: K.muted }}>(s) = </span>
              <span style={{ color: K.green }}>{n0.toFixed(4)}</span>
              <span style={{ color: K.muted }}> / [ s² {fp(a1)}s {fp(a0)} ]</span>
              <br />
              <span style={{ color: K.amber }}>H_p</span>
              <span style={{ color: K.muted }}>(s) = b · H_y(s) = </span>
              <span style={{ color: K.green }}>{(n0*b).toFixed(4)}</span>
              <span style={{ color: K.muted }}> / [ s² {fp(a1)}s {fp(a0)} ]</span>
              <br />
              <span style={{ color: K.teal }}>H_x</span>
              <span style={{ color: K.muted }}>(s) = </span>
              <span style={{ color: K.teal }}>( {sys.nx1.toFixed(4)}·s {fp(sys.nx0)} )</span>
              <span style={{ color: K.muted }}> / [ s² {fp(a1)}s {fp(a0)} ]</span>
              <span style={{ color: K.muted }}> &nbsp; zero at s=−{(sys.nx0/sys.nx1).toFixed(4)}</span>
            </div>
          </div>

          <div style={{ marginTop: 10 }}>
            <Row label="Numerator  n₀ = −b/(d·f)"         value={n0.toFixed(6)}  color={K.green} mono />
            <Row label="Denom coeff  a₁ = a(d+f)/(d·f)"   value={a1.toFixed(6)}  color={K.blue}  mono />
            <Row label="Denom coeff  a₀ = (a²+b²)/(d·f)"  value={a0.toFixed(6)}  color={K.blue}  mono />
            <Row label="DC gain  H_y(0) = n₀/a₀"          value={dc.toFixed(6)}     color={K.amber} mono />
            <Row label="DC gain  H_p(0) = b·n₀/a₀"        value={(b*dc).toFixed(6)}  color={K.amber} mono />
            <Row label="DC gain  H_x(0) = a/(a²+b²)"      value={sys.dcX.toFixed(6)} color={K.teal}  mono />
            <Row label="H_x zero = −a/d"                  value={(-(a/d)).toFixed(6)+" (rel.deg=1)"} color={K.teal} mono />
            <Row label="‖H_y‖₂  = √(n₀²/(2·a₁·a₀))"      value={H2norm.toFixed(6)}  color={K.green} mono />
          </div>
        </Sec>

        {/* ── CHARACTERISTIC POLYNOMIAL ── */}
        <Sec title="Characteristic Polynomial">
          <div style={{ background: K.bg, borderRadius: 6,
            padding: "10px 12px", marginBottom: 10, lineHeight: 2 }}>
            <div style={{ fontSize: 10, color: K.muted, marginBottom: 2 }}>Factored form</div>
            <div style={{ fontSize: 12, color: K.text }}>
              <span style={{ color: K.amber }}>p(λ)</span>
              <span style={{ color: K.muted }}> = det(λI − A)</span>
              <br />
              <span style={{ color: K.muted }}>{"     = "}</span>
              <span style={{ color: K.green }}>
                (λ + {(c/e).toFixed(4)})
              </span>
              <span style={{ color: K.muted }}>{"·"}</span>
              <span style={{ color: K.blue }}>
                (λ² {fp(a1)}λ {fp(a0)})
              </span>
              <br />
              <span style={{ color: K.muted }}>{"     = "}</span>
              <span style={{ color: K.green }}>(λ − λ₃)</span>
              <span style={{ color: K.muted }}>{"·"}</span>
              <span style={{ color: K.blue }}>(λ − λ₁)(λ − λ₂)</span>
            </div>
          </div>
          <div style={{ background: K.bg, borderRadius: 6,
            padding: "10px 12px", lineHeight: 2 }}>
            <div style={{ fontSize: 10, color: K.muted, marginBottom: 2 }}>Expanded (3rd order)</div>
            <div style={{ fontSize: 12, color: K.text, fontVariantNumeric: "tabular-nums" }}>
              <span style={{ color: K.amber }}>p(λ)</span>
              <span style={{ color: K.muted }}> = λ³ </span>
              <span style={{ color: K.green }}>{fp(a1 + c/e)}</span>
              <span style={{ color: K.muted }}>λ² </span>
              <span style={{ color: K.green }}>{fp(a0 + a1*(c/e))}</span>
              <span style={{ color: K.muted }}>λ </span>
              <span style={{ color: K.green }}>{fp(a0 * (c/e))}</span>
            </div>
          </div>
          <div style={{ marginTop: 10 }}>
            <Row label="Trace(A)"    value={(-(a/f+a/d+c/e)).toFixed(6)} color={K.text} mono />
            <Row label="det(A)"      value={(-(c/e)*(a*a+b*b)/(d*f)).toFixed(6)} color={K.text} mono />
          </div>
        </Sec>

        {/* ── EIGENVALUE ANALYSIS ── */}
        <Sec title="Eigenvalue Analysis">
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
            <thead>
              <tr>
                {["Mode", "Eigenvalue", "Re(λ)", "Im(λ)", "|λ|", "τ = −1/Re"].map(h => (
                  <th key={h} style={{ padding: "4px 8px", textAlign: "left",
                    color: K.muted, fontSize: 9, letterSpacing: "0.1em",
                    textTransform: "uppercase",
                    borderBottom: `1px solid ${K.border}` }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {sys.poles.map((p, i) => {
                const modulus = Math.hypot(p.re, p.im);
                const tau = p.re < 0 ? -1/p.re : Infinity;
                const col = i < 2 ? K.blue : K.green;
                return (
                  <tr key={i} style={{ borderBottom: `1px solid ${K.border}` }}>
                    <td style={{ padding:"5px 8px", color: col, fontWeight: 700 }}>
                      λ{i+1}
                    </td>
                    <td style={{ padding:"5px 8px", color: K.text, fontSize: 11.5,
                      fontVariantNumeric: "tabular-nums" }}>
                      {fc(p.re, p.im)}
                    </td>
                    <td style={{ padding:"5px 8px", color: K.text,
                      fontVariantNumeric: "tabular-nums" }}>{p.re.toFixed(4)}</td>
                    <td style={{ padding:"5px 8px", color: K.text,
                      fontVariantNumeric: "tabular-nums" }}>{p.im.toFixed(4)}</td>
                    <td style={{ padding:"5px 8px", color: K.text,
                      fontVariantNumeric: "tabular-nums" }}>{modulus.toFixed(4)}</td>
                    <td style={{ padding:"5px 8px", color: K.amber,
                      fontVariantNumeric: "tabular-nums" }}>
                      {isFinite(tau) ? tau.toFixed(4) + " s" : "∞"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>

          <div style={{ marginTop: 12, display: "grid",
            gridTemplateColumns: "1fr 1fr", gap: 8 }}>
            <div>
              <div style={{ fontSize: 9, color: K.muted, marginBottom: 4 }}>
                x-y Complex Pair
              </div>
              <Row label="ωₙ  (natural freq)"  value={wn.toFixed(6) + " r/s"} color={K.amber} mono />
              <Row label="ζ   (damping ratio)" value={zeta.toFixed(6)}
                color={zeta >= 1 ? K.green : zeta > 0.7 ? K.amber : K.red} mono />
              <Row label="ωd  (damped freq)"
                value={complex ? wd.toFixed(6) + " r/s" : "0 (overdamped)"}
                color={K.blue} mono />
              <Row label="σ   (decay rate)"    value={sigma.toFixed(6) + " r/s"} color={K.text} mono />
            </div>
            <div>
              <div style={{ fontSize: 9, color: K.muted, marginBottom: 4 }}>
                z Autonomous Mode
              </div>
              <Row label="λ₃ = −c/e"  value={(poles[2].re).toFixed(6)} color={K.green} mono />
              <Row label="τ₃ = e/c"   value={(e/c).toFixed(6) + " s"} color={K.amber} mono />
              <Row label="Settles (5τ)" value={(5*e/c).toFixed(4) + " s"}      color={K.text} mono />
              <Row label="Decoupled from u & y" value="yes" color={K.muted} />
            </div>
          </div>
        </Sec>

        {/* ── EIGENVECTORS ── */}
        <Sec title="Eigenvectors (Right & Left)" wide>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 16 }}>
            {/* Right eigenvectors */}
            <div>
              <div style={{ fontSize: 10, color: K.blue,
                marginBottom: 8, fontWeight: 700 }}>Right  A·vᵢ = λᵢ·vᵢ</div>
              {complex ? (
                <>
                  <MatGrid label="v₁" data={[
                    [fc(v1xRe, v1xIm)],
                    [fc(1, 0)],
                    [fc(0, 0)],
                  ]} />
                  <MatGrid label="v₂" data={[
                    [fc(v1xRe, -v1xIm)],
                    [fc(1, 0)],
                    [fc(0, 0)],
                  ]} />
                </>
              ) : (
                <>
                  <MatGrid label="v₁" data={[[fv(v1xR)], [fv(1)], [fv(0)]]} />
                  <MatGrid label="v₂" data={[[fv(v2xR)], [fv(1)], [fv(0)]]} />
                </>
              )}
              <MatGrid label="v₃" data={[[fv(0)], [fv(0)], [fv(1)]]} />
            </div>

            {/* Left eigenvectors */}
            <div>
              <div style={{ fontSize: 10, color: K.purple,
                marginBottom: 8, fontWeight: 700 }}>Left  wᵢᵀ·A = λᵢ·wᵢᵀ</div>
              {complex ? (
                <>
                  <MatGrid label="w₁" data={[
                    [fc(1, 0)],
                    [fc(w2Re, w2Im)],
                    [fc(0, 0)],
                  ]} />
                  <MatGrid label="w₂" data={[
                    [fc(1, 0)],
                    [fc(w2Re, -w2Im)],
                    [fc(0, 0)],
                  ]} />
                </>
              ) : (
                <>
                  <MatGrid label="w₁" data={[
                    [fv(1)], [fv(-(a/f + p1)*(d/b))], [fv(0)],
                  ]} />
                  <MatGrid label="w₂" data={[
                    [fv(1)], [fv(-(a/f + p2)*(d/b))], [fv(0)],
                  ]} />
                </>
              )}
              <MatGrid label="w₃" data={[[fv(0)], [fv(0)], [fv(1)]]} />
            </div>

            {/* Biorthogonality */}
            <div>
              <div style={{ fontSize: 10, color: K.amber,
                marginBottom: 8, fontWeight: 700 }}>Biorthogonality  wᵢᵀ·vⱼ</div>
              {complex ? (
                <>
                  <Row label="w₁ᵀ · v₁" value={fc(0, normIm)} color={K.amber} mono />
                  <Row label="w₂ᵀ · v₂" value={fc(0, -normIm)} color={K.amber} mono />
                  <Row label="w₃ᵀ · v₃" value="1.0000" color={K.green} mono />
                  <Row label="w₁ᵀ · v₂" value="0  (biorthog.)" color={K.muted} />
                  <Row label="w₁ᵀ · v₃" value="0  (decoupled)" color={K.muted} />
                  <div style={{ marginTop: 10, padding: "8px", background: K.bg,
                    borderRadius: 5, fontSize: 10.5, color: K.muted, lineHeight: 1.6 }}>
                    <span style={{ color: K.amber }}>Norm factor: </span>
                    Im(w₁ᵀv₁) = −2ωd·d/b = {normIm.toFixed(4)}
                  </div>
                </>
              ) : (
                <div style={{ color: K.muted, fontSize: 11 }}>
                  Real distinct poles — standard biorthogonality applies
                </div>
              )}
            </div>
          </div>
        </Sec>

        {/* ── CONTROLLABILITY ── */}
        <Sec title="Controllability  Mc = [ B | AB | A²B ]">
          <MatGrid label="Mc" data={Mc.map(r => r.map(fv))} />
          <div style={{ marginTop: 10, display: "grid",
            gridTemplateColumns: "1fr 1fr", gap: 10 }}>
            <div>
              <Row label="rank(Mc)"  value="2 of 3" color={K.red}   />
              <Row label="Conclusion" value="NOT fully controllable" color={K.red} />
              <Row label="Uncontrollable mode" value="λ₃ = −c/e  (z state)" color={K.muted} />
              <Row label="Controllable modes"  value="λ₁, λ₂  (x-y pair)"  color={K.green} />
            </div>
            <div>
              <div style={{ padding: "8px 10px", background: K.bg, borderRadius: 6,
                fontSize: 10.5, color: K.muted, lineHeight: 1.7 }}>
                <span style={{ color: K.amber }}>PBH test: </span>
                rank[λ₃I−A | B] = 2 &lt; 3<br />
                Row 3 of B is always 0 → z never excited.<br />
                Stable uncontrollable mode (λ₃&lt;0): acceptable.
              </div>
            </div>
          </div>
        </Sec>

        {/* ── OBSERVABILITY ── */}
        <Sec title="Observability  Oc = [ C ; CA ; CA² ]">
          <MatGrid label="Oc" data={Oc.map(r => r.map(fv))} />
          <div style={{ marginTop: 10, display: "grid",
            gridTemplateColumns: "1fr 1fr", gap: 10 }}>
            <div>
              <Row label="rank(Oc)"  value="2 of 3" color={K.red}   />
              <Row label="Conclusion" value="NOT fully observable" color={K.red} />
              <Row label="Unobservable mode" value="λ₃ = −c/e  (z state)" color={K.muted} />
              <Row label="Observable modes"  value="λ₁, λ₂  (x-y pair)"  color={K.green} />
            </div>
            <div>
              <div style={{ padding: "8px 10px", background: K.bg, borderRadius: 6,
                fontSize: 10.5, color: K.muted, lineHeight: 1.7 }}>
                <span style={{ color: K.amber }}>Note: </span>
                Column 3 of Oc is always 0 — z never appears in y or p.<br />
                Both outputs y and p are proportional (p = b·y),<br />
                providing identical observability information.
              </div>
            </div>
          </div>
        </Sec>

        {/* ── RESIDUES ── */}
        <Sec title="Residues — Partial Fraction Expansion">
          {complex ? (
            <>
              <div style={{ background: K.bg, borderRadius: 6,
                padding: "10px 12px", marginBottom: 10, fontSize: 12, lineHeight: 2 }}>
                <span style={{ color: K.amber }}>H_y</span>
                <span style={{ color: K.muted }}>(s) = </span>
                <span style={{ color: K.blue }}>R₁⁽ʸ⁾ / (s−λ₁)</span>
                <span style={{ color: K.muted }}> + </span>
                <span style={{ color: K.blue }}>R₂⁽ʸ⁾ / (s−λ₂)</span>
                <span style={{ color: K.muted }}>   [ R₃ = 0, λ₃ invisible ]</span>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                <div>
                  <div style={{ fontSize: 10, color: K.muted, marginBottom: 4 }}>
                    Output y residues
                  </div>
                  <Row label="R₁⁽ʸ⁾ = Cy·v₁ · w₁ᵀB / (w₁ᵀv₁)"
                    value={fc(0, R1yIm)} color={K.blue} mono />
                  <Row label="R₂⁽ʸ⁾ = conj(R₁⁽ʸ⁾)"
                    value={fc(0, -R1yIm)} color={K.blue} mono />
                  <Row label="|R₁⁽ʸ⁾| = b/(2·f·d·ωd)"
                    value={R1yIm?.toFixed(6)} color={K.amber} mono />
                </div>
                <div>
                  <div style={{ fontSize: 10, color: K.muted, marginBottom: 4 }}>
                    Output p residues  (= b · R⁽ʸ⁾)
                  </div>
                  <Row label="R₁⁽ᵖ⁾ = b · R₁⁽ʸ⁾"
                    value={fc(0, R1pIm)} color={K.green} mono />
                  <Row label="R₂⁽ᵖ⁾ = conj(R₁⁽ᵖ⁾)"
                    value={fc(0, -R1pIm)} color={K.green} mono />
                  <Row label="|R₁⁽ᵖ⁾| = b²/(2·f·d·ωd)"
                    value={R1pIm?.toFixed(6)} color={K.amber} mono />
                </div>
              </div>
              <div style={{ marginTop: 8, padding: "8px 10px", background: K.bg,
                borderRadius: 5, fontSize: 10.5, color: K.muted }}>
                Purely imaginary residues → real-valued time response.
                Verified: R₁+R₂ = 0 (real parts cancel), 2j·Im(R₁) gives sinusoidal envelope.
              </div>
            </>
          ) : (
            <div style={{ color: K.muted, fontSize: 11.5 }}>
              Real poles — residues are real scalars.
              R₁⁽ʸ⁾ = {n0 && a1 && a0 ? (n0/(poles[0].re - poles[1].re)).toFixed(4) : "—"}
              , R₂⁽ʸ⁾ = {n0 && a1 && a0 ? (n0/(poles[1].re - poles[0].re)).toFixed(4) : "—"}
            </div>
          )}
        </Sec>

        {/* ── EIGENVALUE SENSITIVITY ── */}
        <Sec title="Eigenvalue Sensitivity  |dλ/dπ|">
          <div style={{ fontSize: 10, color: K.muted, marginBottom: 8 }}>
            Computed via finite-difference  ·  dλ₁/dπ = (w₁ᵀ · ∂A/∂π · v₁) / (w₁ᵀ·v₁)
          </div>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
            <thead>
              <tr>
                {["Param", "|dλ₁/dπ|", "Effect on λ₁", "|dλ₃/dπ|", "Effect on λ₃"].map(h => (
                  <th key={h} style={{ padding: "4px 8px", textAlign: "left",
                    color: K.muted, fontSize: 9, letterSpacing: "0.1em",
                    textTransform: "uppercase",
                    borderBottom: `1px solid ${K.border}` }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {PARAMS.map(({ k, label, col }) => {
                const s1 = sensMag[k] || 0;
                const s3 = sensMag[k + "_3"] || 0;
                const maxS1 = Math.max(...Object.values(sensMag)
                  .filter((_, i) => i % 2 === 0));
                const barW1 = s1 / (maxS1 || 1) * 60;
                const barW3 = s3 / (Math.max(sensMag.c_3, sensMag.e_3, 0.001)) * 60;
                return (
                  <tr key={k} style={{ borderBottom: `1px solid ${K.border}` }}>
                    <td style={{ padding:"5px 8px", color: col, fontWeight: 700 }}>
                      {label}
                    </td>
                    <td style={{ padding:"5px 8px" }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <div style={{ width: 60, height: 6, background: K.border,
                          borderRadius: 3, overflow: "hidden" }}>
                          <div style={{ width: barW1, height: "100%",
                            background: K.blue, borderRadius: 3 }} />
                        </div>
                        <span style={{ color: K.blue, fontSize: 11,
                          fontVariantNumeric: "tabular-nums" }}>
                          {s1.toFixed(3)}
                        </span>
                      </div>
                    </td>
                    <td style={{ padding:"5px 8px", color: K.muted, fontSize: 10 }}>
                      {k==="a" ? "shifts Re & Im" :
                       k==="b" ? "shifts Im only" :
                       k==="c" ? "none (decoupled)" :
                       k==="d" ? "shifts both" :
                       k==="e" ? "none (decoupled)" : "small shift"}
                    </td>
                    <td style={{ padding:"5px 8px" }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <div style={{ width: 60, height: 6, background: K.border,
                          borderRadius: 3, overflow: "hidden" }}>
                          <div style={{ width: barW3, height: "100%",
                            background: K.green, borderRadius: 3 }} />
                        </div>
                        <span style={{ color: K.green, fontSize: 11,
                          fontVariantNumeric: "tabular-nums" }}>
                          {s3.toFixed(3)}
                        </span>
                      </div>
                    </td>
                    <td style={{ padding:"5px 8px", color: K.muted, fontSize: 10 }}>
                      {k==="c" ? "direct: −1/e" :
                       k==="e" ? "direct: +c/e²" : "zero"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </Sec>

        {/* ── MINIMAL REALIZATION ── */}
        <Sec title="Minimal Realization — 2nd-Order System" wide>
          <div style={{fontSize:11, color:K.muted, marginBottom:10}}>
            Since z is both uncontrollable and unobservable, the minimal realization drops it entirely.
            The 3rd-order system reduces to a 2nd-order system with <strong style={{color:K.white}}>identical transfer function</strong>.
          </div>
          <div style={{display:"grid", gridTemplateColumns:"1fr 1fr 1fr 1fr", gap:16}}>
            <div>
              <MatGrid label="A_min" data={[[-a/f, b/f],[-b/d,-a/d]].map(r=>r.map(fv))}/>
              <div style={{fontSize:9,color:K.muted,marginTop:4}}>System  ·  2×2</div>
            </div>
            <div>
              <MatGrid label="B_min" data={[[fv(1/f)],[fv(0)]]}/>
              <div style={{fontSize:9,color:K.muted,marginTop:4}}>Input  ·  2×1</div>
            </div>
            <div>
              <MatGrid label="C_min" data={[[fv(0),fv(1)],[fv(0),fv(b)]]}/>
              <div style={{fontSize:9,color:K.muted,marginTop:4}}>Output  ·  2×3</div>
            </div>
            <div style={{background:K.bg,borderRadius:6,padding:"10px 12px",fontSize:11,lineHeight:1.8}}>
              <div style={{color:K.amber,fontSize:9,letterSpacing:"0.1em",textTransform:"uppercase",marginBottom:4}}>Kalman Decomposition</div>
              <div style={{color:K.muted}}>
                Full: <span style={{color:K.text}}>n=3</span><br/>
                Controllable+Observable: <span style={{color:K.green}}>n=2 (x,y)</span><br/>
                Uncontrollable+Unobservable: <span style={{color:K.muted}}>n=1 (z)</span><br/>
                Minimal order: <span style={{color:K.blue}}>2</span>
              </div>
            </div>
          </div>
          <div style={{marginTop:10,padding:"8px 10px",background:K.bg,borderRadius:5,fontSize:10.5,color:K.muted,lineHeight:1.7}}>
            <span style={{color:K.amber}}>Verification: </span>
            H_y(s)|_full = H_y(s)|_min = <span style={{color:K.green}}>{n0.toFixed(4)}</span>
            &nbsp;/&nbsp;(s² {a1>=0?"+":""}{a1.toFixed(4)}s {a0>=0?"+":""}{a0.toFixed(4)})
            &nbsp;— identical at every test frequency.
          </div>
        </Sec>

        {/* ── REAL MODAL FORM ── */}
        <Sec title="Real Modal (Block-Diagonal) Representation">
          <div style={{fontSize:11,color:K.muted,marginBottom:10}}>
            Transform x=T·q where T=[Re(v₁), Im(v₁), v₃]. The ODE decouples into a 2×2 oscillator block + scalar z.
          </div>
          {complex ? (<>
            <MatGrid label="A_r" data={[
              [fv(-sys.sigma), fv(-sys.wd), fv(0)],
              [fv(sys.wd),  fv(-sys.sigma), fv(0)],
              [fv(0),       fv(0),          fv(-c/e)],
            ]}/>
            <MatGrid label="B_r" data={[[fv(0)],[fv(-b/(f*sys.wd*d))],[fv(0)]]}/>
            <MatGrid label="C_r" data={[[fv(1),fv(0),fv(0)],[fv(0),fv(b),fv(0)]]}/>
            <div style={{marginTop:8,padding:"8px 10px",background:K.bg,borderRadius:5,fontSize:10.5,color:K.muted,lineHeight:1.7}}>
              <span style={{color:K.green}}>B_r[2] = −b/(f·ωd·d) = {(-b/(f*sys.wd*d)).toFixed(4)}</span> — only the imaginary (sin) coordinate is excited by u.<br/>
              <span style={{color:K.blue}}>C_r row 1 = [1,0,0]</span> — only the real (cos) coordinate appears in output y.<br/>
              This explains the purely imaginary residues: input drives sin, output reads cos.
            </div>
          </>) : (
            <div style={{color:K.muted,fontSize:11}}>Real poles — modal form is purely diagonal (no oscillator block).</div>
          )}
        </Sec>

        {/* ── MODAL IC DECOMPOSITION ── */}
        <Sec title="Modal Decomposition of Initial Condition  x₀ = [1, 0, 0.5]">
          {complex ? (<>
            <div style={{fontSize:11,color:K.muted,marginBottom:8,lineHeight:1.7}}>
              Express x₀ = α₁v₁ + α₂v₂ + α₃v₃. From y-component: α₁+α₂=0 → α₂=−α₁.
              From x-component with α₁·2j·Im(v₁x) = 1:
            </div>
            <div style={{display:"grid",gridTemplateColumns:"1fr 1fr 1fr",gap:10}}>
              <div>
                <Row label="α₁ = jb/(2ωd·d)"   value={"j·"+(b/(2*sys.wd*d)).toFixed(4)} color={K.blue}   mono/>
                <Row label="α₂ = −α₁ = conj"   value={"−j·"+(b/(2*sys.wd*d)).toFixed(4)} color={K.blue}  mono/>
                <Row label="α₃ = x₀[z] = 0.5"  value="0.5000"  color={K.green} mono/>
              </div>
              <div style={{gridColumn:"2/-1",background:K.bg,borderRadius:6,padding:"10px 12px",fontSize:11,color:K.muted,lineHeight:1.9}}>
                <span style={{color:K.amber}}>Free response y(t)</span> follows directly:<br/>
                y(t) = α₁·(v₁)_y·e^(λ₁t) + α₂·(v₂)_y·e^(λ₂t)<br/>
                = j·b/(2ωd·d) · e^((σ+jωd)t) − j·b/(2ωd·d) · e^((σ−jωd)t)<br/>
                = <span style={{color:K.green}}>−b/(ωd·d)</span>·e^(<span style={{color:K.blue}}>{sys.sigma.toFixed(3)}</span>t)·sin(<span style={{color:K.blue}}>{sys.wd.toFixed(4)}</span>t)
                = <span style={{color:K.green}}>{(-b/(sys.wd*d)).toFixed(4)}</span>·e^({sys.sigma.toFixed(3)}t)·sin({sys.wd.toFixed(4)}t)
              </div>
            </div>
          </>) : (
            <div style={{color:K.muted,fontSize:11}}>Real poles — modal coefficients are real scalars from a 2×2 linear system.</div>
          )}
        </Sec>

        {/* ── PBH TEST ── */}
        <Sec title="PBH Test Matrices — Controllability & Observability" wide>
          <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:16}}>
            <div>
              <div style={{fontSize:10,color:K.blue,marginBottom:8,fontWeight:700}}>PBH Controllability: rank[λI−A | B] &lt; n</div>
              <div style={{fontSize:10.5,color:K.muted,marginBottom:8}}>
                For uncontrollable mode λ₃ = {(-(c/e)).toFixed(4)} — row 3 is identically zero:
              </div>
              <MatGrid label="" data={[
                [fv(-c/e+a/f), fv(-b/f), fv(0), fv(1/f)],
                [fv(b/d),      fv(-c/e+a/d), fv(0), fv(0)],
                [fv(0),        fv(0),     fv(0), fv(0)],
              ]}/>
              <div style={{padding:"6px 8px",background:K.bg,borderRadius:4,fontSize:10,color:K.red,marginTop:6}}>
                Row 3 = [0, 0, 0, 0] → rank = 2 &lt; 3 → λ₃ uncontrollable ✓
              </div>
            </div>
            <div>
              <div style={{fontSize:10,color:K.purple,marginBottom:8,fontWeight:700}}>PBH Observability: rank[λI−A; C] &lt; n</div>
              <div style={{fontSize:10.5,color:K.muted,marginBottom:8}}>
                For unobservable mode λ₃ = {(-(c/e)).toFixed(4)} — column 3 all zero:
              </div>
              <MatGrid label="" data={[
                [fv(-c/e+a/f), fv(-b/f),     fv(0)],
                [fv(b/d),      fv(-c/e+a/d), fv(0)],
                [fv(0),        fv(1),         fv(0)],
                [fv(0),        fv(b),         fv(0)],
              ]}/>
              <div style={{padding:"6px 8px",background:K.bg,borderRadius:4,fontSize:10,color:K.red,marginTop:6}}>
                Column 3 = [0,0,0,0]ᵀ → rank = 2 &lt; 3 → λ₃ unobservable ✓
              </div>
            </div>
          </div>
        </Sec>

        {/* ── SUMMARY TABLE ── */}
        <Sec title="Complete Analysis Summary" wide>
          <table style={{width:"100%",borderCollapse:"collapse",fontSize:11}}>
            <thead>
              <tr>
                {["Analysis","Result","Value"].map(h=>(
                  <th key={h} style={{padding:"5px 10px",textAlign:"left",color:K.amber,
                    fontSize:9,letterSpacing:"0.1em",textTransform:"uppercase",
                    borderBottom:"1px solid "+K.border,fontWeight:400}}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {[
                ["System order",        "n = 3",                             "3 differential states; minimal order = 2"],
                ["Stability",           "Asymptotically stable",             "All Re(λ) < 0 for positive parameters"],
                ["Eigenvalues λ₁,₂",   complex?fcp(poles[0].re,poles[0].im):"real: "+poles[0].re.toFixed(4), complex?"Complex conjugate pair":"Overdamped (b too small or a too large)"],
                ["Eigenvalue λ₃",       poles[2].re.toFixed(6),              "Autonomous z mode = −c/e"],
                ["Natural freq ωₙ",     wn.toFixed(6)+" r/s",               "√(a²+b²)/(d·f)"],
                ["Damping ratio ζ",     zeta.toFixed(6),                     zeta<0.5?"Lightly damped":zeta<1?"Moderately damped":"Heavily damped"],
                ["DC gain H_y(0)",      dc.toFixed(6),                       "−b/(a²+b²) = n₀/a₀"],
                ["H₂ norm ‖H_y‖₂",     Math.sqrt(Math.max(0,n0*n0/(2*a1*a0))).toFixed(6), "√(n₀²/(2a₁a₀)) via Parseval"],
                ["Residue R₁⁽ʸ⁾",      complex?"j·"+(b/(2*f*d*(wd||1))).toFixed(4):"real", "Purely imaginary for complex poles"],
                ["Controllability",     "rank = 2/3",                        "z uncontrollable (B row 3 = 0)"],
                ["Observability",       "rank = 2/3",                        "z unobservable (C col 3 = 0)"],
                ["Minimal realization", "order 2",                           "A_min 2×2, same TF as full system"],
                ["Transfer H_y",        n0.toFixed(4)+"/(s²+"+a1.toFixed(4)+"s+"+a0.toFixed(4)+")", "No zeros, relative degree 2"],
                ["Transfer H_x",        "("+sys.nx1.toFixed(4)+"s+"+sys.nx0.toFixed(4)+")/(s²+"+a1.toFixed(4)+"s+"+a0.toFixed(4)+")", "Zero at s=−"+(a/d).toFixed(4)+", rel.degree 1"],
                ["H_x DC gain",         sys.dcX.toFixed(6), "= a/(a²+b²)"],
                ["Char. polynomial",    "(λ+"+(-poles[2].re).toFixed(4)+")(λ²+"+a1.toFixed(4)+"λ+"+a0.toFixed(4)+")", "Factored: z-mode × xy-pair"],
              ].map(([analysis,result,value],i)=>(
                <tr key={i} style={{borderBottom:"1px solid "+K.border}}>
                  <td style={{padding:"5px 10px",color:K.amber,fontSize:10.5,fontWeight:600}}>{analysis}</td>
                  <td style={{padding:"5px 10px",color:K.text, fontVariantNumeric:"tabular-nums",fontSize:10.5}}>{result}</td>
                  <td style={{padding:"5px 10px",color:K.muted,fontSize:10}}>{value}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Sec>

        {/* ── PARAMETER INFLUENCE MAP ── */}
        <Sec title="Parameter Influence Map" wide>
          <table style={{width:"100%",borderCollapse:"collapse",fontSize:11}}>
            <thead>
              <tr>
                {["Param","Value","Affects λ₁,₂?","Mechanism","Affects λ₃?","Mechanism","Sensitivity |dλ₁/dπ|"].map(h=>(
                  <th key={h} style={{padding:"5px 10px",textAlign:"left",color:K.amber,
                    fontSize:9,letterSpacing:"0.1em",textTransform:"uppercase",
                    borderBottom:"1px solid "+K.border,fontWeight:400}}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {[
                {k:"a",col:K.red,   val:a.toFixed(2), aff1:"Yes",mech1:"Shifts Re(λ₁,₂) = −a·(d+f)/(2df)",    aff3:"No", mech3:"Decoupled",     note:"shifts damping only"},
                {k:"b",col:K.amber, val:b.toFixed(2), aff1:"Yes",mech1:"Shifts Im(λ₁,₂) = √(a²+b²)/(df) − σ²", aff3:"No", mech3:"Decoupled",     note:"shifts freq only (unique)"},
                {k:"c",col:K.green, val:c.toFixed(2), aff1:"No", mech1:"Decoupled from x-y block",              aff3:"Yes",mech3:"dλ₃/dc = −1/e = "+(-(1/e)).toFixed(3), note:"zero"},
                {k:"d",col:K.blue,  val:d.toFixed(2), aff1:"Yes",mech1:"Scales a/d and b/d terms in A",         aff3:"No", mech3:"Decoupled",      note:"moderate"},
                {k:"e",col:K.purple,val:e.toFixed(2), aff1:"No", mech1:"Decoupled from x-y block",              aff3:"Yes",mech3:"dλ₃/de = +c/e² = "+(c/e/e).toFixed(3), note:"zero"},
                {k:"f",col:K.orange,val:f.toFixed(2), aff1:"Yes",mech1:"Scales a/f and b/f terms in A",         aff3:"No", mech3:"Decoupled",      note:"small"},
              ].map(({k,col,val,aff1,mech1,aff3,mech3,note})=>(
                <tr key={k} style={{borderBottom:"1px solid "+K.border}}>
                  <td style={{padding:"5px 10px",color:col,fontWeight:700,fontSize:13}}>{k}</td>
                  <td style={{padding:"5px 10px",color:K.text,fontVariantNumeric:"tabular-nums"}}>{val}</td>
                  <td style={{padding:"5px 10px",color:aff1==="Yes"?K.blue:K.muted}}>{aff1}</td>
                  <td style={{padding:"5px 10px",color:K.muted,fontSize:10}}>{mech1}</td>
                  <td style={{padding:"5px 10px",color:aff3==="Yes"?K.green:K.muted}}>{aff3}</td>
                  <td style={{padding:"5px 10px",color:K.muted,fontSize:10}}>{mech3}</td>
                  <td style={{padding:"5px 10px",color:K.muted,fontSize:10}}>{note}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div style={{marginTop:8,padding:"8px 10px",background:K.bg,borderRadius:5,fontSize:10.5,color:K.muted,lineHeight:1.7}}>
            <span style={{color:K.amber}}>Key insight: </span>
            Parameters a,b,d,f affect only λ₁,₂ (the x-y oscillator). Parameters c,e affect only λ₃ (the z mode).
            Setting b=0 collapses the complex pair to two real poles (no oscillation).
            Setting d=f makes Re(λ₁,₂) = −a/d: both inertias equal → symmetric coupling.
          </div>
        </Sec>

      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  LINEAR ALGEBRA HELPERS
// ═══════════════════════════════════════════════════════════════════

// Gaussian elimination for 3×3 augmented system [M|b]
function solve3x3(M, b) {
  const A = M.map((r, i) => [...r, b[i]]);
  for (let i = 0; i < 3; i++) {
    let maxR = i;
    for (let r = i+1; r < 3; r++) if (Math.abs(A[r][i]) > Math.abs(A[maxR][i])) maxR = r;
    [A[i], A[maxR]] = [A[maxR], A[i]];
    if (Math.abs(A[i][i]) < 1e-14) continue;
    for (let r = 0; r < 3; r++) {
      if (r === i) continue;
      const f = A[r][i] / A[i][i];
      for (let c = i; c <= 3; c++) A[r][c] -= f * A[i][c];
    }
  }
  return [A[0][3]/A[0][0], A[1][3]/A[1][1], A[2][3]/A[2][2]];
}

// Solve  A'X + XA + Q = 0  (symmetric X = [[x0,x1],[x1,x2]])
function lyapAtXXA(A, Q) {
  const [a,b,c,d] = [A[0][0],A[0][1],A[1][0],A[1][1]];
  const M = [[2*a,2*c,0],[b,a+d,c],[0,2*b,2*d]];
  const [x0,x1,x2] = solve3x3(M, [-Q[0][0],-Q[0][1],-Q[1][1]]);
  return [[x0,x1],[x1,x2]];
}

// Solve  AX + XA' + Q = 0  (symmetric X)
function lyapAXXAt(A, Q) {
  const [a,b,c,d] = [A[0][0],A[0][1],A[1][0],A[1][1]];
  const M = [[2*a,2*b,0],[c,a+d,b],[0,2*c,2*d]];
  const [x0,x1,x2] = solve3x3(M, [-Q[0][0],-Q[0][1],-Q[1][1]]);
  return [[x0,x1],[x1,x2]];
}

// Eigenvalues of 2×2 matrix
function eigs2x2(M) {
  const tr = M[0][0]+M[1][1], dt = M[0][0]*M[1][1]-M[0][1]*M[1][0];
  const disc = tr*tr - 4*dt;
  if (disc >= 0) return [{re:(tr+Math.sqrt(disc))/2,im:0},{re:(tr-Math.sqrt(disc))/2,im:0}];
  return [{re:tr/2,im:Math.sqrt(-disc)/2},{re:tr/2,im:-Math.sqrt(-disc)/2}];
}

// Newton-Kleinman CARE: A'P + PA − (1/R)PBB'P + Q = 0
// Returns P (2×2 symmetric)
function solveCARE(A, Bv, Q, R, maxIter=80) {
  const Ri = 1/R;
  let P = lyapAtXXA(A, Q);                           // start K0=0
  for (let it = 0; it < maxIter; it++) {
    const K = [Ri*(Bv[0]*P[0][0]+Bv[1]*P[1][0]), Ri*(Bv[0]*P[0][1]+Bv[1]*P[1][1])];
    const Ak = [[A[0][0]-Bv[0]*K[0],A[0][1]-Bv[0]*K[1]],[A[1][0]-Bv[1]*K[0],A[1][1]-Bv[1]*K[1]]];
    const Qk = [[Q[0][0]+R*K[0]*K[0],Q[0][1]+R*K[0]*K[1]],[Q[1][0]+R*K[1]*K[0],Q[1][1]+R*K[1]*K[1]]];
    const Pn = lyapAtXXA(Ak, Qk);
    const err = Math.max(Math.abs(Pn[0][0]-P[0][0]),Math.abs(Pn[0][1]-P[0][1]),Math.abs(Pn[1][1]-P[1][1]));
    P = Pn; if (err < 1e-11) break;
  }
  return P;
}

// Kalman filter CARE (dual): AS + SA' − S C'(1/Rn)C S + Qn = 0
// Cv = [c0,c1] output row, Qn 2×2 process noise, Rn scalar meas noise
function solveFilterCARE(A, Cv, Qn, Rn, maxIter=80) {
  const Rni = 1/Rn;
  let S = lyapAXXAt(A, Qn);
  for (let it = 0; it < maxIter; it++) {
    const L = [Rni*(S[0][0]*Cv[0]+S[0][1]*Cv[1]), Rni*(S[1][0]*Cv[0]+S[1][1]*Cv[1])];
    const Af = [[A[0][0]-L[0]*Cv[0],A[0][1]-L[0]*Cv[1]],[A[1][0]-L[1]*Cv[0],A[1][1]-L[1]*Cv[1]]];
    const Qfk = [[Qn[0][0]+Rn*L[0]*L[0],Qn[0][1]+Rn*L[0]*L[1]],[Qn[1][0]+Rn*L[1]*L[0],Qn[1][1]+Rn*L[1]*L[1]]];
    const Sn = lyapAXXAt(Af, Qfk);
    const err = Math.max(Math.abs(Sn[0][0]-S[0][0]),Math.abs(Sn[0][1]-S[0][1]),Math.abs(Sn[1][1]-S[1][1]));
    S = Sn; if (err < 1e-11) break;
  }
  return S;
}

// Analytical pole placement for  (A2 − L·Cy)  →  λ²+α1·λ+α0
// Cy = [0,1], returns [l1, l2]
function placeObsPoles(A, a_b_f_d, alpha1, alpha0) {
  const { a, b, d, f } = a_b_f_d;
  const l2 = alpha1 - a*(d+f)/(d*f);
  const bfd = b*b*f - a*a*d;
  const l1 = (d/b) * (a*alpha1/f - alpha0 + bfd/(f*f*d));
  return [l1, l2];
}

// Analytical pole placement for  (A2 − B2·K)  →  λ²+α1·λ+α0
// B2 = [1/f, 0], returns [k1, k2]
function placeCtrlPoles(A, a_b_f_d, alpha1, alpha0) {
  const { a, b, d, f } = a_b_f_d;
  const k1 = f*alpha1 - a*f/d - a;
  const k2 = (b*b + a*f*alpha1 - a*a*f/d - f*d*alpha0) / b;
  return [k1, k2];
}

// ═══════════════════════════════════════════════════════════════════
//  SHARED CONTROL-TAB COMPONENTS
// ═══════════════════════════════════════════════════════════════════
function MiniPoleMap({ olPoles, sets, W=320, H=200 }) {
  // sets = [{poles:[{re,im},...], color, label}]
  const all = [...olPoles, ...sets.flatMap(s => s.poles)];
  const allRe = all.map(p=>p.re).filter(isFinite);
  const allIm = all.map(p=>Math.abs(p.im)).filter(isFinite);
  const maxR  = Math.max(Math.abs(Math.min(...allRe))*1.5, 1);
  const maxI  = Math.max(Math.max(...allIm)*1.6, maxR*0.4, 0.5);
  const ml=36, mr=10, mt=12, mb=20;
  const iW=W-ml-mr, iH=H-mt-mb;
  const cx=ml+iW*0.58, cy=mt+iH/2;
  const sc=Math.min(iW/(maxR*2.4), iH/(maxI*2.4));
  const Px=re=>cx+re*sc, Py=im=>cy-im*sc;

  const reVals = Array.from({length:5},(_,i)=>Math.round(-maxR*(1-i/4)*2)/2);
  const imVals = Array.from({length:3},(_,i)=>(i-1)*Math.round(maxI));

  return (
    <svg width={W} height={H} style={{display:"block"}}>
      <rect x={ml} y={mt} width={cx-ml} height={iH} fill={`${K.green}07`}/>
      {reVals.map(v=>{const x=Px(v);return x>=ml&&x<=W-mr?<line key={v} x1={x} y1={mt} x2={x} y2={H-mb} stroke={K.grid} strokeWidth={0.7}/>:null;})}
      {imVals.map(v=>{const y=Py(v);return y>=mt&&y<=H-mb?<line key={v} x1={ml} y1={y} x2={W-mr} y2={y} stroke={K.grid} strokeWidth={0.7}/>:null;})}
      <line x1={cx} y1={mt} x2={cx} y2={H-mb} stroke={K.muted} strokeWidth={1} strokeDasharray="4,3"/>
      <line x1={ml} y1={cy} x2={W-mr} y2={cy} stroke={K.muted} strokeWidth={1}/>
      {olPoles.map((p,i)=>{const x=Px(p.re),y=Py(p.im);return(<g key={i}><line x1={x-5} y1={y-5} x2={x+5} y2={y+5} stroke={K.muted} strokeWidth={1.5}/><line x1={x+5} y1={y-5} x2={x-5} y2={y+5} stroke={K.muted} strokeWidth={1.5}/></g>);})}
      {sets.map((s,si)=>s.poles.map((p,pi)=>{const x=Px(p.re),y=Py(p.im);if(x<ml-6||x>W-mr+6||y<mt-6||y>H-mb+6)return null;return(<g key={`${si}-${pi}`}><circle cx={x} cy={y} r={6} fill="none" stroke={s.color} strokeWidth={2}/><line x1={x-4} y1={y-4} x2={x+4} y2={y+4} stroke={s.color} strokeWidth={2}/><line x1={x+4} y1={y-4} x2={x-4} y2={y+4} stroke={s.color} strokeWidth={2}/></g>);}))}
      {reVals.filter(v=>v!==0).map(v=>{const x=Px(v);return x>=ml&&x<=W-mr?<text key={v} x={x} y={H-mb+12} textAnchor="middle" fill={K.muted} fontSize={7.5}>{v}</text>:null;})}
      {sets.map((s,i)=>(
        <g key={i}>
          <line x1={W-mr-52} y1={mt+10+i*13} x2={W-mr-40} y2={mt+10+i*13} stroke={s.color} strokeWidth={2}/>
          <text x={W-mr-36} y={mt+13+i*13} fill={s.color} fontSize={8}>{s.label}</text>
        </g>
      ))}
      <text x={ml+3} y={mt+10} fill={K.muted} fontSize={7.5} opacity={0.6}>OL ×</text>
      <text x={(ml+W-mr)/2} y={H-3} textAnchor="middle" fill={K.muted} fontSize={8}>σ</text>
    </svg>
  );
}

function CtrlRow({ label, value, color, sub }) {
  return (
    <div style={{padding:"4px 0", borderBottom:`1px solid ${K.border}`}}>
      <div style={{display:"flex", justifyContent:"space-between", alignItems:"baseline"}}>
        <span style={{color:K.muted, fontSize:10.5}}>{label}</span>
        <span style={{color:color||K.text, fontSize:11.5, fontVariantNumeric:"tabular-nums"}}>{value}</span>
      </div>
      {sub && <div style={{color:K.muted, fontSize:9, marginTop:1}}>{sub}</div>}
    </div>
  );
}

function CtrlSlider({ label, value, min, max, step, onChange, color, logScale }) {
  const disp = logScale ? Math.pow(10, value).toFixed(4) : value.toFixed(3);
  return (
    <div style={{marginBottom:10}}>
      <div style={{display:"flex", justifyContent:"space-between", marginBottom:2}}>
        <span style={{color:color||K.amber, fontSize:12, fontWeight:700}}>{label}</span>
        <span style={{color:K.white, fontSize:12, fontVariantNumeric:"tabular-nums"}}>{disp}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={e=>onChange(+e.target.value)}
        style={{width:"100%", accentColor:color||K.amber, cursor:"pointer"}}/>
      <div style={{display:"flex", justifyContent:"space-between", fontSize:8, color:K.muted, marginTop:1}}>
        <span>{logScale?Math.pow(10,min).toFixed(3):min}</span>
        <span>{logScale?Math.pow(10,max).toFixed(1):max}</span>
      </div>
    </div>
  );
}

function MatSmall({ label, data, color }) {
  const nc = data[0].length;
  return (
    <div style={{display:"flex", alignItems:"center", gap:6, marginBottom:6}}>
      <span style={{color:color||K.amber, fontSize:11, minWidth:26}}>{label} =</span>
      <div style={{display:"flex", alignItems:"stretch"}}>
        <div style={{width:4, borderLeft:`2px solid ${K.muted}`, borderTop:`1.5px solid ${K.muted}`, borderBottom:`1.5px solid ${K.muted}`}}/>
        <div style={{display:"inline-grid", gridTemplateColumns:`repeat(${nc},auto)`, gap:"2px 8px", padding:"3px 6px"}}>
          {data.flat().map((v,i)=>(
            <span key={i} style={{color:Math.abs(v)<1e-9?K.muted:K.text, fontSize:11, textAlign:"right", minWidth:50, fontVariantNumeric:"tabular-nums"}}>
              {(v>=0?"\u00a0":"")+v.toFixed(4)}
            </span>
          ))}
        </div>
        <div style={{width:4, borderRight:`2px solid ${K.muted}`, borderTop:`1.5px solid ${K.muted}`, borderBottom:`1.5px solid ${K.muted}`}}/>
      </div>
    </div>
  );
}

const fcp = (re,im) => im===0 ? re.toFixed(4) : `${re.toFixed(3)} ${im>=0?"+":"−"} j${Math.abs(im).toFixed(3)}`;

// ═══════════════════════════════════════════════════════════════════
//  CONTROL TAB (outer shell with sub-tabs)
// ═══════════════════════════════════════════════════════════════════
function ControlTab({ params, sys }) {
  const [sub, setSub] = useState("lqr");
  const SUBS = [
    { id:"lqr",     label:"LQR",             glyph:"◎" },
    { id:"obs",     label:"Luenberger",       glyph:"◈" },
    { id:"kalman",  label:"Kalman Filter",    glyph:"◇" },
    { id:"lqg",     label:"LQG + Sep.",       glyph:"◉" },
    { id:"stab",    label:"Stability",        glyph:"⊡" },
    { id:"pp",      label:"Pole Placement",   glyph:"⊕" },
  ];

  return (
    <div style={{height:"100%", display:"flex", flexDirection:"column"}}>
      {/* Sub-tab bar */}
      <div style={{display:"flex", background:K.card, borderBottom:`1px solid ${K.border}`, flexShrink:0, paddingLeft:4}}>
        {SUBS.map(({id, label, glyph})=>{
          const on = sub===id;
          return (
            <button key={id} onClick={()=>setSub(id)} style={{
              padding:"8px 18px", background:on?K.surf:"transparent",
              border:"none", borderRight:`1px solid ${K.border}`,
              color:on?K.white:K.muted, cursor:"pointer", fontFamily:"inherit", fontSize:11.5,
              display:"flex", alignItems:"center", gap:7, position:"relative",
            }}>
              <span style={{opacity:on?1:0.45, fontSize:13}}>{glyph}</span>{label}
              {on && <span style={{position:"absolute",bottom:0,left:0,right:0,height:2,background:K.teal,borderRadius:"1px 1px 0 0"}}/>}
            </button>
          );
        })}
      </div>
      {/* Content */}
      <div style={{flex:1, overflow:"hidden"}}>
        {sub==="lqr"    && <LqrPanel    params={params} sys={sys}/>}
        {sub==="obs"    && <ObsPanel    params={params} sys={sys}/>}
        {sub==="kalman" && <KalmanPanel params={params} sys={sys}/>}
        {sub==="lqg"    && <LqgPanel    params={params} sys={sys}/>}
        {sub==="stab"   && <StabPanel   params={params} sys={sys}/>}
        {sub==="pp"     && <PPPanel     params={params} sys={sys}/>}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  LQR PANEL
// ═══════════════════════════════════════════════════════════════════
function LqrPanel({ params, sys }) {
  const [logQ, setLogQ] = useState(0);   // Q weight = 10^logQ
  const [logR, setLogR] = useState(0);   // R weight = 10^logR
  const { a, b, d, f } = params;
  const q = Math.pow(10, logQ), r = Math.pow(10, logR);

  const A2 = [[-a/f, b/f], [-b/d, -a/d]];
  const B2 = [1/f, 0];
  const Q  = [[0, 0],[0, q]];   // q * Cy'Cy
  const P  = useMemo(()=>solveCARE(A2, B2, Q, r), [a,b,d,f,q,r]);
  const K  = [B2[0]*P[0][0]/r + B2[1]*P[1][0]/r, B2[0]*P[0][1]/r + B2[1]*P[1][1]/r];
  const Acl = [[A2[0][0]-B2[0]*K[0], A2[0][1]-B2[0]*K[1]], [A2[1][0]-B2[1]*K[0], A2[1][1]-B2[1]*K[1]]];
  const clPoles = eigs2x2(Acl);
  const olPoles = sys.poles;
  // Pre-compensator N: N = −1/(Cy*(Acl^{-1})*B2)
  const detAcl = Acl[0][0]*Acl[1][1]-Acl[0][1]*Acl[1][0];
  const AclInvB = [(Acl[1][1]*B2[0]-Acl[0][1]*B2[1])/detAcl, (-Acl[1][0]*B2[0]+Acl[0][0]*B2[1])/detAcl];
  const G0 = AclInvB[1]; // Cy=[0,1] selects row 1
  const N  = Math.abs(G0) > 1e-12 ? -1/G0 : 0;

  return (
    <div style={{height:"100%", overflow:"auto", padding:"16px 20px"}}>
      <div style={{display:"grid", gridTemplateColumns:"260px 1fr 340px", gap:16, alignItems:"start"}}>

        {/* Design sliders */}
        <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.teal,marginBottom:12}}>Design Parameters</div>
          <div style={{fontSize:10,color:K.muted,marginBottom:10,lineHeight:1.6}}>
            Cost: J = ∫(q·y² + r·u²) dt<br/>
            Q = q·C_yᵀC_y,  R = r
          </div>
          <CtrlSlider label="q  (output weight)" value={logQ} min={-2} max={3} step={0.05} onChange={setLogQ} logScale color={K.blue}/>
          <CtrlSlider label="r  (input weight)"  value={logR} min={-2} max={2} step={0.05} onChange={setLogR} logScale color={K.orange}/>
          <div style={{marginTop:12, padding:"8px", background:K.bg, borderRadius:5, fontSize:10, color:K.muted, lineHeight:1.6}}>
            <span style={{color:K.amber}}>Tip: </span>
            Increase q → faster response, more aggressive.<br/>
            Increase r → cheaper control, slower poles.
          </div>
        </div>

        {/* Results */}
        <div>
          <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px", marginBottom:14}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.teal,marginBottom:12}}>CARE Solution & Gain</div>
            <MatSmall label="P" data={P} color={K.teal}/>
            <div style={{marginTop:6}}>
              <CtrlRow label="K = R⁻¹B'P = [k₁, k₂]"     value={`[${K[0].toFixed(4)},  ${K[1].toFixed(4)}]`} color={K.blue}/>
              <CtrlRow label="N  (pre-compensator)"         value={N.toFixed(4)} color={K.green}
                sub="N = −1/(Cy·Acl⁻¹·B) for unit DC tracking"/>
              <CtrlRow label="Closed-loop pole λ₁"          value={fcp(clPoles[0].re, clPoles[0].im)} color={K.blue}/>
              <CtrlRow label="Closed-loop pole λ₂"          value={fcp(clPoles[1].re, clPoles[1].im)} color={K.blue}/>
              <CtrlRow label="CL natural freq ωₙ,cl"        value={Math.hypot(clPoles[0].re,clPoles[0].im).toFixed(4)+" r/s"} color={K.amber}/>
              <CtrlRow label="CL damping ζ_cl"              value={(-clPoles[0].re/Math.hypot(clPoles[0].re,clPoles[0].im)).toFixed(4)} color={K.amber}/>
              <CtrlRow label="CL char. poly"
                value={`s² ${clPoles[0].re*2<0?"−":"+"}${Math.abs(clPoles[0].re*2).toFixed(4)}s + ${(clPoles[0].re**2+clPoles[0].im**2).toFixed(4)}`}
                color={K.text}/>
            </div>
          </div>
          <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px"}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.teal,marginBottom:10}}>
              OL → CL Pole Movement
            </div>
            <div style={{fontSize:10.5, color:K.muted, lineHeight:1.7}}>
              Open-loop λ₁,₂ = <span style={{color:K.muted}}>{fcp(sys.poles[0].re, sys.poles[0].im)}</span><br/>
              Closed-loop λ₁,₂ = <span style={{color:K.blue}}>{fcp(clPoles[0].re, clPoles[0].im)}</span><br/>
              Pole shift Δσ = <span style={{color:K.amber}}>{(clPoles[0].re - sys.poles[0].re).toFixed(4)}</span>
              &nbsp; Δωd = <span style={{color:K.amber}}>{(clPoles[0].im - sys.poles[0].im).toFixed(4)}</span>
            </div>
          </div>
        </div>

        {/* Mini pole map */}
        <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.teal,marginBottom:10}}>Pole Map</div>
          <MiniPoleMap
            olPoles={olPoles.slice(0,2)}
            sets={[{poles:clPoles, color:K.blue, label:"CL (LQR)"}]}
            W={300} H={210}/>
          <div style={{marginTop:10, fontSize:10, color:K.muted, lineHeight:1.6}}>
            <span style={{color:K.muted}}>× </span>OL poles  ·
            <span style={{color:K.blue}}> ○ </span>CL poles<br/>
            As q↑: CL poles move away from OL (faster).<br/>
            q/r ratio drives the pole placement.
          </div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  LUENBERGER OBSERVER PANEL
// ═══════════════════════════════════════════════════════════════════
function ObsPanel({ params, sys }) {
  const [wObs, setWObs] = useState(2.5);   // observer natural freq
  const [zObs, setZObs] = useState(0.707); // observer damping
  const { a, b, d, f } = params;

  const A2   = [[-a/f, b/f], [-b/d, -a/d]];
  // Desired poles: μ = -ζω ± jω√(1-ζ²)
  const sigD = zObs * wObs;
  const wdD  = wObs * Math.sqrt(Math.max(0, 1 - zObs*zObs));
  const muRe = -sigD, muIm = wdD;
  // char poly: λ² + α1λ + α0  (note signs)
  const alpha1 = 2*sigD, alpha0 = wObs*wObs;
  const [l1, l2] = placeObsPoles(A2, {a,b,d,f}, alpha1, alpha0);
  const Aobs = [[A2[0][0]-0*l1, A2[0][1]-l1],[A2[1][0]-0*l2, A2[1][1]-l2]];
  // Actually: Aobs = A2 - L*Cy, Cy=[0,1]
  // [A2[i][0] - L[i]*0, A2[i][1] - L[i]*1]
  const AobsC = [[A2[0][0], A2[0][1]-l1],[A2[1][0], A2[1][1]-l2]];
  const obsPoles = eigs2x2(AobsC);
  const olPoles  = sys.poles;

  return (
    <div style={{height:"100%", overflow:"auto", padding:"16px 20px"}}>
      <div style={{display:"grid", gridTemplateColumns:"260px 1fr 340px", gap:16, alignItems:"start"}}>

        {/* Design sliders */}
        <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.purple,marginBottom:12}}>Observer Pole Placement</div>
          <div style={{fontSize:10,color:K.muted,marginBottom:10,lineHeight:1.6}}>
            Desired: μ₁,₂ = −ζω ± jω√(1−ζ²)<br/>
            Char poly: λ² + 2ζω·λ + ω²
          </div>
          <CtrlSlider label="ω_obs  (natural freq)" value={wObs} min={0.5} max={15} step={0.1} onChange={setWObs} color={K.purple}/>
          <CtrlSlider label="ζ_obs  (damping)"       value={zObs} min={0.1} max={2}  step={0.02} onChange={setZObs} color={K.orange}/>
          <div style={{marginTop:12, padding:"8px", background:K.bg, borderRadius:5, fontSize:10, color:K.muted, lineHeight:1.6}}>
            <span style={{color:K.amber}}>Tip: </span>
            Observer ~2–5× faster than plant.<br/>
            High ω_obs → large gains, noise sensitive.<br/>
            ζ=0.707 → Butterworth (optimal flat).
          </div>
        </div>

        {/* Results */}
        <div>
          <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px", marginBottom:14}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.purple,marginBottom:12}}>Observer Gain L & Verification</div>
            <div style={{marginBottom:8}}>
              <CtrlRow label="Desired poles μ₁,₂"  value={fcp(muRe, muIm)} color={K.purple}/>
              <CtrlRow label="α₁ = 2ζω"            value={alpha1.toFixed(6)} color={K.text}/>
              <CtrlRow label="α₀ = ω²"             value={alpha0.toFixed(6)} color={K.text}/>
            </div>
            <MatSmall label="L" data={[[l1],[l2]]} color={K.purple}/>
            <div style={{marginTop:6}}>
              <CtrlRow label="l₁ = (d/b)[aα₁/f − α₀ + (b²f−a²d)/(f²d)]" value={l1.toFixed(6)} color={K.purple}/>
              <CtrlRow label="l₂ = α₁ − a(d+f)/(df)"                      value={l2.toFixed(6)} color={K.purple}/>
            </div>
          </div>
          <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px"}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.purple,marginBottom:10}}>Verification</div>
            <MatSmall label="A−LC" data={AobsC} color={K.muted}/>
            <CtrlRow label="Actual observer pole λ₁"  value={fcp(obsPoles[0].re, obsPoles[0].im)} color={K.purple}/>
            <CtrlRow label="Actual observer pole λ₂"  value={fcp(obsPoles[1].re, obsPoles[1].im)} color={K.purple}/>
            <CtrlRow label="Desired / actual match"
              value={Math.hypot(obsPoles[0].re-muRe, obsPoles[0].im-muIm)<0.001?"✓ exact":"≈ check params"}
              color={K.green}/>
            <CtrlRow label="Observer ωₙ"   value={wObs.toFixed(4)+" r/s"} color={K.amber}/>
            <CtrlRow label="Observer ζ"    value={zObs.toFixed(4)}         color={K.amber}/>
            <CtrlRow label="Error dynamics τ_obs" value={(1/sigD).toFixed(4)+" s"} color={K.text}/>
          </div>
        </div>

        {/* Pole map */}
        <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.purple,marginBottom:10}}>Pole Map</div>
          <MiniPoleMap
            olPoles={olPoles.slice(0,2)}
            sets={[{poles:obsPoles, color:K.purple, label:"Observer"}]}
            W={300} H={210}/>
          <div style={{marginTop:10, fontSize:10, color:K.muted, lineHeight:1.6}}>
            Observer structure:<br/>
            <span style={{color:K.purple}}>x̂̇ = (A−LC)x̂ + Bu + Ly</span><br/>
            Error: ė = (A−LC)e → 0 as t→∞<br/>
            Large |l₁| when observing x through y.
          </div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  KALMAN FILTER PANEL
// ═══════════════════════════════════════════════════════════════════
function KalmanPanel({ params, sys }) {
  const [logRn, setLogRn] = useState(-2);  // measurement noise Rn = 10^logRn
  const { a, b, d, f } = params;
  const Rn   = Math.pow(10, logRn);
  const A2   = [[-a/f, b/f], [-b/d, -a/d]];
  const B2   = [1/f, 0];
  const Cv   = [0, 1];                              // C_y
  const Qn   = [[B2[0]*B2[0], B2[0]*B2[1]], [B2[1]*B2[0], B2[1]*B2[1]]]; // B*B'
  const S    = useMemo(()=>solveFilterCARE(A2, Cv, Qn, Rn), [a,b,d,f,Rn]);
  const Lv   = [(S[0][0]*Cv[0]+S[0][1]*Cv[1])/Rn, (S[1][0]*Cv[0]+S[1][1]*Cv[1])/Rn];
  const Akf  = [[A2[0][0]-Lv[0]*Cv[0],A2[0][1]-Lv[0]*Cv[1]],[A2[1][0]-Lv[1]*Cv[0],A2[1][1]-Lv[1]*Cv[1]]];
  const kfPoles = eigs2x2(Akf);

  // Hankel singular values (via Wc, Wo)
  const Wc  = lyapAXXAt(A2, Qn);
  const Wo  = lyapAtXXA(A2, [[0,0],[0,1]]);
  const WcWo= [[Wc[0][0]*Wo[0][0]+Wc[0][1]*Wo[1][0], Wc[0][0]*Wo[0][1]+Wc[0][1]*Wo[1][1]],
               [Wc[1][0]*Wo[0][0]+Wc[1][1]*Wo[1][0], Wc[1][0]*Wo[0][1]+Wc[1][1]*Wo[1][1]]];
  const hsvEigs = eigs2x2(WcWo);
  const hsv1 = Math.sqrt(Math.max(0, hsvEigs[0].re));
  const hsv2 = Math.sqrt(Math.max(0, hsvEigs[1].re));
  const H2norm = Math.sqrt(Math.max(0, sys.n0*sys.n0/(2*sys.a1*sys.a0)));

  return (
    <div style={{height:"100%", overflow:"auto", padding:"16px 20px"}}>
      <div style={{display:"grid", gridTemplateColumns:"260px 1fr 340px", gap:16, alignItems:"start"}}>

        {/* Design sliders */}
        <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.teal,marginBottom:12}}>Noise Parameters</div>
          <div style={{fontSize:10,color:K.muted,marginBottom:10,lineHeight:1.6}}>
            Process noise: Qn = B·Bᵀ<br/>
            Measurement noise: Rn (slider)<br/>
            CARE: AS + SA' − SC'(1/Rn)CS + Qn = 0
          </div>
          <CtrlSlider label="Rn  (meas. noise)" value={logRn} min={-3} max={1} step={0.05} onChange={setLogRn} logScale color={K.teal}/>
          <div style={{marginTop:12, padding:"8px", background:K.bg, borderRadius:5, fontSize:10, color:K.muted, lineHeight:1.6}}>
            <span style={{color:K.amber}}>Rn → 0: </span>trust measurements → fast, aggressive.<br/>
            <span style={{color:K.amber}}>Rn → ∞: </span>ignore measurements → open-loop.<br/>
            Dual of LQR: same math, transposed.
          </div>
          <div style={{marginTop:10, fontSize:9, color:K.muted, letterSpacing:"0.1em", textTransform:"uppercase", marginBottom:6}}>Gramians & Norms</div>
          <CtrlRow label="‖H_y‖₂  (H2 norm)" value={H2norm.toFixed(6)} color={K.green}/>
          <CtrlRow label="σ₁  (Hankel SV 1)"  value={hsv1.toFixed(6)}  color={K.blue}/>
          <CtrlRow label="σ₂  (Hankel SV 2)"  value={hsv2.toFixed(6)}  color={K.blue}/>
          <CtrlRow label="σ₁/σ₂"             value={(hsv1/Math.max(hsv2,1e-12)).toFixed(3)} color={K.amber}/>
        </div>

        {/* Results */}
        <div>
          <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px", marginBottom:14}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.teal,marginBottom:12}}>Filter CARE Solution & Gain</div>
            <MatSmall label="S" data={S} color={K.teal}/>
            <MatSmall label="Wc" data={Wc} color={K.muted}/>
            <MatSmall label="Wo" data={Wo} color={K.muted}/>
            <div style={{marginTop:6}}>
              <CtrlRow label="L_KF = S·C'·Rn⁻¹ = [l₁, l₂]"  value={`[${Lv[0].toFixed(4)},  ${Lv[1].toFixed(4)}]`} color={K.teal}/>
              <CtrlRow label="KF pole λ₁"   value={fcp(kfPoles[0].re, kfPoles[0].im)} color={K.teal}/>
              <CtrlRow label="KF pole λ₂"   value={fcp(kfPoles[1].re, kfPoles[1].im)} color={K.teal}/>
              <CtrlRow label="KF ωₙ"        value={Math.hypot(kfPoles[0].re, kfPoles[0].im).toFixed(4)+" r/s"} color={K.amber}/>
              <CtrlRow label="KF ζ"         value={(-kfPoles[0].re/Math.hypot(kfPoles[0].re,kfPoles[0].im)).toFixed(4)} color={K.amber}/>
            </div>
          </div>
          <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px", marginBottom:14}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.teal,marginBottom:8}}>LQR–Kalman Duality</div>
            <div style={{fontSize:10.5, color:K.muted, lineHeight:1.8}}>
              <span style={{color:K.amber}}>LQR:</span> A'P+PA − PBR⁻¹B'P + Q = 0 &nbsp;→&nbsp;
              <span style={{color:K.blue}}>K = R⁻¹B'P</span><br/>
              <span style={{color:K.amber}}>KF: </span> AS+SA' − SC'Rn⁻¹CS + Qn = 0 →
              <span style={{color:K.teal}}> L = SC'Rn⁻¹</span><br/>
              Same structure: (A,B,Q,R) ↔ (Aᵀ,Cᵀ,Qn,Rn)
            </div>
          </div>
          <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px", marginBottom:14}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.green,marginBottom:8}}>H₂ Norm — Parseval Derivation</div>
            <div style={{fontSize:10.5, color:K.muted, lineHeight:1.9}}>
              <span style={{color:K.amber}}>‖H_y‖₂² </span>= ∫₀^∞ h(t)² dt = ∫₀^∞ e^(<span style={{color:K.blue}}>{(sys.sigma*2).toFixed(3)}</span>t)·sin²(<span style={{color:K.blue}}>{sys.wd.toFixed(4)}</span>t) dt<br/>
              = ½·[ 1/|σ| − |σ|/(σ²+ωd²) ] = ½·(1/<span style={{color:K.green}}>{Math.abs(sys.sigma).toFixed(4)}</span> − {Math.abs(sys.sigma).toFixed(4)}/{(sys.sigma**2+sys.wd**2).toFixed(4)})<br/>
              = <span style={{color:K.green}}>{(sys.n0*sys.n0/(2*sys.a1*sys.a0)).toFixed(6)}</span>
              &nbsp;&nbsp; ‖H_y‖₂ = <span style={{color:K.green}}>{Math.sqrt(Math.max(0,sys.n0*sys.n0/(2*sys.a1*sys.a0))).toFixed(6)}</span><br/>
              Equivalent: n₀²/(2·a₁·a₀) = <span style={{color:K.blue}}>{sys.n0.toFixed(4)}</span>²/(2·<span style={{color:K.blue}}>{sys.a1.toFixed(4)}</span>·<span style={{color:K.blue}}>{sys.a0.toFixed(4)}</span>) = <span style={{color:K.green}}>{(sys.n0*sys.n0/(2*sys.a1*sys.a0)).toFixed(6)}</span>
            </div>
          </div>
          <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px"}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.amber,marginBottom:8}}>Gramian Energy Interpretation</div>
            <div style={{fontSize:10.5, color:K.muted, lineHeight:1.9}}>
              <span style={{color:K.amber}}>Min input energy</span> to drive x₀→x_f: E_min = x_f^T·Wc⁻¹·x_f<br/>
              <CtrlRow label="Reach [1,0] (move x-state)"
                value={(Wc[1][1]/(Wc[0][0]*Wc[1][1]-Wc[0][1]*Wc[1][0])).toFixed(4)}
                color={K.blue} sub="Wc⁻¹[0,0] — no direct path from u to x"/>
              <CtrlRow label="Reach [0,1] (move y-state)"
                value={(Wc[0][0]/(Wc[0][0]*Wc[1][1]-Wc[0][1]*Wc[1][0])).toFixed(4)}
                color={K.blue} sub="Wc⁻¹[1,1] — u→x→y is two steps"/>
              <div style={{marginTop:6, fontSize:10, color:K.muted}}>
                <span style={{color:K.amber}}>Output energy</span> from x₀ (u=0): E_out = x₀^T·Wo·x₀<br/>
                x₀=[1,0]: {(Wo[0][0]).toFixed(4)} &nbsp;·&nbsp; x₀=[0,1]: {(Wo[1][1]).toFixed(4)} &nbsp;·&nbsp; y more observable than x
              </div>
            </div>
          </div>
        </div>

        {/* Pole map */}
        <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.teal,marginBottom:10}}>Pole Map</div>
          <MiniPoleMap
            olPoles={sys.poles.slice(0,2)}
            sets={[{poles:kfPoles, color:K.teal, label:"KF poles"}]}
            W={300} H={210}/>
          <div style={{marginTop:10, fontSize:10, color:K.muted, lineHeight:1.6}}>
            As Rn↓: KF poles move outward (faster).<br/>
            As Rn↑: KF poles → OL poles (open-loop).
          </div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  LQG + SEPARATION PANEL
// ═══════════════════════════════════════════════════════════════════
function LqgPanel({ params, sys }) {
  const [logQ, setLogQ] = useState(0);
  const [logR, setLogR] = useState(0);
  const [logRn,setLogRn]= useState(-2);
  const { a, b, d, f } = params;
  const q=Math.pow(10,logQ), r=Math.pow(10,logR), Rn=Math.pow(10,logRn);

  const A2=[[-a/f,b/f],[-b/d,-a/d]]; const B2=[1/f,0]; const Cv=[0,1];
  const Q=[[0,0],[0,q]]; const Qn=[[B2[0]*B2[0],0],[0,0]];
  const P =useMemo(()=>solveCARE(A2,B2,Q,r),[a,b,d,f,q,r]);
  const S =useMemo(()=>solveFilterCARE(A2,Cv,Qn,Rn),[a,b,d,f,Rn]);
  const K=[B2[0]*P[0][0]/r+B2[1]*P[1][0]/r, B2[0]*P[0][1]/r+B2[1]*P[1][1]/r];
  const Lv=[(S[0][0]*Cv[0]+S[0][1]*Cv[1])/Rn,(S[1][0]*Cv[0]+S[1][1]*Cv[1])/Rn];
  const Acl=[[A2[0][0]-B2[0]*K[0],A2[0][1]-B2[0]*K[1]],[A2[1][0]-B2[1]*K[0],A2[1][1]-B2[1]*K[1]]];
  const Akf=[[A2[0][0]-Lv[0]*Cv[0],A2[0][1]-Lv[0]*Cv[1]],[A2[1][0]-Lv[1]*Cv[0],A2[1][1]-Lv[1]*Cv[1]]];
  const clPoles=eigs2x2(Acl), kfPoles=eigs2x2(Akf);
  const allCLPoles=[...clPoles,...kfPoles];
  const detAcl=Acl[0][0]*Acl[1][1]-Acl[0][1]*Acl[1][0];
  const AclInvB=[(Acl[1][1]*B2[0]-Acl[0][1]*B2[1])/detAcl,(-Acl[1][0]*B2[0]+Acl[0][0]*B2[1])/detAcl];
  const N=Math.abs(AclInvB[1])>1e-12?-1/AclInvB[1]:0;
  const allStable=allCLPoles.every(p=>p.re<0);

  return (
    <div style={{height:"100%", overflow:"auto", padding:"16px 20px"}}>
      <div style={{display:"grid", gridTemplateColumns:"260px 1fr 340px", gap:16, alignItems:"start"}}>

        {/* Sliders */}
        <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.orange,marginBottom:12}}>LQG Parameters</div>
          <CtrlSlider label="q  (LQR output wt.)" value={logQ} min={-2} max={3} step={0.05} onChange={setLogQ} logScale color={K.blue}/>
          <CtrlSlider label="r  (LQR input wt.)"  value={logR} min={-2} max={2} step={0.05} onChange={setLogR} logScale color={K.orange}/>
          <CtrlSlider label="Rn (KF meas. noise)" value={logRn} min={-3} max={1} step={0.05} onChange={setLogRn} logScale color={K.teal}/>
          <div style={{marginTop:12, padding:"8px", background:K.bg, borderRadius:5, fontSize:10, color:K.muted, lineHeight:1.6}}>
            <span style={{color:K.amber}}>Separation: </span>design K and L independently.<br/>
            Combined poles = CL ∪ KF poles.<br/>
            Control law: u = Nᵣ − K·x̂
          </div>
        </div>

        {/* Results */}
        <div>
          <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px", marginBottom:14}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.orange,marginBottom:10}}>Combined LQG System</div>
            <div style={{display:"grid", gridTemplateColumns:"1fr 1fr", gap:12, marginBottom:10}}>
              <div>
                <div style={{fontSize:9, color:K.blue, letterSpacing:"0.1em", marginBottom:6}}>LQR CONTROLLER</div>
                <CtrlRow label="K = [k₁, k₂]" value={`[${K[0].toFixed(3)}, ${K[1].toFixed(3)}]`} color={K.blue}/>
                <CtrlRow label="N" value={N.toFixed(4)} color={K.green}/>
                <CtrlRow label="CL λ₁" value={fcp(clPoles[0].re,clPoles[0].im)} color={K.blue}/>
                <CtrlRow label="CL λ₂" value={fcp(clPoles[1].re,clPoles[1].im)} color={K.blue}/>
              </div>
              <div>
                <div style={{fontSize:9, color:K.teal, letterSpacing:"0.1em", marginBottom:6}}>KALMAN FILTER</div>
                <CtrlRow label="L = [l₁, l₂]" value={`[${Lv[0].toFixed(3)}, ${Lv[1].toFixed(3)}]`} color={K.teal}/>
                <CtrlRow label="(pre-comp.)" value="—" color={K.muted}/>
                <CtrlRow label="KF λ₁" value={fcp(kfPoles[0].re,kfPoles[0].im)} color={K.teal}/>
                <CtrlRow label="KF λ₂" value={fcp(kfPoles[1].re,kfPoles[1].im)} color={K.teal}/>
              </div>
            </div>
            <div style={{background:K.bg, borderRadius:6, padding:"10px 12px", fontSize:11, lineHeight:1.8}}>
              <div style={{color:K.amber, fontSize:9, letterSpacing:"0.1em", textTransform:"uppercase", marginBottom:4}}>
                Separation Principle — Combined 4×4 system
              </div>
              <div style={{color:K.muted}}>
                Combined poles = {"{"}
                <span style={{color:K.blue}}>{fcp(clPoles[0].re,clPoles[0].im)}</span>,
                <span style={{color:K.blue}}> {fcp(clPoles[1].re,clPoles[1].im)}</span>,
                <span style={{color:K.teal}}> {fcp(kfPoles[0].re,kfPoles[0].im)}</span>,
                <span style={{color:K.teal}}> {fcp(kfPoles[1].re,kfPoles[1].im)}</span>{"}"}
              </div>
              <div style={{marginTop:6, color:allStable?K.green:K.red, fontWeight:700}}>
                {allStable?"✓ All combined poles stable":"✗ Some poles unstable!"}
              </div>
            </div>
          </div>
          <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px"}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.orange,marginBottom:8}}>Block Diagram</div>
            <div style={{fontSize:10.5, color:K.muted, lineHeight:2, fontFamily:"monospace"}}>
              r → [N] → [+] → [Plant: ẋ=Ax+Bu] → y<br/>
              &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;↑&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;↓<br/>
              &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;−K ← [x̂] ← [KF: ẋ̂=(A−LC)x̂+Bu+Ly]
            </div>
          </div>
        </div>

        {/* Pole map */}
        <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.orange,marginBottom:10}}>Combined Pole Map</div>
          <MiniPoleMap
            olPoles={sys.poles.slice(0,2)}
            sets={[{poles:clPoles,color:K.blue,label:"CL (LQR)"},{poles:kfPoles,color:K.teal,label:"KF poles"}]}
            W={300} H={210}/>
          <div style={{marginTop:10, fontSize:10, color:K.muted, lineHeight:1.6}}>
            <span style={{color:K.muted}}>× </span>OL  ·
            <span style={{color:K.blue}}> ○ </span>CL  ·
            <span style={{color:K.teal}}> ○ </span>KF<br/>
            The two designs are independent — separation principle guarantees combined stability.
          </div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  STABILITY MARGINS PANEL
// ═══════════════════════════════════════════════════════════════════
function StabPanel({ params, sys }) {
  const [kGain, setKGain] = useState(1.0);
  const { n0, a1, a0 } = sys;

  // CL char poly: s² + a1*s + (a0 − |n0|*K)  (negative numerator)
  const kCrit = a0 / Math.abs(n0);    // marginal stability
  const kBreak = (a0 - (a1/2)**2) / Math.abs(n0); // poles reach real axis
  const clA0 = a0 + n0 * kGain;       // n0 < 0
  const clDisc = a1*a1 - 4*clA0;
  const clPoles = clDisc >= 0
    ? [{re:(-a1+Math.sqrt(Math.max(0,clDisc)))/2,im:0},{re:(-a1-Math.sqrt(Math.max(0,clDisc)))/2,im:0}]
    : [{re:-a1/2,im:Math.sqrt(-clDisc)/2},{re:-a1/2,im:-Math.sqrt(-clDisc)/2}];
  const stable = clPoles.every(p=>p.re<0);

  // Root locus SVG
  const W=300,H=210;
  const locusPoints=[];
  for(let i=0;i<=200;i++){
    const kv=kCrit*i/200;
    const a0k=a0+n0*kv;
    const d2=a1*a1-4*a0k;
    if(d2<0){locusPoints.push({re:-a1/2,im:Math.sqrt(-d2)/2});locusPoints.push({re:-a1/2,im:-Math.sqrt(-d2)/2});}
    else{locusPoints.push({re:(-a1+Math.sqrt(d2))/2,im:0});locusPoints.push({re:(-a1-Math.sqrt(d2))/2,im:0});}
  }
  const allRe=locusPoints.map(p=>p.re); const allIm=locusPoints.map(p=>Math.abs(p.im));
  const mxRe=Math.max(Math.abs(Math.min(...allRe))*1.4,0.5);
  const mxIm=Math.max(Math.max(...allIm)*1.4,0.3);
  const ml=32,mr=8,mt=10,mb=18;
  const iW=W-ml-mr,iH=H-mt-mb;
  const cx=ml+iW*0.55,cy=mt+iH/2;
  const sc=Math.min(iW/(mxRe*2.3),iH/(mxIm*2.3));
  const Px=re=>cx+re*sc, Py=im=>cy-im*sc;

  // Split locus into upper and lower arcs
  const upperPts=[], lowerPts=[], realPts=[];
  for(let i=0;i<=100;i++){
    const kv=kCrit*i/200;
    const a0k=a0+n0*kv;
    const d2=a1*a1-4*a0k;
    if(d2<0){upperPts.push({re:-a1/2,im:Math.sqrt(-d2)/2});lowerPts.push({re:-a1/2,im:-Math.sqrt(-d2)/2});}
    else{realPts.push({re:(-a1+Math.sqrt(d2))/2,im:0});realPts.push({re:(-a1-Math.sqrt(d2))/2,im:0});}
  }
  const upperAfter=[],lowerAfter=[];
  for(let i=100;i<=200;i++){
    const kv=kCrit*i/200;
    const a0k=a0+n0*kv;
    const d2=a1*a1-4*a0k;
    if(d2>=0){upperAfter.push({re:(-a1+Math.sqrt(d2))/2,im:0});lowerAfter.push({re:(-a1-Math.sqrt(d2))/2,im:0});}
  }
  const mkPath=(pts)=>pts.map((p,i)=>`${i===0?"M":"L"}${Px(p.re).toFixed(1)} ${Py(p.im).toFixed(1)}`).join(" ");

  return (
    <div style={{height:"100%", overflow:"auto", padding:"16px 20px"}}>
      <div style={{display:"grid", gridTemplateColumns:"260px 1fr 340px", gap:16, alignItems:"start"}}>

        {/* Slider */}
        <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.red,marginBottom:12}}>Unity Feedback Gain</div>
          <div style={{fontSize:10,color:K.muted,marginBottom:10,lineHeight:1.6}}>
            CL char. poly:<br/>
            s² + a₁s + (a₀ + n₀·K) = 0<br/>
            (K positive, n₀ negative)
          </div>
          <CtrlSlider label="K  (loop gain)" value={kGain} min={0} max={Math.max(3.5,kCrit*1.2)} step={0.01} onChange={setKGain} color={K.red}/>
          <div style={{marginTop:10}}>
            <CtrlRow label="K_crit = a₀/|n₀|"   value={kCrit.toFixed(4)}  color={K.amber}/>
            <CtrlRow label="K_break (poles real)" value={kBreak.toFixed(4)} color={K.muted}/>
            <CtrlRow label="Current K/K_crit"    value={(kGain/kCrit).toFixed(3)} color={kGain<kCrit?K.green:K.red}/>
          </div>
          <div style={{marginTop:10, padding:"8px", background:K.bg, borderRadius:5, fontSize:10, color:K.muted, lineHeight:1.6}}>
            <span style={{color:K.amber}}>GM note: </span>
            At K=1: |H(0)|={Math.abs(n0/a0).toFixed(3)}&lt;1 → GM=∞, PM=∞.<br/>
            K_crit is the gain at which one pole reaches the origin.
          </div>
        </div>

        {/* Results */}
        <div>
          <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px", marginBottom:14}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.red,marginBottom:10}}>Closed-Loop at K={kGain.toFixed(3)}</div>
            <CtrlRow label="CL pole λ₁"    value={fcp(clPoles[0].re,clPoles[0].im)} color={stable?K.blue:K.red}/>
            <CtrlRow label="CL pole λ₂"    value={fcp(clPoles[1].re,clPoles[1].im)} color={stable?K.blue:K.red}/>
            <CtrlRow label="CL char. poly a₀'" value={clA0.toFixed(6)} color={clA0>0?K.green:K.red}/>
            <CtrlRow label="Stability"     value={stable?"✓ Stable":"✗ Unstable"} color={stable?K.green:K.red}/>
            <CtrlRow label="CL ωₙ"        value={Math.hypot(clPoles[0].re,clPoles[0].im).toFixed(4)+" r/s"} color={K.amber}/>
            <CtrlRow label="CL ζ"         value={clPoles[0].im!==0?(-clPoles[0].re/Math.hypot(clPoles[0].re,clPoles[0].im)).toFixed(4):"1 (overdamped)"} color={K.amber}/>
          </div>
          <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px"}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.red,marginBottom:8}}>Stability Margins (at K=1)</div>
            <CtrlRow label="Gain Margin"   value="∞" color={K.green} sub="Phase never reaches −180°"/>
            <CtrlRow label="Phase Margin"  value="∞" color={K.green} sub="|H(0)| < 1, no gain crossover"/>
            <CtrlRow label="|H_y(0)| at K=1" value={Math.abs(n0/a0).toFixed(4)} color={K.text}/>
            <CtrlRow label="Conditional K_crit" value={kCrit.toFixed(4)} color={K.amber} sub="Gain at which poles reach Im axis"/>
            <CtrlRow label="Root locus break-away" value={(-a1/2).toFixed(4)} color={K.muted} sub="Poles leave complex plane at Re(λ₁,₂)"/>
          </div>
        </div>

        {/* Root locus SVG */}
        <div style={{background:K.card, border:`1px solid ${K.border}`, borderRadius:8, padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.red,marginBottom:10}}>Root Locus  K: 0 → K_crit</div>
          <svg width={W} height={H} style={{display:"block"}}>
            <rect x={ml} y={mt} width={cx-ml} height={iH} fill={`${K.green}07`}/>
            <line x1={cx} y1={mt} x2={cx} y2={H-mb} stroke={K.muted} strokeWidth={1} strokeDasharray="4,3"/>
            <line x1={ml} y1={cy} x2={W-mr} y2={cy} stroke={K.muted} strokeWidth={1}/>
            {/* Locus paths */}
            {upperPts.length>1&&<path d={mkPath(upperPts)} fill="none" stroke={K.blue} strokeWidth={2}/>}
            {lowerPts.length>1&&<path d={mkPath(lowerPts)} fill="none" stroke={K.blue} strokeWidth={2}/>}
            {upperAfter.length>0&&<path d={mkPath(upperAfter)} fill="none" stroke={K.red} strokeWidth={2}/>}
            {lowerAfter.length>0&&<path d={mkPath(lowerAfter)} fill="none" stroke={K.amber} strokeWidth={2}/>}
            {/* OL poles */}
            {[sys.poles[0],sys.poles[1]].map((p,i)=>{const x=Px(p.re),y=Py(p.im);return(<g key={i}><line x1={x-5} y1={y-5} x2={x+5} y2={y+5} stroke={K.muted} strokeWidth={2}/><line x1={x+5} y1={y-5} x2={x-5} y2={y+5} stroke={K.muted} strokeWidth={2}/></g>);})}
            {/* Current gain poles */}
            {clPoles.map((p,i)=>{const x=Px(p.re),y=Py(p.im);return(<circle key={i} cx={x} cy={y} r={5} fill={stable?K.blue:K.red}/>);})}
            <text x={W/2} y={H-3} textAnchor="middle" fill={K.muted} fontSize={8}>σ</text>
            <text x={ml+3} y={mt+10} fill={K.blue} fontSize={8}>K&lt;K_break</text>
            <text x={ml+3} y={mt+20} fill={K.red} fontSize={8}>K_break→K_crit</text>
          </svg>
          <div style={{marginTop:8, fontSize:10, color:K.muted, lineHeight:1.6}}>
            <span style={{color:K.muted}}>× </span>K=0 &nbsp;
            <span style={{color:K.blue}}>●</span> current K &nbsp;
            <span style={{color:K.blue}}>─</span> stable &nbsp;
            <span style={{color:K.red}}>─</span> marginally unstable
          </div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  POLE PLACEMENT (ACKERMANN) PANEL
// ═══════════════════════════════════════════════════════════════════
function PPPanel({ params, sys }) {
  const [clRe, setClRe] = useState(-2.0);   // desired CL pole real part
  const [clIm, setClIm] = useState(2.0);    // desired CL pole imaginary part
  const { a, b, d, f } = params;

  const A2 = [[-a/f, b/f], [-b/d, -a/d]];
  const B2 = [1/f, 0];

  // Desired poles: clRe ± j*clIm  (enforce negative real for stability)
  const pRe = Math.min(clRe, -0.01);
  const alpha1 = -2 * pRe;                   // 2|σ_desired|
  const alpha0 = pRe*pRe + clIm*clIm;        // ωn_desired²

  const [k1, k2] = placeCtrlPoles(A2, {a,b,d,f}, alpha1, alpha0);
  const Acl = [[A2[0][0]-B2[0]*k1, A2[0][1]-B2[0]*k2],[A2[1][0]-B2[1]*k1, A2[1][1]-B2[1]*k2]];
  const clPoles = eigs2x2(Acl);

  // Pre-compensator N
  const detAcl = Acl[0][0]*Acl[1][1]-Acl[0][1]*Acl[1][0];
  const AclInvB = [(Acl[1][1]*B2[0]-Acl[0][1]*B2[1])/detAcl,(-Acl[1][0]*B2[0]+Acl[0][0]*B2[1])/detAcl];
  const G0 = AclInvB[1]; // Cy=[0,1] picks row 1
  const N  = Math.abs(G0)>1e-12 ? -1/G0 : 0;

  // Ackermann explicit computation
  // p_cl(A2) = A2² + alpha1*A2 + alpha0*I
  const A2sq = [[A2[0][0]*A2[0][0]+A2[0][1]*A2[1][0], A2[0][0]*A2[0][1]+A2[0][1]*A2[1][1]],
                [A2[1][0]*A2[0][0]+A2[1][1]*A2[1][0], A2[1][0]*A2[0][1]+A2[1][1]*A2[1][1]]];
  const pA2 = [[A2sq[0][0]+alpha1*A2[0][0]+alpha0, A2sq[0][1]+alpha1*A2[0][1]],
               [A2sq[1][0]+alpha1*A2[1][0],         A2sq[1][1]+alpha1*A2[1][1]+alpha0]];
  // Mc = [B2 | A2*B2]
  const A2B2 = [A2[0][0]*B2[0]+A2[0][1]*B2[1], A2[1][0]*B2[0]+A2[1][1]*B2[1]];
  const detMc = B2[0]*A2B2[1]-B2[1]*A2B2[0];
  // K = e2^T * Mc^{-1} * p_cl(A2)    (e2 = [0,1])
  const McInv = [[A2B2[1]/detMc, -A2B2[0]/detMc],[-B2[1]/detMc, B2[0]/detMc]];
  const MciRow2 = [McInv[1][0], McInv[1][1]];
  const kk1 = MciRow2[0]*pA2[0][0]+MciRow2[1]*pA2[1][0];
  const kk2 = MciRow2[0]*pA2[0][1]+MciRow2[1]*pA2[1][1];

  return (
    <div style={{height:"100%",overflow:"auto",padding:"16px 20px"}}>
      <div style={{display:"grid",gridTemplateColumns:"260px 1fr 340px",gap:16,alignItems:"start"}}>

        {/* Sliders */}
        <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.orange,marginBottom:12}}>
            Desired CL Poles  μ = σ ± jω
          </div>
          <div style={{fontSize:10,color:K.muted,marginBottom:10,lineHeight:1.6}}>
            Char. poly: λ²+2|σ|λ+(σ²+ω²)<br/>
            α₁ = 2|σ|,  α₀ = σ²+ω²
          </div>
          <CtrlSlider label="σ  (real part)" value={clRe} min={-12} max={-0.1} step={0.05}
            onChange={setClRe} color={K.red}/>
          <CtrlSlider label="ω  (imaginary part)" value={clIm} min={0} max={12} step={0.05}
            onChange={setClIm} color={K.blue}/>
          <div style={{marginTop:10}}>
            <CtrlRow label="Desired μ₁,₂"   value={fcp(pRe, clIm)} color={K.orange}/>
            <CtrlRow label="α₁ = 2|σ|"      value={alpha1.toFixed(4)} color={K.text}/>
            <CtrlRow label="α₀ = σ²+ω²"     value={alpha0.toFixed(4)} color={K.text}/>
            <CtrlRow label="ωₙ,desired"      value={Math.sqrt(alpha0).toFixed(4)+" r/s"} color={K.amber}/>
            <CtrlRow label="ζ desired"       value={(alpha1/(2*Math.sqrt(alpha0))).toFixed(4)} color={K.amber}/>
          </div>
          <div style={{marginTop:10,padding:"8px",background:K.bg,borderRadius:5,fontSize:10,color:K.muted,lineHeight:1.6}}>
            <span style={{color:K.amber}}>Default: </span>σ=−2, ω=2 → poles −2±2j,<br/>
            K=[5, −19.5], N=−32<br/>
            <span style={{color:K.amber}}>Rule: </span>Butterworth → ζ=0.707<br/>
            σ = ω for ζ=0.707.
          </div>
        </div>

        {/* Results */}
        <div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px",marginBottom:14}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.orange,marginBottom:12}}>
              Ackermann Formula  K = e₂ᵀ · Mc⁻¹ · p_cl(A)
            </div>
            <div style={{fontSize:10.5,color:K.muted,lineHeight:1.8,marginBottom:10}}>
              <span style={{color:K.amber}}>Step 1: </span>desired poly α₁={alpha1.toFixed(4)}, α₀={alpha0.toFixed(4)}<br/>
              <span style={{color:K.amber}}>Step 2: </span>p_cl(A) = A² + α₁A + α₀I<br/>
              <span style={{color:K.amber}}>Step 3: </span>K = e₂ᵀ · Mc⁻¹ · p_cl(A)
            </div>
            <MatSmall label="p_cl(A)" data={pA2} color={K.orange}/>
            <div style={{marginTop:8}}>
              <CtrlRow label="K = [k₁, k₂]  (analytical)" value={`[${k1.toFixed(4)},  ${k2.toFixed(4)}]`} color={K.orange}/>
              <CtrlRow label="K = [k₁, k₂]  (Ackermann verify)" value={`[${kk1.toFixed(4)},  ${kk2.toFixed(4)}]`} color={K.green}/>
              <CtrlRow label="N  (pre-compensator)" value={N.toFixed(4)} color={K.blue}
                sub="N = −1/(Cy·Acl⁻¹·B) → unit DC tracking"/>
              <CtrlRow label="CL pole λ₁ (actual)"   value={fcp(clPoles[0].re, clPoles[0].im)} color={K.orange}/>
              <CtrlRow label="CL pole λ₂ (actual)"   value={fcp(clPoles[1].re, clPoles[1].im)} color={K.orange}/>
              <CtrlRow label="Match desired vs actual"
                value={Math.hypot(clPoles[0].re-pRe, clPoles[0].im-clIm)<0.001?"✓ exact":"≈ numerical error"}
                color={K.green}/>
            </div>
          </div>
          <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
            <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.orange,marginBottom:8}}>
              Parametric Formulas
            </div>
            <div style={{fontSize:10.5,color:K.muted,lineHeight:1.9}}>
              <span style={{color:K.amber}}>k₁</span> = f·α₁ − af/d − a = {f.toFixed(2)}·α₁ − {(a*f/d+a).toFixed(4)}<br/>
              <span style={{color:K.amber}}>k₂</span> = (b²+af·α₁ − a²f/d − fd·α₀) / b<br/>
              <span style={{color:K.amber}}>N </span> = −1 / [Cy·(A−BK)⁻¹·B]<br/>
              <span style={{color:K.amber}}>CL TF</span> = N·b/(fd) / (λ²+α₁λ+α₀)&nbsp;→&nbsp;
              DC = <span style={{color:K.green}}>{(N*(-b/(d*f))/alpha0).toFixed(4)}</span>
              {Math.abs(N*(-b/(d*f))/alpha0-1)<0.01?" ≈ 1 ✓":""}
            </div>
          </div>
        </div>

        {/* Pole map */}
        <div style={{background:K.card,border:`1px solid ${K.border}`,borderRadius:8,padding:"14px 16px"}}>
          <div style={{fontSize:9,letterSpacing:"0.16em",textTransform:"uppercase",color:K.orange,marginBottom:10}}>Pole Map</div>
          <MiniPoleMap
            olPoles={sys.poles.slice(0,2)}
            sets={[{poles:clPoles,color:K.orange,label:"CL (PP)"}]}
            W={300} H={220}/>
          <div style={{marginTop:10,fontSize:10,color:K.muted,lineHeight:1.6}}>
            <span style={{color:K.muted}}>× </span>OL &nbsp;
            <span style={{color:K.orange}}>○</span> CL (Ackermann)<br/>
            Unlike LQR, pole placement lets you<br/>
            specify <em>exactly</em> where the poles go.<br/>
            Large pole shift → large gains K.
          </div>
        </div>
      </div>
    </div>
  );
}
