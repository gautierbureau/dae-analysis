import { useState, useMemo } from "react";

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
//  STATICS
// ═══════════════════════════════════════════════════════════════════
const PARAMS = [
  { k:"H",       label:"H",  desc:"Inertia constant [s]",       min:1,   max:15,  step:0.5,  col:K.amber  },
  { k:"D",       label:"D",  desc:"Damping coefficient [p.u.]", min:0,   max:10,  step:0.5,  col:K.green  },
  { k:"Xs",      label:"Xs", desc:"Total reactance [p.u.]",     min:0.2, max:2.0, step:0.05, col:K.orange },
  { k:"E_prime", label:"E'", desc:"Internal voltage [p.u.]",    min:0.8, max:1.4, step:0.05, col:K.purple },
  { k:"Pm",      label:"Pm", desc:"Mechanical power [p.u.]",    min:0.1, max:1.3, step:0.05, col:K.red    },
];

const DEFAULTS = { H:5.0, D:2.0, Xs:0.8, E_prime:1.05, V:1.0, Pm:0.8, f0:50.0 };

const TABS = [
  { id:"power-angle", label:"Power-Angle Curve", glyph:"〜" },
  { id:"pole-map",    label:"Pole Map",           glyph:"×"  },
  { id:"time-domain", label:"Time Domain",        glyph:"∿"  },
  { id:"theory",      label:"Theory",             glyph:"§"  },
];

// ═══════════════════════════════════════════════════════════════════
//  SMIB MATH
// ═══════════════════════════════════════════════════════════════════
function computeSmib({ H, D, Xs, E_prime, V, Pm, f0 }) {
  const omega_s = 2 * Math.PI * f0;
  const M       = 2 * H / omega_s;
  const Pmax    = E_prime * V / Xs;
  if (Pm >= Pmax) return null;
  const delta0  = Math.asin(Pm / Pmax);
  const delta_u = Math.PI - delta0;
  const Ks      = (E_prime * V / Xs) * Math.cos(delta0);
  const sigma   = D / (2 * M);
  const omega_n = Math.sqrt(Ks / M);
  const zeta    = D / (2 * Math.sqrt(Ks * M));
  const disc    = Ks / M - sigma * sigma;
  const lambda_re = -sigma;
  const lambda_im = disc >= 0 ? Math.sqrt(disc) : 0;
  const freq_Hz   = omega_n / (2 * Math.PI);
  const tau       = sigma > 0 ? 1 / sigma : Infinity;
  return {
    omega_s, M, Pmax, delta0, delta_u, Ks,
    sigma, lambda_re, lambda_im, omega_n, zeta, freq_Hz, tau,
    stable: lambda_re < 0,
  };
}

// ═══════════════════════════════════════════════════════════════════
//  RK4 SIMULATION
// ═══════════════════════════════════════════════════════════════════
function rk4Step(f, t, x, dt) {
  const k1 = f(t, x);
  const k2 = f(t + dt / 2, x.map((v, i) => v + dt / 2 * k1[i]));
  const k3 = f(t + dt / 2, x.map((v, i) => v + dt / 2 * k2[i]));
  const k4 = f(t + dt,     x.map((v, i) => v + dt       * k3[i]));
  return x.map((v, i) => v + (dt / 6) * (k1[i] + 2*k2[i] + 2*k3[i] + k4[i]));
}

function simulateFault({ H, D, Xs, E_prime, V, Pm, f0 }, delta0,
                        clearTime = 0.1, tEnd = 6.0, dt = 0.01) {
  const omega_s = 2 * Math.PI * f0;
  const pts = [];
  let x = [delta0, 0];
  let t = 0, step = 0;
  const ode = (t, x) => {
    const [delta, domega] = x;
    const Xs_eff = t < clearTime ? 1e9 : Xs;
    const Pe = (E_prime * V / Xs_eff) * Math.sin(delta);
    return [
      domega,
      (omega_s / (2 * H)) * (Pm - Pe - D * domega / omega_s),
    ];
  };
  while (t <= tEnd + dt / 2) {
    if (step % 2 === 0) pts.push({ t, delta: x[0], domega: x[1] });
    x = rk4Step(ode, t, x, dt);
    t += dt; step++;
  }
  return pts;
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
const f2 = v => (!isFinite(v) || isNaN(v) ? "—" : v.toFixed(2));
const f1 = v => (!isFinite(v) || isNaN(v) ? "—" : v.toFixed(1));

// ═══════════════════════════════════════════════════════════════════
//  POWER-ANGLE CURVE
// ═══════════════════════════════════════════════════════════════════
function PowerAnglePlot({ sys, params }) {
  if (!sys) return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:"100%", color:K.red, fontSize:13 }}>
      No equilibrium — reduce Pm or increase E′·V/Xs
    </div>
  );

  const W = 720, H = 380;
  const ml = 56, mr = 24, mt = 20, mb = 40;
  const ph = H - mt - mb;
  const yMax = sys.Pmax * 1.15;

  const Xd = rad => lin(rad, 0, Math.PI, ml, W - mr);
  const Yp = pw  => lin(pw,  0, yMax,   H - mb, mt);

  const curveData = Array.from({ length: 300 }, (_, i) => {
    const delta = (i / 299) * Math.PI;
    return { delta, Pe: sys.Pmax * Math.sin(delta) };
  });
  const curvePath = svgPath(curveData, d => Xd(d.delta), d => Yp(d.Pe), [mt-2, H-mb+2]);

  const yStep = niceStep(yMax / 4);
  const yTicks = [];
  for (let y = 0; y <= yMax + yStep / 2; y += yStep) yTicks.push(y);
  const xDeg = [0, 30, 60, 90, 120, 150, 180];
  const d0deg = sys.delta0 * 180 / Math.PI;

  return (
    <div style={{ width:"100%", height:"100%", display:"flex", flexDirection:"column", overflow:"hidden" }}>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ flex:1, minHeight:0, width:"100%", display:"block" }}>
        <rect x={ml} y={mt} width={W-ml-mr} height={ph} fill={K.grid} />
        {yTicks.map(y => (
          <g key={y}>
            <line x1={ml} x2={W-mr} y1={Yp(y)} y2={Yp(y)} stroke={K.border} strokeWidth={y===0?1.2:0.6} />
            <text x={ml-6} y={Yp(y)+4} textAnchor="end" fontSize={9} fill={K.muted}>{y.toFixed(1)}</text>
          </g>
        ))}
        {xDeg.map(deg => (
          <g key={deg}>
            <line x1={Xd(deg*Math.PI/180)} x2={Xd(deg*Math.PI/180)} y1={mt} y2={H-mb} stroke={K.border} strokeWidth={0.6} />
            <text x={Xd(deg*Math.PI/180)} y={H-mb+14} textAnchor="middle" fontSize={9} fill={K.muted}>{deg}°</text>
          </g>
        ))}
        <text x={W/2} y={H-2} textAnchor="middle" fontSize={10} fill={K.muted}>Rotor angle δ [degrees]</text>
        <text x={12} y={mt+ph/2} textAnchor="middle" fontSize={10} fill={K.muted}
          transform={`rotate(-90,12,${mt+ph/2})`}>Power [p.u.]</text>
        {curvePath && <path d={curvePath} fill="none" stroke={K.blue} strokeWidth={2.5} />}
        {/* Pm line */}
        <line x1={ml} x2={W-mr} y1={Yp(params.Pm)} y2={Yp(params.Pm)}
          stroke={K.red} strokeWidth={1.5} strokeDasharray="6,3" />
        <text x={W-mr-4} y={Yp(params.Pm)-5} textAnchor="end" fontSize={9} fill={K.red}>
          Pm={params.Pm.toFixed(2)}
        </text>
        {/* Stable eq */}
        <line x1={Xd(sys.delta0)} x2={Xd(sys.delta0)} y1={mt} y2={H-mb}
          stroke={K.green} strokeWidth={1.2} strokeDasharray="4,3" />
        <circle cx={Xd(sys.delta0)} cy={Yp(params.Pm)} r={6}
          fill={K.green} stroke={K.bg} strokeWidth={1.5} />
        <text x={Xd(sys.delta0)+8} y={Yp(params.Pm)-8} fontSize={9} fill={K.green}>
          δ₀={d0deg.toFixed(1)}°
        </text>
        {/* Unstable eq */}
        <line x1={Xd(sys.delta_u)} x2={Xd(sys.delta_u)} y1={mt} y2={H-mb}
          stroke={K.amber} strokeWidth={1} strokeDasharray="2,4" opacity={0.6} />
        <circle cx={Xd(sys.delta_u)} cy={Yp(params.Pm)} r={5}
          fill="none" stroke={K.amber} strokeWidth={1.5} />
        <text x={Xd(sys.delta_u)+8} y={Yp(params.Pm)-8} fontSize={9} fill={K.amber}>
          δᵤ={f1(sys.delta_u*180/Math.PI)}°
        </text>
        <text x={W-mr-4} y={Yp(sys.Pmax)-5} textAnchor="end" fontSize={9} fill={K.blue}>
          Pmax={sys.Pmax.toFixed(3)}
        </text>
      </svg>
      <div style={{ background:K.surf, borderTop:`1px solid ${K.border}`,
        padding:"8px 20px", display:"flex", gap:12, flexWrap:"wrap", flexShrink:0 }}>
        {[
          { l:"Pmax", v:`${sys.Pmax.toFixed(3)} p.u.`, c:K.blue   },
          { l:"δ₀",   v:`${d0deg.toFixed(2)}°`,         c:K.green  },
          { l:"δᵤ",   v:`${f1(sys.delta_u*180/Math.PI)}°`, c:K.amber },
          { l:"Ks",   v:`${f3(sys.Ks)} p.u./rad`,       c:K.orange },
          { l:"M",    v:`${f3(sys.M)} s²/rad`,           c:K.purple },
        ].map(({ l, v, c }) => (
          <span key={l} style={{ background:K.card, border:`1px solid ${c}33`, color:c,
            padding:"3px 9px", borderRadius:4, fontSize:10.5 }}>{l} = {v}</span>
        ))}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  POLE MAP
// ═══════════════════════════════════════════════════════════════════
function PoleMapPlot({ sys, params }) {
  if (!sys) return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:"100%", color:K.red, fontSize:13 }}>
      No equilibrium — reduce Pm or increase E′·V/Xs
    </div>
  );

  const W = 440, H = 380;
  const pad = 48;
  const axRange = Math.max(sys.omega_n * 1.6, Math.abs(sys.sigma) * 2.5, 2);
  const Xc = v => lin(v, -axRange, axRange, pad, W - pad);
  const Yc = v => lin(v, -axRange, axRange, H - pad, pad);

  const circleData = Array.from({ length: 200 }, (_, i) => {
    const th = (i / 199) * 2 * Math.PI;
    return { x: sys.omega_n * Math.cos(th), y: sys.omega_n * Math.sin(th) };
  });
  const circlePath = svgPath(circleData, d => Xc(d.x), d => Yc(d.y));

  const step = niceStep(axRange / 3);
  const ticks = [];
  for (let v = -axRange; v <= axRange + step / 2; v += step) {
    const r = Math.round(v * 1000) / 1000;
    if (Math.abs(r) > 0.001) ticks.push(r);
  }

  const zetaAngle = sys.zeta < 1 ? Math.acos(Math.min(sys.zeta, 1)) : 0;

  return (
    <div style={{ width:"100%", height:"100%", display:"flex", overflow:"hidden" }}>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ flexShrink:0, width:W, height:"100%", display:"block" }}>
        <rect x={pad} y={pad} width={W-2*pad} height={H-2*pad} fill={K.grid} />
        {ticks.map(v => (
          <g key={v}>
            <line x1={Xc(v)} x2={Xc(v)} y1={pad} y2={H-pad} stroke={K.border} strokeWidth={0.6} />
            <line x1={pad} x2={W-pad} y1={Yc(v)} y2={Yc(v)} stroke={K.border} strokeWidth={0.6} />
            <text x={Xc(v)} y={H-pad+12} textAnchor="middle" fontSize={8} fill={K.muted}>{v.toFixed(1)}</text>
            <text x={pad-4} y={Yc(v)+3} textAnchor="end" fontSize={8} fill={K.muted}>{v.toFixed(1)}</text>
          </g>
        ))}
        <line x1={pad} x2={W-pad} y1={Yc(0)} y2={Yc(0)} stroke={K.muted} strokeWidth={1} />
        <line x1={Xc(0)} x2={Xc(0)} y1={pad} y2={H-pad} stroke={K.muted} strokeWidth={1} />
        <text x={W-pad+2} y={Yc(0)+4} fontSize={10} fill={K.muted}>σ</text>
        <text x={Xc(0)+4} y={pad-4} fontSize={10} fill={K.muted}>jω</text>
        <text x={W/2} y={H-4} textAnchor="middle" fontSize={9} fill={K.muted}>Real [rad/s]</text>
        <text x={10} y={H/2} textAnchor="middle" fontSize={9} fill={K.muted}
          transform={`rotate(-90,10,${H/2})`}>Imaginary [rad/s]</text>
        {circlePath && (
          <path d={circlePath} fill="none" stroke={K.blue}
            strokeWidth={1.2} strokeDasharray="5,3" opacity={0.5} />
        )}
        {sys.lambda_im > 0.001 && zetaAngle > 0 && (
          <>
            <line x1={Xc(0)} y1={Yc(0)}
              x2={Xc(-axRange * Math.cos(zetaAngle))} y2={Yc( axRange * Math.sin(zetaAngle))}
              stroke={K.green} strokeWidth={1} strokeDasharray="3,4" opacity={0.4} />
            <line x1={Xc(0)} y1={Yc(0)}
              x2={Xc(-axRange * Math.cos(zetaAngle))} y2={Yc(-axRange * Math.sin(zetaAngle))}
              stroke={K.green} strokeWidth={1} strokeDasharray="3,4" opacity={0.4} />
          </>
        )}
        {[sys.lambda_im, -sys.lambda_im].map((im, i) => (
          <g key={i}>
            <line x1={Xc(sys.lambda_re)-7} x2={Xc(sys.lambda_re)+7} y1={Yc(im)} y2={Yc(im)}
              stroke={K.red} strokeWidth={2.2} />
            <line x1={Xc(sys.lambda_re)} x2={Xc(sys.lambda_re)} y1={Yc(im)-7} y2={Yc(im)+7}
              stroke={K.red} strokeWidth={2.2} />
          </g>
        ))}
        <text x={Xc(sys.lambda_re)+10} y={Yc(sys.lambda_im)-4} fontSize={9} fill={K.red}>
          {f3(sys.lambda_re)}+j{f3(sys.lambda_im)}
        </text>
        {sys.lambda_im > 0.001 && (
          <text x={Xc(sys.lambda_re)+10} y={Yc(-sys.lambda_im)+13} fontSize={9} fill={K.red}>
            {f3(sys.lambda_re)}−j{f3(sys.lambda_im)}
          </text>
        )}
        <text x={Xc(sys.omega_n * 0.65)} y={Yc(sys.omega_n * 0.65)-5}
          fontSize={9} fill={K.blue} opacity={0.8}>ωn={f3(sys.omega_n)}</text>
      </svg>

      <div style={{ flex:1, padding:"20px 24px", display:"flex", flexDirection:"column",
        gap:10, overflowY:"auto", borderLeft:`1px solid ${K.border}` }}>
        <div style={{ color:K.white, fontSize:13, fontWeight:700, marginBottom:4 }}>
          Electromechanical Mode
        </div>
        {[
          { label:"Natural freq ωn", val:`${f3(sys.omega_n)} rad/s`, col:K.blue   },
          { label:"Frequency fn",    val:`${f3(sys.freq_Hz)} Hz`,     col:K.blue   },
          { label:"Damping ratio ζ", val:f3(sys.zeta),                col:sys.zeta >= 0.05 ? K.green : K.amber },
          { label:"Decay rate σ",    val:`${f3(sys.sigma)} rad/s`,    col:K.teal   },
          { label:"Time constant τ", val:`${f2(sys.tau)} s`,          col:K.teal   },
          { label:"Stability",       val:sys.stable ? "STABLE" : "UNSTABLE",
            col:sys.stable ? K.green : K.red },
        ].map(({ label, val, col }) => (
          <div key={label} style={{ background:K.card, border:`1px solid ${K.border}`,
            borderRadius:6, padding:"9px 12px" }}>
            <div style={{ fontSize:9, color:K.muted, letterSpacing:"0.12em",
              textTransform:"uppercase", marginBottom:3 }}>{label}</div>
            <div style={{ fontSize:15, color:col, fontWeight:700 }}>{val}</div>
          </div>
        ))}
        <div style={{ marginTop:4, color:K.muted, fontSize:10, lineHeight:1.7 }}>
          <div style={{ color:K.white, fontSize:11, marginBottom:6 }}>A matrix</div>
          <div style={{ fontFamily:"monospace", background:K.card, padding:"8px 12px",
            borderRadius:4, border:`1px solid ${K.border}`, fontSize:11 }}>
            <div>[ 0,      1     ]</div>
            <div>[ {f3(-sys.Ks/sys.M)},  {f3(-params.D/sys.M)} ]</div>
          </div>
          <div style={{ marginTop:5, fontSize:9 }}>
            −Ks/M = {f3(-sys.Ks/sys.M)} &nbsp;·&nbsp; −D/M = {f3(-params.D/sys.M)}
          </div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  TIME DOMAIN
// ═══════════════════════════════════════════════════════════════════
function TimeDomainPlot({ sys, params }) {
  const [clearTime, setClearTime] = useState(0.1);

  const tdData = useMemo(() => {
    if (!sys) return null;
    return simulateFault(params, sys.delta0, clearTime, 6.0, 0.01);
  }, [sys, params, clearTime]);

  if (!sys || !tdData) return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
      height:"100%", color:K.red, fontSize:13 }}>
      No equilibrium — reduce Pm or increase E′·V/Xs
    </div>
  );

  const W = 720, H = 380;
  const ml = 56, mr = 24, mt = 14, mb = 30;
  const tEnd = tdData[tdData.length - 1].t;
  const mid  = mt + (H - mt - mb) / 2 - 6;
  const sep  = 10;

  const deltaDegs = tdData.map(d => d.delta * 180 / Math.PI);
  const dMin = Math.min(...deltaDegs), dMax = Math.max(...deltaDegs);
  const dPad = (dMax - dMin) * 0.15 + 5;

  const domegaVals = tdData.map(d => d.domega);
  const wMin = Math.min(...domegaVals), wMax = Math.max(...domegaVals);
  const wPad = (wMax - wMin) * 0.15 + 0.1;

  const Xt = t => lin(t, 0, tEnd, ml, W - mr);
  const Yd = v => lin(v, dMin - dPad, dMax + dPad, mid - 2, mt);
  const Yw = v => lin(v, wMin - wPad, wMax + wPad, H - mb, mid + sep);

  const deltaPath  = svgPath(tdData, d => Xt(d.t), d => Yd(d.delta * 180 / Math.PI), [mt-2, mid]);
  const domegaPath = svgPath(tdData, d => Xt(d.t), d => Yw(d.domega), [mid+sep-2, H-mb+2]);

  const d0deg   = sys.delta0 * 180 / Math.PI;
  const tStep   = niceStep(tEnd / 5);

  return (
    <div style={{ width:"100%", height:"100%", display:"flex", flexDirection:"column", overflow:"hidden" }}>
      <div style={{ background:K.surf, borderBottom:`1px solid ${K.border}`,
        padding:"6px 20px", display:"flex", alignItems:"center", gap:12, flexShrink:0 }}>
        <span style={{ fontSize:10, color:K.muted }}>Fault clear time:</span>
        <input type="range" min={0.02} max={0.5} step={0.01} value={clearTime}
          onChange={e => setClearTime(+e.target.value)}
          style={{ accentColor:K.red, width:160, cursor:"pointer" }} />
        <span style={{ background:K.card, border:`1px solid ${K.red}44`, color:K.red,
          padding:"2px 8px", borderRadius:3, fontSize:11 }}>
          t_c = {clearTime.toFixed(2)} s
        </span>
        <span style={{ color:K.muted, fontSize:10 }}>
          (3-phase fault: Pe→0, cleared at t_c)
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ flex:1, minHeight:0, width:"100%", display:"block" }}>
        <rect x={ml} y={mt}     width={W-ml-mr} height={mid-mt-2}     fill={K.grid} />
        <rect x={ml} y={mid+sep} width={W-ml-mr} height={H-mb-mid-sep} fill={K.grid} />
        {Array.from({ length: Math.floor(tEnd / tStep) + 1 }, (_, i) => i * tStep)
          .filter(t => t <= tEnd + 0.01).map(t => (
          <g key={t}>
            <line x1={Xt(t)} x2={Xt(t)} y1={mt} y2={H-mb} stroke={K.border} strokeWidth={0.6} />
            <text x={Xt(t)} y={H-mb+12} textAnchor="middle" fontSize={8.5} fill={K.muted}>
              {t.toFixed(1)}s
            </text>
          </g>
        ))}
        <line x1={Xt(clearTime)} x2={Xt(clearTime)} y1={mt} y2={H-mb}
          stroke={K.red} strokeWidth={1.2} strokeDasharray="4,3" opacity={0.8} />
        <text x={Xt(clearTime)+4} y={mt+12} fontSize={9} fill={K.red}>
          t_c={clearTime.toFixed(2)}s
        </text>
        <line x1={ml} x2={W-mr} y1={Yd(d0deg)} y2={Yd(d0deg)}
          stroke={K.muted} strokeWidth={0.8} strokeDasharray="3,4" />
        <line x1={ml} x2={W-mr} y1={Yw(0)} y2={Yw(0)}
          stroke={K.muted} strokeWidth={0.8} strokeDasharray="3,4" />
        {deltaPath  && <path d={deltaPath}  fill="none" stroke={K.blue}  strokeWidth={2} />}
        {domegaPath && <path d={domegaPath} fill="none" stroke={K.green} strokeWidth={2} />}
        <text x={ml+8} y={mt+14}      fontSize={9} fill={K.blue}>δ [degrees]</text>
        <text x={ml+8} y={mid+sep+14} fontSize={9} fill={K.green}>Δω [rad/s]</text>
        <text x={W/2}  y={H-2} textAnchor="middle" fontSize={9} fill={K.muted}>Time [s]</text>
      </svg>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  THEORY PANEL
// ═══════════════════════════════════════════════════════════════════
function TheoryPanel({ sys, params }) {
  const eqRows = [
    ["States",           "δ (rotor angle),  Δω (speed deviation)"],
    ["Swing eq.",        "dδ/dt  = Δω"],
    ["",                 "dΔω/dt = (ωs/2H)·(Pm − Pe − D·Δω/ωs)"],
    ["Electrical power", "Pe = (E′·V / Xs)·sin(δ)"],
    ["Inertia coeff M",  "M = 2H / ωs"],
    ["Sync. coeff Ks",   "Ks = (E′·V/Xs)·cos(δ0)"],
    ["A matrix",         "A = [[ 0, 1 ], [−Ks/M, −D/M]]"],
    ["Natural freq ωn",  "ωn = √(Ks / M)"],
    ["Damping ratio ζ",  "ζ  = D / (2·√(Ks·M))"],
    ["Eigenvalues λ",    "λ = −D/(2M) ± j·√(Ks/M − (D/2M)²)"],
  ];

  const influences = [
    { p:"H ↑",   e:"M ↑  →  ωn ↓, ζ ↓",  d:"Higher inertia slows both frequency and damping", c:K.amber  },
    { p:"D ↑",   e:"ζ ↑ (only)",            d:"Damping only affects ζ, not ωn",                 c:K.green  },
    { p:"Xs ↑",  e:"Ks ↓  →  ωn ↓, ζ ↓",  d:"Weaker coupling reduces synchronising torque",    c:K.orange },
    { p:"Pm ↑",  e:"δ0 ↑  →  Ks ↓",        d:"Higher loading pushes δ0 toward 90°, reducing Ks",c:K.red   },
    { p:"E′ ↑",  e:"Ks ↑  →  ωn ↑, ζ ↑",  d:"Higher excitation increases synchronising torque",c:K.purple },
  ];

  return (
    <div style={{ width:"100%", height:"100%", overflowY:"auto",
      padding:"24px 32px", display:"grid", gridTemplateColumns:"1fr 1fr", gap:24 }}>
      <div>
        <div style={{ color:K.white, fontSize:13, fontWeight:700, marginBottom:14 }}>
          Model Equations
        </div>
        <div style={{ background:K.card, border:`1px solid ${K.border}`, borderRadius:8, overflow:"hidden" }}>
          {eqRows.map(([label, eq], i) => (
            <div key={i} style={{ display:"grid", gridTemplateColumns:"160px 1fr",
              borderBottom: i < eqRows.length-1 ? `1px solid ${K.border}` : "none",
              padding:"9px 14px", background: i%2===0 ? "transparent" : K.surf }}>
              <div style={{ color:K.muted, fontSize:10, letterSpacing:"0.08em",
                textTransform:"uppercase", paddingTop:1 }}>{label}</div>
              <div style={{ color:K.teal, fontSize:11, fontFamily:"monospace",
                whiteSpace:"pre" }}>{eq}</div>
            </div>
          ))}
        </div>
      </div>

      <div>
        <div style={{ color:K.white, fontSize:13, fontWeight:700, marginBottom:14 }}>
          Parameter Influence on Mode
        </div>
        <div style={{ display:"flex", flexDirection:"column", gap:8 }}>
          {influences.map(({ p, e, d, c }) => (
            <div key={p} style={{ background:K.card, border:`1px solid ${c}33`,
              borderRadius:6, padding:"10px 14px" }}>
              <div style={{ display:"flex", alignItems:"baseline", gap:12, marginBottom:4 }}>
                <span style={{ color:c, fontWeight:700, fontSize:14,
                  fontFamily:"monospace", minWidth:36 }}>{p}</span>
                <span style={{ color:K.white, fontSize:12, fontFamily:"monospace" }}>{e}</span>
              </div>
              <div style={{ color:K.muted, fontSize:10 }}>{d}</div>
            </div>
          ))}
        </div>
        {sys && (
          <div style={{ marginTop:16, background:K.card, border:`1px solid ${K.blue}33`,
            borderRadius:6, padding:"12px 14px" }}>
            <div style={{ color:K.blue, fontSize:11, fontWeight:700, marginBottom:8 }}>
              Current Values
            </div>
            {[
              { l:"ωs",   v:`${sys.omega_s.toFixed(2)} rad/s` },
              { l:"M",    v:`${f3(sys.M)} s²/rad` },
              { l:"Pmax", v:`${f3(sys.Pmax)} p.u.` },
              { l:"δ₀",   v:`${(sys.delta0*180/Math.PI).toFixed(2)}°` },
              { l:"Ks",   v:`${f3(sys.Ks)} p.u./rad` },
              { l:"ωn",   v:`${f3(sys.omega_n)} rad/s` },
              { l:"ζ",    v:f3(sys.zeta) },
            ].map(({ l, v }) => (
              <div key={l} style={{ display:"flex", justifyContent:"space-between",
                padding:"2px 0", fontSize:11, borderBottom:`1px solid ${K.border}` }}>
                <span style={{ color:K.muted }}>{l}</span>
                <span style={{ color:K.teal, fontFamily:"monospace" }}>{v}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  ROOT COMPONENT
// ═══════════════════════════════════════════════════════════════════
export default function PowerSystems() {
  const [params, setParams] = useState(DEFAULTS);
  const [activeTab, setTab] = useState("power-angle");

  const setP = (k, v) => setParams(p => {
    const next = { ...p, [k]: +v };
    const newPmax = next.E_prime * next.V / next.Xs;
    if (next.Pm >= newPmax) next.Pm = Math.round(newPmax * 0.9 * 20) / 20;
    return next;
  });

  const sys = useMemo(() => computeSmib(params), [params]);
  const Pmax = params.E_prime * params.V / params.Xs;

  const headerBadges = sys ? [
    { l:`ωn = ${f3(sys.omega_n)} rad/s`, c: K.blue  },
    { l:`ζ  = ${f3(sys.zeta)}`,           c: sys.zeta >= 0.05 ? K.green : K.amber },
    { l:`δ₀ = ${f1(sys.delta0 * 180 / Math.PI)}°`, c: K.orange },
    { l:`fn = ${f3(sys.freq_Hz)} Hz`,      c: K.teal  },
  ] : [
    { l: "NO EQUILIBRIUM", c: K.red },
  ];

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
            textTransform: "uppercase", color: K.orange, marginBottom: 2 }}>
            Power Systems · Chapter 1
          </div>
          <div style={{ fontSize: "1.05rem", color: K.white, fontWeight: 700,
            fontFamily: "Georgia,'Times New Roman',serif" }}>
            SMIB Classical Model — 2nd Order
          </div>
        </div>
        <div style={{ marginLeft: "auto", display: "flex", gap: 6, flexWrap: "wrap" }}>
          {headerBadges.map(({ l, c }, i) => (
            <span key={i} style={{
              background: K.card, border: `1px solid ${c}33`, color: c,
              padding: "3px 9px", borderRadius: 4, fontSize: 10.5, whiteSpace: "nowrap",
            }}>{l}</span>
          ))}
        </div>
      </div>

      {/* SLIDERS */}
      <div style={{
        background: K.surf, borderBottom: `1px solid ${K.border}`,
        padding: "8px 20px", display: "grid",
        gridTemplateColumns: `repeat(${PARAMS.length},1fr)`, gap: 8, flexShrink: 0,
      }}>
        {PARAMS.map(({ k, label, desc, min, max, step, col }) => {
          const effMax = k === "Pm"
            ? Math.min(max, Math.round(Pmax * 0.95 * 20) / 20)
            : max;
          return (
            <div key={k} style={{
              background: K.card, border: `1px solid ${K.border}`,
              borderRadius: 6, padding: "7px 10px",
            }}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
                <span style={{ color: col, fontWeight: 700, fontSize: 15 }}>{label}</span>
                <span style={{ color: K.white, fontSize: 13 }}>{params[k].toFixed(2)}</span>
              </div>
              <div style={{ fontSize: 8, color: K.muted, marginBottom: 4,
                letterSpacing: "0.12em", textTransform: "uppercase" }}>{desc}</div>
              <input type="range" min={min} max={effMax} step={step} value={params[k]}
                onChange={e => setP(k, e.target.value)}
                style={{ width: "100%", accentColor: col, cursor: "pointer" }} />
              <div style={{ display: "flex", justifyContent: "space-between",
                fontSize: 8, color: K.muted, marginTop: 1 }}>
                <span>{min}</span><span>{effMax}</span>
              </div>
            </div>
          );
        })}
      </div>

      {/* TAB BAR */}
      <div style={{
        background: K.surf, borderBottom: `1px solid ${K.border}`,
        display: "flex", flexShrink: 0, paddingLeft: 4,
      }}>
        {TABS.map(({ id, label, glyph }) => {
          const active = activeTab === id;
          return (
            <button key={id} onClick={() => setTab(id)} style={{
              position: "relative", padding: "10px 24px",
              background: active ? K.bg : "transparent",
              border: "none", borderRight: `1px solid ${K.border}`,
              color: active ? K.white : K.muted,
              cursor: "pointer", fontFamily: "inherit", fontSize: 12,
              display: "flex", alignItems: "center", gap: 8,
              transition: "color 0.15s",
            }}>
              <span style={{ fontSize: 14, opacity: active ? 1 : 0.45 }}>{glyph}</span>
              {label}
              {active && (
                <span style={{
                  position: "absolute", bottom: 0, left: 0, right: 0,
                  height: 2, background: K.orange, borderRadius: "1px 1px 0 0",
                }} />
              )}
            </button>
          );
        })}
      </div>

      {/* CONTENT */}
      <div style={{ flex: 1, overflow: "hidden", position: "relative" }}>
        {activeTab === "power-angle" && <PowerAnglePlot sys={sys} params={params} />}
        {activeTab === "pole-map"    && <PoleMapPlot  sys={sys} params={params} />}
        {activeTab === "time-domain" && <TimeDomainPlot sys={sys} params={params} />}
        {activeTab === "theory"      && <TheoryPanel  sys={sys} params={params} />}
      </div>
    </div>
  );
}
