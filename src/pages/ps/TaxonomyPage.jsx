import { useState, useMemo } from "react";

// ═══════════════════════════════════════════════════════════════════
//  PALETTE
// ═══════════════════════════════════════════════════════════════════
const K = {
  bg:     "#090b10", surf:   "#0f1219", card:   "#141720",
  border: "#1c2030", grid:   "#161b28", dim:    "#1e243a",
  blue:   "#5b9cf6", amber:  "#f0c040", green:  "#4dde90",
  red:    "#f0606e", purple: "#b87cf8", orange: "#f5894e",
  teal:   "#3dd6c8", muted:  "#5a6580", white:  "#e8eaf0",
  text:   "#c8ccd8",
};

// ═══════════════════════════════════════════════════════════════════
//  DATA
// ═══════════════════════════════════════════════════════════════════
const MODES = [
  {
    id: "local",
    label: "Local Plant",
    fLo: 0.8,
    fHi: 2.0,
    color: K.blue,
    minModel: "2nd-order",
    chapters: ["ch1", "ch2", "ch3"],
    chLabels: ["Ch.1 Classical", "Ch.2 Flux Decay", "Ch.3 Salient Pole"],
    modelDepth: 1,
    desc: "Single generator oscillating against infinite bus or rest of system. Driven by generator inertia & synchronising torque. Damped by PSS / AVR.",
    status: "most common",
    statusColor: K.blue,
    causes: ["Weak tie line", "High external reactance", "Poor PSS tuning"],
    typicalFreq: "1.0 – 1.8 Hz",
  },
  {
    id: "interarea",
    label: "Inter-Area",
    fLo: 0.1,
    fHi: 0.8,
    color: K.amber,
    minModel: "multi-machine",
    chapters: ["ch8"],
    chLabels: ["Ch.8 Multi-Machine"],
    modelDepth: 4,
    desc: "Groups of generators in one area swinging against generators in another. Involve large portions of the network; can span entire interconnections.",
    status: "high-impact",
    statusColor: K.amber,
    causes: ["Heavy inter-area transfer", "Insufficient inter-area damping", "Control interactions"],
    typicalFreq: "0.2 – 0.7 Hz",
  },
  {
    id: "intraplant",
    label: "Intra-Plant",
    fLo: 1.5,
    fHi: 4.0,
    color: K.green,
    minModel: "3rd-order",
    chapters: ["ch2", "ch3"],
    chLabels: ["Ch.2 Flux Decay", "Ch.3 Salient Pole"],
    modelDepth: 2,
    desc: "Units within the same power plant swinging against each other. Often excited during generation dispatch changes or startup/shutdown sequences.",
    status: "plant-level",
    statusColor: K.green,
    causes: ["Identical machines poorly decoupled", "Shared bus with low impedance", "AVR gain mismatch"],
    typicalFreq: "1.5 – 3.0 Hz",
  },
  {
    id: "control",
    label: "Control Mode",
    fLo: 2.0,
    fHi: 15.0,
    color: K.purple,
    minModel: "exciter model",
    chapters: ["ch5", "ch6"],
    chLabels: ["Ch.5 Exciter/AVR", "Ch.6 PSS"],
    modelDepth: 3,
    desc: "Introduced by fast control loops such as AVR, PSS or HVDC controllers. Frequency above local modes. Can destabilise if gain/bandwidth not tuned carefully.",
    status: "control-driven",
    statusColor: K.purple,
    causes: ["AVR high gain", "PSS gain & phase mismatch", "HVDC modulation"],
    typicalFreq: "2 – 10 Hz",
  },
  {
    id: "torsional",
    label: "Torsional / SSR",
    fLo: 5.0,
    fHi: 50.0,
    color: K.red,
    minModel: "torsional model",
    chapters: [],
    chLabels: [],
    modelDepth: 5,
    desc: "Shaft torsional modes of multi-mass turbine-generator sets interacting with series-compensated lines (Sub-Synchronous Resonance). Potentially destructive.",
    status: "destructive risk",
    statusColor: K.red,
    causes: ["Series capacitor compensation", "HVDC fast controllers", "High-speed governor"],
    typicalFreq: "5 – 48 Hz",
  },
];

const MODEL_COLS = [
  { id: 1, label: "2nd Order",    desc: "δ, Δω" },
  { id: 2, label: "3rd Order",    desc: "+ Eq'" },
  { id: 3, label: "+ AVR/PSS",    desc: "SEXS + LL" },
  { id: 4, label: "Multi-Machine",desc: "Network Y" },
  { id: 5, label: "Torsional",    desc: "Multi-mass" },
];

// ═══════════════════════════════════════════════════════════════════
//  EXAMPLE SCENARIOS  — per-mode simulation config
// ═══════════════════════════════════════════════════════════════════
const EXAMPLE_SCENARIOS = {
  local: {
    fn: 1.2, zeta: 0.08, tEnd: 8,
    signal: "Δω", unit: "p.u.",
    physDesc: "Speed deviation of single generator vs infinite bus after a small perturbation.",
    fnRange:  [0.5,  3.0,  0.1],
    zetaRange:[0.01, 0.30, 0.01],
  },
  interarea: {
    fn: 0.3, zeta: 0.04, tEnd: 30,
    signal: "δ₁₂", unit: "deg",
    physDesc: "Relative rotor angle between two areas — slow cross-tie oscillation.",
    fnRange:  [0.05, 0.8,  0.05],
    zetaRange:[0.01, 0.20, 0.01],
  },
  intraplant: {
    fn: 2.2, zeta: 0.06, tEnd: 4,
    signal: "δ₁−δ₂", unit: "deg",
    physDesc: "Anti-phase relative angle between two identical units on a shared plant bus.",
    fnRange:  [1.0,  5.0,  0.1],
    zetaRange:[0.01, 0.20, 0.01],
  },
  control: {
    fn: 5.0, zeta: 0.10, tEnd: 1.5,
    signal: "ΔVt", unit: "p.u.",
    physDesc: "Terminal voltage deviation driven by a high-gain AVR control loop.",
    fnRange:  [1.0,  15.0, 0.5],
    zetaRange:[0.01, 0.35, 0.01],
  },
  torsional: {
    fn: 25, zeta: 0.008, tEnd: 0.3,
    signal: "Δθ_TG", unit: "deg",
    physDesc: "Shaft twist angle between turbine and generator masses — very lightly damped.",
    fnRange:  [5,   50,   1],
    zetaRange:[0.001,0.05, 0.001],
  },
};

// ═══════════════════════════════════════════════════════════════════
//  SIMULATION  — universal damped sinusoid trace
// ═══════════════════════════════════════════════════════════════════
function generateTrace(fn, zeta, tEnd) {
  const omegaN = 2 * Math.PI * fn;
  const sigma  = -zeta * omegaN;
  const omegaD = omegaN * Math.sqrt(Math.max(1e-9, 1 - zeta * zeta));
  const nPts   = 600;
  const dt     = tEnd / nPts;
  const pts    = [];
  for (let i = 0; i <= nPts; i++) {
    const t = i * dt;
    pts.push({ t, y: Math.exp(sigma * t) * Math.sin(omegaD * t) });
  }
  return pts;
}

// ═══════════════════════════════════════════════════════════════════
//  LOG-FREQUENCY HELPERS
// ═══════════════════════════════════════════════════════════════════
const FMIN = 0.08;
const FMAX = 60;
const SX   = 40;
const EX   = 820;

const freqToX = f =>
  SX + (Math.log10(f) - Math.log10(FMIN)) / (Math.log10(FMAX) - Math.log10(FMIN)) * (EX - SX);

// ═══════════════════════════════════════════════════════════════════
//  FreqSpectrum  (SVG log-frequency band diagram)
// ═══════════════════════════════════════════════════════════════════
const TICK_FREQS = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10, 20, 50];

function FreqSpectrum({ hovered, onHover, selected, onSelect }) {
  const H = 110;
  const bandY = 18, bandH = 46;
  const labelY = bandY + bandH + 14;

  return (
    <svg viewBox={`0 0 860 ${H}`} style={{ width: "100%", display: "block" }}>
      {/* background */}
      <rect width={860} height={H} fill={K.surf} rx={6} />

      {/* grid ticks + labels */}
      {TICK_FREQS.map(f => {
        const x = freqToX(f);
        return (
          <g key={f}>
            <line x1={x} y1={bandY} x2={x} y2={bandY + bandH + 6}
              stroke={K.grid} strokeWidth={1} />
            <text x={x} y={H - 4} textAnchor="middle"
              fill={K.muted} fontSize={9} fontFamily="monospace">
              {f < 1 ? f.toFixed(1) : f}
            </text>
          </g>
        );
      })}

      {/* axis label */}
      <text x={EX + 14} y={labelY + 2} fill={K.muted} fontSize={9} fontFamily="monospace">Hz</text>

      {/* mode bands */}
      {MODES.map(m => {
        const x0 = freqToX(m.fLo);
        const x1 = freqToX(m.fHi);
        const w  = x1 - x0;
        const isHov = hovered === m.id;
        const isSel = selected === m.id;
        return (
          <g key={m.id}
            onMouseEnter={() => onHover(m.id)}
            onMouseLeave={() => onHover(null)}
            onClick={() => onSelect(isSel ? null : m.id)}
            style={{ cursor: "pointer" }}>
            <rect
              x={x0} y={bandY} width={w} height={bandH}
              fill={m.color}
              fillOpacity={isSel ? 0.55 : isHov ? 0.45 : 0.22}
              stroke={m.color}
              strokeOpacity={isSel ? 1 : isHov ? 1 : 0.55}
              strokeWidth={isSel ? 2.5 : isHov ? 2 : 1}
              rx={2}
            />
            {/* label inside band — only if wide enough */}
            {w > 36 && (
              <text
                x={x0 + w / 2} y={bandY + bandH / 2 + 4}
                textAnchor="middle" fill={m.color}
                fillOpacity={isHov ? 1 : 0.8}
                fontSize={w > 80 ? 9 : 8}
                fontFamily="monospace"
                fontWeight={isHov ? "bold" : "normal"}>
                {m.label}
              </text>
            )}
          </g>
        );
      })}

      {/* axis line */}
      <line x1={SX} y1={bandY + bandH + 6} x2={EX} y2={bandY + bandH + 6}
        stroke={K.border} strokeWidth={1} />
    </svg>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  MiniPoleMap  — compact complex-plane sketch for one mode
// ═══════════════════════════════════════════════════════════════════
function MiniPoleMap({ fn, zeta, color }) {
  const W = 220, H = 170;
  const cx = 110, cy = H / 2;
  // scale: show ±1.5·ωn on each axis
  const omegaN = 2 * Math.PI * fn;
  const sigma  = -zeta * omegaN;
  const omegaD = omegaN * Math.sqrt(Math.max(1e-9, 1 - zeta * zeta));
  const scale  = (cy - 16) / (omegaN * 1.1);
  const px = cx + sigma * scale;
  const py = cy - omegaD * scale;

  // ζ-angle line: from origin to eigenvalue direction
  const angLen = (cy - 16) * 1.05;
  const ang = Math.atan2(omegaD, -sigma);
  const lx = cx - Math.cos(ang) * angLen;
  const ly = cy - Math.sin(ang) * angLen;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: W, height: H, flexShrink: 0 }}>
      <rect width={W} height={H} fill={K.card} rx={4} />
      {/* LHP shading */}
      <rect x={0} y={0} width={cx} height={H} fill={K.green} fillOpacity={0.04} />
      {/* axes */}
      <line x1={0} y1={cy} x2={W} y2={cy} stroke={K.border} strokeWidth={1} />
      <line x1={cx} y1={0} x2={cx} y2={H} stroke={K.border} strokeWidth={1} />
      {/* axis labels */}
      <text x={W - 8} y={cy - 4} fill={K.muted} fontSize={8} textAnchor="end" fontFamily="monospace">Re</text>
      <text x={cx + 4} y={10} fill={K.muted} fontSize={8} fontFamily="monospace">Im</text>
      {/* ζ angle reference line */}
      <line x1={cx} y1={cy} x2={lx} y2={ly}
        stroke={color} strokeWidth={1} strokeDasharray="3,3" strokeOpacity={0.4} />
      <line x1={cx} y1={cy} x2={lx} y2={2 * cy - ly}
        stroke={color} strokeWidth={1} strokeDasharray="3,3" strokeOpacity={0.4} />
      {/* eigenvalue pair */}
      {[1, -1].map(sign => {
        const ey = cy - sign * omegaD * scale;
        return (
          <g key={sign}>
            <line x1={px - 5} y1={ey - 5} x2={px + 5} y2={ey + 5} stroke={color} strokeWidth={2} />
            <line x1={px + 5} y1={ey - 5} x2={px - 5} y2={ey + 5} stroke={color} strokeWidth={2} />
          </g>
        );
      })}
      {/* ωn circle arc */}
      <circle cx={cx} cy={cy} r={omegaN * scale}
        fill="none" stroke={K.muted} strokeWidth={0.5} strokeDasharray="2,4" />
      {/* annotations */}
      <text x={px - 6} y={py - 8} fill={color} fontSize={8} fontFamily="monospace" textAnchor="end">
        {`λ = ${sigma.toFixed(2)} ± j${omegaD.toFixed(2)}`}
      </text>
      <text x={cx + 4} y={cy - omegaN * scale - 2} fill={K.muted} fontSize={7} fontFamily="monospace">
        ωn
      </text>
    </svg>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  OscillationExample  — time-domain plot + pole map + sliders
// ═══════════════════════════════════════════════════════════════════
function OscillationExample({ modeId, onClose }) {
  const mode = MODES.find(m => m.id === modeId);
  const scen = EXAMPLE_SCENARIOS[modeId];
  const [fn,   setFn]   = useState(scen.fn);
  const [zeta, setZeta] = useState(scen.zeta);

  const pts = useMemo(() => generateTrace(fn, zeta, scen.tEnd), [fn, zeta, scen.tEnd]);

  // SVG geometry
  const W = 520, H = 160;
  const ml = 46, mr = 12, mt = 14, mb = 30;
  const pw = W - ml - mr, ph = H - mt - mb;
  const tEnd = scen.tEnd;
  const yExt = 1.05;

  const xT = t => ml + (t / tEnd) * pw;
  const yV = v => mt + ph * (1 - (v + yExt) / (2 * yExt));

  // SVG path builder
  let d = "";
  for (let i = 0; i < pts.length; i++) {
    const x = xT(pts[i].t), y = yV(pts[i].y);
    d += i === 0 ? `M${x},${y}` : ` L${x},${y}`;
  }

  // Envelope
  const omegaN = 2 * Math.PI * fn;
  const sigma  = -zeta * omegaN;
  let dEnv = "", dEnvN = "";
  for (let i = 0; i <= 120; i++) {
    const t = (i / 120) * tEnd;
    const e = Math.exp(sigma * t);
    const x = xT(t);
    dEnv  += i === 0 ? `M${x},${yV(e)}`  : ` L${x},${yV(e)}`;
    dEnvN += i === 0 ? `M${x},${yV(-e)}` : ` L${x},${yV(-e)}`;
  }

  // Y-axis ticks
  const yTicks = [-1, -0.5, 0, 0.5, 1];
  // Time-axis ticks: ~5 evenly spaced
  const tStep = tEnd <= 1 ? 0.05 : tEnd <= 3 ? 0.5 : tEnd <= 10 ? 1 : tEnd <= 20 ? 5 : 10;
  const tTicks = [];
  for (let t = 0; t <= tEnd + tStep / 2; t += tStep) tTicks.push(parseFloat(t.toFixed(3)));

  // Key values
  const tau    = -1 / sigma;
  const period = 1 / fn;
  const omegaD = omegaN * Math.sqrt(Math.max(0, 1 - zeta * zeta));

  const f3 = v => v.toPrecision(3);
  const f2 = v => v.toFixed(2);

  return (
    <div style={{
      background: K.surf,
      border: `1px solid ${mode.color}`,
      borderRadius: 8,
      overflow: "hidden",
    }}>
      {/* Header */}
      <div style={{
        background: K.card, borderBottom: `1px solid ${K.border}`,
        padding: "10px 16px", display: "flex", alignItems: "center", gap: 10,
      }}>
        <div style={{
          width: 10, height: 10, borderRadius: "50%",
          background: mode.color, flexShrink: 0,
        }} />
        <span style={{ color: mode.color, fontWeight: 700, fontSize: 13 }}>
          {mode.label}
        </span>
        <span style={{
          fontSize: 10, color: K.muted,
          border: `1px solid ${K.border}`, borderRadius: 3, padding: "1px 6px",
        }}>
          example oscillation
        </span>
        <span style={{ color: K.muted, fontSize: 10, marginLeft: 8 }}>
          {scen.physDesc}
        </span>
        <button
          onClick={onClose}
          style={{
            marginLeft: "auto", background: "transparent",
            border: `1px solid ${K.border}`, borderRadius: 3,
            color: K.muted, fontSize: 11, padding: "1px 8px", cursor: "pointer",
          }}
        >
          ✕
        </button>
      </div>

      {/* Body: plot + right panel */}
      <div style={{ display: "flex", gap: 0 }}>

        {/* Time-domain SVG */}
        <div style={{ padding: "14px 12px 8px 14px", flex: 1 }}>
          <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", display: "block" }}>
            {/* background */}
            <rect width={W} height={H} fill={K.bg} rx={3} />
            {/* zero line */}
            <line x1={ml} y1={yV(0)} x2={W - mr} y2={yV(0)}
              stroke={K.border} strokeWidth={1} />
            {/* y-axis ticks */}
            {yTicks.map(v => (
              <g key={v}>
                <line x1={ml - 3} y1={yV(v)} x2={ml} y2={yV(v)}
                  stroke={K.border} strokeWidth={1} />
                <text x={ml - 5} y={yV(v) + 3.5} textAnchor="end"
                  fill={K.muted} fontSize={8} fontFamily="monospace">
                  {v}
                </text>
              </g>
            ))}
            {/* t-axis ticks */}
            {tTicks.map(t => (
              <g key={t}>
                <line x1={xT(t)} y1={mt + ph} x2={xT(t)} y2={mt + ph + 3}
                  stroke={K.border} strokeWidth={1} />
                <text x={xT(t)} y={mt + ph + 12} textAnchor="middle"
                  fill={K.muted} fontSize={8} fontFamily="monospace">
                  {t}
                </text>
              </g>
            ))}
            {/* axis labels */}
            <text x={ml - 2} y={mt - 3} fill={K.muted} fontSize={8} fontFamily="monospace"
              textAnchor="middle">
              {scen.signal}
            </text>
            <text x={W - mr} y={mt + ph + 12} fill={K.muted} fontSize={8}
              fontFamily="monospace" textAnchor="end">
              t [s]
            </text>
            {/* envelope */}
            <path d={dEnv}  fill="none" stroke={mode.color} strokeWidth={0.8}
              strokeDasharray="4,3" strokeOpacity={0.45} />
            <path d={dEnvN} fill="none" stroke={mode.color} strokeWidth={0.8}
              strokeDasharray="4,3" strokeOpacity={0.45} />
            {/* signal */}
            <path d={d} fill="none" stroke={mode.color} strokeWidth={1.8} />
            {/* period annotation */}
            {period < tEnd * 0.9 && (() => {
              const x1 = xT(0), x2 = xT(period);
              const ay = yV(-1.0) + 12;
              return (
                <g>
                  <line x1={x1} y1={ay} x2={x2} y2={ay}
                    stroke={K.muted} strokeWidth={0.8} markerEnd="url(#ar)" />
                  <text x={(x1 + x2) / 2} y={ay - 3} textAnchor="middle"
                    fill={K.muted} fontSize={7} fontFamily="monospace">
                    T={period < 1 ? (period * 1000).toFixed(0) + "ms" : period.toFixed(2) + "s"}
                  </text>
                </g>
              );
            })()}
          </svg>
        </div>

        {/* Right panel: mini pole map + values + sliders */}
        <div style={{
          width: 260, flexShrink: 0,
          borderLeft: `1px solid ${K.border}`,
          padding: "14px 14px 12px",
          display: "flex", flexDirection: "column", gap: 12,
        }}>
          {/* Mini pole map */}
          <MiniPoleMap fn={fn} zeta={zeta} color={mode.color} />

          {/* Key values */}
          <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
            {[
              { l: "fn",      v: `${fn.toFixed(2)} Hz`               },
              { l: "ωn",      v: `${f3(omegaN)} rad/s`               },
              { l: "ωd",      v: `${f3(omegaD)} rad/s`               },
              { l: "ζ",       v: f2(zeta)                             },
              { l: "σ",       v: `${f2(sigma)} rad/s`                 },
              { l: "τ (63%)", v: `${tau < 1 ? (tau * 1000).toFixed(0) + " ms" : tau.toFixed(2) + " s"}` },
              { l: "T",       v: `${period < 1 ? (period * 1000).toFixed(1) + " ms" : period.toFixed(3) + " s"}` },
            ].map(({ l, v }) => (
              <div key={l} style={{
                display: "flex", justifyContent: "space-between",
                fontSize: 10, borderBottom: `1px solid ${K.grid}`, padding: "2px 0",
              }}>
                <span style={{ color: K.muted }}>{l}</span>
                <span style={{ color: K.teal, fontFamily: "monospace" }}>{v}</span>
              </div>
            ))}
          </div>

          {/* Sliders */}
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div>
              <div style={{
                display: "flex", justifyContent: "space-between",
                fontSize: 10, color: K.muted, marginBottom: 3,
              }}>
                <span>fn [Hz]</span>
                <span style={{ color: mode.color, fontFamily: "monospace" }}>
                  {fn.toFixed(2)}
                </span>
              </div>
              <input type="range"
                min={scen.fnRange[0]} max={scen.fnRange[1]} step={scen.fnRange[2]}
                value={fn}
                onChange={e => setFn(parseFloat(e.target.value))}
                style={{ width: "100%", accentColor: mode.color }}
              />
            </div>
            <div>
              <div style={{
                display: "flex", justifyContent: "space-between",
                fontSize: 10, color: K.muted, marginBottom: 3,
              }}>
                <span>ζ (damping ratio)</span>
                <span style={{ color: mode.color, fontFamily: "monospace" }}>
                  {zeta.toFixed(3)}
                </span>
              </div>
              <input type="range"
                min={scen.zetaRange[0]} max={scen.zetaRange[1]} step={scen.zetaRange[2]}
                value={zeta}
                onChange={e => setZeta(parseFloat(e.target.value))}
                style={{ width: "100%", accentColor: mode.color }}
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  ModeCard
// ═══════════════════════════════════════════════════════════════════
function ModeCard({ mode, isHighlighted, isSelected, onSelect, goTo }) {
  return (
    <div
      onClick={() => onSelect(isSelected ? null : mode.id)}
      style={{
        background: isSelected ? `${mode.color}12` : K.card,
        border: `1px solid ${isSelected ? mode.color : isHighlighted ? mode.color : K.border}`,
        borderLeft: `3px solid ${mode.color}`,
        borderRadius: 6,
        padding: "14px 16px",
        transition: "border-color 0.15s, background 0.15s",
        cursor: "pointer",
      }}
    >
      {/* Header row */}
      <div style={{ display: "flex", alignItems: "baseline", gap: 10, marginBottom: 6 }}>
        <span style={{ color: mode.color, fontWeight: 700, fontSize: 13 }}>
          {mode.label}
        </span>
        <span style={{
          fontSize: 10, color: mode.statusColor,
          border: `1px solid ${mode.statusColor}`,
          borderRadius: 3, padding: "1px 5px", opacity: 0.9,
        }}>
          {mode.status}
        </span>
        <span style={{ marginLeft: "auto", color: K.muted, fontSize: 10, fontFamily: "monospace" }}>
          {mode.typicalFreq}
        </span>
        <span style={{
          fontSize: 9, color: isSelected ? mode.color : K.muted,
          border: `1px solid ${isSelected ? mode.color : K.border}`,
          borderRadius: 3, padding: "1px 5px", marginLeft: 4,
        }}>
          {isSelected ? "▼ example" : "▶ example"}
        </span>
      </div>

      {/* Description */}
      <p style={{ color: K.text, fontSize: 11, lineHeight: 1.55, margin: "0 0 10px 0" }}>
        {mode.desc}
      </p>

      {/* Causes */}
      <div style={{ marginBottom: 10 }}>
        <span style={{ color: K.muted, fontSize: 10, fontFamily: "monospace" }}>
          typical causes:{" "}
        </span>
        {mode.causes.map((c, i) => (
          <span key={i} style={{ color: K.amber, fontSize: 10 }}>
            {c}{i < mode.causes.length - 1 ? " · " : ""}
          </span>
        ))}
      </div>

      {/* Min model badge */}
      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <span style={{
          fontSize: 10, color: K.teal,
          border: `1px solid ${K.teal}`, borderRadius: 3, padding: "1px 6px",
          fontFamily: "monospace",
        }}>
          min model: {mode.minModel}
        </span>

        {/* Chapter navigation buttons */}
        {mode.chapters.length > 0 ? (
          mode.chapters.map((chId, i) => (
            <button
              key={chId}
              onClick={e => { e.stopPropagation(); goTo(chId); }}
              style={{
                background: "transparent",
                border: `1px solid ${mode.color}`,
                borderRadius: 3,
                color: mode.color,
                fontSize: 10,
                padding: "1px 8px",
                cursor: "pointer",
                fontFamily: "monospace",
              }}
            >
              → {mode.chLabels[i]}
            </button>
          ))
        ) : (
          <span style={{ color: K.muted, fontSize: 10, fontStyle: "italic" }}>
            not yet covered
          </span>
        )}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  ModelMatrix  — which mode requires which model depth
// ═══════════════════════════════════════════════════════════════════
function ModelMatrix() {
  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{
        borderCollapse: "collapse",
        width: "100%",
        fontSize: 11,
        fontFamily: "monospace",
        color: K.text,
      }}>
        <thead>
          <tr>
            <th style={{
              textAlign: "left", padding: "6px 12px",
              borderBottom: `1px solid ${K.border}`,
              color: K.muted, fontWeight: 400, fontSize: 10,
            }}>
              Oscillation family
            </th>
            {MODEL_COLS.map(col => (
              <th key={col.id} style={{
                textAlign: "center", padding: "6px 10px",
                borderBottom: `1px solid ${K.border}`,
                color: K.muted, fontWeight: 400, fontSize: 10,
                minWidth: 90,
              }}>
                <div>{col.label}</div>
                <div style={{ color: K.dim, fontSize: 9 }}>{col.desc}</div>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {MODES.map((m, ri) => (
            <tr key={m.id} style={{
              background: ri % 2 === 0 ? K.surf : K.card,
            }}>
              <td style={{
                padding: "7px 12px",
                borderBottom: `1px solid ${K.grid}`,
                color: m.color, fontWeight: 600,
              }}>
                {m.label}
              </td>
              {MODEL_COLS.map(col => {
                const sufficient = col.id >= m.modelDepth;
                const exact      = col.id === m.modelDepth;
                return (
                  <td key={col.id} style={{
                    textAlign: "center",
                    padding: "7px 10px",
                    borderBottom: `1px solid ${K.grid}`,
                    color: sufficient
                      ? (exact ? K.green : K.teal)
                      : K.dim,
                    fontSize: 13,
                  }}>
                    {sufficient ? (exact ? "✓" : "·") : "—"}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <div style={{ padding: "6px 12px", fontSize: 10, color: K.muted }}>
        <span style={{ color: K.green }}>✓</span> minimum model required &nbsp;
        <span style={{ color: K.teal }}>·</span> also supported &nbsp;
        <span style={{ color: K.dim }}>—</span> insufficient
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════
//  TaxonomyPage  (root export)
// ═══════════════════════════════════════════════════════════════════
export default function TaxonomyPage({ goTo }) {
  const [hovered,  setHovered]  = useState(null);
  const [selected, setSelected] = useState(null);

  return (
    <div style={{
      background: K.bg, minHeight: "100vh",
      padding: "0 0 60px 0",
      fontFamily: "'Inter', 'Segoe UI', sans-serif",
      color: K.text,
    }}>
      {/* ── Page header ── */}
      <div style={{
        background: K.surf,
        borderBottom: `1px solid ${K.border}`,
        padding: "18px 24px 16px",
      }}>
        <div style={{ display: "flex", alignItems: "baseline", gap: 10 }}>
          <span style={{ color: K.orange, fontWeight: 700, fontSize: 16 }}>
            Ch.0
          </span>
          <span style={{ color: K.white, fontWeight: 600, fontSize: 15 }}>
            Oscillation Mode Atlas
          </span>
          <span style={{
            marginLeft: 8,
            fontSize: 10, color: K.muted,
            border: `1px solid ${K.border}`,
            borderRadius: 3, padding: "1px 7px",
          }}>
            reference
          </span>
        </div>
        <p style={{ color: K.muted, fontSize: 11, margin: "6px 0 0 0" }}>
          A taxonomy of power-system oscillation families — frequency ranges, minimum
          model requirements, and typical causes. Hover to highlight · click to show
          an interactive example oscillation.
        </p>
      </div>

      <div style={{ padding: "20px 24px", display: "flex", flexDirection: "column", gap: 20 }}>

        {/* ── Section 1: Frequency spectrum ── */}
        <section>
          <h3 style={{ color: K.white, fontSize: 12, fontWeight: 600, margin: "0 0 10px 0", letterSpacing: "0.05em" }}>
            FREQUENCY SPECTRUM (log scale)
          </h3>
          <FreqSpectrum
            hovered={hovered} onHover={setHovered}
            selected={selected} onSelect={setSelected}
          />
        </section>

        {/* ── Section 2: Mode cards ── */}
        <section>
          <h3 style={{ color: K.white, fontSize: 12, fontWeight: 600, margin: "0 0 10px 0", letterSpacing: "0.05em" }}>
            MODE FAMILIES
          </h3>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(320px, 1fr))", gap: 12 }}>
            {MODES.map(m => (
              <ModeCard
                key={m.id}
                mode={m}
                isHighlighted={hovered === m.id}
                isSelected={selected === m.id}
                onSelect={setSelected}
                goTo={goTo}
              />
            ))}
          </div>
        </section>

        {/* ── Section 2b: Oscillation Example (shown when a mode is selected) ── */}
        {selected && (
          <section>
            <h3 style={{ color: K.white, fontSize: 12, fontWeight: 600, margin: "0 0 10px 0", letterSpacing: "0.05em" }}>
              INTERACTIVE EXAMPLE
            </h3>
            <OscillationExample
              key={selected}
              modeId={selected}
              onClose={() => setSelected(null)}
            />
          </section>
        )}

        {/* ── Section 3: Model matrix ── */}
        <section>
          <h3 style={{ color: K.white, fontSize: 12, fontWeight: 600, margin: "0 0 10px 0", letterSpacing: "0.05em" }}>
            MODEL DEPTH MATRIX
          </h3>
          <div style={{
            background: K.surf,
            border: `1px solid ${K.border}`,
            borderRadius: 6,
            overflow: "hidden",
          }}>
            <ModelMatrix />
          </div>
        </section>

        {/* ── Section 4: Quick reference table ── */}
        <section>
          <h3 style={{ color: K.white, fontSize: 12, fontWeight: 600, margin: "0 0 10px 0", letterSpacing: "0.05em" }}>
            QUICK REFERENCE
          </h3>
          <div style={{
            background: K.surf,
            border: `1px solid ${K.border}`,
            borderRadius: 6,
            overflowX: "auto",
          }}>
            <table style={{
              borderCollapse: "collapse",
              width: "100%",
              fontSize: 11,
              fontFamily: "monospace",
            }}>
              <thead>
                <tr>
                  {["Family", "Freq [Hz]", "Inertia", "Synchronising torque", "Main damping tool", "Risk"].map(h => (
                    <th key={h} style={{
                      textAlign: "left", padding: "7px 12px",
                      borderBottom: `1px solid ${K.border}`,
                      color: K.muted, fontWeight: 400, fontSize: 10,
                    }}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[
                  ["Local Plant",       "0.8 – 2.0",  "single unit", "Ks = E'V/Xs · cos δ₀",  "PSS (lead-lag)",        "Trip on large fault"],
                  ["Inter-Area",        "0.1 – 0.8",  "area groups", "tie-line susceptance",   "Wide-area PSS / HVDC",  "Cascade instability"],
                  ["Intra-Plant",       "1.5 – 4.0",  "plant units", "plant bus reactance",    "Unit decoupling",       "Plant islanding"],
                  ["Control Mode",      "2 – 15",     "—",           "fast loop feedback",     "Gain/phase retuning",   "Controller instability"],
                  ["Torsional / SSR",   "5 – 50",     "shaft masses","shaft stiffness",        "SSR filters / FACTS",   "Shaft fatigue/fracture"],
                ].map(([fam, freq, inertia, sync, damp, risk], i) => {
                  const m = MODES[i];
                  return (
                    <tr key={i} style={{ background: i % 2 === 0 ? K.surf : K.card }}>
                      <td style={{ padding: "6px 12px", borderBottom: `1px solid ${K.grid}`, color: m.color, fontWeight: 600 }}>{fam}</td>
                      <td style={{ padding: "6px 12px", borderBottom: `1px solid ${K.grid}`, color: K.text }}>{freq}</td>
                      <td style={{ padding: "6px 12px", borderBottom: `1px solid ${K.grid}`, color: K.text }}>{inertia}</td>
                      <td style={{ padding: "6px 12px", borderBottom: `1px solid ${K.grid}`, color: K.text }}>{sync}</td>
                      <td style={{ padding: "6px 12px", borderBottom: `1px solid ${K.grid}`, color: K.green }}>{damp}</td>
                      <td style={{ padding: "6px 12px", borderBottom: `1px solid ${K.grid}`, color: K.red, fontSize: 10 }}>{risk}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        {/* ── Footer note ── */}
        <div style={{
          borderTop: `1px solid ${K.border}`,
          paddingTop: 12,
          fontSize: 10,
          color: K.muted,
          lineHeight: 1.6,
        }}>
          <strong style={{ color: K.text }}>Note:</strong>{" "}
          Frequency ranges are approximate and vary with system strength and machine parameters.
          IEEE Std 1110 and Kundur (1994) are the primary references for this taxonomy.
          Use the navigation buttons in each card to explore the corresponding chapter.
        </div>

      </div>
    </div>
  );
}
