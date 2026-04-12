import { useState } from "react";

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

function FreqSpectrum({ hovered, onHover }) {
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
        return (
          <g key={m.id}
            onMouseEnter={() => onHover(m.id)}
            onMouseLeave={() => onHover(null)}
            style={{ cursor: "pointer" }}>
            <rect
              x={x0} y={bandY} width={w} height={bandH}
              fill={m.color}
              fillOpacity={isHov ? 0.45 : 0.22}
              stroke={m.color}
              strokeOpacity={isHov ? 1 : 0.55}
              strokeWidth={isHov ? 2 : 1}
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
//  ModeCard
// ═══════════════════════════════════════════════════════════════════
function ModeCard({ mode, isHighlighted, goTo }) {
  return (
    <div
      style={{
        background: K.card,
        border: `1px solid ${isHighlighted ? mode.color : K.border}`,
        borderLeft: `3px solid ${mode.color}`,
        borderRadius: 6,
        padding: "14px 16px",
        transition: "border-color 0.15s",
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
              onClick={() => goTo(chId)}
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
  const [hovered, setHovered] = useState(null);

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
          model requirements, and typical causes. Hover a band to highlight a mode family.
        </p>
      </div>

      <div style={{ padding: "20px 24px", display: "flex", flexDirection: "column", gap: 20 }}>

        {/* ── Section 1: Frequency spectrum ── */}
        <section>
          <h3 style={{ color: K.white, fontSize: 12, fontWeight: 600, margin: "0 0 10px 0", letterSpacing: "0.05em" }}>
            FREQUENCY SPECTRUM (log scale)
          </h3>
          <FreqSpectrum hovered={hovered} onHover={setHovered} />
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
                goTo={goTo}
              />
            ))}
          </div>
        </section>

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
