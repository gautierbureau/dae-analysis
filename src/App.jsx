import { useState } from 'react'
import LinearSystem   from './pages/LinearSystem.jsx'
import NonlinearSystem from './pages/NonlinearSystem.jsx'
import PowerSystems    from './pages/PowerSystems.jsx'

// ── palette (shared with sub-pages) ─────────────────────────────
const K = {
  bg:'#090b10', surf:'#0f1219', card:'#141720',
  border:'#1c2030',
  blue:'#5b9cf6', amber:'#f0c040', green:'#4dde90',
  red:'#f0606e', teal:'#3dd4c8', purple:'#b87cf8', orange:'#f5894e',
  text:'#c8d2e8', muted:'#5a6380', white:'#eef2ff',
}

const PAGES = [
  { id: 'home',         label: null },
  { id: 'reference',    label: 'Static Reference' },
  { id: 'linear',       label: 'Linear DAE' },
  { id: 'nonlinear',    label: 'Nonlinear DAE' },
  { id: 'powersystems', label: 'Power Systems' },
]

// ── Static reference page — renders the HTML in an iframe ────────
function ReferencePage() {
  return (
    <div style={{ width:'100%', height:'100%', display:'flex', flexDirection:'column' }}>
      <div style={{
        background: K.surf, borderBottom: `1px solid ${K.border}`,
        padding: '10px 20px', display: 'flex', alignItems: 'center', gap: 12,
        flexShrink: 0,
      }}>
        <div style={{ fontSize:9, letterSpacing:'0.2em', textTransform:'uppercase', color:K.amber }}>
          Static Reference
        </div>
        <div style={{ fontSize:'1rem', color:K.white, fontWeight:700, fontFamily:'Georgia,serif' }}>
          Model3Diff2Alg — Complete Analysis Document
        </div>
        <div style={{ marginLeft:'auto', fontSize:10, color:K.muted }}>
          25 sections · MathJax rendered
        </div>
      </div>
      <iframe
        src="./state_space_analysis.html"
        style={{ flex:1, border:'none', background: K.bg }}
        title="Static Reference"
      />
    </div>
  )
}

// ── Home / landing page ──────────────────────────────────────────
function HomePage({ navigate }) {
  const CARDS = [
    {
      id: 'reference',
      glyph: '§',
      glyphCol: K.amber,
      title: 'Static Reference',
      subtitle: 'Model3Diff2Alg',
      desc: '25 analytical sections. State-space derivation, eigenvalues, transfer functions, controllability, residues, LQR, Kalman — fully rendered with MathJax.',
      stats: [
        { label: 'Sections', val: '25' },
        { label: 'Type', val: 'HTML+MathJax' },
        { label: 'Model', val: 'Linear DAE' },
      ],
      accent: K.amber,
    },
    {
      id: 'linear',
      glyph: 'Σ',
      glyphCol: K.blue,
      title: 'Interactive Linear Analysis',
      subtitle: 'Model3Diff2Alg · 6 parameters',
      desc: 'Full interactive page: Bode (H_y + H_x), Nyquist, Time Domain, Pole-Zero Map, System analysis (controllability, Gramians, residues, modal decomp), Control (LQR, Luenberger, Kalman, LQG, Stability, Pole Placement).',
      stats: [
        { label: 'Lines', val: '2 748' },
        { label: 'Tabs', val: '6' },
        { label: 'Sliders', val: '6' },
      ],
      accent: K.blue,
    },
    {
      id: 'nonlinear',
      glyph: '◐',
      glyphCol: K.teal,
      title: 'Interactive Nonlinear Analysis',
      subtitle: 'Van der Pol / Stuart-Landau · μ parameter',
      desc: 'Phase portrait, Time Domain, Bode, Nyquist, Pole-Zero, Bifurcation diagram, System analysis, Control (LQR, Luenberger, Kalman, LQG, Stability, Pole Placement), Theory (DAE→SS, Eigenvalues, TF, Residues, LQR, Luenberger, Kalman, Bode, Nyquist).',
      stats: [
        { label: 'Lines', val: '3 481' },
        { label: 'Tabs', val: '9' },
        { label: 'Sliders', val: '7 (incl. μ)' },
      ],
      accent: K.teal,
    },
    {
      id: 'powersystems',
      glyph: 'φ',
      glyphCol: K.orange,
      title: 'Power Systems Tutorial',
      subtitle: 'SMIB Classical Model · Ch. 1',
      desc: 'Interactive SMIB classical (2nd order) model: power-angle curve, electromechanical mode pole map, fault-clearing time-domain simulation, and parameter influence theory.',
      stats: [
        { label: 'Order', val: '2nd' },
        { label: 'Tabs',  val: '4'   },
        { label: 'Sliders', val: '5' },
      ],
      accent: K.orange,
    },
  ]

  return (
    <div style={{
      background: K.bg, minHeight: '100vh', color: K.text,
      fontFamily: "'IBM Plex Mono','Fira Code',Consolas,monospace",
      display: 'flex', flexDirection: 'column',
    }}>

      {/* Hero */}
      <div style={{
        padding: '60px 48px 40px',
        background: `linear-gradient(160deg, #0a0d14 0%, #0f1219 60%, #090b10 100%)`,
        borderBottom: `1px solid ${K.border}`,
        position: 'relative', overflow: 'hidden',
      }}>
        {/* decorative grid lines */}
        <svg style={{ position:'absolute', inset:0, width:'100%', height:'100%', opacity:0.04 }}
          preserveAspectRatio="none">
          {Array.from({length:20},(_,i)=>(
            <line key={i} x1={`${i*5.26}%`} y1="0" x2={`${i*5.26}%`} y2="100%"
              stroke={K.blue} strokeWidth="1"/>
          ))}
          {Array.from({length:10},(_,i)=>(
            <line key={i} x1="0" y1={`${i*11.1}%`} x2="100%" y2={`${i*11.1}%`}
              stroke={K.blue} strokeWidth="1"/>
          ))}
        </svg>

        <div style={{ position:'relative', maxWidth:860 }}>
          <div style={{
            fontSize: 9, letterSpacing: '0.25em', textTransform: 'uppercase',
            color: K.teal, marginBottom: 12,
          }}>
            Differential–Algebraic Equations · State-Space Analysis Suite
          </div>
          <h1 style={{
            fontSize: 'clamp(1.8rem, 4vw, 3rem)', color: K.white, fontWeight: 700,
            fontFamily: 'Georgia, "Times New Roman", serif',
            margin: '0 0 16px', lineHeight: 1.15, letterSpacing: '-0.02em',
          }}>
            DAE Analysis Suite
          </h1>
          <p style={{
            fontSize: 13, color: K.muted, lineHeight: 1.8, maxWidth: 680, margin: '0 0 28px',
          }}>
            Three interconnected tools for analysing semi-explicit DAEs with mass matrices.
            Covers the full pipeline from DAE derivation and matrix construction to frequency
            analysis, controllability, observer design, optimal control, and bifurcation theory.
          </p>

          {/* Model equation preview */}
          <div style={{
            display: 'flex', gap: 16, flexWrap: 'wrap',
          }}>
            {[
              { eq: 'M·ṡ = F(s,α,u)', desc: 'Differential', col: K.blue },
              { eq: '0 = G(s,α,u)',    desc: 'Algebraic',    col: K.orange },
              { eq: 'y = H(s,α,u)',    desc: 'Output',       col: K.amber },
            ].map(({eq,desc,col}) => (
              <div key={desc} style={{
                background: K.card, border: `1px solid ${col}33`,
                borderRadius: 6, padding: '8px 16px',
              }}>
                <div style={{ color: col, fontSize: 13, fontWeight: 700 }}>{eq}</div>
                <div style={{ color: K.muted, fontSize: 9, letterSpacing:'0.1em',
                  textTransform:'uppercase', marginTop: 2 }}>{desc}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Cards */}
      <div style={{
        flex: 1, padding: '40px 48px',
        display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
        gap: 20, alignItems: 'start',
      }}>
        {CARDS.map(card => (
          <button key={card.id} onClick={() => navigate(card.id)} style={{
            background: K.card, border: `1px solid ${card.accent}33`,
            borderRadius: 10, padding: '24px 24px 20px',
            cursor: 'pointer', textAlign: 'left', color: K.text,
            fontFamily: 'inherit', transition: 'all 0.18s',
            display: 'flex', flexDirection: 'column', gap: 0,
          }}
          onMouseEnter={e => {
            e.currentTarget.style.border = `1px solid ${card.accent}88`
            e.currentTarget.style.background = K.surf
          }}
          onMouseLeave={e => {
            e.currentTarget.style.border = `1px solid ${card.accent}33`
            e.currentTarget.style.background = K.card
          }}>

            {/* glyph */}
            <div style={{
              fontSize: 32, color: card.accent, marginBottom: 14,
              lineHeight: 1, fontFamily: 'Georgia, serif',
            }}>{card.glyph}</div>

            <div style={{
              fontSize: 9, letterSpacing: '0.15em', textTransform: 'uppercase',
              color: card.accent, marginBottom: 5,
            }}>
              {card.subtitle}
            </div>
            <div style={{
              fontSize: '1.05rem', color: K.white, fontWeight: 700,
              fontFamily: 'Georgia, serif', marginBottom: 12, lineHeight: 1.3,
            }}>
              {card.title}
            </div>
            <div style={{
              fontSize: 11, color: K.muted, lineHeight: 1.7, marginBottom: 18, flex: 1,
            }}>
              {card.desc}
            </div>

            {/* stats row */}
            <div style={{
              display: 'flex', gap: 0, borderTop: `1px solid ${K.border}`,
              paddingTop: 12, marginTop: 'auto',
            }}>
              {card.stats.map(({label,val}) => (
                <div key={label} style={{ flex: 1, textAlign: 'center' }}>
                  <div style={{ color: card.accent, fontSize: 14, fontWeight: 700,
                    fontVariantNumeric: 'tabular-nums' }}>{val}</div>
                  <div style={{ color: K.muted, fontSize: 8.5, letterSpacing:'0.08em',
                    textTransform:'uppercase', marginTop: 1 }}>{label}</div>
                </div>
              ))}
            </div>

            {/* CTA */}
            <div style={{
              marginTop: 14, padding: '8px 0 2px',
              color: card.accent, fontSize: 11, display: 'flex',
              alignItems: 'center', gap: 6,
            }}>
              <span>Open</span>
              <span style={{ fontSize: 14 }}>→</span>
            </div>

          </button>
        ))}
      </div>

      {/* Footer */}
      <div style={{
        borderTop: `1px solid ${K.border}`, padding: '16px 48px',
        display: 'flex', justifyContent: 'space-between', alignItems: 'center',
        fontSize: 10, color: K.muted,
      }}>
        <span>DAE Analysis Suite · Model3Diff2Alg &amp; Model3NL</span>
        <span>State-Space · Frequency Domain · Optimal Control · Bifurcation Theory</span>
      </div>
    </div>
  )
}

// ── Top navigation bar (shown when not on home) ───────────────────
function NavBar({ page, navigate }) {
  const labels = {
    reference:    '§ Static Reference',
    linear:       'Σ Linear DAE',
    nonlinear:    '◐ Nonlinear DAE',
    powersystems: 'φ Power Systems',
  }

  return (
    <div style={{
      background: K.surf, borderBottom: `1px solid ${K.border}`,
      display: 'flex', alignItems: 'center', gap: 0,
      height: 40, flexShrink: 0,
      fontFamily: "'IBM Plex Mono','Fira Code',Consolas,monospace",
    }}>
      {/* Home button */}
      <button onClick={() => navigate('home')} style={{
        padding: '0 16px', height: '100%', background: 'transparent',
        border: 'none', borderRight: `1px solid ${K.border}`,
        color: K.teal, cursor: 'pointer', fontSize: 11,
        fontFamily: 'inherit', display: 'flex', alignItems: 'center', gap: 6,
      }}>
        ← Home
      </button>

      {/* Page tabs */}
      {['reference','linear','nonlinear','powersystems'].map(id => {
        const on = page === id
        const accents = { reference: K.amber, linear: K.blue, nonlinear: K.teal, powersystems: K.orange }
        const col = accents[id]
        return (
          <button key={id} onClick={() => navigate(id)} style={{
            padding: '0 20px', height: '100%', background: on ? K.bg : 'transparent',
            border: 'none', borderRight: `1px solid ${K.border}`,
            color: on ? K.white : K.muted, cursor: 'pointer', fontSize: 11,
            fontFamily: 'inherit', position: 'relative',
            display: 'flex', alignItems: 'center',
          }}>
            {on && <span style={{
              position: 'absolute', bottom: 0, left: 0, right: 0,
              height: 2, background: col,
            }}/>}
            {labels[id]}
          </button>
        )
      })}

      <div style={{ marginLeft: 'auto', padding: '0 16px', fontSize: 9,
        color: K.muted, letterSpacing: '0.12em', textTransform: 'uppercase' }}>
        DAE Analysis Suite
      </div>
    </div>
  )
}

// ── Root App ─────────────────────────────────────────────────────
export default function App() {
  const [page, setPage] = useState('home')

  return (
    <div style={{
      background: K.bg, height: '100vh',
      display: 'flex', flexDirection: 'column', overflow: 'hidden',
    }}>
      {page !== 'home' && <NavBar page={page} navigate={setPage} />}

      <div style={{ flex: 1, overflow: 'hidden' }}>
        {page === 'home'         && <HomePage    navigate={setPage} />}
        {page === 'reference'    && <ReferencePage />}
        {page === 'linear'       && <LinearSystem />}
        {page === 'nonlinear'    && <NonlinearSystem />}
        {page === 'powersystems' && <PowerSystems />}
      </div>
    </div>
  )
}
