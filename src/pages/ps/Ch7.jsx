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

// === MATH + COMPONENTS APPENDED BELOW ===
