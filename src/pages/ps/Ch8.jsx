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

// === MATH + COMPONENTS BELOW ===
