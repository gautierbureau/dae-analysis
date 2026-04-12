/**
 * Eq — lightweight KaTeX equation renderer.
 *
 * Usage:
 *   <Eq>{String.raw`\frac{d\delta}{dt} = \Delta\omega`}</Eq>   (inline)
 *   <Eq display>{String.raw`A = \begin{bmatrix}...`}</Eq>      (display / block)
 *
 * Props:
 *   children  string   LaTeX source
 *   display   bool     render in display mode (centred, larger)
 *   style     object   extra wrapper styles
 */
import katex from "katex";

export default function Eq({ children = "", display = false, style }) {
  let html = "";
  try {
    html = katex.renderToString(String(children), {
      displayMode: display,
      throwOnError: false,
      strict: false,
    });
  } catch {
    html = `<span style="color:#f0606e;font-size:11px">[KaTeX error: ${children}]</span>`;
  }

  return (
    <span
      style={{ display: display ? "block" : "inline", ...style }}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
