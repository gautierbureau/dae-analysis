"""
streamlit_app.py  --  Interactive visualisation of Model3NL analyses.

Run:  streamlit run streamlit_app.py

Two modes
---------
• Run Live   -- compute on-the-fly from sidebar sliders (any parameter set)
• Load File  -- pick a previously saved JSON from outputs/ (reproducible)

Saving: in Run Live mode click "Save results" to write the current
        analysis to outputs/<analysis>.json for future Load use.
"""

import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st

# ── import analysis modules ───────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from analyses import (
    compute_phase_portrait, compute_time_domain, compute_linearisation,
    compute_eigenvalues, compute_tf_residues, compute_bode, compute_nyquist,
    compute_ctrl_obs, compute_gramians, compute_bifurcation,
    compute_pole_placement, compute_lqr, compute_luenberger,
    compute_kalman, compute_lqg, compute_stability,
    save_result, load_result,
)

# ── colour palette (matches web app) ─────────────────────────────
C = dict(blue="#5b9cf6", amber="#f0c040", green="#4dde90",
         red="#f0606e", teal="#3dd4c8", orange="#f5894e",
         muted="#5a6380", bg="#090b10")

OUTDIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTDIR, exist_ok=True)

ANALYSES = {
    "Phase Portrait":          ("phase",     "02"),
    "Time Domain":             ("time",      "03"),
    "Linearisation (DAE→SS)":  ("lin",       "04"),
    "Eigenvalues":             ("eig",       "05"),
    "Transfer Functions & Residues": ("tf",  "06"),
    "Bode Plot":               ("bode",      "07"),
    "Nyquist Plot":            ("nyq",       "08"),
    "Controllability & Observability": ("ctrl","09"),
    "Gramians & H₂ Norm":     ("gram",      "10"),
    "Bifurcation Diagram":     ("bifurc",    "11"),
    "Pole Placement":          ("pp",        "12"),
    "LQR":                     ("lqr",       "13"),
    "Luenberger Observer":     ("luenb",     "14"),
    "Kalman Filter":           ("kf",        "15"),
    "LQG + Separation":        ("lqg",       "16"),
    "Stability / Root Locus":  ("stab",      "17"),
}

# ── page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Model3NL Analysis",
    page_icon="∂",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
body { background-color: #090b10; color: #c8d2e8; }
.stMetric label { font-size: 0.7rem; }
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("∂  Model3NL")
    st.caption("Van der Pol / Stuart-Landau DAE")

    st.subheader("Mode")
    mode = st.radio("", ["🔄  Run Live", "📂  Load File"], label_visibility="collapsed")
    live = mode.startswith("🔄")

    st.subheader("Analysis")
    ana_name = st.selectbox("", list(ANALYSES.keys()), label_visibility="collapsed")
    ana_key, ana_num = ANALYSES[ana_name]

    if live:
        st.subheader("Parameters")
        a   = st.slider("a  (x,y damping)", 0.1, 4.0, 1.0, 0.05)
        b   = st.slider("b  (coupling)",    0.01,3.0, 0.5, 0.05)
        c   = st.slider("c  (z damping)",   0.1, 5.0, 2.0, 0.05)
        d   = st.slider("d  (y inertia)",   0.1, 4.0, 1.0, 0.05)
        e   = st.slider("e  (z inertia)",   0.1, 2.0, 0.5, 0.05)
        f   = st.slider("f  (x inertia)",   0.1, 4.0, 2.0, 0.05)
        mu  = st.slider("μ  (nonlinearity)",0.0, 4.0, 0.0, 0.05)
        params = dict(a=a, b=b, c=c, d=d, e=e, f=f, mu=mu)

        # Extra options per analysis
        if ana_key == "time":
            td_mode = st.radio("Response mode", ["free","step","impulse"])
        if ana_key in ("pp","stab"):
            sig_d = st.slider("Desired σ", -12.0, -0.1, -2.0, 0.1)
            om_d  = st.slider("Desired ω", 0.0, 12.0, 2.0, 0.1)
        if ana_key in ("kf","lqg"):
            Qn_s  = st.slider("Qn (process noise)", 0.01, 10.0, 1.0, 0.05)
            Rn_s  = st.slider("Rn (meas. noise)",   0.01, 10.0, 1.0, 0.05)
        if ana_key in ("lqr","lqg"):
            Q_s   = st.slider("Q scale (state cost)", 0.01,10.0, 1.0, 0.05)
            R_s   = st.slider("R scale (input cost)", 0.01,10.0, 1.0, 0.05)

    else:
        # Load mode: list saved JSON files for this analysis
        pattern = os.path.join(OUTDIR, f"{ana_num}_*.json")
        files   = sorted(glob.glob(pattern))
        if not files:
            st.warning(f"No saved results found for {ana_name}.\n\nRun the script first:\n`python {ana_num}_*.py --save`")
            params = None
        else:
            chosen = st.selectbox("Saved result", [os.path.basename(f) for f in files])
            file_path = os.path.join(OUTDIR, chosen)


# ═════════════════════════════════════════════════════════════════
#  COMPUTE OR LOAD
# ═════════════════════════════════════════════════════════════════
data = None

if live:
    with st.spinner("Computing…"):
        try:
            if ana_key == "phase":
                data = compute_phase_portrait(params)
            elif ana_key == "time":
                data = compute_time_domain(params, td_mode)
            elif ana_key == "lin":
                data = compute_linearisation(params)
            elif ana_key == "eig":
                data = compute_eigenvalues(params)
            elif ana_key == "tf":
                data = compute_tf_residues(params)
            elif ana_key == "bode":
                data = compute_bode(params)
            elif ana_key == "nyq":
                data = compute_nyquist(params)
            elif ana_key == "ctrl":
                data = compute_ctrl_obs(params)
            elif ana_key == "gram":
                data = compute_gramians(params)
            elif ana_key == "bifurc":
                data = compute_bifurcation(params)
            elif ana_key == "pp":
                data = compute_pole_placement(params, sig_d, om_d)
            elif ana_key == "lqr":
                data = compute_lqr(params, Q_s, R_s)
            elif ana_key == "luenb":
                data = compute_luenberger(params, sig_d, om_d)
            elif ana_key == "kf":
                data = compute_kalman(params, Qn_s, Rn_s)
            elif ana_key == "lqg":
                data = compute_lqg(params, Q_s, R_s, Qn_s, Rn_s)
            elif ana_key == "stab":
                data = compute_stability(params)
        except Exception as ex:
            st.error(f"Compute error: {ex}")

    # Save button
    if data:
        out_path = os.path.join(OUTDIR, f"{ana_num}_{ana_key}_mu{mu:.2f}.json")
        if st.sidebar.button("💾  Save results"):
            save_result(data, out_path)
            st.sidebar.success(f"Saved → {os.path.basename(out_path)}")

elif params is None:
    st.stop()
else:
    data = load_result(file_path)
    params = data.get("params", {})


# ═════════════════════════════════════════════════════════════════
#  VISUALISATION HELPERS
# ═════════════════════════════════════════════════════════════════
def dark_fig(w=10, h=5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor("#0f1219")
    ax.set_facecolor("#0f1219")
    ax.tick_params(colors="#5a6380"); ax.xaxis.label.set_color("#5a6380")
    ax.yaxis.label.set_color("#5a6380"); ax.title.set_color("#c8d2e8")
    for sp in ax.spines.values(): sp.set_color("#1c2030")
    ax.grid(True, color="#161b28", linewidth=0.7)
    return fig, ax

def dark_fig2(w=10, h=8):
    fig, axes = plt.subplots(2,1,figsize=(w,h), sharex=True)
    fig.patch.set_facecolor("#0f1219")
    for ax in axes:
        ax.set_facecolor("#0f1219")
        ax.tick_params(colors="#5a6380"); ax.xaxis.label.set_color("#5a6380")
        ax.yaxis.label.set_color("#5a6380")
        for sp in ax.spines.values(): sp.set_color("#1c2030")
        ax.grid(True, color="#161b28", linewidth=0.7)
    return fig, axes

def pole_plot(ax, poles, color, marker="x", label="", ms=10):
    for p in poles:
        ax.plot(p["re"], p["im"], marker, color=color, ms=ms, mew=2.5, label=label)
        if p["im"] != 0 and marker == "x":
            ax.plot(p["re"], -p["im"], marker, color=color, ms=ms, mew=2.5)
        label=""  # only first gets legend label

def make_pole_ax(ax, title="Poles"):
    ax.set_facecolor("#0f1219"); ax.set_title(title, color="#c8d2e8")
    ax.axhline(0, color="#5a6380", lw=0.8)
    ax.axvline(0, color="#5a6380", lw=0.8, ls="--")
    ax.fill_betweenx([-20,20], -20, 0, alpha=0.04, color="#4dde90")
    ax.set_xlabel("σ", color="#5a6380"); ax.set_ylabel("jω", color="#5a6380")
    ax.tick_params(colors="#5a6380")
    for sp in ax.spines.values(): sp.set_color("#1c2030")
    ax.grid(True, color="#161b28")

def mat_table(st_ctx, M, label, fmt=".4f"):
    arr = np.array(M)
    import pandas as pd
    df = pd.DataFrame(arr, columns=[f"col{i}" for i in range(arr.shape[1])],
                      index=[f"row{i}" for i in range(arr.shape[0])])
    st_ctx.markdown(f"**{label}**")
    st_ctx.dataframe(df.style.format(fmt), use_container_width=True)


# ═════════════════════════════════════════════════════════════════
#  RENDER
# ═════════════════════════════════════════════════════════════════
if data is None:
    st.info("Select an analysis in the sidebar.")
    st.stop()

st.header(ana_name)
mu_val = data.get("mu", 0)
stable = data.get("stable", True)

# ── PHASE PORTRAIT ────────────────────────────────────────────────
if ana_key == "phase":
    fig, ax = dark_fig(8, 7)
    colors_t = plt.cm.tab10(np.linspace(0, 1, len(data["trajectories"])))
    for traj, col in zip(data["trajectories"], colors_t):
        ax.plot(traj["x"], traj["y"], color=col, lw=1.5, alpha=0.85)
        ax.plot(traj["ic"][0], traj["ic"][1], "o", color=col, ms=5)
    for v in data["vf"]:
        ax.quiver(v["x"],v["y"],v["vx"],v["vy"],scale=28,width=0.003,alpha=0.2,color="#5a6380")
    if data["r_LC"]:
        r = data["r_LC"]
        th = np.array(data["theta"])
        ax.plot(r*np.cos(th), r*np.sin(th), "--", color=C["teal"], lw=2, label=f"LC r={r:.4f}")
        ax.plot(0,0,"rx",ms=10,mew=2,label="origin (unstable)")
    else:
        ax.plot(0,0,"+",color=C["blue"],ms=12,mew=2,label="origin (stable)")
    ax.set_xlim(-2.2,2.2); ax.set_ylim(-2.2,2.2)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(f"Phase Portrait  μ={mu_val}", color="#c8d2e8")
    ax.set_aspect("equal"); ax.legend(facecolor="#141720",labelcolor="#c8d2e8",fontsize=9)
    fig.tight_layout(); st.pyplot(fig); plt.close()

# ── TIME DOMAIN ───────────────────────────────────────────────────
elif ana_key == "time":
    t = np.array(data["t"])
    fig, axes = plt.subplots(4,1,figsize=(11,9),sharex=True)
    fig.patch.set_facecolor("#0f1219")
    lbls  = ["x(t)","y(t)","r(t)=|x,y|","z(t)"]
    sigs  = [data["x_nl"],data["y_nl"],data["r_nl"],data["z_nl"]]
    cols  = [C["teal"],C["blue"],C["green"],C["amber"]]
    for ax,lbl,sig,col in zip(axes,lbls,sigs,cols):
        ax.set_facecolor("#0f1219")
        for sp in ax.spines.values(): sp.set_color("#1c2030")
        ax.grid(True,color="#161b28"); ax.tick_params(colors="#5a6380")
        ax.plot(t, sig, color=col, lw=2, label=lbl)
        ax.plot(t, data["y_lin"], "--", color="#5a6380", lw=1.1, alpha=0.5, label="μ=0 linear")
        if data["r_LC"]:
            if lbl == "r(t)=|x,y|": ax.axhline(data["r_LC"],color=C["teal"],lw=1,ls=":",alpha=0.7)
            if lbl == "z(t)":        ax.axhline(mu_val-1, color=C["amber"],lw=1,ls=":",alpha=0.7)
        ax.set_ylabel(lbl,color="#c8d2e8",fontsize=9)
        ax.legend(facecolor="#141720",labelcolor="#c8d2e8",fontsize=8,loc="upper right")
    axes[-1].set_xlabel("t (s)",color="#5a6380")
    fig.suptitle(f"Time Domain — {data['mode']}  μ={mu_val}",color="#c8d2e8",y=1.01)
    fig.tight_layout(); st.pyplot(fig); plt.close()

# ── LINEARISATION ─────────────────────────────────────────────────
elif ana_key == "lin":
    c1, c2, c3 = st.columns(3)
    with c1:
        mat_table(st, data["Fs"], "Fs = ∂F/∂s  (diagonal)")
        mat_table(st, data["Gs"], "Gs = ∂G/∂s  (off-diagonal coupling)")
    with c2:
        mat_table(st, data["FsMinusGs"], "Fs − Gs")
        mat_table(st, data["A"], "A = M⁻¹·(Fs−Gs)")
    with c3:
        mat_table(st, data["B"], "B = M⁻¹·Fu")
        mat_table(st, data["C"], "C = Hs − Hα·Gs")
    st.info(f"Fα = Gα = I  (index-1 DAE) → A = M⁻¹(Fs−Gs)   ae = a(μ−1) = {data['ae']:.4f}")

# ── EIGENVALUES ────────────────────────────────────────────────────
elif ana_key == "eig":
    col1, col2 = st.columns([1,1])
    with col1:
        # Pole-zero plot
        fig, ax = plt.subplots(figsize=(5,5))
        make_pole_ax(ax, "Poles")
        poles = data["poles"]
        colors_p = [C["blue"],C["blue"],C["green"]]
        for pol, col in zip(poles, colors_p):
            ax.plot(pol["re"],pol["im"],"x",color=col,ms=10,mew=2.5)
            if pol["im"] != 0:
                ax.plot(pol["re"],-pol["im"],"x",color=col,ms=10,mew=2.5)
        fig.patch.set_facecolor("#0f1219")
        ax.set_xlim(min(p["re"] for p in poles)*1.8-0.5, 0.8)
        ax.set_ylim(-abs(poles[0]["im"])*3-0.2, abs(poles[0]["im"])*3+0.2)
        fig.tight_layout(); st.pyplot(fig); plt.close()
    with col2:
        # Metrics
        st.metric("ωn", f"{data['wn']:.6f} r/s")
        st.metric("ζ",  f"{data['zeta']:.6f}")
        st.metric("σ",  f"{data['sigma']:.6f}")
        st.metric("ωd", f"{data['wd']:.6f} r/s")
        st.metric("ωH", f"{data['wH']:.6f} r/s")
        if data["r_LC"]: st.metric("r_LC", f"{data['r_LC']:.6f}")
        if data["z_LC"]: st.metric("z_LC", f"{data['z_LC']:.6f}")
        st.success("Origin STABLE" if data["stable"] else "Origin UNSTABLE")

# ── TRANSFER FUNCTIONS & RESIDUES ─────────────────────────────────
elif ana_key == "tf":
    import pandas as pd
    st.subheader("Transfer Function Formulas")
    p_ = data["params"]
    st.latex(r"H_y(s) = \frac{" + f"{data['n0']:.4f}" + r"}{s^2 + " +
             f"{data['a1']:.4f}" + r"s + " + f"{data['a0']:.4f}" + r"}")
    st.latex(r"H_x(s) = \frac{" + f"{data['nx1']:.4f}" + r"s + " +
             f"{data['nx0']:.4f}" + r"}{s^2 + " +
             f"{data['a1']:.4f}" + r"s + " + f"{data['a0']:.4f}" + r"}")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("H_y(0)", f"{data['dc_y']:.6f}")
    c2.metric("H_x(0)", f"{data['dc_x']:.6f}")
    c3.metric("H_x zero", f"{data['zero_x']:.4f}" if data["zero_x"] else "—")
    c4.metric("‖H_y‖₂", f"{data['H2']:.6f}" if data["H2"] else "—")
    st.subheader("Residues")
    st.write(f"R₁ = {data['R1_re']:.6f} + j·{data['R1_im']:.6f}  "
             f"(purely imaginary: {abs(data['R1_re'])<1e-8})")
    st.subheader("Frequency Response Table")
    df = pd.DataFrame(data["table"])
    df.columns = ["ω","│H_y│","H_y dB","∠H_y°","│H_x│","H_x dB","∠H_x°"]
    st.dataframe(df.style.format({"ω":"{:.4f}","│H_y│":"{:.5f}","H_y dB":"{:.3f}",
        "∠H_y°":"{:.2f}","│H_x│":"{:.5f}","H_x dB":"{:.3f}","∠H_x°":"{:.2f}"}),
        use_container_width=True)

# ── BODE ──────────────────────────────────────────────────────────
elif ana_key == "bode":
    w = np.array(data["w"])
    fig, (ax1,ax2) = dark_fig2(11,7)
    ax1.semilogx(w, data["db_ref"], "--", color="#5a6380", lw=1.2, alpha=0.5, label="μ=0 ref")
    ax1.semilogx(w, data["db_y"],   "-",  color=C["blue"],  lw=2,   label=f"|H_y| μ={mu_val}")
    ax1.semilogx(w, data["db_x"],  "--",  color=C["teal"],  lw=2,   label=f"|H_x| μ={mu_val}")
    ax1.axvline(data["wn"], color=C["amber"], lw=1.2, ls=":", alpha=0.7, label=f"ωn={data['wn']:.3f}")
    ax1.set_ylabel("Magnitude (dB)"); ax1.legend(facecolor="#141720",labelcolor="#c8d2e8",fontsize=9)
    ax2.semilogx(w, data["ph_y"],  "-",  color=C["amber"],  lw=2, label="∠H_y")
    ax2.semilogx(w, data["ph_x"], "--",  color=C["orange"], lw=2, label="∠H_x")
    ax2.set_ylabel("Phase (°)"); ax2.set_xlabel("ω (rad/s)")
    ax2.legend(facecolor="#141720",labelcolor="#c8d2e8",fontsize=9)
    fig.suptitle(f"Bode Plot  μ={mu_val}", color="#c8d2e8")
    fig.tight_layout(); st.pyplot(fig); plt.close()

# ── NYQUIST ───────────────────────────────────────────────────────
elif ana_key == "nyq":
    fig, ax = dark_fig(8,8)
    # μ=0 reference
    ax.plot(data["H0_re"], data["H0_im"],  "--", color="#5a6380", lw=1.1, alpha=0.4, label="H_y μ=0")
    ax.plot(data["H0_re"], [-v for v in data["H0_im"]], "--", color="#5a6380", lw=1.1, alpha=0.3)
    # H_y
    ax.plot(data["Hy_re"], data["Hy_im"],  "-",  color=C["blue"], lw=2, label=f"H_y μ={mu_val}")
    ax.plot(data["Hy_re"], [-v for v in data["Hy_im"]], "--", color=C["blue"], lw=1.5, alpha=0.55)
    # H_x
    ax.plot(data["Hx_re"], data["Hx_im"],  "-",  color=C["teal"], lw=2, label=f"H_x μ={mu_val}")
    ax.plot(data["Hx_re"], [-v for v in data["Hx_im"]], "--", color=C["teal"], lw=1.5, alpha=0.55)
    # Critical point and DC dots
    ax.plot(-1,0,"rx",ms=12,mew=2.5,label="−1")
    ax.plot(data["dc_y"],0,"o",color=C["blue"],ms=7)
    ax.plot(data["dc_x"],0,"o",color=C["teal"],ms=6)
    ax.axhline(0,color="#5a6380",lw=0.6); ax.axvline(0,color="#5a6380",lw=0.6,ls="--")
    ax.set_xlabel("Re H(jω)"); ax.set_ylabel("Im H(jω)")
    ax.set_title(f"Nyquist  μ={mu_val}",color="#c8d2e8")
    ax.set_aspect("equal"); ax.legend(facecolor="#141720",labelcolor="#c8d2e8",fontsize=9)
    fig.tight_layout(); st.pyplot(fig); plt.close()

# ── CONTROLLABILITY / OBSERVABILITY ──────────────────────────────
elif ana_key == "ctrl":
    c1,c2 = st.columns(2)
    with c1:
        mat_table(st, data["Mc"], "Mc = [B | AB | A²B]")
        col_a, col_b = st.columns(2)
        col_a.metric("rank(Mc)", f"{data['rank_Mc']} / 3")
        col_b.metric("rank PBH ctrl", f"{data['rank_PBH_c']} / 3")
        if data["rank_Mc"] < 3:
            st.error("z-state uncontrollable (all μ) — B[z-row]=0")
    with c2:
        mat_table(st, data["Oc"], "Oc = [C; CA; CA²]  (y-output)")
        col_a, col_b = st.columns(2)
        col_a.metric("rank(Oc)", f"{data['rank_Oc']} / 3")
        col_b.metric("rank PBH obs", f"{data['rank_PBH_o']} / 3")
        if data["rank_Oc"] < 3:
            st.warning("z-state unobservable (μ=0 → set μ>0 to observe z)")
        else:
            st.success("z-state observable (μ>0)")

# ── GRAMIANS ──────────────────────────────────────────────────────
elif ana_key == "gram":
    if not data.get("stable"):
        st.error("Origin unstable (μ>1) — Gramians are undefined. Set μ < 1.")
    else:
        c1,c2 = st.columns(2)
        with c1:
            mat_table(st, data["Wc"], "Wc  (controllability)")
            st.caption("Solves  A·Wc + Wc·Aᵀ + B·Bᵀ = 0")
        with c2:
            mat_table(st, data["Wo"], "Wo  (observability)")
            st.caption("Solves  Aᵀ·Wo + Wo·A + Cᵀ·C = 0")
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("‖H‖₂ via Wo",      f"{data['H2_Wo']:.8f}")
        c2.metric("‖H‖₂ via Wc",      f"{data['H2_Wc']:.8f}")
        c3.metric("‖H‖₂ Parseval",    f"{data['H2_parseval']:.8f}" if data["H2_parseval"] else "—")
        c4.metric("Max HSV",           f"{data['hsv_max']:.6f}")
        st.metric("Min energy → [1,0,0]", f"{data['E_x']:.6f}")
        st.metric("Min energy → [0,1,0]", f"{data['E_y']:.6f}")

# ── BIFURCATION ───────────────────────────────────────────────────
elif ana_key == "bifurc":
    fig, ax = dark_fig(10,5)
    mu_arr  = np.array(data["mu"])
    r_a = np.array(data["r_anal"])
    r_n = np.array(data["r_num"])
    ax.fill_between(mu_arr[mu_arr<=1], 0, 1.2, alpha=0.06, color="#5b9cf6")
    ax.fill_between(mu_arr[mu_arr>=1], 0, 1.2, alpha=0.05, color="#3dd4c8")
    ax.axvline(1, color=C["amber"], lw=1.8, ls="--", label="Hopf μ=1")
    ax.plot(mu_arr[mu_arr<=1], np.zeros(sum(mu_arr<=1)), color=C["blue"], lw=2.5, label="r=0 stable")
    ax.plot(mu_arr[mu_arr>=1], np.zeros(sum(mu_arr>=1)), "--", color=C["red"], lw=2, label="r=0 unstable")
    ax.plot(mu_arr, r_a, color=C["teal"], lw=2.5, label="analytical √((μ-1)/μ)")
    ax.plot(mu_arr, r_n, "--", color=C["green"], lw=2, label="numerical")
    if data["mu_cur"] > 0:
        r_cur = np.interp(data["mu_cur"], mu_arr, r_n)
        ax.plot(data["mu_cur"], r_cur, "o", color=C["orange"], ms=9, label=f"μ={data['mu_cur']:.2f}")
    ax.set_xlabel("μ"); ax.set_ylabel("r∞")
    ax.set_title("Bifurcation Diagram", color="#c8d2e8")
    ax.legend(facecolor="#141720",labelcolor="#c8d2e8",fontsize=9)
    fig.tight_layout(); st.pyplot(fig); plt.close()

# ── POLE PLACEMENT ────────────────────────────────────────────────
elif ana_key == "pp":
    c1,c2 = st.columns([1,2])
    with c1:
        st.metric("K₁", f"{data['K'][0]:.4f}")
        st.metric("K₂", f"{data['K'][1]:.4f}")
        st.metric("N",  f"{data['N']:.4f}")
        st.metric("α₁", f"{data['al1']:.4f}")
        st.metric("α₀", f"{data['al0']:.4f}")
    with c2:
        fig, ax = plt.subplots(figsize=(5,5))
        make_pole_ax(ax,"OL vs CL Poles")
        pole_plot(ax, data["ol_poles"], C["blue"], "x", "OL")
        pole_plot(ax, data["cl_poles"], C["orange"], "o", "CL (PP)")
        ax.legend(facecolor="#141720",labelcolor="#c8d2e8",fontsize=9)
        fig.patch.set_facecolor("#0f1219"); fig.tight_layout(); st.pyplot(fig); plt.close()

# ── LQR ──────────────────────────────────────────────────────────
elif ana_key == "lqr":
    c1,c2 = st.columns([1,2])
    with c1:
        mat_table(st, data["P_mat"], "CARE solution P")
        st.metric("K₁", f"{data['K'][0]:.4f}")
        st.metric("K₂", f"{data['K'][1]:.4f}")
        st.metric("J* (x₀=[1,0])", f"{data['J0']:.6f}")
    with c2:
        fig, ax = plt.subplots(figsize=(5,5))
        make_pole_ax(ax,"OL vs CL Poles")
        pole_plot(ax, data["ol_poles"], C["blue"],  "x", "OL")
        pole_plot(ax, data["cl_poles"], C["green"], "o", "CL (LQR)")
        ax.legend(facecolor="#141720",labelcolor="#c8d2e8",fontsize=9)
        fig.patch.set_facecolor("#0f1219"); fig.tight_layout(); st.pyplot(fig); plt.close()

# ── LUENBERGER ────────────────────────────────────────────────────
elif ana_key == "luenb":
    c1,c2 = st.columns([1,2])
    with c1:
        st.write("**L_y  (from y-output)**")
        st.write(f"l₁={data['L_y'][0]:.4f},  l₂={data['L_y'][1]:.4f}")
        st.write("**L_x  (from x-output)**")
        st.write(f"l₁={data['L_x'][0]:.4f},  l₂={data['L_x'][1]:.4f}")
        st.metric("z-observer gain lz", f"{data['lz']:.4f}")
    with c2:
        fig, ax = plt.subplots(figsize=(5,5))
        make_pole_ax(ax,"OL vs Observer Poles")
        pole_plot(ax, data["ol_poles"], C["blue"],   "x", "OL")
        pole_plot(ax, data["obs_poles_y"], C["purple"],"o", "Obs-y")
        pole_plot(ax, data["obs_poles_x"], C["orange"],"s", "Obs-x")
        ax.legend(facecolor="#141720",labelcolor="#c8d2e8",fontsize=9)
        fig.patch.set_facecolor("#0f1219"); fig.tight_layout(); st.pyplot(fig); plt.close()

# ── KALMAN ────────────────────────────────────────────────────────
elif ana_key == "kf":
    c1,c2 = st.columns([1,2])
    with c1:
        mat_table(st, data["S"], "Error covariance S")
        st.metric("L₁", f"{data['L'][0]:.4f}")
        st.metric("L₂", f"{data['L'][1]:.4f}")
        st.metric("σ_x", f"{data['sigma_x']:.6f}")
        st.metric("σ_y", f"{data['sigma_y']:.6f}")
        if data["H2"]: st.metric("‖H_y‖₂", f"{data['H2']:.6f}")
    with c2:
        fig, ax = plt.subplots(figsize=(5,5))
        make_pole_ax(ax,"OL vs KF Poles")
        pole_plot(ax, data["ol_poles"],  C["blue"],   "x", "OL")
        pole_plot(ax, data["obs_poles"], C["purple"], "o", "KF")
        ax.legend(facecolor="#141720",labelcolor="#c8d2e8",fontsize=9)
        fig.patch.set_facecolor("#0f1219"); fig.tight_layout(); st.pyplot(fig); plt.close()

# ── LQG ──────────────────────────────────────────────────────────
elif ana_key == "lqg":
    c1,c2 = st.columns([1,2])
    with c1:
        st.write(f"**K = [{data['K'][0]:.4f},  {data['K'][1]:.4f}]**")
        st.write(f"**L = [{data['L'][0]:.4f},  {data['L'][1]:.4f}]**")
        st.metric("Ctrl ωn", f"{data['wn_ctrl']:.4f} r/s")
        st.metric("Obs ωn",  f"{data['wn_obs']:.4f} r/s")
        ratio = data["ratio"]
        col = "green" if ratio>=3 else "orange"
        st.markdown(f"**Speed ratio**: :{col}[{ratio:.2f}×] "
                    f"{'✓' if ratio>=3 else '↑ obs too slow'}")
        if mu_val > 1:
            st.error("μ>1: separation does NOT hold exactly")
        else:
            st.success("μ<1: separation principle holds")
    with c2:
        fig, ax = plt.subplots(figsize=(5,5))
        make_pole_ax(ax,"All LQG Poles")
        pole_plot(ax, data["ol_poles"],   C["blue"],   "x", "OL")
        pole_plot(ax, data["ctrl_poles"], C["green"],  "o", "Ctrl")
        pole_plot(ax, data["obs_poles"],  C["purple"], "s", "Obs/KF")
        ax.legend(facecolor="#141720",labelcolor="#c8d2e8",fontsize=9)
        fig.patch.set_facecolor("#0f1219"); fig.tight_layout(); st.pyplot(fig); plt.close()

# ── STABILITY / ROOT LOCUS ────────────────────────────────────────
elif ana_key == "stab":
    fig, ax = dark_fig(9,7)
    ax.fill_betweenx([-10,10],-10,0,alpha=0.04,color="#4dde90")
    ax.axvline(0,color="#5a6380",lw=0.8,ls="--")
    ax.axhline(0,color="#5a6380",lw=0.6)

    K_vals = data["K_vals"]
    upper  = [(p["re"], p["im"]) if p else (None,None) for p in data["upper"]]
    lower  = [(p["re"], p["im"]) if p else (None,None) for p in data["lower"]]
    r_u = [v[0] for v in upper if v[0] is not None]
    i_u = [v[1] for v in upper if v[1] is not None]
    r_l = [v[0] for v in lower if v[0] is not None]
    i_l = [v[1] for v in lower if v[1] is not None]
    if r_u: ax.plot(r_u, i_u, color=C["teal"], lw=2, label="Root locus")
    if r_l: ax.plot(r_l, i_l, color=C["teal"], lw=2)
    # OL poles
    pole_plot(ax, data["ol_poles"], C["blue"], "x", "OL poles")
    ax.set_xlabel("σ"); ax.set_ylabel("jω")
    ax.set_title(f"Root Locus  K: 0→{K_vals[-1]:.0f}  μ={mu_val}",color="#c8d2e8")
    ax.legend(facecolor="#141720",labelcolor="#c8d2e8",fontsize=9)
    if data["ol_poles"]:
        re_vals = [p["re"] for p in data["ol_poles"]]
        ax.set_xlim(min(re_vals)*2-0.5, 0.8)
    fig.tight_layout(); st.pyplot(fig); plt.close()

    c1,c2,c3 = st.columns(3)
    c1.metric("Gain Margin K_crit", f"{data['Kcrit']:.4f}" if data["Kcrit"] else "∞")
    c2.metric("Phase Margin (K=1)", f"{data['PM']:.2f}°")
    c3.metric("ω_gc", f"{data['w_gc']:.4f} r/s")
