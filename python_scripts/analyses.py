"""
analyses.py  --  compute_*() functions for every analysis tab.

Each function takes a params dict and returns a pure-Python / numpy dict
that is JSON-serialisable (lists, floats, strings — no numpy arrays at top level).
Import this module from the Streamlit app OR from individual scripts.

Helper: save_result(data, path)  --  write JSON  (numpy arrays → lists)
        load_result(path)        --  load JSON
"""

import json, os
import numpy as np
from scipy.linalg import solve_continuous_are, solve_continuous_lyapunov as lyap
from model import P, simulate, linearise, ode


# ── Serialisation helpers ─────────────────────────────────────────

def _to_py(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, complex):
        return {"re": float(obj.real), "im": float(obj.imag)}
    if isinstance(obj, dict):
        return {k: _to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_py(v) for v in obj]
    return obj

def save_result(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(_to_py(data), f, indent=2)

def load_result(path):
    with open(path) as f:
        return json.load(f)


# ── Shared math ────────────────────────────────────────────────────

def tf_coeffs(p):
    a, b, c, d, e, f, mu = p["a"],p["b"],p["c"],p["d"],p["e"],p["f"],p["mu"]
    ae  = a * (mu - 1)
    n0  = -b / (d * f)
    a1  = -ae * (d + f) / (d * f)
    a0  = (ae**2 + b**2) / (d * f)
    nx1 = 1.0 / f
    nx0 = -ae / (d * f)
    return n0, a1, a0, nx1, nx0

def Hjw(w, n0, a1, a0):
    D = (a0 - w**2) + 1j * a1 * w
    return n0 / D if abs(D) > 1e-30 else 0j

def Hxjw(w, nx0, nx1, a1, a0):
    D = (a0 - w**2) + 1j * a1 * w
    return (nx0 + 1j*w*nx1) / D if abs(D) > 1e-30 else 0j


# ── 02 Phase Portrait ──────────────────────────────────────────────

def compute_phase_portrait(p, n_steps=500, dt=0.05):
    ICs = [[0.15,0,0],[0,0.3,0],[0.5,0.2,0],[0.7,0,0],
           [1.4,0,0],[0,1.5,0],[1.1,0.8,0],[1.8,-0.3,0]]
    mu = p["mu"]

    trajectories = []
    for s0 in ICs:
        t, traj = simulate(np.array(s0, float), lambda t: 0, p, dt, n_steps)
        trajectories.append({"x": traj[:,0].tolist(), "y": traj[:,1].tolist(),
                              "z": traj[:,2].tolist(), "ic": s0[:2]})

    # Vector field (coarse grid)
    xs = np.linspace(-2, 2, 15)
    a_, b_, d_, f_ = p["a"], p["b"], p["d"], p["f"]
    vf = []
    for xi in xs:
        for yi in xs:
            r2 = xi*xi + yi*yi
            vx = (-a_*xi + mu*a_*(1-r2)*xi + b_*yi) / f_
            vy = (-b_*xi - a_*yi + mu*a_*(1-r2)*yi) / d_
            nm = np.hypot(vx, vy) + 1e-9
            vf.append({"x":float(xi),"y":float(yi),"vx":float(vx/nm),"vy":float(vy/nm)})

    r_LC = float(np.sqrt((mu-1)/mu)) if mu > 1 else None
    theta = np.linspace(0, 2*np.pi, 200).tolist()

    return {"trajectories": trajectories, "vf": vf, "r_LC": r_LC,
            "theta": theta, "mu": mu, "params": p}


# ── 03 Time Domain ─────────────────────────────────────────────────

def compute_time_domain(p, mode="free", dt=0.05, steps=500):
    if mode == "free":
        s0 = np.array([1.0, 0.0, 0.5])
        u_fn = lambda t: 0.0
    elif mode == "step":
        s0 = np.zeros(3)
        u_fn = lambda t: 1.0
    else:
        s0 = np.array([1/p["f"], 0.0, 0.0])
        u_fn = lambda t: 0.0

    t, nl  = simulate(s0.copy(), u_fn, p,               dt, steps)
    _,  lin = simulate(s0.copy(), u_fn, {**p, "mu":0.0}, dt, steps)

    mu = p["mu"]
    r_LC = float(np.sqrt((mu-1)/mu)) if mu > 1 else None
    return {
        "t":     t.tolist(),
        "x_nl":  nl[:,0].tolist(),  "y_nl":  nl[:,1].tolist(),
        "z_nl":  nl[:,2].tolist(),  "r_nl":  np.sqrt(nl[:,0]**2+nl[:,1]**2).tolist(),
        "y_lin": lin[:,1].tolist(),
        "r_LC":  r_LC, "mode": mode, "mu": mu, "params": p,
    }


# ── 04 Linearisation ──────────────────────────────────────────────

def compute_linearisation(p):
    a, b, c, d, e, f, mu = p["a"],p["b"],p["c"],p["d"],p["e"],p["f"],p["mu"]
    ae = a*(mu-1)
    M   = np.diag([f, d, e])
    Fs  = np.array([[ae,0,0],[0,ae,0],[0,0,-c]])
    Fa  = np.eye(3)
    Gs  = np.array([[0,-b,0],[b,0,0],[0,0,0]])
    Ga  = np.eye(3)
    Fu  = np.array([[1.0],[0],[0]])
    FmG = Fs - Gs
    A, B, C = linearise(p)
    return {
        "M":Fs.tolist(), "Fs":Fs.tolist(), "Gs":Gs.tolist(),
        "Fa":Fa.tolist(), "Ga":Ga.tolist(), "Fu":Fu.tolist(),
        "FsMinusGs": FmG.tolist(),
        "A": A.tolist(), "B": B.tolist(), "C": C.tolist(),
        "ae": float(ae), "mu": mu, "params": p,
    }


# ── 05 Eigenvalues ────────────────────────────────────────────────

def compute_eigenvalues(p):
    a, b, c, d, e, f, mu = p["a"],p["b"],p["c"],p["d"],p["e"],p["f"],p["mu"]
    ae = a*(mu-1)
    a1 = -ae*(d+f)/(d*f); a0 = (ae**2+b**2)/(d*f)
    disc = a1**2-4*a0
    sigma = -a1/2
    wd    = np.sqrt(-disc)/2 if disc < 0 else 0.0
    wn    = np.sqrt(abs(a0))
    zeta  = a1/(2*wn) if wn > 1e-12 else 0.0
    lam3  = -c/e
    wH    = b/np.sqrt(d*f)

    # Eigenvectors
    A, _, _ = linearise(p)
    A2 = A[:2,:2]
    evals, evecs = np.linalg.eig(A2)
    idx = np.argsort(evals.imag)[::-1]
    evals, evecs = evals[idx], evecs[:,idx]

    poles = [{"re":float(evals[0].real),"im":float(evals[0].imag)},
             {"re":float(evals[1].real),"im":float(evals[1].imag)},
             {"re":float(lam3),"im":0.0}]

    r_LC = float(np.sqrt((mu-1)/mu)) if mu > 1 else None
    z_LC = float(mu-1) if mu > 1 else None

    return {"a1":float(a1),"a0":float(a0),"disc":float(disc),
            "sigma":float(sigma),"wd":float(wd),"wn":float(wn),
            "zeta":float(zeta),"lam3":float(lam3),"wH":float(wH),
            "poles":poles,"r_LC":r_LC,"z_LC":z_LC,
            "stable":bool(sigma<0),"mu":mu,"params":p}


# ── 06 Transfer functions & residues ─────────────────────────────

def compute_tf_residues(p):
    a, b, c, d, e, f, mu = p["a"],p["b"],p["c"],p["d"],p["e"],p["f"],p["mu"]
    n0, a1, a0, nx1, nx0 = tf_coeffs(p)
    dc_y = float(n0/a0) if abs(a0)>1e-12 else 0.0
    dc_x = float(nx0/a0) if abs(a0)>1e-12 else 0.0
    zero_x = float(-nx0/nx1) if abs(nx1)>1e-12 else None
    H2 = float(np.sqrt(max(0,n0**2/(2*a1*a0)))) if a1>0 and a0>0 else None

    disc = a1**2-4*a0
    R1_re, R1_im = 0.0, 0.0
    if disc < 0:
        wd = np.sqrt(-disc)/2
        A, B, C = linearise(p)
        evals, evecs = np.linalg.eig(A[:2,:2])
        idx = np.argsort(evals.imag)[::-1]
        evecs = evecs[:,idx]
        w1H = np.linalg.inv(evecs)[0,:]
        R1 = (C[0,:2]@evecs[:,0]) * (w1H@B[:2,0])
        R1_re, R1_im = float(R1.real), float(R1.imag)

    # Frequency table
    wn = float(np.sqrt(abs(a0)))
    freqs = [0.01, 0.1, 0.25, 0.5, wn, 1.0, 2.0, 5.0, 10.0]
    table = []
    for w in freqs:
        hy = Hjw(w,n0,a1,a0); hx = Hxjw(w,nx0,nx1,a1,a0)
        table.append({"w":float(w), "mag_y":float(abs(hy)),
                      "db_y":float(20*np.log10(abs(hy)+1e-15)),
                      "ph_y":float(np.angle(hy)*180/np.pi),
                      "mag_x":float(abs(hx)),
                      "db_x":float(20*np.log10(abs(hx)+1e-15)),
                      "ph_x":float(np.angle(hx)*180/np.pi)})
    return {"n0":float(n0),"a1":float(a1),"a0":float(a0),
            "nx1":float(nx1),"nx0":float(nx0),
            "dc_y":dc_y,"dc_x":dc_x,"zero_x":zero_x,"H2":H2,
            "R1_re":R1_re,"R1_im":R1_im,"table":table,"mu":mu,"params":p}


# ── 07 Bode ───────────────────────────────────────────────────────

def compute_bode(p, N=400):
    n0, a1, a0, nx1, nx0 = tf_coeffs(p)
    n0_lin, a1_lin, a0_lin, nx1_lin, nx0_lin = tf_coeffs({**p,"mu":0})
    w = np.logspace(-2, 2, N)
    Hy  = np.array([Hjw(wi,n0,a1,a0) for wi in w])
    Hx  = np.array([Hxjw(wi,nx0,nx1,a1,a0) for wi in w])
    Hy0 = np.array([Hjw(wi,n0_lin,a1_lin,a0_lin) for wi in w])
    wn  = float(np.sqrt(abs(a0)))
    return {"w":w.tolist(),
            "db_y":  (20*np.log10(np.abs(Hy)+1e-15)).tolist(),
            "ph_y":  (np.angle(Hy)*180/np.pi).tolist(),
            "db_x":  (20*np.log10(np.abs(Hx)+1e-15)).tolist(),
            "ph_x":  (np.angle(Hx)*180/np.pi).tolist(),
            "db_ref":(20*np.log10(np.abs(Hy0)+1e-15)).tolist(),
            "wn":wn, "mu":p["mu"], "params":p}


# ── 08 Nyquist ────────────────────────────────────────────────────

def compute_nyquist(p, N=500):
    n0, a1, a0, nx1, nx0 = tf_coeffs(p)
    n0_0, a1_0, a0_0, nx1_0, nx0_0 = tf_coeffs({**p,"mu":0})
    t  = np.linspace(0, np.pi/2*0.9999, N)
    w  = np.tan(t)
    Hy = np.array([Hjw(wi,n0,a1,a0) for wi in w])
    Hx = np.array([Hxjw(wi,nx0,nx1,a1,a0) for wi in w])
    H0 = np.array([Hjw(wi,n0_0,a1_0,a0_0) for wi in w])
    dc_y = float(n0/a0) if abs(a0)>1e-12 else 0
    dc_x = float(nx0/a0) if abs(a0)>1e-12 else 0
    return {"Hy_re":Hy.real.tolist(),"Hy_im":Hy.imag.tolist(),
            "Hx_re":Hx.real.tolist(),"Hx_im":Hx.imag.tolist(),
            "H0_re":H0.real.tolist(),"H0_im":H0.imag.tolist(),
            "dc_y":dc_y,"dc_x":dc_x,"mu":p["mu"],"params":p}


# ── 09 Controllability / Observability ────────────────────────────

def compute_ctrl_obs(p):
    A, B, C = linearise(p)
    n = A.shape[0]
    Mc = np.hstack([np.linalg.matrix_power(A,k)@B for k in range(n)])
    C_y = C[[0],:]
    Oc  = np.vstack([C_y@np.linalg.matrix_power(A,k) for k in range(n)])
    lam3 = -p["c"]/p["e"]
    PBH_c = np.hstack([lam3*np.eye(n)-A, B])
    PBH_o = np.vstack([lam3*np.eye(n)-A, C_y])
    return {"Mc":Mc.tolist(),"Oc":Oc.tolist(),
            "rank_Mc":int(np.linalg.matrix_rank(Mc,tol=1e-10)),
            "rank_Oc":int(np.linalg.matrix_rank(Oc,tol=1e-10)),
            "rank_PBH_c":int(np.linalg.matrix_rank(PBH_c,tol=1e-10)),
            "rank_PBH_o":int(np.linalg.matrix_rank(PBH_o,tol=1e-10)),
            "lam3":float(lam3),"mu":p["mu"],"params":p}


# ── 10 Gramians ───────────────────────────────────────────────────

def compute_gramians(p):
    A, B, C = linearise(p)
    eigs = np.linalg.eigvals(A)
    if any(e.real >= 0 for e in eigs):
        return {"stable":False,"mu":p["mu"],"params":p}
    C_y = C[[0],:]
    Wc = lyap(A,   -B@B.T)
    Wo = lyap(A.T, -C_y.T@C_y)
    H2_Wo = float(np.sqrt(max(0,(B.T@Wo@B)[0,0])))
    H2_Wc = float(np.sqrt(max(0,(C_y@Wc@C_y.T)[0,0])))
    n0,a1,a0,_,_ = tf_coeffs(p)
    H2_p = float(np.sqrt(max(0,n0**2/(2*a1*a0)))) if a1>0 and a0>0 else None
    hsv = float(np.sqrt(np.abs(np.linalg.eigvals(Wc@Wo))).max())
    Wc_inv = np.linalg.pinv(Wc)
    E1 = float(np.array([1,0,0])@Wc_inv@np.array([1,0,0]))
    E2 = float(np.array([0,1,0])@Wc_inv@np.array([0,1,0]))
    return {"Wc":Wc.tolist(),"Wo":Wo.tolist(),"H2_Wo":H2_Wo,
            "H2_Wc":H2_Wc,"H2_parseval":H2_p,"hsv_max":hsv,
            "E_x":E1,"E_y":E2,"stable":True,"mu":p["mu"],"params":p}


# ── 11 Bifurcation ────────────────────────────────────────────────

def compute_bifurcation(p, n_mu=61):
    mu_vals = np.linspace(0, 4, n_mu)
    with np.errstate(invalid="ignore", divide="ignore"):
        r_anal = np.where(mu_vals>1, np.sqrt((mu_vals-1)/mu_vals), 0.0)
    r_num = []
    for mu in mu_vals:
        pp = {**p, "mu":float(mu)}
        t, traj = simulate(np.array([0.5,0,0.]),lambda t:0, pp, 0.1, 400)
        r_num.append(float(np.sqrt(traj[-30:,0]**2+traj[-30:,1]**2).mean()))
    return {"mu":mu_vals.tolist(),"r_anal":r_anal.tolist(),
            "r_num":r_num,"mu_cur":float(p["mu"]),"params":p}


# ── 12 Pole Placement ─────────────────────────────────────────────

def compute_pole_placement(p, sigma_des=-2.0, omega_des=2.0):
    A, B, _ = linearise(p)
    A2 = A[:2,:2]; B2 = B[:2,0]
    al1 = -2*sigma_des; al0 = sigma_des**2+omega_des**2
    Mc  = np.column_stack([B2, A2@B2])
    A2sq = A2@A2
    pA2  = A2sq + al1*A2 + al0*np.eye(2)
    K    = np.array([0.,1.]) @ np.linalg.inv(Mc) @ pA2
    Acl  = A2 - np.outer(B2, K)
    cl_p = np.linalg.eigvals(Acl)
    det  = Acl[0,0]*Acl[1,1]-Acl[0,1]*Acl[1,0]
    AclInvB = np.array([(Acl[1,1]*B2[0]-Acl[0,1]*B2[1])/det,
                        (-Acl[1,0]*B2[0]+Acl[0,0]*B2[1])/det])
    N = -1/AclInvB[1] if abs(AclInvB[1])>1e-12 else 0.0
    ol_p = np.linalg.eigvals(A2)
    return {"K":K.tolist(),"N":float(N),
            "cl_poles":[{"re":float(e.real),"im":float(e.imag)} for e in cl_p],
            "ol_poles":[{"re":float(e.real),"im":float(e.imag)} for e in ol_p],
            "sigma_des":sigma_des,"omega_des":omega_des,
            "al1":float(al1),"al0":float(al0),"mu":p["mu"],"params":p}


# ── 13 LQR ───────────────────────────────────────────────────────

def compute_lqr(p, Q_scale=1.0, R_scale=1.0):
    A, B, _ = linearise(p)
    A2 = A[:2,:2]; B2 = B[:2,:]
    Q = Q_scale*np.eye(2); R = R_scale*np.array([[1.]])
    P_mat = solve_continuous_are(A2, B2, Q, R)
    K = np.linalg.solve(R, B2.T@P_mat).flatten()
    Acl = A2 - B2@K.reshape(1,-1)
    cl_p = np.linalg.eigvals(Acl)
    ol_p = np.linalg.eigvals(A2)
    J0 = float(np.array([1.,0.])@P_mat@np.array([1.,0.]))
    return {"P_mat":P_mat.tolist(),"K":K.tolist(),
            "cl_poles":[{"re":float(e.real),"im":float(e.imag)} for e in cl_p],
            "ol_poles":[{"re":float(e.real),"im":float(e.imag)} for e in ol_p],
            "J0":J0,"Q_scale":Q_scale,"R_scale":R_scale,"mu":p["mu"],"params":p}


# ── 14 Luenberger ────────────────────────────────────────────────

def compute_luenberger(p, sigma_obs=-4.0, omega_obs=4.0):
    A, B, C = linearise(p)
    A2 = A[:2,:2]; C_y = C[0,:2]; C_x = C[2,:2]
    al1 = -2*sigma_obs; al0 = sigma_obs**2+omega_obs**2
    def ack_obs(A2, Cv):
        At = A2.T; Ct = Cv.reshape(-1,1)
        Mo = np.column_stack([Ct, At@Ct])
        At2 = At@At
        pAt = At2 + al1*At + al0*np.eye(2)
        return (pAt @ np.linalg.inv(Mo) @ np.array([0.,1.]))
    L_y = ack_obs(A2, C_y)
    L_x = ack_obs(A2, C_x)
    obs_y = np.linalg.eigvals(A2 - np.outer(L_y, C_y))
    obs_x = np.linalg.eigvals(A2 - np.outer(L_x, C_x))
    lam3 = -p["c"]/p["e"]
    lz = (sigma_obs-1) - lam3
    ol_p = np.linalg.eigvals(A2)
    return {"L_y":L_y.tolist(),"L_x":L_x.tolist(),
            "obs_poles_y":[{"re":float(e.real),"im":float(e.imag)} for e in obs_y],
            "obs_poles_x":[{"re":float(e.real),"im":float(e.imag)} for e in obs_x],
            "ol_poles":[{"re":float(e.real),"im":float(e.imag)} for e in ol_p],
            "lz":float(lz),"lam3":float(lam3),
            "sigma_obs":sigma_obs,"omega_obs":omega_obs,"mu":p["mu"],"params":p}


# ── 15 Kalman Filter ─────────────────────────────────────────────

def compute_kalman(p, Qn=1.0, Rn=1.0):
    A, B, C = linearise(p)
    A2 = A[:2,:2]; C_y = C[0,:2].reshape(1,-1)
    S  = solve_continuous_are(A2.T, C_y.T, Qn*np.eye(2), Rn*np.array([[1.]]))
    L  = (S@C_y.T)/Rn
    Ao = A2 - L@C_y
    ob_p = np.linalg.eigvals(Ao)
    ol_p = np.linalg.eigvals(A2)
    lam3 = -p["c"]/p["e"]
    Sz = Qn/(2*abs(lam3)); lzKF = Sz/(Sz+Rn)
    n0,a1,a0,_,_ = tf_coeffs(p)
    H2 = float(np.sqrt(max(0,n0**2/(2*a1*a0)))) if a1>0 and a0>0 else None
    return {"S":S.tolist(),"L":L.flatten().tolist(),
            "obs_poles":[{"re":float(e.real),"im":float(e.imag)} for e in ob_p],
            "ol_poles":[{"re":float(e.real),"im":float(e.imag)} for e in ol_p],
            "sigma_x":float(np.sqrt(max(0,S[0,0]))),
            "sigma_y":float(np.sqrt(max(0,S[1,1]))),
            "lzKF":float(lzKF),"H2":H2,"Qn":Qn,"Rn":Rn,"mu":p["mu"],"params":p}


# ── 16 LQG ────────────────────────────────────────────────────────

def compute_lqg(p, Q_sc=1.0, R_sc=1.0, Qn=1.0, Rn=1.0):
    A, B, C = linearise(p)
    A2=A[:2,:2]; B2=B[:2,:]; C_y=C[0,:2].reshape(1,-1)
    P_mat = solve_continuous_are(A2, B2, Q_sc*np.eye(2), R_sc*np.array([[1.]]))
    K = np.linalg.solve(R_sc*np.array([[1.]]), B2.T@P_mat).flatten()
    S = solve_continuous_are(A2.T, C_y.T, Qn*np.eye(2), Rn*np.array([[1.]]))
    L = (S@C_y.T)/Rn
    Acl = A2 - B2@K.reshape(1,-1); Ao = A2 - L@C_y
    ctrl_p = np.linalg.eigvals(Acl); obs_p = np.linalg.eigvals(Ao)
    ol_p   = np.linalg.eigvals(A2)
    all_p  = np.concatenate([ctrl_p, obs_p])
    wn_ctrl= float(abs(ctrl_p[0])); wn_obs = float(abs(obs_p[0]))
    return {"K":K.tolist(),"L":L.flatten().tolist(),
            "ctrl_poles":[{"re":float(e.real),"im":float(e.imag)} for e in ctrl_p],
            "obs_poles": [{"re":float(e.real),"im":float(e.imag)} for e in obs_p],
            "ol_poles":  [{"re":float(e.real),"im":float(e.imag)} for e in ol_p],
            "wn_ctrl":wn_ctrl,"wn_obs":wn_obs,"ratio":wn_obs/max(wn_ctrl,1e-9),
            "mu":p["mu"],"params":p}


# ── 17 Stability / Root Locus ─────────────────────────────────────

def compute_stability(p, K_max=20.0, N=200):
    n0, a1, a0, _, _ = tf_coeffs(p)
    K_vals = np.linspace(0, K_max, N)
    upper, lower, real1, real2 = [], [], [], []
    for K in K_vals:
        a0cl = a0 + K*n0; disc = a1**2-4*a0cl
        if disc < 0:
            wd = np.sqrt(-disc)/2
            upper.append({"re":float(-a1/2),"im":float( wd)})
            lower.append({"re":float(-a1/2),"im":float(-wd)})
            real1.append(None); real2.append(None)
        else:
            s = np.sqrt(max(0,disc))
            upper.append(None); lower.append(None)
            real1.append(float((-a1+s)/2)); real2.append(float((-a1-s)/2))
    Kcrit = float(-a0/n0) if n0 < 0 else None
    ws = np.linspace(0.001,30,5000)
    mags = np.abs([Hjw(w,n0,a1,a0) for w in ws])
    idx = int(np.argmin(np.abs(mags-1.0)))
    w_gc = float(ws[idx])
    PM = float(180+np.angle(Hjw(w_gc,n0,a1,a0))*180/np.pi)
    ol_p = np.linalg.eigvals(linearise(p)[0][:2,:2])
    return {"K_vals":K_vals.tolist(),"upper":upper,"lower":lower,
            "real1":real1,"real2":real2,"Kcrit":Kcrit,"PM":float(PM),
            "w_gc":w_gc,"ol_poles":[{"re":float(e.real),"im":float(e.imag)} for e in ol_p],
            "mu":p["mu"],"params":p}
