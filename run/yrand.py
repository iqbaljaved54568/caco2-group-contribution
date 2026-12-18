# =============================================================================
#  SELECTION-AWARE Y-RANDOMISATION  —  standalone rebuild of run/yrand.py
#
#  Self-contained. Does NOT need the FINAL pipeline cell to have run, and does
#  not write to your figure/Excel outputs. Paste as a new cell in a fresh
#  runtime; the only thing it needs is the CSV.
#
#  It rebuilds the descriptors, the candidate pool, the forward selection and
#  the ridge fit with code copied verbatim from HIA_Final cell 3, so the
#  pipeline is identical to the main path rather than a reimplementation
#  of it.
#
#  PART 1 reproduces the published fixed-descriptor anchors. If those do not
#  come back, the selection-aware figures below them are not trustworthy
#  either, so read Part 1 before quoting anything from Part 2.
#
#  PART 2 is the selection-aware test: forward selection repeated inside
#  every permutation, so each permuted response gets the same access to the
#  34-descriptor pool that the real response had.
#
#  Runtime: ~5-15 min on a Colab CPU runtime at N_PERMS = 200.
#  Save this file into the deposit as run/yrand.py.
# =============================================================================

import os
# Default resolves inside this repository. Override with the CACO2_CSV
# environment variable, or edit the path directly.
# On Colab the original path was:
#   /content/drive/MyDrive/HIA_Final_134/pham_the_2011_134cpds_clean.csv
CSV_PATH = os.environ.get("CACO2_CSV",
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "..", "data", "pham_the_2011_134cpds_clean.csv"))
OUT_DIR  = "."          # "." keeps results in the Colab session, touching nothing
N_PERMS       = 200
N_DESCRIPTORS = 12
MIN_GROUP_FREQ = 5
RANDOM_STATE  = 42

# ---------------------------------------------------------------- setup -----
import os, sys, time, json, warnings
try:
    import rdkit
except ImportError:
    print("installing rdkit ..."); os.system(f"{sys.executable} -m pip install -q rdkit")
    import rdkit

import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.linear_model import Ridge, RidgeCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore"); RDLogger.DisableLog("rdApp.*")
print(f"rdkit {rdkit.__version__}")

if not os.path.exists(CSV_PATH):
    print(f"\nNot found: {CSV_PATH}")
    try:
        from google.colab import files
        print("Upload pham_the_2011_134cpds_clean.csv:")
        CSV_PATH = list(files.upload().keys())[0]
    except Exception:
        raise FileNotFoundError("Set CSV_PATH at the top of this cell.")

# ----------------------------------------- verbatim from HIA_Final cell 3 ---
SMARTS = {
    "nC":"[#6]","amide":"[NX3][C;X3]=O","amine_ar":"[n]",
    "n_NO2":"[$([NX3](=O)=O),$([NX3+](=O)[O-])]","n_urea":"[NX3][C](=O)[NX3]",
    "n_carbamate":"[NX3][C](=O)[OX2]","n_sulfonam":"[NX3][S](=O)(=O)",
    "n_guanidine":"[NX3][C](=[NX2])[NX3]","n_CN":"[NX1]#[CX2]",
    "n_ether":"[OX2;!H1]([CX4,c])[CX4,c]","n_COOH":"[CX3](=O)[OX2H1]",
    "n_ester":"[CX3](=O)[OX2;!H1][#6]","n_lactone":"[C;R](=O)[O;R]",
    "n_ketone":"[CX3](=O)([#6])[#6]","n_CHO":"[CX3H1](=O)","carbonyl":"[CX3]=O",
    "nS":"[#16]","n_SH":"[SX2H]","n_S_ether":"[SX2;!H1]([#6])[#6]",
    "n_SO":"[SX3](=O)","n_SO2":"[SX4](=O)(=O)","nF":"[F]","nCl":"[Cl]","nBr":"[Br]",
    "n_halogen":"[F,Cl,Br,I]","n_CF3":"[CX4](F)(F)F","nP":"[#15]",
    "n_C=C":"[CX3;!R]=[CX3;!R]","n_C=C_ring":"[CX3;R]=[CX3;R]","n_Ctri":"[CX2]#[CX2]",
    "primary_OH":"[CX4;H2,H3][OX2H]","secondary_OH":"[CX4;H1][OX2H]",
    "tertiary_OH":"[CX4;H0][OX2H]","phenol_OH":"[OX2H][c]",
    "primary_amine":"[NX3H2;!$(NC=O);!$(NS=O);!$(N~[#7,#8,#16])]",
    "secondary_amine":"[NX3H1;!$(NC=O);!$(NS=O);!$(N~[#7,#8,#16])]",
    "tertiary_amine":"[NX3H0;!$(NC=O);!$(NS=O);!$(N~[#7,#8,#16])]",
}

def canonicalise(smi):
    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None: return None
        mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
        return Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True)
    except Exception:
        return None

def ring_descriptors(mol):
    rings = mol.GetRingInfo().AtomRings(); ar=ali=rN=rO=rS=fused=0
    for ring in rings:
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        anums = {a.GetAtomicNum() for a in atoms}
        if all(a.GetIsAromatic() for a in atoms): ar += 1
        else: ali += 1
        if 7 in anums: rN += 1
        if 8 in anums: rO += 1
        if 16 in anums: rS += 1
    for i, r1 in enumerate(rings):
        s1 = set(r1)
        for j, r2 in enumerate(rings):
            if i != j and len(s1 & set(r2)) >= 2:
                fused += 1; break
    return dict(ring_total=len(rings), ring_ar=ar, ring_ali=ali, ring_N=rN,
                ring_O=rO, ring_S=rS, ring_fused=fused)

_SMARTS_MOL = {n: Chem.MolFromSmarts(s) for n, s in SMARTS.items()}

def compute_descriptors(smi):
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None: return None
    row = {n: len(mol.GetSubstructMatches(patt, uniquify=True))
           for n, patt in _SMARTS_MOL.items()}
    row.update(ring_descriptors(mol))
    row["MW"] = round(Descriptors.MolWt(mol), 1)
    row["nHeavy"] = mol.GetNumHeavyAtoms()
    return row

def tune_alpha(X, y, cv=None):
    return RidgeCV(alphas=np.logspace(-3, 4, 100), cv=cv).fit(X, y).alpha_

def rep_kfold_predict(X, y, alpha, n_splits=5, n_rep=10, rs=RANDOM_STATE):
    preds = []
    for r in range(n_rep):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=rs + r)
        yr = np.full_like(y, np.nan, dtype=float)
        for tr, te in kf.split(X):
            yr[te] = Ridge(alpha=alpha).fit(X[tr], y[tr]).predict(X[te])
        preds.append(yr)
    return np.mean(preds, axis=0)

def forward_select(X, y, names, n_target, cv):
    rem, sel, steps = list(range(len(names))), [], []
    for _ in range(min(n_target, len(names))):
        best_r2, best_f = -np.inf, None
        for f in rem:
            Xc = StandardScaler().fit_transform(X[:, sel + [f]])
            r2 = cross_val_score(LinearRegression(), Xc, y, cv=cv, scoring="r2").mean()
            if r2 > best_r2: best_r2, best_f = r2, f
        sel.append(best_f); rem.remove(best_f)
        steps.append((len(sel), names[best_f], best_r2))
    return [names[i] for i in sel], steps

# ------------------------------------------------- rebuild the main path ----
raw = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
cmap = {}
for c in raw.columns:
    k = c.strip().lower()
    if k == "name": cmap[c] = "Name"
    elif k in ("smiles", "canonical_smiles", "smile"): cmap[c] = "SMILES"
    elif k in ("logpapp", "log_papp", "logp_app", "log papp"): cmap[c] = "logPapp"
df = raw.rename(columns=cmap)[["Name", "SMILES", "logPapp"]].copy()
df["logPapp"] = pd.to_numeric(df["logPapp"], errors="coerce")
df = df.dropna(subset=["logPapp"])
df["SMILES"] = df["SMILES"].apply(canonicalise)
df = df.dropna(subset=["SMILES"])
df = df[~df.duplicated(subset="SMILES", keep="first")].reset_index(drop=True)

n = len(df)
y = df["logPapp"].values.astype(float)
ddf = pd.DataFrame([compute_descriptors(s) or {} for s in df["SMILES"]])
full_df = pd.concat([df.reset_index(drop=True), ddf], axis=1)

pool = [c for c in ddf.columns
        if c != "MW" and ddf[c].std() > 0
        and (c in ("nC", "nHeavy") or (ddf[c] > 0).sum() >= MIN_GROUP_FREQ)]

cv5 = KFold(5, shuffle=True, random_state=RANDOM_STATE)
Xpool = full_df[pool].values.astype(float)
order, _steps = forward_select(Xpool, y, pool, N_DESCRIPTORS, cv5)
X = full_df[order].values.astype(float)
XsA = StandardScaler().fit_transform(X)
alphaA = tune_alpha(XsA, y, cv5)
Q2_A = r2_score(y, rep_kfold_predict(XsA, y, alphaA))

# =============================================================================
print("\n" + "=" * 78)
print("  PART 1 - reproduction check against the published numbers")
print("=" * 78)

_rng = np.random.default_rng(RANDOM_STATE)
PERMS = [_rng.permutation(y) for _ in range(N_PERMS)]
rand_fixed = np.array([
    r2_score(yp, cross_val_predict(Ridge(alpha=alphaA), XsA, yp, cv=cv5))
    for yp in PERMS])

anchors = [
    ("compounds n",            n,                        134,     0),
    ("candidate pool size",    len(pool),                34,      0),
    ("alpha (Model A)",        float(alphaA),            5.5908,  1e-3),
    ("Q2 repeated 5-fold",     float(Q2_A),              0.6929,  5e-4),
    ("permuted mean (fixed)",  float(rand_fixed.mean()), -0.1399, 5e-4),
    ("permuted SD (fixed)",    float(rand_fixed.std()),  0.0722,  5e-4),
    ("permuted max (fixed)",   float(rand_fixed.max()),  0.0279,  5e-4),
    ("threshold mean+3SD",     float(rand_fixed.mean() + 3*rand_fixed.std()),
                                                         0.0766,  5e-4),
]
print(f"  {'quantity':<24}{'published':>12}{'this run':>12}   verdict")
print("  " + "-" * 62)
all_ok = True
for label, got, want, tol in anchors:
    ok = abs(got - want) <= tol; all_ok &= ok
    print(f"  {label:<24}{want:>12}{got:>12.4f}   {'match' if ok else '*** DIFFERS ***'}")

published_order = ['secondary_OH','primary_amine','n_COOH','phenol_OH','n_sulfonam',
                   'amide','primary_OH','secondary_amine','tertiary_OH',
                   'tertiary_amine','amine_ar','n_halogen']
same = (order == published_order); all_ok &= same
print(f"\n  selection order  {'matches published' if same else '*** DIFFERS ***'}")
print("    this run :", order)
if not same: print("    published:", published_order)
print()
print("  ALL ANCHORS MATCH - Part 2 is trustworthy." if all_ok else
      "  ANCHORS DIFFER - most likely a descriptor count moved between RDKit\n"
      "  versions. Check the selection order before using Part 2.")

# =============================================================================
print("\n" + "=" * 78)
print("  PART 2 - selection-aware Y-randomisation")
print("=" * 78)
print(f"  {N_PERMS} permutations; forward selection of {N_DESCRIPTORS} from "
      f"{len(pool)} re-run inside each.\n")

q2_retuned, q2_fixalpha = np.empty(N_PERMS), np.empty(N_PERMS)
t0 = time.time()
for i, yp in enumerate(PERMS):
    sel_names, _ = forward_select(Xpool, yp, pool, N_DESCRIPTORS, cv5)
    Xsel = StandardScaler().fit_transform(full_df[sel_names].values.astype(float))
    a_i = tune_alpha(Xsel, yp, cv5)
    q2_retuned[i]  = r2_score(yp, cross_val_predict(Ridge(alpha=a_i),    Xsel, yp, cv=cv5))
    q2_fixalpha[i] = r2_score(yp, cross_val_predict(Ridge(alpha=alphaA), Xsel, yp, cv=cv5))
    if (i + 1) % 20 == 0:
        el = time.time() - t0
        print(f"    {i+1:>3}/{N_PERMS}  {el:6.1f}s elapsed, ~{el/(i+1)*(N_PERMS-i-1):5.1f}s left"
              f"   running mean {q2_retuned[:i+1].mean():+.4f}")
print(f"\n  done in {time.time()-t0:.1f}s\n")

def summarise(arr, label):
    m, s, mx = arr.mean(), arr.std(), arr.max()
    out = dict(mean=float(m), sd=float(s), max=float(mx), threshold=float(m+3*s),
               sd_margin=float((Q2_A-m)/s), n_exceeding=int((arr >= Q2_A).sum()))
    print(f"  --- {label} ---")
    print(f"    permuted Q2       : {m:+.4f} +/- {s:.4f}")
    print(f"    best permutation  : {mx:.4f}")
    print(f"    threshold mean+3SD: {m+3*s:.4f}")
    print(f"    observed Q2       : {Q2_A:.4f}")
    print(f"    margin            : {(Q2_A-m)/s:.1f} SD above the permuted mean")
    print(f"    reached by        : {int((arr >= Q2_A).sum())} of {len(arr)} permutations\n")
    return out

res_fixed  = summarise(rand_fixed,  "fixed descriptors (the published 11.5 SD test)")
res_sel    = summarise(q2_retuned,  "SELECTION-AWARE, alpha re-tuned  <-- use this one")
res_sel_fa = summarise(q2_fixalpha, "selection-aware, alpha held at alphaA")

print("=" * 78); print("  NUMBERS FOR THE MANUSCRIPT"); print("=" * 78)
print(f"""
  Section 4, replace:
    chance baseline         {res_sel['mean']:+.4f} +/- {res_sel['sd']:.4f}   (was +0.0464 +/- 0.0482)
    single best permutation {res_sel['max']:.4f}             (was 0.2297)
    SD margin               {res_sel['sd_margin']:.1f}                (was 13.4)

  Conclusion, "lifted the acceptance threshold only to 0.191":
    new threshold           {res_sel['threshold']:.4f}

  Unchanged (fixed-descriptor test):
    {res_fixed['mean']:+.4f} +/- {res_fixed['sd']:.4f}, max {res_fixed['max']:.4f},
    threshold {res_fixed['threshold']:.4f}, margin {res_fixed['sd_margin']:.1f} SD
""")

np.savetxt(f"{OUT_DIR}/yrand_selection_aware_q2.csv", q2_retuned,
           delimiter=",", header="q2_selection_aware_alpha_retuned", comments="")
with open(f"{OUT_DIR}/yrand_results.json", "w") as fh:
    json.dump(dict(n_perms=N_PERMS, random_state=RANDOM_STATE, n_compounds=n,
                   pool_size=len(pool), n_descriptors=N_DESCRIPTORS,
                   observed_q2=float(Q2_A), alpha_model_A=float(alphaA),
                   selected=order, anchors_reproduced=bool(all_ok),
                   fixed_descriptor=res_fixed,
                   selection_aware_alpha_retuned=res_sel,
                   selection_aware_alpha_fixed=res_sel_fa,
                   rdkit_version=rdkit.__version__), fh, indent=2)
print(f"  Saved: {OUT_DIR}/yrand_selection_aware_q2.csv")
print(f"  Saved: {OUT_DIR}/yrand_results.json")
