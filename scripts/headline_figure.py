"""Draw the report's headline figure: how much better the storm is tracked, in one image.

Panel (a) follows Hurricane Sandy (2012), a test-season storm famous for its sharp left turn into New
Jersey, and draws the 24-hour forecasts made every 12 hours by persistence, the GRU that sees only the
track, and the same GRU with steering winds. Panel (b) gives the mean error of the same three forecasts
over the whole test set of Experiment 2 (4,024 forecasts, 241 storms).

So that the figure shows exactly the models in the report, we reload the six saved Experiment 2
networks (notebook 07b), rebuild their inputs the same way, and first check that they reproduce the
saved test errors before drawing anything.

Output: reports/figures/report/r12_headline_sandy.png
Usage:  conda activate stormtrack && python scripts/headline_figure.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stormtrack.data_io import load_clean, PROCESSED                                       # noqa: E402
from stormtrack.windows import (build_samples, build_sequences, persistence_displacement,   # noqa: E402
                                track_error_km, to_latlon, TARGET_COLS, STEP_FEATURES)
from stormtrack.steering import STEERING_COLS                                               # noqa: E402
from stormtrack.rnn import RNNForecaster, predict                                           # noqa: E402

MODELS = ROOT / "models"
CFG = json.loads((MODELS / "round2_config.json").read_text())
SB = json.loads((MODELS / "studyb_config.json").read_text())
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
KW = dict(keep_default_na=False, na_values=[""], parse_dates=["ISO_TIME"])

# So, first we rebuild Experiment 2's forecasts exactly as notebook 07b did: the forecast samples,
# joined to the saved steering features and split, with one indicator column per basin.
tracks = load_clean()
S_all = build_samples(tracks)
steer = pd.read_csv(PROCESSED / "steering_features.csv.gz", **KW)
S = S_all.merge(steer[["SEG_ID", "ISO_TIME", "split_b"] + STEERING_COLS], on=["SEG_ID", "ISO_TIME"], how="inner")
for b in sorted(S_all["BASIN"].unique()):
    S[f"basin_{b}"] = (S["BASIN"] == b).astype(float)
is_tr, is_te = S["split_b"].eq("train").to_numpy(), S["split_b"].eq("test").to_numpy()

# Then the inputs, scaled with statistics from the Experiment 2 training seasons only (as in 07b).
SEQ = build_sequences(tracks, S, n_steps=CFG["n_steps"])
mu, sd = np.array(SB["seq_mu"]), np.array(SB["seq_sd"])
SEQ_SC = np.where(SEQ[..., -1:] == 1, (SEQ - mu) / sd, 0.0).astype(np.float32)
P = persistence_displacement(S)
y_sc = np.array(SB["y_scale"])


def ensemble_forecast(label):
    """Average of the three saved networks for one input set, as a displacement in km."""
    cols = SB["feature_sets"][label]
    st = S[cols].to_numpy(dtype=float)
    s_mu, s_sd = st[is_tr].mean(0), st[is_tr].std(0)
    s_sd[s_sd == 0] = 1.0
    st = ((st - s_mu) / s_sd).astype(np.float32)
    preds = []
    for seed in SB["seeds"]:
        net = RNNForecaster(len(STEP_FEATURES), len(cols), cell=CFG["cell"], hidden=CFG["hidden"],
                            layers=CFG["layers"], dropout=CFG["dropout"])
        tag = label.replace(" + ", "_").replace(" ", "_")
        net.load_state_dict(torch.load(MODELS / f"studyb_gru_{tag}_seed{seed}.pt", map_location="cpu"))
        preds.append(predict(net.to(DEVICE), torch.tensor(SEQ_SC[is_te]), torch.tensor(st[is_te]), DEVICE))
    return np.mean(preds, axis=0) * y_sc + P[is_te]


te = S[is_te].reset_index(drop=True)
fc = {"Persistence": P[is_te], "GRU, track only": ensemble_forecast("tracks only"),
      "GRU, track + winds": ensemble_forecast("tracks + winds")}
err = {k: track_error_km(te, d) for k, d in fc.items()}

# Before drawing, we check the reloaded models against the errors notebook 07b saved, forecast by forecast.
saved = pd.read_csv(PROCESSED / "preds_studyb_gru.csv", **KW)
saved = te[["SEG_ID", "ISO_TIME"]].merge(saved, on=["SEG_ID", "ISO_TIME"], how="left")
for k, col in (("GRU, track only", "err_gru_tracks_only_km"), ("GRU, track + winds", "err_gru_tracks_winds_km")):
    gap = np.abs(saved[col].to_numpy() - err[k]).max()
    assert gap < 0.5, f"{k}: reloaded model differs from the saved errors by {gap:.2f} km"
    print(f"{k}: reproduces saved test errors (largest difference {gap:.3f} km); mean {err[k].mean():.1f} km")

# Here, we pick out Sandy's forecasts and turn every forecast into a position.
sandy_sid = tracks.loc[tracks["NAME"].eq("SANDY") & tracks["SEASON"].eq(2012) & tracks["BASIN"].eq("NA"), "SID"].iloc[0]
sel = (te["SID"] == sandy_sid).to_numpy()
pos = {k: to_latlon(te["LAT"], te["LON"], d[:, 0], d[:, 1]) for k, d in fc.items()}
trk = tracks[tracks["SID"] == sandy_sid]
every12 = np.flatnonzero(sel)[::2]
for k in fc:
    print(f"Sandy, {k}: {err[k][sel].mean():.0f} km over {sel.sum()} forecasts")

# Finally, the figure. Panel (a): Sandy's actual path against the path traced by each model's 24-hour
# forecasts (each point is where that model said Sandy would be 24 h later). Panel (b): the error ladder
# of both experiments, each on its own test set.
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5, "axes.linewidth": 0.6})
COL = {"Persistence": "#E07B39", "GRU, track only": "#8FB3DE", "GRU, track + winds": "#C9453B"}
STY = {"Persistence": dict(ls="--", marker="s"), "GRU, track only": dict(ls=":", marker="^"),
       "GRU, track + winds": dict(ls="-", marker="o")}
fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.3, 5.3), gridspec_kw={"height_ratios": [3.0, 1.55], "hspace": 0.62})
idx = np.flatnonzero(sel)
order = idx[np.argsort(te.loc[idx, "ISO_TIME"].to_numpy())]
ax.plot(te.loc[order, "lon_true"], te.loc[order, "lat_true"], color="k", lw=1.6, marker="o", ms=2.4, zorder=5,
        label="Actual position")
for k in COL:
    lat, lon = pos[k]
    ax.plot(lon[order], lat[order], color=COL[k], lw=1.0, ms=2.2, alpha=0.95, zorder=4,
            label=f"{k}: {err[k][sel].mean():.0f} km", **STY[k])
ax.set(xlabel="Longitude", ylabel="Latitude", aspect="equal")
ax.set_title("(a) Hurricane Sandy, 2012: where each model said\nSandy would be 24 h later", fontsize=7)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, columnspacing=1.0,
          title="Mean error over Sandy’s 23 forecasts", title_fontsize=6)

groups = [("Experiment 1: track history only\n(test 2020–2024, 6,745 forecasts)",
           [("Persistence", 167.8, "#E07B39"), ("XGBoost", 150.3, "#2F6DB3"), ("GRU (chosen)", 147.7, "#8FB3DE")]),
          ("Experiment 2: track + steering winds\n(test 2010–2012, 4,024 forecasts)",
           [("Persistence", err["Persistence"].mean(), "#E07B39"),
            ("GRU, track only", err["GRU, track only"].mean(), "#8FB3DE"),
            ("GRU, track + winds", err["GRU, track + winds"].mean(), "#C9453B")])]
rows_y, labels, bold = [], [], []
yy = 0.0
for title, rows in groups:
    rows_y.append(yy); labels.append(title.split("\n")[0].replace(":", ",").split(",")[0] + ", " + title.split("(")[1].rstrip(")").split(",")[0]); bold.append(True)
    yy -= 1.0
    for name, v, c in rows:
        bx.barh(yy, v, color=c, edgecolor="k", lw=0.3, height=0.7)
        bx.text(v + 2, yy, f"{v:.1f}", va="center", fontsize=5.8)
        rows_y.append(yy); labels.append(name); bold.append(False)
        yy -= 1.0
    yy -= 0.3
bx.set_yticks(rows_y, labels)
for t, b_ in zip(bx.get_yticklabels(), bold):
    if b_:
        t.set_fontweight("bold"); t.set_fontsize(6)
bx.tick_params(axis="y", length=0)
bx.set(xlim=(0, 205), ylim=(yy + 0.6, 0.6), xlabel="Mean 24-h track error (km)")
bx.grid(axis="y", visible=False)
bx.set_title("(b) Both experiments, on their own held-out test seasons", fontsize=7)
out = ROOT / "reports" / "figures" / "report" / "r12_headline_sandy.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out.relative_to(ROOT))
