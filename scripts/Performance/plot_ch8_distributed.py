"""
Generate Chapter 8 "Entraînement distribué" figures for the beamer presentation.

Methodology notes
-----------------
MPI scaling experiments — two distinct protocols:

  A. Fixed local_batch=64 (local_batch fixé)
     np=1,2,4  from  output/mpi_cnn_search/summary.csv
     global_batch grows with np  →  NOT strict strong scaling.
     Speedups: 1.00×, 1.62×, 2.64×

  B. Fixed global_batch=128 (strong scaling)
     np=1 (lb=128)  from  output/mpi_cnn_search/summary.csv
     np=2 (lb=64)   from  output/mpi_cnn_search/summary.csv
     np=4 (lb=32)   from  output/mpi_cnn_search_refine/summary.csv
     global_batch=128 constant, same step count per epoch  →  standard strong scaling.
     Speedups: 1.00×, 1.82×, 3.90×

Profile experiments — CNN/MNIST, np=4, 20 epochs each:
  bucketed        lb=128, global_batch=512, ~117 steps/epoch
  overlap_bucketed lb=256, global_batch=1024, ~58 steps/epoch

  Because the batch sizes differ, the per-epoch sync_wait values are NOT
  directly comparable as a measure of the overlap benefit alone.
  Per-step analysis shows similar sync_wait/step (~0.67 ms vs ~0.73 ms),
  confirming that the overlap mechanism is correctness-only in this
  single-machine MPI setup.  The profile figure uses per-epoch values for
  context but carries an explicit note.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.join(os.path.dirname(__file__), "..", "..")
OUT  = os.path.join(REPO, "output", "presentation_ch8")
os.makedirs(OUT, exist_ok=True)

# ── Shared style ──────────────────────────────────────────────────────────────
DPI       = 150
COLOR_BAR  = "#4C72B0"
COLOR_IDEAL= "#C44E52"
COLOR_FWD  = "#6D8EB4"
COLOR_WAIT = "#E07B54"

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    11,
    "axes.labelsize":    11,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   9,
    "figure.dpi":        DPI,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# ── Figure 1: fixed local_batch scaling ──────────────────────────────────────
np_vals  = [1, 2, 4]
times_lb = [31.66, 19.49, 11.98]
sp_lb    = [times_lb[0] / t for t in times_lb]

fig, ax1 = plt.subplots(figsize=(7.5, 4.0))
ax2 = ax1.twinx()

ax1.bar(np_vals, times_lb, width=0.5, color=COLOR_BAR, zorder=3, label="Wall time (s)")
ax1.set_xlabel("Nombre de processus (np)")
ax1.set_ylabel("Durée d'une epoch (s)", color=COLOR_BAR)
ax1.tick_params(axis="y", labelcolor=COLOR_BAR)
ax1.set_xticks(np_vals)
ax1.set_xticklabels(["1", "2", "4"])
ax1.set_ylim(0, 38)
ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)

for x, t, sp in zip(np_vals, times_lb, sp_lb):
    ax1.text(x, t + 0.6, f"{t:.2f} s\n({sp:.2f}×)",
             ha="center", va="bottom", fontsize=8.5)

ax2.plot(np_vals, sp_lb, "o--", color=COLOR_IDEAL, lw=1.8, ms=7, zorder=4,
         label="Speedup mesuré")
ax2.plot(np_vals, [float(n) for n in np_vals], "s:", color="gray",
         lw=1.2, ms=5, zorder=3, label="Speedup idéal")
ax2.set_ylabel("Speedup", color=COLOR_IDEAL)
ax2.tick_params(axis="y", labelcolor=COLOR_IDEAL)
ax2.set_ylim(0, 5)

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper right", framealpha=0.85, fontsize=8)

ax1.set_title(
    "Scaling MPI — local_batch fixé = 64  (CNN/MNIST, 1 epoch, seed=42)\n"
    "global_batch = np × 64  →  pas un strong scaling strict",
    pad=6, fontsize=9.5
)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "mpi_scaling_fixed_local_batch.png"),
            dpi=DPI, bbox_inches="tight")
plt.close(fig)
print("Saved: mpi_scaling_fixed_local_batch.png")

# ── Figure 2: fixed global_batch strong scaling ───────────────────────────────
# np=1 lb=128, np=2 lb=64, np=4 lb=32  →  global_batch=128 throughout
np_vals_ss = [1, 2, 4]
times_ss   = [35.49, 19.49, 9.09]
sp_ss      = [times_ss[0] / t for t in times_ss]
lb_info    = [128, 64, 32]

fig, ax1 = plt.subplots(figsize=(7.5, 4.0))
ax2 = ax1.twinx()

ax1.bar(np_vals_ss, times_ss, width=0.5, color=COLOR_BAR, zorder=3, label="Wall time (s)")
ax1.set_xlabel("Nombre de processus (np)")
ax1.set_ylabel("Durée d'une epoch (s)", color=COLOR_BAR)
ax1.tick_params(axis="y", labelcolor=COLOR_BAR)
ax1.set_xticks(np_vals_ss)
ax1.set_xticklabels(["1", "2", "4"])
ax1.set_ylim(0, 42)
ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)

for x, t, sp, lb in zip(np_vals_ss, times_ss, sp_ss, lb_info):
    ax1.text(x, t + 0.6, f"{t:.2f} s\n({sp:.2f}×)\nlb={lb}",
             ha="center", va="bottom", fontsize=8)

ax2.plot(np_vals_ss, sp_ss, "o--", color=COLOR_IDEAL, lw=1.8, ms=7, zorder=4,
         label="Speedup mesuré")
ax2.plot(np_vals_ss, [float(n) for n in np_vals_ss], "s:", color="gray",
         lw=1.2, ms=5, zorder=3, label="Speedup idéal")
ax2.set_ylabel("Speedup", color=COLOR_IDEAL)
ax2.tick_params(axis="y", labelcolor=COLOR_IDEAL)
ax2.set_ylim(0, 5)

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper right", framealpha=0.85, fontsize=8)

ax1.set_title(
    "Strong scaling — global_batch fixé = 128  (CNN/MNIST, 1 epoch, seed=42)\n"
    "local_batch = 128/np, même nombre de steps par epoch dans tous les cas",
    pad=6, fontsize=9.5
)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "mpi_scaling_fixed_global_batch.png"),
            dpi=DPI, bbox_inches="tight")
plt.close(fig)
print("Saved: mpi_scaling_fixed_global_batch.png")

# ── Figure 3: profile bucketed vs overlap_bucketed ────────────────────────────
# Per-epoch medians over 20 epochs.
# IMPORTANT: bucketed uses lb=128 (117 steps/epoch),
#            overlap_bucketed uses lb=256 (58 steps/epoch).
# Per-step sync_wait is nearly identical (~0.67 ms/step vs ~0.73 ms/step),
# confirming the overlap benefit is negligible in this single-machine setup.
# The figure shows per-epoch values because total epoch work ≈ same (60k samples).

def load_profile(rel):
    return pd.read_csv(os.path.join(REPO, "output", rel, "profile_epoch_summary.csv"))

df_bk = load_profile("mnist_sync_bucketed")
df_ov = load_profile("mnist_sync_overlap_bucketed")

steps_bk = 117   # ~60000/512
steps_ov = 58    # ~60000/1024

med_bk_fwd  = float(df_bk["fwd_bwd_s"].median())
med_bk_wait = float(df_bk["sync_wait_s"].median())
med_ov_fwd  = float(df_ov["fwd_bwd_s"].median())
med_ov_wait = float(df_ov["sync_wait_s"].median())

# Derived per-step values (for annotation)
perstep_bk_wait  = med_bk_wait  / steps_bk * 1000   # ms
perstep_ov_wait  = med_ov_wait  / steps_ov * 1000   # ms

labels   = ["bucketed\n(lb=128, 117 steps/ep)", "overlap_bucketed\n(lb=256, 58 steps/ep)"]
fwd_vals = [med_bk_fwd,  med_ov_fwd]
wt_vals  = [med_bk_wait, med_ov_wait]
x = np.arange(2)
w = 0.45

fig, ax = plt.subplots(figsize=(7.5, 4.2))

b1 = ax.bar(x, fwd_vals, w, label="fwd_bwd",  color=COLOR_FWD,  zorder=3)
b2 = ax.bar(x, wt_vals,  w, bottom=fwd_vals, label="sync_wait", color=COLOR_WAIT, zorder=3)

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9.5)
ax.set_ylabel("Temps médian par epoch (s)")
ax.set_ylim(0, 0.57)
ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
ax.legend(loc="upper right", framealpha=0.85)

# Annotate sync_wait values (per epoch and per step)
for xi, fv, wv, ps in zip(x, fwd_vals, wt_vals,
                            [perstep_bk_wait, perstep_ov_wait]):
    ax.text(xi, fv + wv + 0.010,
            f"wait/ep={wv*1000:.1f} ms\n({ps:.2f} ms/step)",
            ha="center", va="bottom", fontsize=8, color=COLOR_WAIT)

ax.set_title(
    "Profil de synchronisation — CNN/MNIST, np=4, médiane sur 20 epochs\n"
    "Par step, sync_wait est similaire (0.67 vs 0.73 ms) : overlap correctness-only ici",
    pad=6, fontsize=9.5
)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "mpi_profile_bucketed_vs_overlap.png"),
            dpi=DPI, bbox_inches="tight")
plt.close(fig)
print("Saved: mpi_profile_bucketed_vs_overlap.png")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n=== Methodology summary ===")
print("Fixed lb=64:  np=1→{:.2f}s  np=2→{:.2f}s (×{:.2f})  np=4→{:.2f}s (×{:.2f})".format(
    times_lb[0], times_lb[1], sp_lb[1], times_lb[2], sp_lb[2]))
print("Fixed gb=128: np=1→{:.2f}s  np=2→{:.2f}s (×{:.2f})  np=4→{:.2f}s (×{:.2f})".format(
    times_ss[0], times_ss[1], sp_ss[1], times_ss[2], sp_ss[2]))
print(f"Profile (per-epoch median):")
print(f"  bucketed        fwd={med_bk_fwd*1000:.1f}ms  sync_wait={med_bk_wait*1000:.1f}ms  "
      f"({perstep_bk_wait:.2f}ms/step, {steps_bk} steps)")
print(f"  overlap_bucketed fwd={med_ov_fwd*1000:.1f}ms  sync_wait={med_ov_wait*1000:.1f}ms  "
      f"({perstep_ov_wait:.2f}ms/step, {steps_ov} steps)")
print("  → Per-step sync_wait nearly equal: overlap benefit negligible in single-machine setup")
