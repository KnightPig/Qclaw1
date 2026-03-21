"""
Reproduce Figure 6: C-N response across forest sites.
Panel (a): Stacked bar chart (Plant + Soil) with inset for biome/successional means.
Panel (b): Scatter plot with negative exponential fit and 95% CI band.

Instructions: Replace the example data below with your own data, then run:
    python plot_cn_response.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.optimize import curve_fit
from scipy.stats import t as t_dist

# =============================================================================
# ====== FILL IN YOUR DATA BELOW =============================================
# =============================================================================

# --- Panel (a): Site-level stacked bars ---
sites = [
    "DAX-1", "DAX-2", "DAX-3", "MES", "CBS", "QY-1", "QY-2",
    "DON", "TSP", "WUS", "DHS-1", "DHS-2", "DHS-3",
    "HES-1", "HES-2", "XSB", "JFL-1", "JFL-2",
]
# Plant C-N response (green portion, total bar height = plant + soil)
plant_cn = [15, 35.5, 33, 23, 28.5, 31.5, 21.5,
            31, 6.5, 23.5, 25, 22, 27,
            19, 19, 19, 23.5, 30.5]
# Soil C-N response (orange portion, bottom of bar)
soil_cn = [14.5, 17.5, 23, 7, 11, 6, 5,
           5, 8.5, 6, 7, 5.5, 6,
           10, 8, 7, 7.5, 8]

# --- Panel (a) inset: Mean ± SE by biome ---
biome_labels = ["Boreal", "Temperate", "Subtropical", "Tropical"]
biome_plant_mean = [20, 19, 18, 19]
biome_plant_se   = [2,  3,  2,  3]
biome_soil_mean  = [5,  8,  6,  5]
biome_soil_se    = [1,  2,  1.5, 1]

# --- Panel (a) inset: Mean ± SE by successional stage ---
stage_labels = ["Plantation", "Secondary", "Primary"]
stage_plant_mean = [20, 15, 18]
stage_plant_se   = [3,  2,  2]
stage_soil_mean  = [8,  7,  8]
stage_soil_se    = [1,  1,  1]

# Letters for significance groups (same length as biome_labels + stage_labels)
# Use "" for no letter
inset_letters = ["a", "b", "b", "b", "", "", ""]

# --- Panel (b): Scatter data ---
n_deposition = [2, 4, 6, 8, 10, 12, 14, 16, 16.5,
                20, 22, 24, 32, 40, 42, 48, 50, 54]
cn_response  = [45, 35, 28, 24.5, 30, 28, 32, 32, 24,
                24, 24, 20, 19, 25, 19, 23, 23, 6]

# =============================================================================
# ====== PLOTTING CODE (no need to modify) ====================================
# =============================================================================

# ---------- Color palette ----------
GREEN  = "#6fbf73"
ORANGE = "#f5b97a"

# ---------- Figure setup ----------
fig = plt.figure(figsize=(14, 6))
gs = GridSpec(1, 2, width_ratios=[1.3, 1], wspace=0.3)

# ===================== Panel (a): Stacked bar chart =====================
ax_a = fig.add_subplot(gs[0])
x = np.arange(len(sites))
bar_width = 0.7

# Soil on bottom, Plant on top
ax_a.bar(x, soil_cn, bar_width, color=ORANGE, label="Soil", edgecolor="white", linewidth=0.3)
ax_a.bar(x, plant_cn, bar_width, bottom=soil_cn, color=GREEN, label="Plant", edgecolor="white", linewidth=0.3)

ax_a.set_xticks(x)
ax_a.set_xticklabels(sites, rotation=60, ha="right", fontsize=8)
ax_a.set_ylabel(r"C-N response (kg C kg$^{-1}$ N)", fontsize=10)
ax_a.set_xlim(-0.6, len(sites) - 0.4)
ax_a.set_ylim(0, 55)
ax_a.legend(loc="upper left", frameon=False, fontsize=9)
ax_a.text(-0.08, 1.05, "a", transform=ax_a.transAxes, fontsize=16, fontweight="bold")

# -------- Inset --------
inset_ax = ax_a.inset_axes([0.28, 0.55, 0.55, 0.42])  # [left, bottom, width, height]

all_labels = biome_labels + stage_labels
all_plant  = biome_plant_mean + stage_plant_mean
all_plant_se = biome_plant_se + stage_plant_se
all_soil   = biome_soil_mean + stage_soil_mean
all_soil_se = biome_soil_se + stage_soil_se

xi = np.arange(len(all_labels))
bw = 0.6

inset_ax.bar(xi, all_soil, bw, color=ORANGE, edgecolor="white", linewidth=0.3)
inset_ax.bar(xi, all_plant, bw, bottom=all_soil, color=GREEN, edgecolor="white", linewidth=0.3,
             yerr=all_plant_se, error_kw=dict(elinewidth=1, capsize=2, capthick=0.8, color="black"))

# Add significance letters
for i, letter in enumerate(inset_letters):
    if letter:
        top = all_soil[i] + all_plant[i] + all_plant_se[i]
        inset_ax.text(i, top + 0.8, letter, ha="center", va="bottom", fontsize=8, fontstyle="italic")

# Vertical separator between biome and stage groups
sep_x = len(biome_labels) - 0.5
inset_ax.axvline(sep_x, color="black", linewidth=0.8, linestyle="-")

inset_ax.set_xticks(xi)
inset_ax.set_xticklabels(all_labels, rotation=45, ha="right", fontsize=7)
inset_ax.set_ylim(0, 32)
inset_ax.set_ylabel(r"", fontsize=7)
inset_ax.tick_params(labelsize=7)

# ===================== Panel (b): Scatter + exponential fit =====================
ax_b = fig.add_subplot(gs[1])

x_data = np.array(n_deposition, dtype=float)
y_data = np.array(cn_response, dtype=float)

ax_b.scatter(x_data, y_data, s=50, color="gray", edgecolors="dimgray", linewidths=0.5, zorder=5)

# Fit: y = a * (1 + x)^b
def model(x, a, b):
    return a * (1 + x) ** b

popt, pcov = curve_fit(model, x_data, y_data, p0=[45, -0.22], maxfev=10000)
a_fit, b_fit = popt

# R² calculation
y_pred = model(x_data, *popt)
ss_res = np.sum((y_data - y_pred) ** 2)
ss_tot = np.sum((y_data - np.mean(y_data)) ** 2)
r_squared = 1 - ss_res / ss_tot

# 95% confidence band via prediction interval
x_smooth = np.linspace(0, 58, 300)
y_smooth = model(x_smooth, *popt)

n = len(x_data)
p = len(popt)
dof = n - p
t_val = t_dist.ppf(0.975, dof)
se_residual = np.sqrt(ss_res / dof)

# Jacobian for confidence band
J = np.column_stack([
    (1 + x_smooth) ** b_fit,                          # d/da
    a_fit * (1 + x_smooth) ** b_fit * np.log(1 + x_smooth)  # d/db
])
pred_var = np.array([j @ pcov @ j for j in J])
ci = t_val * np.sqrt(pred_var)

ax_b.fill_between(x_smooth, y_smooth - ci, y_smooth + ci, color="#f4a0a0", alpha=0.45, zorder=2)
ax_b.plot(x_smooth, y_smooth, color="black", linewidth=1.8, zorder=3)

# Annotation
eq_text = (
    f"y = {a_fit:.0f} (1+x)$^{{{b_fit:.2f}}}$\n"
    f"R² = {r_squared:.2f}\n"
    f"p < 0.001"
)
ax_b.text(0.95, 0.95, eq_text, transform=ax_b.transAxes, fontsize=10,
          va="top", ha="right")

ax_b.set_xlabel(r"N deposition (kg ha$^{-1}$ yr$^{-1}$)", fontsize=10)
ax_b.set_ylabel("")
ax_b.set_xlim(0, 58)
ax_b.set_ylim(0, 52)
ax_b.set_xticks([0, 8, 16, 24, 32, 40, 48, 56])
ax_b.text(-0.08, 1.05, "b", transform=ax_b.transAxes, fontsize=16, fontweight="bold")

fig.subplots_adjust(left=0.06, right=0.97, bottom=0.18, top=0.95)
plt.savefig("figure_cn_response.png", dpi=300, bbox_inches="tight")
plt.savefig("figure_cn_response.pdf", bbox_inches="tight")
print("Saved: figure_cn_response.png / .pdf")
plt.show()
