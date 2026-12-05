"""
Data Analysis – violy_10.csv
Ratings (1–5) given by 10 participants across 5 UI/design categories:
  Standard, Digital, Contrast, Layout, Color

Python concepts demonstrated in this file:
  1.  Variables
  2.  Data Types
  3.  Lists
  4.  Loops
  5.  Functions
  6.  Lambda Functions
  7.  Printing
  8.  Libraries  (SciPy and Pandas)
  9.  DataFrames
  10. Methods
"""

# ════════════════════════════════════════════════════════════════
# CONCEPT 8 – Libraries
#   Import external libraries that add capabilities beyond
#   built-in Python.  pandas handles tabular data, numpy does
#   numerical arrays, matplotlib draws charts, scipy provides
#   statistical tests, itertools gives combinatorics helpers.
# ════════════════════════════════════════════════════════════════
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import stats
from itertools import combinations


# ════════════════════════════════════════════════════════════════
# CONCEPT 1 – Variables
#   A variable is a named container that stores a value.
#   Python infers the type from what you assign.
# ════════════════════════════════════════════════════════════════
FILE_PATH  = "analysis_data/violy_10.csv"   # str  – path to the data file
SCALE_MIN  = 1                               # int  – lowest possible rating
SCALE_MAX  = 5                               # int  – highest possible rating
ALPHA      = 0.05                            # float – significance level


# ════════════════════════════════════════════════════════════════
# CONCEPT 3 – Lists
#   An ordered, mutable collection of items.
#   Here we store the five category names we care about.
# ════════════════════════════════════════════════════════════════
categories = ["Standard", "Digital", "Contrast", "Layout", "Color"]

# A list of hex colour strings – one colour per category for plots.
palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]


# ════════════════════════════════════════════════════════════════
# CONCEPT 2 – Data Types
#   Python's core types: str, int, float, bool, list, dict.
#   The examples below show each type explicitly.
# ════════════════════════════════════════════════════════════════
title_str   : str   = "violy_10 – Design Rating Analysis"  # string
n_people    : int   = 10                                    # integer
neutral     : float = 3.0                                   # float
is_likert   : bool  = True                                  # boolean
# 'categories' above is a list; 'palette' is also a list.
type_summary: dict  = {                                     # dictionary
    "file"      : type(FILE_PATH).__name__,
    "scale_min" : type(SCALE_MIN).__name__,
    "alpha"     : type(ALPHA).__name__,
    "categories": type(categories).__name__,
    "is_likert" : type(is_likert).__name__,
}


# ════════════════════════════════════════════════════════════════
# CONCEPT 5 – Functions
#   A reusable block of code defined with 'def'.
#   Each function below does one clear job.
# ════════════════════════════════════════════════════════════════
def section_header(title: str) -> None:
    """Print a formatted section header to the console."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def descriptive_stats(df: "pd.DataFrame", cols: list) -> "pd.DataFrame":
    """Return a tidy descriptive-stats table for the given columns."""
    desc = df[cols].describe().loc[["mean", "50%", "std", "min", "max"]]
    desc.index = ["Mean", "Median", "Std Dev", "Min", "Max"]
    return desc.round(2)


def friedman_test(df: "pd.DataFrame", cols: list) -> tuple:
    """
    Run Friedman's test across repeated-measure columns.
    Returns (chi2_statistic, p_value).
    """
    # CONCEPT 8 – Libraries (SciPy)
    #   stats.friedmanchisquare comes from scipy.stats.
    #   The * unpacks the list of Series into positional arguments.
    chi2, p = stats.friedmanchisquare(*[df[c] for c in cols])
    return chi2, p


def posthoc_wilcoxon(df: "pd.DataFrame", cols: list, alpha_level: float) -> list:
    """
    Pairwise Wilcoxon signed-rank tests with Bonferroni correction.
    Returns a list of tuples: (cat_a, cat_b, W, p, sig_label, median_diff).
    """
    pairs      = list(combinations(cols, 2))   # CONCEPT 3 – list()
    n_pairs    = len(pairs)
    alpha_bonf = alpha_level / n_pairs         # CONCEPT 1 – variable reuse
    results    = []                            # CONCEPT 3 – empty list to fill

    # CONCEPT 4 – Loops
    #   'for' iterates over every pair in the list.
    for cat_a, cat_b in pairs:
        w, p_val  = stats.wilcoxon(df[cat_a], df[cat_b], zero_method="wilcox")
        sig_label = "✓" if p_val < alpha_bonf else "✗"
        med_diff  = df[cat_a].median() - df[cat_b].median()
        results.append((cat_a, cat_b, w, p_val, sig_label, med_diff))

    return results, alpha_bonf


def rating_label(value: float) -> str:
    """Convert a numeric mean to a qualitative label."""
    if value >= 4.0:
        return "Excellent"
    elif value >= 3.0:
        return "Good"
    elif value >= 2.0:
        return "Fair"
    else:
        return "Poor"


# ════════════════════════════════════════════════════════════════
# CONCEPT 6 – Lambda Functions
#   A lambda is a small, anonymous, one-expression function.
#   Useful for short transformations passed to other functions.
# ════════════════════════════════════════════════════════════════

# Returns a bar colour: green if the value meets the neutral threshold, red otherwise.
bar_color = lambda v: "#2ecc71" if v >= neutral else "#e74c3c"

# Formats a p-value for printing: bold marker if below threshold.
fmt_sig = lambda p_val, threshold: "✓" if p_val < threshold else "✗"

# Rounds any number to 2 decimal places (used in list comprehensions below).
round2 = lambda x: round(x, 2)


# ════════════════════════════════════════════════════════════════
# CONCEPT 9 – DataFrames
#   A DataFrame is a 2-D table from pandas – rows × columns.
#   We load the CSV into one, clean it, and derive new columns.
# ════════════════════════════════════════════════════════════════

# CONCEPT 8 – Libraries (Pandas)
#   pd.read_csv() reads the file into a DataFrame.
df = pd.read_csv(FILE_PATH, skipinitialspace=True)

# CONCEPT 10 – Methods
#   Methods are functions that belong to an object.
#   .str.strip() is a method on the string-accessor of a Series.
#   .columns, .strip() etc. are all method/attribute calls on df.
df.columns      = df.columns.str.strip()      # remove whitespace from column names
df["Person"]    = df["Person"].str.strip()    # remove whitespace from person IDs

# Isolate only the rating columns as a new DataFrame.
ratings = df[categories]                       # CONCEPT 9 – DataFrame slice

# Add a derived column: each participant's average across all categories.
# .mean(axis=1) is a DataFrame method (axis=1 → across columns).
df["Avg"] = ratings.mean(axis=1).round(2)     # CONCEPT 10 – .mean(), .round()

# Add a qualitative label column using the rating_label function.
# .apply() is a DataFrame method that calls a function on every row value.
df["Label"] = df["Avg"].apply(rating_label)   # CONCEPT 10 – .apply()


# ════════════════════════════════════════════════════════════════
# ── 1. Raw Data ──────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════
section_header(f"{FILE_PATH}  –  Raw Data")     # CONCEPT 7 – Printing (via function)

# CONCEPT 7 – Printing
#   print() sends output to the console.
#   f-strings (f"...") embed variable values directly in the string.
print(df.to_string(index=False))

# Show the data-type summary we built earlier.
section_header("CONCEPT 2 – Data Types in this script")
for type_name, py_type in type_summary.items():   # CONCEPT 4 – Loop over dict
    print(f"  {type_name:<12} → {py_type}")        # CONCEPT 7 – f-string print


# ════════════════════════════════════════════════════════════════
# ── 2. Descriptive Statistics ────────────────────────────────────
# ════════════════════════════════════════════════════════════════
section_header("Descriptive Statistics (per category)")
desc_table = descriptive_stats(df, categories)    # CONCEPT 5 – call a function
print(desc_table.to_string())

# CONCEPT 4 – Loops
#   Iterate over categories and print a one-line summary each.
section_header("Per-Category Summary (loop + lambda)")
for cat in categories:                            # CONCEPT 4 – for loop
    mean_val = round2(df[cat].mean())             # CONCEPT 6 – lambda call
    label    = rating_label(mean_val)             # CONCEPT 5 – function call
    print(f"  {cat:<10}  mean = {mean_val}  →  {label}")


# ════════════════════════════════════════════════════════════════
# ── 3. Per-Participant Averages ──────────────────────────────────
# ════════════════════════════════════════════════════════════════
section_header("Per-Participant Average Rating")
print(df[["Person", "Avg", "Label"]].to_string(index=False))

# CONCEPT 3 – Lists
#   Build a plain Python list of averages with a list comprehension.
avg_list: list = [round2(df.loc[i, "Avg"]) for i in df.index]
print(f"\n  Averages as a Python list: {avg_list}")
print(f"  Type: {type(avg_list).__name__},  length: {len(avg_list)}")


# ════════════════════════════════════════════════════════════════
# ── 4. Friedman Test ─────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════
section_header("Friedman Test  (differences across categories)")
chi2_stat, p_value = friedman_test(df, categories)   # CONCEPT 5 – function
print(f"  χ² = {chi2_stat:.3f},  p = {p_value:.4f}")
print(f"  Result (α = {ALPHA}): {fmt_sig(p_value, ALPHA)}",  # CONCEPT 6 – lambda
      "Significant" if p_value < ALPHA else "Not significant")


# ════════════════════════════════════════════════════════════════
# ── 4b. Post-hoc Wilcoxon + Bonferroni ───────────────────────────
# ════════════════════════════════════════════════════════════════
posthoc_results, alpha_bonf = posthoc_wilcoxon(df, categories, ALPHA)
n_pairs = len(posthoc_results)

section_header("Post-hoc Pairwise Wilcoxon Signed-Rank Tests")
print(f"  Bonferroni correction: α = {ALPHA} / {n_pairs} pairs = {alpha_bonf:.4f}")
print(f"  {'Pair':<22}  {'W':>7}  {'p-value':>9}  {'Sig (Bonf.)':>12}  {'Median diff':>12}")
print("  " + "-" * 68)

# CONCEPT 4 – Loops (unpacking a list of tuples)
for cat_a, cat_b, w, p_val, sig_label, med_diff in posthoc_results:
    print(f"  {cat_a} vs {cat_b:<14}  {w:>7.1f}  {p_val:>9.4f}"
          f"  {sig_label:>12}  {med_diff:>+12.1f}")

print(f"\n  ✓ = p < {alpha_bonf:.4f} (Bonferroni-corrected)")


# ════════════════════════════════════════════════════════════════
# ── 5. Spearman Correlation ───────────────────────────────────────
# ════════════════════════════════════════════════════════════════
section_header("Spearman Correlation Matrix")

# CONCEPT 10 – Methods
#   .corr() is a DataFrame method; method="spearman" is a parameter.
corr = ratings.corr(method="spearman")
print(corr.round(2).to_string())


# ════════════════════════════════════════════════════════════════
# ── 6. Plots ─────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(3, 2, figsize=(12, 13))
fig.suptitle(title_str, fontsize=14, fontweight="bold")   # CONCEPT 1 – variable

means = ratings.mean()    # CONCEPT 10 – DataFrame method
stds  = ratings.std()     # CONCEPT 10 – DataFrame method

# 6a. Mean ± Std bar chart
ax = axes[0, 0]
bars = ax.bar(categories, means, yerr=stds, capsize=5, color=palette, alpha=0.85)
ax.set_ylim(0, 6)
ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
ax.set_title("Mean Rating ± Std Dev")
ax.set_ylabel("Rating (1–5)")
# CONCEPT 4 – Loop + CONCEPT 6 – enumerate used with zip
for i, (bar, m) in enumerate(zip(bars, means)):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + stds.iloc[i] + 0.1,
            f"{m:.2f}", ha="center", va="bottom", fontsize=9)

# 6b. Box plot
ax = axes[0, 1]
# CONCEPT 3 – List comprehension builds the data list inline
bp = ax.boxplot([ratings[c] for c in categories],   # CONCEPT 3 – list comp
                tick_labels=categories, patch_artist=True,
                medianprops=dict(color="black", linewidth=2))
for patch, color in zip(bp["boxes"], palette):       # CONCEPT 4 – loop
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
ax.set_ylim(0, 6)
ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
ax.set_title("Distribution per Category")
ax.set_ylabel("Rating (1–5)")

# 6c. Heatmap of raw ratings
ax = axes[1, 0]
im = ax.imshow(ratings.values, aspect="auto", cmap="YlOrRd",
               vmin=SCALE_MIN, vmax=SCALE_MAX)        # CONCEPT 1 – variables
ax.set_xticks(range(len(categories)))
ax.set_xticklabels(categories)
ax.set_yticks(range(len(df)))
ax.set_yticklabels(df["Person"])
ax.set_title("Rating Heatmap (Participant × Category)")
# CONCEPT 4 – Nested loops to annotate every cell
for i in range(len(df)):
    for j in range(len(categories)):
        ax.text(j, i, str(ratings.values[i, j]),
                ha="center", va="center", fontsize=9)
plt.colorbar(im, ax=ax, label="Rating")

# 6d. Per-participant average bar chart
ax = axes[1, 1]
avg_sorted  = df.sort_values("Avg")                   # CONCEPT 10 – .sort_values()
# CONCEPT 6 – Lambda used inside a list comprehension
bar_colors  = [bar_color(v) for v in avg_sorted["Avg"]]
ax.barh(avg_sorted["Person"], avg_sorted["Avg"], color=bar_colors, alpha=0.8)
ax.axvline(neutral, color="gray", linestyle="--", linewidth=1,
           label=f"Neutral ({neutral})")              # CONCEPT 1 – variable in f-string
ax.set_xlim(0, SCALE_MAX)
ax.set_title("Per-Participant Average Rating")
ax.set_xlabel("Average Rating")
ax.legend(fontsize=8)

# 6e. Post-hoc p-value heatmap (lower triangle)
ax = axes[2, 0]
n = len(categories)
pval_matrix = np.ones((n, n))
sig_matrix  = np.zeros((n, n), dtype=bool)

# CONCEPT 4 – Loop over posthoc_results list
for cat_a, cat_b, w, p_val, sig_label, med_diff in posthoc_results:
    i, j = categories.index(cat_a), categories.index(cat_b)
    pval_matrix[i, j] = p_val
    pval_matrix[j, i] = p_val
    sig_matrix[i, j]  = (sig_label == "✓")
    sig_matrix[j, i]  = (sig_label == "✓")

mask    = np.triu(np.ones((n, n), dtype=bool), k=1)
display = np.where(mask, np.nan, pval_matrix)
cmap    = plt.cm.RdYlGn_r
cmap.set_bad("white")
im2 = ax.imshow(display, cmap=cmap, vmin=0, vmax=0.1, aspect="auto")
ax.set_xticks(range(n)); ax.set_xticklabels(categories, fontsize=9)
ax.set_yticks(range(n)); ax.set_yticklabels(categories, fontsize=9)
ax.set_title(f"Post-hoc p-values (Bonferroni α = {alpha_bonf:.4f})")
for i in range(n):
    for j in range(n):
        if i > j:
            weight = "bold" if sig_matrix[i, j] else "normal"
            color  = "white" if pval_matrix[i, j] < 0.03 else "black"
            ax.text(j, i, f"{pval_matrix[i,j]:.3f}",
                    ha="center", va="center", fontsize=8,
                    fontweight=weight, color=color)
        elif i == j:
            ax.text(j, i, "—", ha="center", va="center", fontsize=9, color="gray")
plt.colorbar(im2, ax=ax, label="p-value")

# 6f. Median difference for significant pairs
ax = axes[2, 1]
# CONCEPT 3 – List comprehension filters only significant pairs
sig_pairs = [(f"{a}\nvs\n{b}", md)
             for a, b, w, pp, s, md in posthoc_results if s == "✓"]
if sig_pairs:
    labels_sp, diffs_sp = zip(*sig_pairs)
    # CONCEPT 6 – Lambda inside list comprehension
    sp_colors = [bar_color(neutral + d) for d in diffs_sp]
    ax.bar(range(len(diffs_sp)), diffs_sp, color=sp_colors, alpha=0.8)
    ax.set_xticks(range(len(labels_sp)))
    ax.set_xticklabels(labels_sp, fontsize=8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Significant Pairs – Median Difference")
    ax.set_ylabel("Median diff (row − column)")
else:
    ax.text(0.5, 0.5, "No significant pairs\nafter Bonferroni correction",
            ha="center", va="center", transform=ax.transAxes, fontsize=11)
    ax.set_title("Significant Pairs – Median Difference")
    ax.axis("off")

plt.tight_layout()
out_path = "analysis_data/violy_10_analysis.png"
plt.savefig(out_path, dpi=150)
print(f"\nPlot saved → {out_path}")   # CONCEPT 7 – Printing
plt.show()


# ════════════════════════════════════════════════════════════════
# ── 7. Key Findings ──────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════
section_header("Key Findings")

top_cat    = means.idxmax()     # CONCEPT 10 – Series method
bottom_cat = means.idxmin()     # CONCEPT 10 – Series method
top_p      = df.loc[df["Avg"].idxmax(), "Person"]
bottom_p   = df.loc[df["Avg"].idxmin(), "Person"]
most_varied = stds.idxmax()
most_agreed = stds.idxmin()

# CONCEPT 7 – Printing with f-strings
print(f"  Highest-rated category : {top_cat:<10}  mean {means[top_cat]:.2f}"
      f"  ({rating_label(means[top_cat])})")
print(f"  Lowest-rated category  : {bottom_cat:<10}  mean {means[bottom_cat]:.2f}"
      f"  ({rating_label(means[bottom_cat])})")
print(f"  Most positive rater    : {top_p}   avg {df['Avg'].max():.2f}")
print(f"  Most critical rater    : {bottom_p}  avg {df['Avg'].min():.2f}")
print(f"  Most varied opinions   : {most_varied:<10}  σ = {stds[most_varied]:.2f}")
print(f"  Strongest consensus    : {most_agreed:<10}  σ = {stds[most_agreed]:.2f}")

# CONCEPT 2 – Data Types recap: show the Python type of key results
section_header("CONCEPT 2 – Data Types of key results")
print(f"  chi2_stat  → {type(chi2_stat).__name__}   value: {chi2_stat:.3f}")
print(f"  p_value    → {type(p_value).__name__}   value: {p_value:.4f}")
print(f"  categories → {type(categories).__name__}   length: {len(categories)}")
print(f"  df         → {type(df).__name__}   shape: {df.shape}")
print(f"  avg_list   → {type(avg_list).__name__}   values: {avg_list}")
