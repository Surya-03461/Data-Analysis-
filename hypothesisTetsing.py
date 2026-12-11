import numpy as np
from scipy import stats

# 1. Two-Sample t-test (A/B Testing: Control vs New UI Conversion Times)
control_group = [12.1, 11.8, 12.5, 13.0, 11.9, 12.4, 12.2, 12.8]
variant_group = [10.8, 11.2, 10.5, 11.0, 10.9, 11.4, 10.7, 11.1]

t_stat, p_val = stats.ttest_ind(control_group, variant_group)
print(f"T-test -> t-stat: {t_stat:.3f}, p-value: {p_val:.5f}")
print("Decision:", "Reject H0 (Significant difference)" if p_val < 0.05 else "Fail to reject H0")

# 2. Chi-Square Goodness-of-Fit Test 
observed = [60, 45, 40, 55]
expected = [50, 50, 50, 50] 
chi2_stat, chi2_p = stats.chisquare(f_obs=observed, f_exp=expected)
print(f"\nChi-Square -> chi2: {chi2_stat:.3f}, p-value: {chi2_p:.4f}")

# 3. One-Way ANOVA (Comparing 3 ML Models across folds)
model_A = [82, 84, 83, 85, 81]
model_B = [88, 90, 89, 91, 87]
model_C = [79, 80, 78, 81, 77]

f_stat, anova_p = stats.f_oneway(model_A, model_B, model_C)
print(f"\nANOVA -> F-stat: {f_stat:.3f}, p-value: {anova_p:.6f}") 