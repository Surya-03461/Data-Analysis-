import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# 1. Data: Study Hours vs Exam Scores
hours = np.array([1, 2, 3, 4, 5, 6, 7, 8])
scores = np.array([48, 55, 63, 70, 78, 84, 91, 95])

# 2. Pearson & Spearman Correlation
r_pearson, _ = stats.pearsonr(hours, scores)
r_spearman, _ = stats.spearmanr(hours, scores)
print(f"Pearson r: {r_pearson:.4f} | Spearman rho: {r_spearman:.4f}")

# 3. Simple Linear Regression (OLS)
slope, intercept, r_val, p_val, std_err = stats.linregress(hours, scores)
predicted_scores = intercept + slope * hours
r_squared = r_val**2
print(f"Equation: y = {intercept:.2f} + {slope:.2f}x | R^2 = {r_squared:.4f}")

# 4. Time Series: 3-Period Simple Moving Average (SMA)
sales = np.array([100, 112, 108, 125, 130, 128, 145, 152])
sma_3 = np.convolve(sales, np.ones(3)/3, mode="valid")
print(f"3-Period Moving Average: {np.round(sma_3, 2)}")

# 5. Plot Regression Line & Residuals
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.scatter(hours, scores, color="blue", label="Actual Data")
plt.plot(hours, predicted_scores, color="red", label="OLS Regression Line")
plt.title("Simple Linear Regression")
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.legend()

plt.subplot(1, 2, 2)
residuals = scores - predicted_scores
plt.scatter(predicted_scores, residuals, color="purple")
plt.axhline(0, color="black", linestyle="--")
plt.title("Residual Analysis Plot")
plt.xlabel("Predicted Score")
plt.ylabel("Residuals (y - y_hat)")

plt.tight_layout()
plt.show()