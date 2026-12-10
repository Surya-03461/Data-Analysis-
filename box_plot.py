import numpy as np
import matplotlib.pyplot as plt

# 1. Sample with a few outliers
data = [12, 15, 18, 20, 22, 24, 25, 28, 30, 32, 35, 38, 40, 65, 72]

mean_val = np.mean(data)  
median_val = np.median(data)
q1,q3 = np.percentile(data,[25,75])     
iqr = q3-q1     
#Calculating lower and upper whiskers/fences 
lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr
outliers = [x for x in data if x < lower_fence or x > upper_fence]

print(f"Mean: {mean_val:.2f} | Median: {median_val:.2f}")
print(f"Q1: {q1} | Q3: {q3} | IQR: {iqr}")
print(f"Outliers: {outliers}")

# 3. Plotting Box Plot & Distribution (Histogram) side-by-side
plt.figure(figsize=(10, 4))

# Left Plot: Box Plot
plt.subplot(1, 2, 1)
plt.boxplot(data, vert=True)
plt.title("Box Plot (5-Number Summary)")
plt.ylabel("Values")

# Right Plot: Distribution (Histogram)
plt.subplot(1, 2, 2)
plt.hist(data, bins=8, color="skyblue", edgecolor="black")
plt.axvline(mean_val, color="red", linestyle="--", label=f"Mean ({mean_val:.1f})")
plt.axvline(median_val, color="green", linestyle="-", label=f"Median ({median_val:.1f})")
plt.title("Data Distribution (Histogram)")
plt.xlabel("Values")
plt.ylabel("Frequency")
plt.legend()

plt.tight_layout()
plt.show()