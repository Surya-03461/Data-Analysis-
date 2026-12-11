import numpy as np
import matplotlib.pyplot as plt
import math

np.random.seed(42)

plt.figure(figsize=(12, 4))

# 1. Binomial Distribution (n=10, p=0.5)
n, p = 10, 0.5
x_binom = np.arange(0, n + 1)
pmf_binom = [math.comb(n, k) * (p**k) * ((1 - p)**(n - k)) for k in x_binom]

plt.subplot(1, 3, 1)
plt.bar(x_binom, pmf_binom, color="steelblue", edgecolor="black")
plt.title("Binomial PMF (n=10, p=0.5)")
plt.xlabel("Successes (k)")
plt.ylabel("Probability")

# 2. Poisson Distribution (lambda=3)
lam = 3
x_pois = np.arange(0, 12)
pmf_pois = [(np.exp(-lam) * (lam**k)) / math.factorial(k) for k in x_pois]

plt.subplot(1, 3, 2)
plt.bar(x_pois, pmf_pois, color="coral", edgecolor="black")
plt.title("Poisson PMF (lambda=3)")
plt.xlabel("Events (k)")

# 3. Central Limit Theorem Demo (Population = Skewed Exponential)
population = np.random.exponential(scale=2.0, size=10000)
sample_means = [np.mean(np.random.choice(population, size=40)) for _ in range(1000)]

plt.subplot(1, 3, 3)
plt.hist(sample_means, bins=25, color="mediumseagreen", edgecolor="black", density=True)
plt.title("CLT: Means of 1000 Samples (n=40)")
plt.xlabel("Sample Mean")

plt.tight_layout()
plt.show() 