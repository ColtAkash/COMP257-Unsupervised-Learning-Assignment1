# -*- coding: utf-8 -*-
"""
Created on Thu Sep 18 22:52:22 2025

@author: Akash
"""

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.datasets import make_swiss_roll
from sklearn.decomposition import KernelPCA

# 1. Generate the Swiss roll Dataset
X_swiss_Akash, t = make_swiss_roll(n_samples=1000, noise=0.2, random_state=42)

# 2. Plot the 3D figure
fig = plt.figure(figsize=(7, 6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X_swiss_Akash[:, 0], X_swiss_Akash[:, 1], X_swiss_Akash[:, 2], c=t, cmap=plt.cm.Spectral)
ax.view_init(10, -70)
ax.set_xlabel("$x_1$", fontsize=18)
ax.set_ylabel("$x_2$", fontsize=18)
ax.set_zlabel("$x_3$", fontsize=18)
fig.savefig("swiss_roll_plot.png")
plt.show()

# 3. Apply Kernel PCA with Linear, RBF, and Sigmoid
lin_pca = KernelPCA(n_components=2, kernel="linear", fit_inverse_transform=True)
rbf_pca = KernelPCA(n_components=2, kernel="rbf", gamma=0.002, fit_inverse_transform=True)
sig_pca = KernelPCA(n_components=2, kernel="sigmoid", gamma=0.002, coef0=1, fit_inverse_transform=True)

# 4. Visualize and Compare
plt.figure(figsize=(11, 4))
for subplot, pca, title in (
    (131, lin_pca, "Linear kernel"),
    (132, rbf_pca, "RBF kernel, $\gamma=0.002$"),
    (133, sig_pca, "Sigmoid kernel, $\gamma=0.002, coef0=1$")
):
    X_reduced = pca.fit_transform(X_swiss_Akash)
    plt.subplot(subplot)
    plt.title(title, fontsize=14)
    plt.scatter(X_reduced[:, 0], X_reduced[:, 1], c=t, cmap=plt.cm.hot)
    plt.xlabel("$z_1$", fontsize=18)
    if subplot == 131:
        plt.ylabel("$z_2$", fontsize=18, rotation=0)
    plt.grid(True)

plt.tight_layout()
plt.show()

from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Define the target variable for classification
y = t > 6.9

# Build the pipeline
pipeline = Pipeline([
    ('kpca', KernelPCA(n_components=2)),
    ('log_reg', LogisticRegression())
])

# Define the parameter grid for GridSearchCV
param_grid = {
    'kpca__kernel': ['rbf', 'poly', 'sigmoid'],
    'kpca__gamma': [0.01, 0.1, 1.0, 10.0]
}

# Perform Grid Search
grid_search = GridSearchCV(pipeline, param_grid, cv=3)
grid_search.fit(X_swiss_Akash, y)

# Print the best parameters and score
print("Best parameters found by GridSearchCV:")
print(grid_search.best_params_)
print("Best cross-validation accuracy:")
print(grid_search.best_score_)


# 1. Get best parameters from GridSearchCV
best_kernel = grid_search.best_params_['kpca__kernel']
best_gamma = grid_search.best_params_['kpca__gamma']

# 2. Apply KernelPCA with best config
best_kpca = KernelPCA(n_components=2, kernel=best_kernel, gamma=best_gamma)
X_kpca = best_kpca.fit_transform(X_swiss_Akash)

# 3. Plot 2D projection
plt.figure(figsize=(8,6))
scatter = plt.scatter(X_kpca[:, 0], X_kpca[:, 1], c=y, cmap='coolwarm', edgecolor='k', s=40)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title(f"KernelPCA Projection using {best_kernel} kernel (gamma={best_gamma})")
plt.colorbar(scatter, label="Class (y = t > 6.9)")
plt.show()
