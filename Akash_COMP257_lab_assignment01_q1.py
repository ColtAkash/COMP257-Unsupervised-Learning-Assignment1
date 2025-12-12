from sklearn.datasets import fetch_openml # type: ignore
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import IncrementalPCA


mnist = fetch_openml('mnist_784', version=1, as_frame=False)

X, y = mnist.data, mnist.target.astype(int)

df_Akash = pd.DataFrame(X)
df_Akash['label'] = y

print("Shape of X:", X.shape)
print("Shape of y:", y.shape)
df_Akash.head()

print("Standardizing the data...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

sample_images = []
for digit in range(10):
    # Find the first occurrence of this digit
    idx = (y == digit).nonzero()[0][0]
    sample_images.append(X[idx].reshape(28, 28))  # Reshape to 28x28

plt.figure(figsize=(10, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)  # 2 rows, 5 columns
    plt.imshow(sample_images[i], cmap="gray")  # Show image in grayscale
    plt.title(f"Digit {i}")
    plt.axis("off")  # Hide axis ticks

plt.tight_layout()
plt.show()

#PCA Implementation
from sklearn.decomposition import PCA 

pca = PCA(n_components = 2)
X2D = pca.fit_transform(X)
print("Shape of X2D:", X2D.shape)
print("Explained variance ratio:", pca.explained_variance_ratio_)


plt.figure(figsize=(8, 6))
scatter = plt.scatter(X2D[:, 0], X2D[:, 1], c=y, cmap="tab10", s=10, alpha=0.6)

# Add legend (digits 0–9)
plt.legend(*scatter.legend_elements(), title="Digits", bbox_to_anchor=(1.05, 1), loc="upper left")

#2D Plotting
plt.xlabel("1st Principal Component")
plt.ylabel("2nd Principal Component")
plt.title("MNIST Projected onto 2D PCA Hyperplane")
plt.show()

#Incremental PCA
n_components_ipca = 154
batch_size = 10000

print(f"\n--- Step 2: Applying Incremental PCA with {n_components_ipca} components ---")
ipca = IncrementalPCA(n_components=n_components_ipca)


print(f"Applying IPCA in batches of {batch_size}...")
for i in range(0, len(X_scaled), batch_size):
    X_batch = X_scaled[i:i + batch_size]
    ipca.partial_fit(X_batch)
    print(f"Processed batch {i // batch_size + 1}/{len(X_scaled) // batch_size}")

print("Incremental PCA training complete.")

#Transform and Inverse Transform

print("\n--- Step 3: Transforming and Reconstructing the Dataset ---")
# Transform the data to the reduced dimension
X_reduced = ipca.transform(X_scaled)

# Apply the inverse transform to reconstruct the dataset
X_reconstructed = ipca.inverse_transform(X_reduced)

print("PCA Configuration: IncrementalPCA(n_components=154)")

# Record the shapes of the datasets
print(f"Shape of the original dataset: {X_scaled.shape}")
print(f"Shape of the reduced dataset: {X_reduced.shape}")
print(f"Shape of the reconstructed dataset: {X_reconstructed.shape}")

# Transform and reconstruct the data
X_reduced = ipca.transform(X_scaled)
X_reconstructed = ipca.inverse_transform(X_reduced)
X_reconstructed_original_scale = scaler.inverse_transform(X_reconstructed)

# Define the provided plot_digits function
def plot_digits(instances, images_per_row=10, **options):
    """
    Plots a grid of MNIST digit images.
    """
    size = 28
    images_per_row = min(len(instances), images_per_row)
    images = [instance.reshape(size, size) for instance in instances]
    n_rows = (len(instances) - 1) // images_per_row + 1
    row_images = []
    n_empty = n_rows * images_per_row - len(instances)
    images.append(np.zeros((size, size * n_empty)))
    for row in range(n_rows):
        rimages = images[row * images_per_row : (row + 1) * images_per_row]
        row_images.append(np.concatenate(rimages, axis=1))
    image = np.concatenate(row_images, axis=0)
    plt.imshow(image, cmap=plt.cm.binary, **options)
    plt.axis("off")

# ----------------- Finalized Plotting Code -----------------
# Select images to plot
# Note: Using a fixed random seed for reproducibility
np.random.seed(42)
indices = np.random.choice(len(X), size=10, replace=False)

# Get the original and reconstructed images for plotting
X_original_plot = X[indices]
X_reconstructed_plot = X_reconstructed_original_scale[indices]

# Create the figure and subplots
plt.figure(figsize=(10, 5))

# Plot Original Images
plt.subplot(1, 2, 1)
plot_digits(X_original_plot, images_per_row=10)
plt.title("Original Images", fontsize=16)

# Plot Reconstructed Images
plt.subplot(1, 2, 2)
plot_digits(X_reconstructed_plot, images_per_row=10)
plt.title("Reconstructed Images", fontsize=16)

# Add a super title for clarity
plt.suptitle("MNIST Digit Reconstruction", fontsize=20, y=1.02)

# Adjust layout and display the plot
plt.tight_layout()
plt.show()


















