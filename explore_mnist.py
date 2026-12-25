import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.datasets import mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Inspect the dataset
print("Training images shape:", x_train.shape)
print("Training labels shape:", y_train.shape)

print("Testing images shape:", x_test.shape)
print("Testing labels shape:", y_test.shape)

print("\nImage data type:", x_train.dtype)
print("Minimum pixel value:", x_train.min())
print("Maximum pixel value:", x_train.max())

print("\nUnique labels:", np.unique(y_train))

plt.figure(figsize=(12, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.axis("off")

# Normalize image pixel values
x_train_normalized = x_train.astype("float32") / 255.0
x_test_normalized = x_test.astype("float32") / 255.0

# Add channel dimension (grayscale = 1 channel)
x_train_normalized = np.expand_dims(x_train_normalized, axis=-1)
x_test_normalized = np.expand_dims(x_test_normalized, axis=-1)

# Check the shapes
print("\nAfter preprocessing:")
print("Training shape:", x_train_normalized.shape)
print("Testing shape:", x_test_normalized.shape)

# Check normalized values
print("Data type:", x_train_normalized.dtype)
print("Minimum:", x_train_normalized.min())
print("Maximum:", x_train_normalized.max())

# Inspect the pixel values of the first image
first_image = x_train[0]

print("\nFirst image:")
print(first_image)

print("\nImage shape:", first_image.shape)
print("Image label:", y_train[0])

plt.tight_layout()
plt.show()

