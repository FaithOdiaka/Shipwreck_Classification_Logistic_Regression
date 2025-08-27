import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# Import your custom modules
from data_generation import generate_galleon_data
from logistic_regression import LogisticRegression

# --- Configuration ---
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("talk")
OUTPUT_DIR = "plots" # Directory to save plots
import os
os.makedirs(OUTPUT_DIR, exist_ok=True) # Create the directory if it doesn't exist

def main():
    # --- Data Generation ---
    print("Generating synthetic shipwreck data...")
    X, y = generate_galleon_data(n_samples=1000, random_seed=42)
    y = y.flatten() # Ensure y is 1D for sklearn's train_test_split stratify

    # --- Data Splitting ---
    print("Splitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set shape: X_train={X_train.shape}, y_train={y_train.shape}")
    print(f"Test set shape: X_test={X_test.shape}, y_test={y_test.shape}")

    # --- Model Training ---
    print("\nTraining Logistic Regression Model:")
    model = LogisticRegression(learning_rate=0.001, n_iterations=10000, verbose=True)
    model.fit(X_train, y_train.reshape(-1, 1)) # Reshape y_train for model.fit

    # --- Model Evaluation ---
    print("\n--- Model Performance on Test Set ---")
    predictions = model.predict(X_test).flatten() # Flatten predictions for accuracy_score
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"This indicates the model correctly identifies shipwreck types {accuracy * 100:.2f}% of the time.")

    # --- Plotting Loss Curve ---
    print("Generating Loss Curve plot...")
    plt.figure(figsize=(10, 6))
    plt.plot(model.loss_history, color='skyblue', linewidth=2)
    plt.title("Model Training: Binary Cross-Entropy Loss Curve", fontsize=16)
    plt.xlabel("Iteration", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"))
    plt.close() # Close plot to free memory

    # --- Plotting Confusion Matrix ---
    print("Generating Confusion Matrix plot...")
    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Barren Wreck (Predicted 0)', 'Treasure Galleon (Predicted 1)'],
                yticklabels=['Barren Wreck (True 0)', 'Treasure Galleon (True 1)'])
    plt.title('Confusion Matrix: Prediction Performance', fontsize=16)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    plt.close()

    # --- Decision Boundary Visualization ---
    print("Generating Decision Boundary plot...")
    fig, ax = plt.subplots(figsize=(12, 8))
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolor='k', alpha=0.7, s=80,
                         label="Shipwreck Data Points")

    x1_min, x1_max = X[:, 0].min() - 20, X[:, 0].max() + 20
    x2_min, x2_max = X[:, 1].min() - 5, X[:, 1].max() + 5
    x1_plot = np.linspace(x1_min, x1_max, 100)
    w = model.weights.flatten()
    b = model.bias

    if abs(w[1]) > 1e-8:
        x2_plot = -(w[0] * x1_plot + b) / w[1]
        ax.plot(x1_plot, x2_plot, 'k--', lw=3, label="Decision Boundary")
    else:
        x_intercept = -b / w[0] if abs(w[0]) > 1e-8 else None
        if x_intercept is not None:
            ax.axvline(x=x_intercept, color='k', linestyle='--', lw=3, label="Decision Boundary")

    ax.set_title("Shipwreck Classification: Decision Boundary", fontsize=18, fontweight='bold', pad=15)
    ax.set_xlabel("Wreck Depth (meters)", fontsize=14)
    ax.set_ylabel("Cannon Count", fontsize=14)
    ax.set_xlim(x1_min, x1_max)
    ax.set_ylim(x2_min, x2_max)

    legend1 = ax.legend(*scatter.legend_elements(), title="True Wreck Type", loc="upper left", fontsize=12)
    ax.add_artist(legend1)
    ax.legend(loc='lower right', fontsize=12)
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.set_facecolor('#f8f9fa')
    fig.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "decision_boundary.png"))
    plt.close()
    print("All plots generated and saved to 'plots/' directory.")

if __name__ == "__main__":
    main()