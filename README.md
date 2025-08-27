# Logistic Regression from Scratch: Shipwreck Classification

## Project Overview

This project demonstrates a foundational understanding of machine learning by implementing a Logistic Regression classifier from scratch using NumPy. The goal is to predict the likelihood of a newly discovered shipwreck being a "Treasure Galleon" based on its depth and cannon count, a binary classification problem. This showcases proficiency in core machine learning algorithms, mathematical implementation, and data visualization.

---

## Business Context & Problem Definition

Nautilus Analytics, a deep-sea exploration firm, aims to optimize its shipwreck identification process. Historically, identifying valuable wrecks has been a costly and time-consuming endeavor. This project develops a predictive model to differentiate between ordinary "Barren Wrecks" (Class 0) and high-value "Treasure Galleons" (Class 1) with high accuracy. This model will serve as a crucial tool for guiding future exploration efforts, reducing operational costs, and increasing the efficiency of treasure recovery missions.

---

## Data Description

A synthetic dataset has been generated to simulate historical shipwreck findings. Each record represents a discovered shipwreck and includes two primary features:

*   **Wreck Depth (meters):** The depth at which the shipwreck was found. Treasure galleons are often hypothesized to be in deeper, more challenging waters due to historical trade routes or strategic sinking.
*   **Cannon Count:** The number of cannons identified on the vessel. A higher cannon count typically indicates a larger, more heavily armed ship, which could be a warship or a merchant vessel protecting valuable cargo.

The target variable is binary: `0` for a Barren Wreck and `1` for a Treasure Galleon.

---

## Model Architecture: Logistic Regression from Scratch

This project implements Logistic Regression, a linear model for binary classification, entirely from fundamental NumPy operations. This demonstrates a deep understanding of the algorithm's mechanics, including:

*   **Sigmoid Function:** Transforms the linear output into a probability (0-1).
*   **Binary Cross-Entropy Loss:** Quantifies the difference between predicted probabilities and true labels.
*   **Gradient Descent:** Iteratively adjusts weights and bias to minimize the loss function.

The core components are encapsulated within the `LogisticRegression` class in `logistic_regression.py`.

---

## Files in this Repository

*   `data_generation.py`: Contains the `generate_galleon_data` function for creating the synthetic dataset.
*   `logistic_regression.py`: Implements the `LogisticRegression` class from scratch, including `_sigmoid`, `_compute_loss`, `fit`, and `predict` methods.
*   `main.py`: The main script to run the entire pipeline: data generation, model training, evaluation, and plot generation.
*   `logistic_regression.ipynb`: A Jupyter Notebook providing a detailed, step-by-step walkthrough of the project, including code execution and inline explanations. This is great for an interactive overview.
*   `requirements.txt`: Lists all necessary Python libraries for setting up the environment.
*   `.gitignore`: Specifies files and directories to be ignored by Git (e.g., `__pycache__`, virtual environments, plot outputs until they are explicitly created).
*   `images/`: Directory to store generated visualization images (loss curve, confusion matrix, decision boundary).

---

## How to Run the Project

To run this project locally, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/YourUsername/Shipwreck_Classification_Logistic_Regression.git
    cd Shipwreck_Classification_Logistic_Regression
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    # On Windows:
    .\venv\Scripts\activate
    # On macOS/Linux:
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the main script:**
    This script will train the model, evaluate it, and save all generated plots to the `plots/` directory.
    ```bash
    python main.py
    ```

5.  **Explore the Jupyter Notebook (Optional):**
    If you prefer an interactive walkthrough, you can open and run the Jupyter Notebook:
    ```bash
    jupyter notebook notebook.ipynb
    ```

---

## Future Enhancements

*   Experiment with different optimization algorithms (e.g., Adam, SGD with momentum).
*   Add regularization (L1 or L2) to prevent overfitting.
*   Implement more robust data scaling techniques.
*   Explore additional feature engineering based on shipwreck characteristics.
*   Extend to multi-class classification (e.g., adding a "Merchant Vessel" class).

---

## Author

**Adeyinka Odiaka** - https://www.linkedin.com/in/adeyinka-odiaka-8602b91aa/

---