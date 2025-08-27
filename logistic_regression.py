class LogisticRegression:
    """
    A Logistic Regression classifier implemented from scratch using NumPy.

    Attributes:
        learning_rate (float): The step size for gradient descent.
        n_iterations (int): The number of iterations to run gradient descent.
        verbose (bool): If True, prints loss at specified intervals during training.
        weights (np.ndarray): Learned coefficients for the features.
        bias (float): Learned intercept term.
        loss_history (list): Records the loss at each iteration during training.
    """
    def __init__(self, learning_rate=0.01, n_iterations=1000, verbose=False):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.verbose = verbose
        self.weights = None
        self.bias = None
        self.loss_history = []

    def _sigmoid(self, z):
        """
        Computes the sigmoid activation function.

        Args:
            z (np.ndarray): Linear model output.

        Returns:
            np.ndarray: Probabilities between 0 and 1.
        """
        # Clip values to prevent overflow warnings for large exponents
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def _compute_loss(self, y_true, y_pred_proba):
        """
        Calculates the Binary Cross-Entropy loss.

        Args:
            y_true (np.ndarray): True binary labels.
            y_pred_proba (np.ndarray): Predicted probabilities.

        Returns:
            float: The computed binary cross-entropy loss.
        """
        epsilon = 1e-9 # Small value to prevent log(0)
        loss = -1/len(y_true) * np.sum(
            y_true * np.log(y_pred_proba + epsilon) +
            (1 - y_true) * np.log(1 - y_pred_proba + epsilon)
        )
        return loss

    def fit(self, X, y):
        """
        Trains the Logistic Regression model using gradient descent.

        Args:
            X (np.ndarray): Training feature data.
            y (np.ndarray): True labels for training data.
        """
        n_samples, n_features = X.shape
        self.weights = np.zeros((n_features, 1))
        self.bias = 0
        y = y.reshape(-1, 1) # Ensure y is a column vector

        for i in range(self.n_iterations):
            # Linear model: Z = XW + B
            linear_model = np.dot(X, self.weights) + self.bias
            # Apply sigmoid to get predicted probabilities
            y_predicted_proba = self._sigmoid(linear_model)
            
            # Compute and record loss
            loss = self._compute_loss(y, y_predicted_proba)
            self.loss_history.append(loss)
            
            # Calculate gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted_proba - y))
            db = (1 / n_samples) * np.sum(y_predicted_proba - y)
            
            # Update weights and bias
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            if self.verbose and (i % (self.n_iterations // 10) == 0 or i == self.n_iterations - 1):
                print(f"Iteration {i}/{self.n_iterations}: Loss = {loss:.4f}")

    def predict(self, X, threshold=0.5):
        """
        Predicts binary labels (0 or 1) based on learned parameters.

        Args:
            X (np.ndarray): Feature data for prediction.
            threshold (float): Probability threshold for classification. Defaults to 0.5.

        Returns:
            np.ndarray: Predicted binary labels.
        """
        linear_model = np.dot(X, self.weights) + self.bias
        probabilities = self._sigmoid(linear_model)
        return (probabilities >= threshold).astype(int)