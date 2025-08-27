def generate_galleon_data(n_samples=200, random_seed=None):
    """
    Generates a synthetic dataset of historical shipwreck findings for binary classification.

    Args:
        n_samples (int): Total number of samples to generate. Must be an even number.
        random_seed (int, optional): Seed for reproducibility. Defaults to None.

    Returns:
        tuple:
            - X (np.ndarray): Feature matrix (Wreck Depth, Cannon Count).
            - y (np.ndarray): Target vector (0 for Barren Wreck, 1 for Treasure Galleon).
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    n_half = n_samples // 2

    # Barren Wrecks (Class 0) 
    # Representing typical merchant ships or smaller vessels
    barren_depth = np.random.normal(loc=250, scale=80, size=(n_half, 1))
    barren_cannons = np.random.normal(loc=15, scale=5, size=(n_half, 1))
    barren_features = np.hstack((barren_depth, barren_cannons))
    barren_labels = np.zeros((n_half, 1))

    # Treasure Galleons (Class 1) 
    # Representing heavily armed and often sunk in deeper, more treacherous waters
    treasure_depth = np.random.normal(loc=400, scale=60, size=(n_half, 1))
    treasure_cannons = np.random.normal(loc=40, scale=8, size=(n_half, 1))
    treasure_features = np.hstack((treasure_depth, treasure_cannons))
    treasure_labels = np.ones((n_half, 1))

    # Combine and shuffle the dataset
    X = np.vstack((barren_features, treasure_features))
    y = np.vstack((barren_labels, treasure_labels))
    
    # Ensure cannon counts are non-negative integers as cannons cannot be fractional or negative
    X[:, 1] = np.maximum(0, X[:, 1]).astype(int)

    # Permute rows to mix classes randomly
    permutation = np.random.permutation(len(X))
    X = X[permutation]
    y = y[permutation]

    return X, y