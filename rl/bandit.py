import numpy as np


class LinUCBBandit:
    """
    LinUCB contextual bandit for choosing search tools.

    Each arm a has:
        A_a (d x d), initialized as I
        b_a (d), initialized as 0

    At each step with context x:
        theta_a = A_a^{-1} b_a
        ucb_a = x^T theta_a + alpha * sqrt(x^T A_a^{-1} x)
        choose arm with highest ucb_a
    """

    def __init__(self, n_arms, context_dim, alpha=1.0):
        self.n_arms = n_arms
        self.context_dim = context_dim
        self.alpha = alpha

        self.A = [np.eye(context_dim) for _ in range(n_arms)]
        self.b = [np.zeros((context_dim,)) for _ in range(n_arms)]

    def select_arm(self, context_vec):
        """
        context_vec: np.array shape (context_dim,)
        """
        best_arm = 0
        best_ucb = -np.inf
        for a in range(self.n_arms):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            mean = context_vec @ theta
            var = np.sqrt(context_vec @ A_inv @ context_vec)
            ucb = mean + self.alpha * var
            if ucb > best_ucb:
                best_ucb = ucb
                best_arm = a
        return best_arm

    def update(self, arm, context_vec, reward):
        """
        Update parameters for chosen arm after observing reward.
        """
        x = context_vec.reshape(-1, 1)
        self.A[arm] += x @ x.T
        self.b[arm] += reward * context_vec
