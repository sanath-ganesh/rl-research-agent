import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque


class DQN(nn.Module):
    def __init__(self, state_dim, n_actions, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, s, a, r, ns, d):
        self.buffer.append((s, a, r, ns, d))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, ns, d = map(np.array, zip(*batch))
        return s, a, r, ns, d

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(
        self,
        state_dim,
        n_actions,
        lr=1e-3,
        gamma=0.99,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=0.995,
        target_update_freq=100,
        buffer_capacity=10000,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.step_count = 0
        self.target_update_freq = target_update_freq

        self.policy_net = DQN(state_dim, n_actions).to(self.device)
        self.target_net = DQN(state_dim, n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(capacity=buffer_capacity)

    def select_action(self, state_vec):
        """
        Epsilon-greedy action selection.
        """
        self.step_count += 1
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        state = torch.tensor(
            state_vec, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state)
        return int(q_values.argmax(dim=1).item())

    def set_eval_mode(self):
        """
        Use greedy policy at evaluation time.
        """
        self.epsilon = 0.0

    def update_epsilon(self):
        """
        Decay epsilon after each training step.
        """
        self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)

    def optimize(self, batch_size=32):
        """
        Run one gradient step of DQN if we have enough experience.
        """
        if len(self.buffer) < batch_size:
            return

        s, a, r, ns, d = self.buffer.sample(batch_size)
        s = torch.tensor(s, dtype=torch.float32, device=self.device)
        ns = torch.tensor(ns, dtype=torch.float32, device=self.device)
        a = torch.tensor(a, dtype=torch.int64, device=self.device)
        r = torch.tensor(r, dtype=torch.float32, device=self.device)
        d = torch.tensor(d, dtype=torch.float32, device=self.device)

        # Q(s,a)
        q_values = self.policy_net(s)
        q_sa = q_values.gather(1, a.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_net(ns)
            max_next_q = next_q_values.max(dim=1)[0]
            target = r + self.gamma * max_next_q * (1 - d)

        loss = nn.MSELoss()(q_sa, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Periodically update target network
        if self.step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
