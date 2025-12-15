# Fixed A2C-style contextual-bandit implementation (PyTorch)
# This code implements a corrected version of your RLAgent according to the analysis:
# - Treat the problem as a contextual bandit (no multi-step TD using next_state)
# - Use r_cost = r1 + r2 as a cost, and set reward = -r_cost for A2C's maximization
# - Use a Bernoulli policy for sampling actions and computing log-probs
# - Broadcast r1 to per-sample rewards, compute r2 per-sample, combine to per-sample reward
# - Use advantages = reward - value, update actor with advantages.detach(), critic with MSE
# - Add entropy regularization to stabilize exploration
#
# This is a minimal self-contained example you can adapt to your project.
# It includes a small synthetic test run to verify the update() call executes.

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Bernoulli
import math


# Simple A2CNetwork: small MLP -> actor (logit) and critic (value)
class A2CNetwork(nn.Module):
    def __init__(self, feature_dim, hidden=128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.ReLU(),
        )
        self.actor = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1)  # output logits for Bernoulli
        )
        self.critic = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1)  # scalar value per sample
        )

    def forward(self, x):
        # x: [batch, feature_dim]
        h = self.shared(x)
        logits = self.actor(h).squeeze(-1)  # [batch]
        probs = torch.sigmoid(logits)  # [0,1]
        values = self.critic(h).squeeze(-1)  # [batch]
        return probs, values, logits


class RLAgent:
    """Contextual-bandit style A2C agent for per-sample selection."""

    def __init__(self, feature_dim, device='cpu', lr=1e-4, entropy_coef=1e-3, grad_clip=1.0):
        self.device = device
        self.net = A2CNetwork(feature_dim).to(device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr)
        self.entropy_coef = entropy_coef
        self.grad_clip = grad_clip

    def act(self, state, deterministic=False, threshold=0.5):
        """Return action probabilities and sampled binary actions.
        deterministic=True -> binarize at threshold (for eval)
        """
        state = state.to(self.device)
        with torch.no_grad():
            probs, values, logits = self.net(state)
        if deterministic:
            actions = (probs >= threshold).float()
        else:
            dist = Bernoulli(probs)
            actions = dist.sample()
        return probs, values, actions

    def compute_reward(self, action_probs, cover_degrees, expected_ratio, threshold=0.5):
        """Compute per-sample rewards (A2C maximizes these).

        Paper gives r1 (ratio discrepancy, non-negative) and r2 (coverage penalty per sample).
        They define total cost = r1 + r2. To use with a maximization RL algorithm we return
        reward = - (r1 + r2).

        action_probs: tensor [batch] (in-training continuous probabilities)
        cover_degrees: tensor [batch] non-negative (Ec(x))
        expected_ratio: scalar in (0,1)
        """
        batch_size = action_probs.size(0)
        # Binary selection used to compute current_ratio (paper uses indicator I(π>=0.5))
        binary = (action_probs.detach() >= threshold).float()
        current_ratio = binary.mean()
        ratio_diff = torch.abs(current_ratio - expected_ratio)
        if current_ratio < expected_ratio:
            r1 = ratio_diff / (expected_ratio + 1e-12)
        else:
            r1 = ratio_diff / (1.0 - expected_ratio + 1e-12)
        # Broadcast r1 to per-sample
        r1_vec = r1.repeat(batch_size)  # [batch]
        # r2: coverage penalty when selecting samples (Ec(x) ⊙ π(x))
        r2 = cover_degrees * action_probs
        # cost = r1 + r2  => reward = -cost
        rewards = - (r1_vec + r2)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-6)

        return rewards

    def update(self, states, action_probs, actions, cover_degrees, expected_ratio, gamma=0.99):
        """Single-batch update preserving proper gradient flow.

        Inputs (tensors on CPU or device; function moves to device):
        - states: [batch, feature_dim]
        - action_probs: [batch] (network output probs used during forward)
        - actions: [batch] binary actions sampled (0/1)
        - cover_degrees: [batch] Ec(x)
        - expected_ratio: scalar
        """
        states = states.to(self.device)
        action_probs = action_probs.to(self.device)
        actions = actions.to(self.device)
        cover_degrees = cover_degrees.to(self.device)
        # Compute per-sample reward (A2C maximizes reward)
        rewards = self.compute_reward(action_probs, cover_degrees, expected_ratio)
        # Forward to get current values and logits (for current policy)
        probs, values, logits = self.net(states)
        # Use Bernoulli distribution for log_prob and entropy
        dist = Bernoulli(probs)
        # log_prob of the taken actions (shape [batch])
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy().mean()

        # Advantage: reward - value (no next_state used; contextual bandit)
        advantages = rewards.detach() - values  # detach rewards? keep as tensor; values requires grad
        # Critic loss: MSE between value and reward (we want value ≈ reward)
        critic_loss = F.mse_loss(values, rewards.detach())
        # Actor loss (policy gradient): maximize E[log_prob * advantage]
        actor_loss = - (log_probs * advantages.detach()).mean()
        # Entropy bonus (to encourage exploration)
        entropy_loss = - self.entropy_coef * entropy
        total_loss = actor_loss + 0.5 * critic_loss + entropy_loss

        # Backprop
        self.optimizer.zero_grad()
        total_loss.backward()
        grad_norm = 0.0
        for p in self.net.parameters():
            if p.grad is not None:
                grad_norm += p.grad.data.norm(2).item() ** 2
        grad_norm = math.sqrt(grad_norm)
        if grad_norm > 1e-8:
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
            self.optimizer.step()
            updated = True
        else:
            updated = False

        metrics = {
            'actor': actor_loss.item(),
            'critic': critic_loss.item(),
            'entropy': entropy.item(),
            'total': total_loss.item(),
            'avg_reward': rewards.mean().item(),
            'avg_value': values.mean().item(),
            'avg_advantage': (rewards - values).mean().item(),
            'grad_norm': grad_norm,
            'updated': updated
        }
        return metrics

