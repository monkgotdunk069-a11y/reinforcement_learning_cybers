"""CyberShield-RL: DQN-based intrusion detection and automated defence (educational simulator)."""
from .defense_env import ACTIONS, DefenseConfig, DefenseEnv
from .detector import DQNDetector
from .dqn import DQNAgent, DQNConfig, train_agent
from .ids_env import IDSEnv, default_reward_matrix
from .traffic import CLASSES, FEATURES

__all__ = ["ACTIONS", "CLASSES", "FEATURES", "DefenseConfig", "DefenseEnv", "DQNAgent", "DQNConfig",
           "DQNDetector", "IDSEnv", "default_reward_matrix", "train_agent"]
