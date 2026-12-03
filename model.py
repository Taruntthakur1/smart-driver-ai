import random
import gymnasium as gym
import numpy as np

env = gym.make('Taxi-v4')

# Hyperparameters 
alpha = 0.1          # Learning rate (0.9 se 0.1 )
gamma = 0.95         # Discount factor
epsilon = 1.0        # Exploration rate
epsilon_decay = 0.9995
min_epsilon = 0.01
num_episodes = 10000
max_steps = 200      # Taxi 200 steps 

# 1. Q-Table Initialize 
# Taxi-v3  500 states and 6 actions
state_size = env.observation_space.n   # 500 
action_size = env.action_space.n       #  6 

q_table = np.zeros((state_size, action_size))

# 2. (Epsilon-Greedy Policy)
def choose_action(state):
    if random.uniform(0, 1) < epsilon:
        return env.action_space.sample() # Random action (Exploration)
    else:
        return np.argmax(q_table[state]) # Best action (Exploitation)   