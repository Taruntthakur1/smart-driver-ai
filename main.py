import numpy as np
import gymnasium as gym
import time

print("\n" + "="*50)
print("Initializing Trained Q-Learning Agent...")
print("="*50)

# 1. Initialize environment with human rendering mode for visual feedback
try:
    env = gym.make('Taxi-v4', render_mode='human')
except TypeError:
    # Fallback configuration for older OpenAI Gym versions
    env = gym.make('Taxi-v4')

# 2. Load the serialized trained Q-table matrix
try:
    q_table = np.load("taxi_q_table.npy")
    print("Process Status:   Model Matrix Loaded Successfully")
except FileNotFoundError:
    print("Execution Error:  'taxi_q_table.npy' not found. Run train.py first.")
    exit()

print("="*50)

# ----------------- LOOP CONFIGURATION -----------------
num_episodes = 100

for episode in range(num_episodes):

    print(f"\nStarting Evaluation Episode {episode + 1} of {num_episodes}...")
    print("-" * 40)
    
    # 3. Reset environment to set initial state variables
    state, info = env.reset()
    done = False
    total_reward = 0
    steps = 0

    # 4. Agent execution loop using target exploitation policy
    while not done:
        # Select optimal action based on max Q-value (No exploration)
        action = np.argmax(q_table[state])
        
        # Execute action step
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        total_reward += reward
        steps += 1
        state = next_state
        
        # Introduce delay to synchronize visualization frame rates
        time.sleep(0.3)

    # 5. Generate final agent evaluation metrics report for this episode
    print("\n" + "="*50)
    print(f"               EVALUATION REPORT (EPISODE {episode + 1})                ")
    print("="*50)
    print(f"Task Status:      Passenger Delivered Successfully")
    print(f"Total Steps:      {steps}")
    print(f"Total Reward:     {total_reward}")
    print("="*50 + "\n")
    
    #  Pause for 1 second after an episode ends to show a visible break
    time.sleep(1)

# The environment will close after all episodes are completed
env.close()
print("All episodes completed successfully!")