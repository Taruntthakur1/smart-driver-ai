import numpy as np
import gymnasium as gym
from model import env, alpha, gamma, num_episodes, max_steps, q_table, choose_action, epsilon_decay, min_epsilon

# Epsilon value ko dynamically track aur update karne ke liye model module import kiya
import model 

print("\n" + "="*50)
print("Initializing Q-Learning Training...")
print("="*50)

# Training execution loop
for episode in range(num_episodes):
    # Har episode ke shuru mein environment state ko reset karna
    state, info = env.reset()
    done = False
    
    for step in range(max_steps):
        # 1. Current policy (Epsilon)
        action = choose_action(state)
        
        # 2. Environment 
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        # 3. Q-Learning formula ke mutabik Q-table update karna
        best_next_action = np.argmax(q_table[next_state])
        td_target = reward + gamma * q_table[next_state][best_next_action]
        td_error = td_target - q_table[state][action]
        
        q_table[state][action] += alpha * td_error
        
        # State transition
        state = next_state
        
        if done:
            break
            
    # 4. Exploration rate (Epsilon) decay
    if model.epsilon > min_epsilon:
        model.epsilon *= epsilon_decay

    # Progress monitoring (Har 1000 episodes par logging)
    if (episode + 1) % 1000 == 0:
        print(f"Episode: {episode + 1:5d}/{num_episodes} | Current Epsilon: {model.epsilon:.4f}")

print("-" * 50)

# Trained weights/matrix serialization
np.save("taxi_q_table.npy", q_table)

print("Process Status:   Execution Completed")
print("Artifact Saved:   'taxi_q_table.npy'")
print("="*50 + "\n")