"""
Part 2 Final Assessment - Neural Network Architecture Comparison for Snake AI
===============================================================================
This script compares three different neural network architectures for DQN:
1. Baseline: 2 hidden layers (256-256) - Standard architecture
2. Increased: 4 hidden layers (512-512-256-256) - Wider and deeper
3. Deeper: 6 hidden layers with BatchNorm - Very deep architecture

Each architecture is trained for 500 episodes and results are compared.

Author: Shahzad Sadruddin
Student ID: 2513806
Date: December 2025
"""

# ==============================================================================
# IMPORTS
# ==============================================================================
import torch                         # PyTorch for neural networks
import torch.nn as nn               # Neural network modules
import torch.optim as optim         # Optimizers
import random                       # Random sampling
import numpy as np                  # Numerical operations
import time                         # Training time tracking
import json                         # Save results to JSON
from datetime import datetime       # Timestamps
from collections import deque       # Replay memory
from game import SnakeGameAI, Direction, Point  # Game environment
from model import QTrainer                       # Training class
import matplotlib.pyplot as plt                   # Visualization
import matplotlib
import os
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=UserWarning)
# Clear console and configure matplotlib
os.system('cls' if os.name == 'nt' else 'clear')
import shutil
matplotlib.use('Agg')  # Non-interactive backend (save only, no display)

# ==============================================================================
# HYPERPARAMETERS
# ==============================================================================
MAX_MEMORY = 100_000      # Replay memory capacity
BATCH_SIZE = 1000         # Mini-batch size for training
LR = 0.001               # Learning rate
GAMMA = 0.9              # Discount rate for future rewards
MAX_EPISODES = 500       # Episodes per architecture 
METRICS_WINDOW = 50      # Window for rolling averages (reduced from 100)
CHARTS_DIR = 'part2_charts'  # Directory for saving all charts

class ImprovedQTrainer:
    """Improved QTrainer with gradient clipping and weight decay"""
    def __init__(self, model, lr, gamma, gradient_clip=None):
        self.lr = lr
        self.gamma = gamma
        self.model = model
        # Add weight decay for regularization
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr, weight_decay=1e-5)
        self.criterion = nn.MSELoss()
        self.gradient_clip = gradient_clip
        
    def train_step(self, state, action, reward, next_state, done):
        state = torch.tensor(state, dtype=torch.float)
        next_state = torch.tensor(next_state, dtype=torch.float)
        action = torch.tensor(action, dtype=torch.long)
        reward = torch.tensor(reward, dtype=torch.float)
        
        if len(state.shape) == 1:
            # Add batch dimension if single sample
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            done = (done, )

        pred = self.model(state)
        target = pred.clone()
        
        for idx in range(len(done)):
            Q_new = reward[idx]
            if not done[idx]:
                with torch.no_grad():
                    Q_new = reward[idx] + self.gamma * torch.max(self.model(next_state[idx]))
            
            target[idx][torch.argmax(action[idx]).item()] = Q_new
        
        self.optimizer.zero_grad()
        loss = self.criterion(target, pred)
        loss.backward()
        
        # Apply gradient clipping if specified
        if self.gradient_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
        
        self.optimizer.step()

# ==============================================================================
# CUSTOM AGENT WITH ADAPTIVE EXPLORATION
# ==============================================================================

def reset_directory(dir_path):
    """Clear and recreate directory"""
    shutil.rmtree(dir_path, ignore_errors=True)
    os.makedirs(dir_path)

reset_directory(CHARTS_DIR)

class ArchAgent:
    """
    Custom DQN Agent that accepts different neural network architectures
    
    This agent is designed to work with multiple Q-Network architectures,
    allowing fair comparison between different model designs while keeping
    all other training parameters constant.
    """
    """Custom Agent that accepts different model architectures"""
    def __init__(self, model_class, hidden_size=256):
        self.n_games = 0
        self.epsilon = 0  # randomness
        self.gamma = 0.9  # discount rate
        self.memory = deque(maxlen=MAX_MEMORY)
        self.model = model_class(11, hidden_size, 3)  # state_size=11, hidden, action_size=3
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)
    
    def get_state(self, game):
        """Get the current state representation"""
        head = game.snake[0]
        point_l = Point(head.x - 20, head.y)
        point_r = Point(head.x + 20, head.y)
        point_u = Point(head.x, head.y - 20)
        point_d = Point(head.x, head.y + 20)
        
        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            # Danger straight
            (dir_r and game.is_collision(point_r)) or 
            (dir_l and game.is_collision(point_l)) or 
            (dir_u and game.is_collision(point_u)) or 
            (dir_d and game.is_collision(point_d)),

            # Danger right
            (dir_u and game.is_collision(point_r)) or 
            (dir_d and game.is_collision(point_l)) or 
            (dir_l and game.is_collision(point_u)) or 
            (dir_r and game.is_collision(point_d)),

            # Danger left
            (dir_d and game.is_collision(point_r)) or 
            (dir_u and game.is_collision(point_l)) or 
            (dir_r and game.is_collision(point_u)) or 
            (dir_l and game.is_collision(point_d)),
            
            # Move direction
            dir_l,
            dir_r,
            dir_u,
            dir_d,
            
            # Food location 
            game.food.x < game.head.x,  # food left
            game.food.x > game.head.x,  # food right
            game.food.y < game.head.y,  # food up
            game.food.y > game.head.y   # food down
        ]

        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        """Store experience in memory"""
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        """Train on batch from memory"""
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        """Train on single experience"""
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        """Choose action using epsilon-greedy"""
        # Random moves: tradeoff exploration / exploitation
        self.epsilon = 120 - self.n_games
        final_move = [0, 0, 0]
        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1

        return final_move

# ==============================================================================
# NEURAL NETWORK ARCHITECTURES
# ==============================================================================

class BaselineQNet(nn.Module):
    """Baseline: 2 Hidden Layers (Standard from lecture) - ORIGINAL"""
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        x = torch.relu(self.linear1(x))
        x = self.linear2(x)
        return x
    
    def get_name(self):
        return "Baseline (2 Layers - Original)"
    
    def save(self, file_name='model_baseline.pth'):
        torch.save(self.state_dict(), file_name)


class IncreasedQNet(nn.Module):
    """Increased: 4 Hidden Layers with Residual Connections"""
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        # Reduced layer sizes for better gradient flow
        self.linear1 = nn.Linear(input_size, 128)
        self.ln1 = nn.LayerNorm(128)  # LayerNorm works with single samples
        
        self.linear2 = nn.Linear(128, 128)
        self.ln2 = nn.LayerNorm(128)
        
        self.linear3 = nn.Linear(128, 64)
        self.ln3 = nn.LayerNorm(64)
        
        self.linear4 = nn.Linear(64, 64)
        self.ln4 = nn.LayerNorm(64)
        
        self.linear5 = nn.Linear(64, output_size)
        
        # Skip connection projections
        self.skip1 = nn.Linear(128, 128)
        self.skip2 = nn.Linear(64, 64)
        
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        # First block with residual
        identity1 = x
        x = torch.relu(self.ln1(self.linear1(x)))
        x = self.dropout(x) if self.training else x
        
        # Second block with residual connection
        identity2 = self.skip1(x) if x.shape[-1] == 128 else x
        x = torch.relu(self.ln2(self.linear2(x)))
        x = x + identity2  # Residual connection
        x = self.dropout(x) if self.training else x
        
        # Third block
        x = torch.relu(self.ln3(self.linear3(x)))
        x = self.dropout(x) if self.training else x
        
        # Fourth block with residual connection
        identity3 = self.skip2(x) if x.shape[-1] == 64 else x
        x = torch.relu(self.ln4(self.linear4(x)))
        x = x + identity3  # Residual connection
        x = self.dropout(x) if self.training else x
        
        x = self.linear5(x)
        return x
    
    def get_name(self):
        return "Increased (4 Layers + Residual)"
    
    def save(self, file_name='model_increased.pth'):
        torch.save(self.state_dict(), file_name)

class DeeperQNet(nn.Module):
    """Deeper: 7 Hidden Layers with Residual Connections and LayerNorm"""
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        # Narrow architecture for deep network
        self.linear1 = nn.Linear(input_size, 64)
        self.ln1 = nn.LayerNorm(64)
        
        self.linear2 = nn.Linear(64, 64)
        self.ln2 = nn.LayerNorm(64)
        
        self.linear3 = nn.Linear(64, 32)
        self.ln3 = nn.LayerNorm(32)
        
        self.linear4 = nn.Linear(32, 32)
        self.ln4 = nn.LayerNorm(32)
        
        self.linear5 = nn.Linear(32, 16)
        self.ln5 = nn.LayerNorm(16)
        
        self.linear6 = nn.Linear(16, 16)
        self.ln6 = nn.LayerNorm(16)
        
        self.linear7 = nn.Linear(16, 32)
        self.ln7 = nn.LayerNorm(32)
        self.linear8 = nn.Linear(32, output_size)
        
        
        # Skip connections
        self.skip1 = nn.Linear(64, 64)
        self.skip2 = nn.Linear(32, 32)
        self.skip3 = nn.Linear(16, 16)
        
        self.dropout = nn.Dropout(0.3)  # Higher dropout for deeper network
        
    def forward(self, x):
        # Block 1
        x = torch.relu(self.ln1(self.linear1(x)))
        x = self.dropout(x) if self.training else x
        
        # Block 2 with residual
        identity1 = self.skip1(x) if x.shape[-1] == 64 else x
        x = torch.relu(self.ln2(self.linear2(x)))
        x = x + identity1
        x = self.dropout(x) if self.training else x
        
        # Block 3
        x = torch.relu(self.ln3(self.linear3(x)))
        x = self.dropout(x) if self.training else x
        
        # Block 4 with residual
        identity2 = self.skip2(x) if x.shape[-1] == 32 else x
        x = torch.relu(self.ln4(self.linear4(x)))
        x = x + identity2
        x = self.dropout(x) if self.training else x
        
        # Block 5
        x = torch.relu(self.ln5(self.linear5(x)))
        x = self.dropout(x) if self.training else x
        
        # Block 6 with residual
        identity3 = self.skip3(x) if x.shape[-1] == 16 else x
        x = torch.relu(self.ln6(self.linear6(x)))
        x = x + identity3
        x = self.dropout(x) if self.training else x
        
        # Block 7
        x = torch.relu(self.ln7(self.linear7(x)))
        x = self.dropout(x) if self.training else x
        
        # Output layer
        x = self.linear8(x)
        return x
    
    def get_name(self):
        return "Deeper (7 Layers + Residual + LayerNorm)"
    
    def save(self, file_name='model_deeper.pth'):
        torch.save(self.state_dict(), file_name)



# ==============================================================================
# LIVE PLOTTING FUNCTION
# ==============================================================================

def plot_training_progress(scores, mean_scores, architecture_name, current_episode, record):
    """Update live training progress chart and save with episode number"""
    plt.clf()  # Clear current figure
    
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.8, 2.2, 2.2], hspace=0.45, wspace=0.35)
    
    # Top banner with live stats
    ax_banner = fig.add_subplot(gs[0, :])
    ax_banner.axis('off')
    current_score = scores[-1] if scores else 0
    current_mean = mean_scores[-1] if mean_scores else 0
    recent_avg = sum(scores[-100:]) / len(scores[-100:]) if len(scores) >= 100 else current_mean
    
    banner_text = (
        f"{architecture_name} - LIVE TRAINING\n"
        f"Episode: {current_episode}/{MAX_EPISODES}  |  "
        f"Current Score: {current_score}  |  "
        f"Mean Score: {current_mean:.2f}  |  "
        f"Record: {record}  |  "
        f"Avg(Last 100): {recent_avg:.2f}"
    )
    ax_banner.text(0.5, 0.5, banner_text, ha='center', va='center', 
                  fontsize=14, fontweight='bold', 
                  bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # Plot 1: Full Score and Mean Score over all episodes
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.plot(scores, label='Episode Score', color='#3498db', alpha=0.5, linewidth=1)
    ax1.plot(mean_scores, label='Cumulative Mean', color='#e74c3c', linewidth=2.5)
    ax1.axhline(y=record, color='#2ecc71', linestyle='--', linewidth=2, label=f'Best: {record}')
    ax1.set_xlabel('Episode', fontweight='bold', fontsize=10)
    ax1.set_ylabel('Score', fontweight='bold', fontsize=10)
    ax1.set_title('Complete Training History', fontweight='bold', fontsize=11, pad=12)
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_xlim(0, max(len(scores), 50))
    if scores:
        ax1.set_ylim(0, max(max(scores), record) * 1.1)
    
    # Plot 2: Recent scores bar chart (last 100)
    ax2 = fig.add_subplot(gs[1, 1])
    recent_start = max(0, len(scores) - 100)
    recent_scores = scores[recent_start:]
    colors = ['#2ecc71' if s >= recent_avg else '#e74c3c' for s in recent_scores]
    ax2.bar(range(len(recent_scores)), recent_scores, color=colors, alpha=0.7, width=1)
    if len(recent_scores) > 0:
        ax2.axhline(y=recent_avg, color='#f39c12', linestyle='-', linewidth=3, 
                   label=f'Avg: {recent_avg:.2f}')
    ax2.set_xlabel('Recent Episodes', fontweight='bold', fontsize=10)
    ax2.set_ylabel('Score', fontweight='bold', fontsize=10)
    ax2.set_title(f'Last {len(recent_scores)} Episodes Performance', fontweight='bold', fontsize=11, pad=12)
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Plot 3: Moving average (window of 50)
    ax3 = fig.add_subplot(gs[2, 0])
    if len(scores) >= 50:
        moving_avg = [sum(scores[max(0, i-49):i+1]) / min(i+1, 50) for i in range(len(scores))]
        ax3.plot(moving_avg, color='#9b59b6', linewidth=2.5)
        ax3.fill_between(range(len(moving_avg)), 0, moving_avg, alpha=0.3, color='#9b59b6')
    ax3.set_xlabel('Episode', fontweight='bold', fontsize=10)
    ax3.set_ylabel('Moving Avg Score', fontweight='bold', fontsize=10)
    ax3.set_title('Moving Average (Window=50)', fontweight='bold', fontsize=11, pad=12)
    ax3.grid(True, alpha=0.3, linestyle='--')
    
    # Plot 4: Score distribution histogram
    ax4 = fig.add_subplot(gs[2, 1])
    if scores:
        ax4.hist(scores, bins=20, color='#1abc9c', alpha=0.7, edgecolor='black')
        ax4.axvline(x=current_mean, color='#e74c3c', linestyle='--', linewidth=2, 
                   label=f'Mean: {current_mean:.2f}')
        ax4.axvline(x=record, color='#2ecc71', linestyle='--', linewidth=2, 
                   label=f'Best: {record}')
    ax4.set_xlabel('Score', fontweight='bold', fontsize=10)
    ax4.set_ylabel('Frequency', fontweight='bold', fontsize=10)
    ax4.set_title('Score Distribution', fontweight='bold', fontsize=11, pad=12)
    ax4.legend(loc='upper right', fontsize=9)
    ax4.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Save chart with episode number to preserve all charts
    os.makedirs(CHARTS_DIR, exist_ok=True)
    arch_short = architecture_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
    chart_filename = f'{arch_short}_ep{current_episode:03d}.png'
    chart_path = os.path.join(CHARTS_DIR, chart_filename)
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'✓ Chart saved: {chart_filename}')


# ==============================================================================
# EXPERIMENT LOGGER
# ==============================================================================
class ExperimentLogger:
    """Systematic logging of training experiments with hyperparameters and metrics"""
    
    def __init__(self, log_file):
        self.log_file = log_file
        self.start_time = None
        
        # Initialize log file with header
        with open(log_file, 'w') as f:
            f.write("=" * 100 + "\n")
            f.write(f"{'PART 2: ARCHITECTURE COMPARISON - EXPERIMENT LOG':^100}\n")
            f.write("=" * 100 + "\n")
            f.write(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 100 + "\n\n")
    
    def log_experiment_start(self, exp_type, config_name, hyperparams):
        """Log experiment start with hyperparameter configuration"""
        self.start_time = time.time()
        
        with open(self.log_file, 'a') as f:
            f.write("\n" + "=" * 100 + "\n")
            f.write(f"EXPERIMENT: {exp_type} - {config_name}\n")
            f.write("=" * 100 + "\n")
            f.write(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("HYPERPARAMETERS:\n")
            for key, value in hyperparams.items():
                f.write(f"  {key}: {value}\n")
            f.write("\n")
    
    def log_training_progress(self, episode, score, record, avg_score, observations=""):
        """Log training progress at regular intervals"""
        with open(self.log_file, 'a') as f:
            if episode % 50 == 0:
                f.write(f"\nEpisode {episode}: Score={score}, Record={record}, "
                       f"Avg(100)={avg_score:.2f}\n")
                if observations:
                    f.write(f"  Observations: {observations}\n")
    
    def log_experiment_end(self, results, analysis):
        """Log experiment completion with final results and analysis"""
        training_time = time.time() - self.start_time if self.start_time else 0
        
        with open(self.log_file, 'a') as f:
            f.write("\n" + "-" * 100 + "\n")
            f.write("FINAL RESULTS\n")
            f.write("-" * 100 + "\n")
            
            f.write(f"  Total Episodes: {results['total_episodes']}\n")
            f.write(f"  Best Score: {results['best_score']}\n")
            f.write(f"  Mean Score: {results['mean_score']:.2f}\n")
            f.write(f"  Worst Score: {results['worst_score']}\n")
            f.write(f"  Avg Last 100: {results['avg_last_100']:.2f}\n")
            f.write(f"  Avg First 100: {results['avg_first_100']:.2f}\n")
            f.write(f"  Improvement: {results['improvement']:.2f}\n")
            f.write(f"  Std Dev: {results['std_dev']:.2f}\n")
            f.write(f"  Training Time: {training_time/60:.2f} minutes\n\n")
            
            f.write("ANALYSIS & OBSERVATIONS:\n")
            for obs_type, obs_text in analysis.items():
                f.write(f"  {obs_type}: {obs_text}\n")
            
            f.write("\n" + "=" * 100 + "\n")
            f.write(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 100 + "\n\n")

# ==============================================================================
# TRAINING FUNCTION
# ==============================================================================

def train_architecture(model_class, architecture_name, hidden_size=256):
    """Train a specific architecture for 500 episodes"""
    print("\n" + "=" * 80)
    print(f"{'TRAINING: ' + architecture_name:^80}")
    print("=" * 80)
    
    start_time = time.time()
    plot_scores = []
    plot_mean_scores = []
    avg_scores_per_100 = []
    total_score = 0
    record = 0
    
    agent = ArchAgent(model_class, hidden_size)
    game = SnakeGameAI()
    
    # Initialize experiment logger
    log_file = os.path.join(CHARTS_DIR, f'part2_{architecture_name.lower().replace(" ", "_")}_log.txt')
    logger = ExperimentLogger(log_file)
    
    # Log hyperparameters
    hyperparams = {
        'Architecture': architecture_name,
        'Input Size': 11,
        'Hidden Size': hidden_size,
        'Output Size': 3,
        'Learning Rate': LR,
        'Gamma': GAMMA,
        'Memory Size': MAX_MEMORY,
        'Batch Size': BATCH_SIZE,
        'Episodes': MAX_EPISODES
    }
    logger.log_experiment_start('Architecture Comparison', architecture_name, hyperparams)

    total_params = sum(p.numel() for p in agent.model.parameters())
    print(f"\nArchitecture: {agent.model.get_name()}")
    print(f"Parameters: {total_params:,}")
    print(f"Episodes: {MAX_EPISODES}\n")
    
    while agent.n_games < MAX_EPISODES:
        state_old = agent.get_state(game)
        final_move = agent.get_action(state_old)
        reward, done, score = game.play_step(final_move)
        state_new = agent.get_state(game)
        agent.train_short_memory(state_old, final_move, reward, state_new, done)
        agent.remember(state_old, final_move, reward, state_new, done)

        if done:
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            if score > record:
                record = score
                agent.model.save()

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            
            if agent.n_games >= METRICS_WINDOW:
                avg_last_100 = sum(plot_scores[-METRICS_WINDOW:]) / METRICS_WINDOW
            else:
                avg_last_100 = mean_score
            avg_scores_per_100.append(avg_last_100)
            
            # Print EVERY episode result for detailed tracking
            print(f'Ep {agent.n_games:3d}/{MAX_EPISODES} | '
                  f'Score: {score:3d} | Record: {record:3d} | '
                  f'Avg(100): {avg_last_100:6.2f} | Mean: {mean_score:6.2f}')
            
            # Log progress with observations
            observations = ""
            if agent.n_games % 100 == 0:
                if avg_last_100 < 5:
                    observations = "Architecture struggling - low scores"
                elif avg_last_100 < 15:
                    observations = "Moderate learning - basic patterns emerging"
                else:
                    observations = "Strong performance - architecture performing well"
            logger.log_training_progress(agent.n_games, score, record, avg_last_100, observations)
            
            # Milestone summary every 100 episodes
            if agent.n_games % METRICS_WINDOW == 0:
                milestone_avg = sum(plot_scores[-METRICS_WINDOW:]) / METRICS_WINDOW
                print(f'\n{"═" * 80}')
                print(f'MILESTONE {agent.n_games//METRICS_WINDOW} - Episodes {agent.n_games - METRICS_WINDOW + 1}-{agent.n_games}')
                print(f'Avg: {milestone_avg:.2f} | Best: {max(plot_scores[-METRICS_WINDOW:])} | '
                      f'Worst: {min(plot_scores[-METRICS_WINDOW:])} | Overall Record: {record}')
                print(f'{"═" * 80}\n')
            
            # Update live chart every 50 episodes (less frequent to avoid slowing training)
            if agent.n_games % 50 == 0:
                plot_training_progress(plot_scores, plot_mean_scores, architecture_name, agent.n_games, record)
    
    # Close the game window properly after training completes
    try:
        import pygame
        pygame.quit()
    except:
        pass
    
    training_time = time.time() - start_time
    
    results = {
        'architecture': architecture_name,
        'model_name': agent.model.get_name(),
        'total_params': total_params,
        'training_time': training_time,
        'total_episodes': agent.n_games,
        'final_score': plot_scores[-1],
        'best_score': record,
        'mean_score': mean_score,
        'avg_last_100': avg_scores_per_100[-1],
        'avg_first_100': sum(plot_scores[:100]) / 100,
        'improvement': avg_scores_per_100[-1] - sum(plot_scores[:100]) / 100,
        'scores': plot_scores,
        'mean_scores': plot_mean_scores,
        'std_dev': np.std(plot_scores)
    }
    
    print(f"✓ Game window closed for {architecture_name}")
    print(f"{'=' * 80}\n")
    
    # Log final results and analysis
    results['worst_score'] = min(plot_scores)
    analysis = {
        'Training Stability': 'Stable' if np.std(plot_scores[-100:]) < np.std(plot_scores[:100]) else 'Variable',
        'Learning Progress': f"Improved by {results['improvement']:.2f} points",
        'Final Performance': f"Last 100 avg: {results['avg_last_100']:.2f}",
        'Architecture Efficiency': f"{total_params:,} parameters",
        'Performance Rating': 'Strong' if results['avg_last_100'] > 15 else ('Moderate' if results['avg_last_100'] > 10 else 'Needs Tuning')
    }
    logger.log_experiment_end(results, analysis)
    print(f"✓ Detailed log saved to '{log_file}'")

    return results# ==============================================================================
# COMPARISON
# ==============================================================================

def compare_results(all_results):
    print("\n" + "=" * 80)
    print(f"{'COMPARISON RESULTS':^80}")
    print("=" * 80)
    
    print(f"\n{'Architecture':<35} {'Params':>10} {'Best':>6} {'Mean':>8} {'Avg(100)':>9} {'Time(m)':>8}")
    print("─" * 80)
    
    for r in all_results:
        print(f"{r['model_name']:<35} {r['total_params']:>10,} {r['best_score']:>6} "
              f"{r['mean_score']:>8.2f} {r['avg_last_100']:>9.2f} {r['training_time']/60:>8.2f}")
    
    best = max(all_results, key=lambda x: x['avg_last_100'])
    print(f"\nBEST: {best['model_name']} with {best['avg_last_100']:.2f} avg score\n")
    
    # Create comprehensive comparison charts
    fig = plt.figure(figsize=(20, 13))
    gs = fig.add_gridspec(3, 3, hspace=0.40, wspace=0.35, top=0.94, bottom=0.06, left=0.06, right=0.97)
    
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    names = [r['model_name'].split('(')[0].strip() for r in all_results]
    
    # ========== ROW 1: Line Charts for Direct Comparison ==========
    
    # Plot 1: Episode Scores Over Time (All Architectures)
    ax1 = fig.add_subplot(gs[0, 0])
    for i, r in enumerate(all_results):
        ax1.plot(r['scores'], label=names[i], color=colors[i], alpha=0.4, linewidth=1)
    ax1.set_xlabel('Episode', fontweight='bold', fontsize=10)
    ax1.set_ylabel('Score', fontweight='bold', fontsize=10)
    ax1.set_title('Episode Scores - Direct Comparison', fontweight='bold', fontsize=11, pad=10)
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    # Plot 2: Cumulative Mean Scores (Critical Comparison)
    ax2 = fig.add_subplot(gs[0, 1])
    for i, r in enumerate(all_results):
        ax2.plot(r['mean_scores'], label=names[i], color=colors[i], linewidth=2.5)
    ax2.set_xlabel('Episode', fontweight='bold', fontsize=10)
    ax2.set_ylabel('Cumulative Mean Score', fontweight='bold', fontsize=10)
    ax2.set_title('Mean Score Progression - Key Metric', fontweight='bold', fontsize=11, pad=10)
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    # Plot 3: Moving Average Comparison (Smoothed Trends)
    ax3 = fig.add_subplot(gs[0, 2])
    for i, r in enumerate(all_results):
        if len(r['scores']) >= 50:
            moving_avg = [sum(r['scores'][max(0, j-49):j+1]) / min(j+1, 50) 
                         for j in range(len(r['scores']))]
            ax3.plot(moving_avg, label=names[i], color=colors[i], linewidth=2.5)
    ax3.set_xlabel('Episode', fontweight='bold', fontsize=10)
    ax3.set_ylabel('Moving Avg (Window=50)', fontweight='bold', fontsize=10)
    ax3.set_title('Smoothed Performance Trends', fontweight='bold', fontsize=11, pad=10)
    ax3.legend(loc='upper left', fontsize=9)
    ax3.grid(True, alpha=0.3, linestyle='--')
    
    # ========== ROW 2: Performance Metrics ==========
    
    # Plot 4: Final Performance (Last 100 Episodes Average)
    ax4 = fig.add_subplot(gs[1, 0])
    avgs = [r['avg_last_100'] for r in all_results]
    bars = ax4.bar(names, avgs, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax4.set_ylabel('Avg Score (Last 100)', fontweight='bold', fontsize=10)
    ax4.set_title('Final Performance Comparison', fontweight='bold', fontsize=11, pad=10)
    ax4.tick_params(axis='x', rotation=12, labelsize=9)
    for bar, val in zip(bars, avgs):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', fontweight='bold', fontsize=10)
    ax4.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Plot 5: Best Scores Achieved
    ax5 = fig.add_subplot(gs[1, 1])
    bests = [r['best_score'] for r in all_results]
    bars = ax5.bar(names, bests, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax5.set_ylabel('Best Score', fontweight='bold', fontsize=10)
    ax5.set_title('Peak Performance', fontweight='bold', fontsize=11, pad=10)
    ax5.tick_params(axis='x', rotation=12, labelsize=9)
    for bar, val in zip(bars, bests):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val}', ha='center', fontweight='bold', fontsize=10)
    ax5.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Plot 6: Training Efficiency (Score per Parameter)
    ax6 = fig.add_subplot(gs[1, 2])
    params = [r['total_params'] for r in all_results]
    efficiency = [r['avg_last_100'] / (r['total_params'] / 1000) for r in all_results]
    bars = ax6.bar(names, efficiency, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax6.set_ylabel('Score / 1K Parameters', fontweight='bold', fontsize=10)
    ax6.set_title('Parameter Efficiency', fontweight='bold', fontsize=11, pad=10)
    ax6.tick_params(axis='x', rotation=12, labelsize=9)
    for bar, val in zip(bars, efficiency):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.2f}', ha='center', fontweight='bold', fontsize=9)
    ax6.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # ========== ROW 3: Advanced Metrics ==========
    
    # Plot 7: Learning Speed (Improvement First 100 to Last 100)
    ax7 = fig.add_subplot(gs[2, 0])
    improvements = [r['improvement'] for r in all_results]
    bars = ax7.bar(names, improvements, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax7.set_ylabel('Score Improvement', fontweight='bold', fontsize=10)
    ax7.set_title('Learning Progress (Last 100 - First 100)', fontweight='bold', fontsize=11, pad=10)
    ax7.tick_params(axis='x', rotation=12, labelsize=9)
    for bar, val in zip(bars, improvements):
        ax7.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', fontweight='bold', fontsize=10)
    ax7.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax7.axhline(y=0, color='black', linestyle='-', linewidth=1)
    
    # Plot 8: Stability (Standard Deviation)
    ax8 = fig.add_subplot(gs[2, 1])
    stds = [r['std_dev'] for r in all_results]
    bars = ax8.bar(names, stds, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax8.set_ylabel('Standard Deviation', fontweight='bold', fontsize=10)
    ax8.set_title('Performance Stability (Lower=Better)', fontweight='bold', fontsize=11, pad=10)
    ax8.tick_params(axis='x', rotation=12, labelsize=9)
    for bar, val in zip(bars, stds):
        ax8.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{val:.1f}', ha='center', fontweight='bold', fontsize=10)
    ax8.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Plot 9: Model Complexity vs Performance
    ax9 = fig.add_subplot(gs[2, 2])
    params_k = [r['total_params'] / 1000 for r in all_results]
    for i, r in enumerate(all_results):
        ax9.scatter(params_k[i], avgs[i], s=300, color=colors[i], alpha=0.7, 
                   edgecolor='black', linewidth=2, label=names[i])
        ax9.text(params_k[i], avgs[i] + 0.8, names[i], ha='center', 
                fontweight='bold', fontsize=8)
    ax9.set_xlabel('Parameters (Thousands)', fontweight='bold', fontsize=10)
    ax9.set_ylabel('Avg Score (Last 100)', fontweight='bold', fontsize=10)
    ax9.set_title('Complexity vs Performance Trade-off', fontweight='bold', fontsize=11, pad=10)
    ax9.grid(True, alpha=0.3, linestyle='--')
    
    # Add overall title
    fig.suptitle('COMPREHENSIVE ARCHITECTURE COMPARISON - PART B', 
                fontsize=14, fontweight='bold')
    
    # Save final comparison chart to directory
    os.makedirs(CHARTS_DIR, exist_ok=True)
    chart_path = os.path.join(CHARTS_DIR, 'part2_architecture_comparison.png')
    plt.savefig(chart_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Saved comprehensive comparison charts to '{chart_path}'\n")
    

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("\n" + "=" * 80)
    print(f"{'NN ARCHITECTURE COMPARISON - Part B':^80}")
    print("=" * 80)
    print(f"\n3 architectures × 500 episodes = 1,500 total episodes\n")
    
    all_results = []
    
    results_baseline = train_architecture(BaselineQNet, "Baseline")
    all_results.append(results_baseline)
    
    results_increased = train_architecture(IncreasedQNet, "Increased")
    all_results.append(results_increased)
    
    results_deeper = train_architecture(DeeperQNet, "Deeper")
    all_results.append(results_deeper)
    
    compare_results(all_results)
    
    with open('arch_results.json', 'w') as f:
        json.dump({r['architecture']: {k: v for k, v in r.items() 
                   if k not in ['scores', 'mean_scores']} for r in all_results}, f, indent=2)
    
    # Final cleanup - ensure all pygame resources are released
    try:
        import pygame
        pygame.quit()
    except:
        pass
    
    print(f"\u2713 Game window closed")
    print(f"\u2713 All charts saved to '{CHARTS_DIR}/' directory")
    print("=" * 70)
    print(f"{'All game windows closed successfully':^80}")
    print("=" * 80)
    print(f"{'EXPERIMENT COMPLETE!':^80}")
    print("=" * 80)


if __name__ == '__main__':
    main()
