"""
Part 3 Final Assessment - Replay Memory Size Analysis for Snake AI
====================================================================================
This script analyzes the impact of different replay memory buffer sizes on DQN performance.
Tests three memory configurations across all three architectures:
1. Small Memory: 10,000 experiences
2. Standard Memory: 100,000 experiences (baseline)
3. Large Memory: 500,000 experiences

Total experiments: 3 architectures × 3 memory sizes × 500 episodes = 4,500 episodes

Author: Shahzad Sadruddin
Student ID: 2513806
Date: December 2025
"""

# ==============================================================================
# IMPORTS
# ==============================================================================
import shutil
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
import time
import json
from datetime import datetime
from collections import deque
from game import SnakeGameAI, Direction, Point
from model import QTrainer
import os
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Clear console and configure matplotlib for inline display
os.system('cls' if os.name == 'nt' else 'clear')

# Use Agg backend for stable inline plotting without GUI windows
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==============================================================================
# HYPERPARAMETERS - MEMORY CONFIGURATIONS
# ==============================================================================
MEMORY_CONFIGS = {
    'Small': 10_000,      # Limited memory - tests sample efficiency
    'Standard': 100_000,  # Baseline from Parts 1 & 2
    'Large': 500_000      # Extended memory - tests long-term learning
}

BATCH_SIZE = 1000
LR = 0.001
GAMMA = 0.9
MAX_EPISODES = 500
METRICS_WINDOW = 50

# Directory for saving all training charts
CHARTS_DIR = 'part3_memory_analysis_charts'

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
# Reset Charts Directory
# ==============================================================================

def reset_directory(dir_path):
    """Clear and recreate directory"""
    shutil.rmtree(dir_path, ignore_errors=True)
    os.makedirs(dir_path)

reset_directory(CHARTS_DIR)


# ==============================================================================
# AGENT WITH CONFIGURABLE MEMORY
# ==============================================================================
class MemoryAgent:
    """DQN Agent with configurable replay memory size"""
    def __init__(self, model_class, hidden_size=256, memory_size=100_000):
        self.n_games = 0
        self.epsilon = 0
        self.gamma = 0.9
        self.memory = deque(maxlen=memory_size)  # Configurable memory size
        self.memory_size = memory_size
        self.model = model_class(11, hidden_size, 3)
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)
    
    def get_state(self, game):
        """Extract 11-dimensional state representation"""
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
            (dir_r and game.is_collision(point_r)) or 
            (dir_l and game.is_collision(point_l)) or 
            (dir_u and game.is_collision(point_u)) or 
            (dir_d and game.is_collision(point_d)),
            (dir_u and game.is_collision(point_r)) or 
            (dir_d and game.is_collision(point_l)) or 
            (dir_l and game.is_collision(point_u)) or 
            (dir_r and game.is_collision(point_d)),
            (dir_d and game.is_collision(point_r)) or 
            (dir_u and game.is_collision(point_l)) or 
            (dir_r and game.is_collision(point_u)) or 
            (dir_l and game.is_collision(point_d)),
            dir_l, dir_r, dir_u, dir_d,
            game.food.x < game.head.x,
            game.food.x > game.head.x,
            game.food.y < game.head.y,
            game.food.y > game.head.y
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
# NEURAL NETWORK ARCHITECTURES (REUSED FROM PART 2)
# ==============================================================================
class BaselineQNet(nn.Module):
    """Baseline: 2 Hidden Layers"""
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        x = torch.relu(self.linear1(x))
        x = self.linear2(x)
        return x
    
    def get_name(self):
        return "Baseline"
    
    def save(self, file_name='model_baseline_memory.pth'):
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
def plot_training_progress(scores, mean_scores, config_name, current_episode, record, charts_dir='part3_memory_analysis_charts'):
    """Display live training progress chart inline and save to directory"""
    plt.clf()
    
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.8, 2.2, 2.2], hspace=0.45, wspace=0.35)
    
    # Banner with live stats
    ax_banner = fig.add_subplot(gs[0, :])
    ax_banner.axis('off')
    current_score = scores[-1] if scores else 0
    current_mean = mean_scores[-1] if mean_scores else 0
    recent_avg = sum(scores[-50:]) / len(scores[-50:]) if len(scores) >= 50 else current_mean
    
    banner_text = (
        f"{config_name} - LIVE TRAINING PROGRESS\n"
        f"Episode: {current_episode}/{MAX_EPISODES}  |  "
        f"Current Score: {current_score}  |  "
        f"Mean Score: {current_mean:.2f}  |  "
        f"Record: {record}  |  "
        f"Avg(Last 50): {recent_avg:.2f}"
    )
    ax_banner.text(0.5, 0.5, banner_text, ha='center', va='center',
                  fontsize=14, fontweight='bold',
                  bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # Plot 1: Score and Mean Score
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
    
    # Plot 2: Recent Performance Bar Chart
    ax2 = fig.add_subplot(gs[1, 1])
    recent_start = max(0, len(scores) - 50)
    recent_scores = scores[recent_start:]
    colors = ['#2ecc71' if s >= recent_avg else '#e74c3c' for s in recent_scores]
    ax2.bar(range(len(recent_scores)), recent_scores, color=colors, alpha=0.7, width=1)
    if len(recent_scores) > 0:
        ax2.axhline(y=recent_avg, color='#f39c12', linestyle='-', linewidth=3,
                   label=f'Avg: {recent_avg:.2f}')
    ax2.set_xlabel('Recent Episodes', fontweight='bold', fontsize=10)
    ax2.set_ylabel('Score', fontweight='bold', fontsize=10)
    ax2.set_title(f'Last {len(recent_scores)} Episodes', fontweight='bold', fontsize=11, pad=12)
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Plot 3: Moving Average
    ax3 = fig.add_subplot(gs[2, 0])
    if len(scores) >= 50:
        moving_avg = [sum(scores[max(0, i-49):i+1]) / min(i+1, 50) for i in range(len(scores))]
        ax3.plot(moving_avg, color='#9b59b6', linewidth=2.5)
        ax3.fill_between(range(len(moving_avg)), 0, moving_avg, alpha=0.3, color='#9b59b6')
    ax3.set_xlabel('Episode', fontweight='bold', fontsize=10)
    ax3.set_ylabel('Moving Avg', fontweight='bold', fontsize=10)
    ax3.set_title('Moving Average (Window=50)', fontweight='bold', fontsize=11, pad=12)
    ax3.grid(True, alpha=0.3, linestyle='--')
    
    # Plot 4: Score Distribution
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
    
    # Save to buffer and display inline
    from io import BytesIO
    import base64
    from IPython.display import display, Image as IPImage
    
    # Save chart to directory with episode number
    chart_filename = f'{config_name.lower().replace("-", "_")}_ep{current_episode:03d}.png'
    chart_path = os.path.join(charts_dir, chart_filename)
    plt.savefig(chart_path, format='png', dpi=150, bbox_inches='tight')
    
    # Also display inline in VS Code
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    
    try:
        display(IPImage(buf.read()))
    except:
        pass  # Charts are saved to file anyway
    
    plt.close(fig)  # Close figure to free memory
    buf.close()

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
            f.write(f"{'PART 3: MEMORY ANALYSIS - EXPERIMENT LOG':^100}\n")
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
    
    def log_training_progress(self, episode, score, record, avg_score, memory_usage, observations=""):
        """Log training progress at regular intervals"""
        with open(self.log_file, 'a') as f:
            if episode % 50 == 0:
                f.write(f"\nEpisode {episode}: Score={score}, Record={record}, "
                       f"Avg(100)={avg_score:.2f}, Memory={memory_usage}\n")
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
# TRAINING FUNCTION WITH MEMORY TRACKING
# ==============================================================================
def train_with_memory_config(model_class, architecture_name, memory_size, memory_label, hidden_size=256, charts_dir='part3_memory_analysis_charts'):
    """Train architecture with specific memory configuration"""
    config_name = f"{architecture_name}-{memory_label}"
    
    print("\n" + "=" * 90)
    print(f"{'TRAINING: ' + config_name:^90}")
    print("=" * 90)
    
    start_time = time.time()
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    memory_utilization = []  # Track memory usage over time
    
    agent = MemoryAgent(model_class, hidden_size, memory_size)
    game = SnakeGameAI()
    
    # Initialize experiment logger
    log_file = os.path.join(charts_dir, f'part3_{config_name.lower().replace("-", "_")}_log.txt')
    logger = ExperimentLogger(log_file)
    
    # Log hyperparameters
    hyperparams = {
        'Architecture': architecture_name,
        'Memory Size': f'{memory_size:,} experiences',
        'Memory Label': memory_label,
        'Input Size': 11,
        'Hidden Size': hidden_size,
        'Output Size': 3,
        'Learning Rate': LR,
        'Gamma': GAMMA,
        'Batch Size': BATCH_SIZE,
        'Episodes': MAX_EPISODES
    }
    logger.log_experiment_start('Memory Analysis', config_name, hyperparams)

    total_params = sum(p.numel() for p in agent.model.parameters())
    print(f"\nConfiguration:")
    print(f"  Architecture: {agent.model.get_name()}")
    print(f"  Memory Size: {memory_size:,} experiences")
    print(f"  Parameters: {total_params:,}")
    print(f"  Episodes: {MAX_EPISODES}\n")
    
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
                agent.model.save(f'model_{architecture_name.lower()}_{memory_label.lower()}.pth')

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            
            # Track memory utilization
            memory_util = len(agent.memory) / agent.memory_size * 100
            memory_utilization.append(memory_util)
            
            if agent.n_games >= METRICS_WINDOW:
                avg_last_50 = sum(plot_scores[-METRICS_WINDOW:]) / METRICS_WINDOW
            else:
                avg_last_50 = mean_score
            
            # Print EVERY episode with memory utilization
            print(f'Ep {agent.n_games:3d}/{MAX_EPISODES} | '
                  f'Score: {score:3d} | Record: {record:3d} | '
                  f'Avg(50): {avg_last_50:6.2f} | Mean: {mean_score:6.2f} | '
                  f'Memory: {memory_util:5.1f}%')
            
            # Log training progress with memory observations
            observations = ""
            if agent.n_games % 100 == 0:
                if memory_util > 90:
                    observations = "Memory near capacity - experiencing forgetting"
                elif memory_util > 50:
                    observations = "Memory filling - diverse experiences stored"
                else:
                    observations = "Early training - building experience base"
            logger.log_training_progress(agent.n_games, score, record, avg_last_50, 
                                        f"{memory_util:.1f}%", observations)
            
            # Show live training chart every 50 episodes
            if agent.n_games % 50 == 0:
                plot_training_progress(plot_scores, plot_mean_scores, config_name, agent.n_games, record, charts_dir)
                print(f'✓ Chart updated and saved: {config_name}_ep{agent.n_games:03d}.png\n')
            
            # Milestone report every 100 episodes
            if agent.n_games % 100 == 0:
                milestone_avg = sum(plot_scores[-100:]) / min(100, agent.n_games)
                print(f'\n{"═" * 90}')
                print(f'MILESTONE - Episode {agent.n_games}')
                print(f'Avg(100): {milestone_avg:.2f} | Best: {max(plot_scores[-100:])} | '
                      f'Memory Full: {memory_util:.1f}%')
                print(f'{"═" * 90}\n')
    
    # Close game window
    try:
        import pygame
        pygame.quit()
    except:
        pass
    
    training_time = time.time() - start_time
    
    results = {
        'config_name': config_name,
        'architecture': architecture_name,
        'memory_label': memory_label,
        'memory_size': memory_size,
        'model_name': agent.model.get_name(),
        'total_params': total_params,
        'training_time': training_time,
        'total_episodes': agent.n_games,
        'final_score': plot_scores[-1],
        'best_score': record,
        'mean_score': mean_score,
        'avg_last_100': sum(plot_scores[-100:]) / 100,
        'avg_first_100': sum(plot_scores[:100]) / 100,
        'improvement': sum(plot_scores[-100:]) / 100 - sum(plot_scores[:100]) / 100,
        'std_dev': np.std(plot_scores),
        'scores': plot_scores,
        'mean_scores': plot_mean_scores,
        'memory_utilization': memory_utilization,
        'avg_memory_util': np.mean(memory_utilization)
    }
    
    print(f"✓ Training complete for {config_name}")
    print(f"  Time: {training_time/60:.1f} minutes")
    print(f"  Final Avg: {results['avg_last_100']:.2f}")
    print(f"  Memory Usage: {results['avg_memory_util']:.1f}%\n")
    
    # Log final results and analysis
    results['worst_score'] = min(plot_scores)
    analysis = {
        'Training Stability': 'Stable' if np.std(plot_scores[-100:]) < np.std(plot_scores[:100]) else 'Variable',
        'Learning Progress': f"Improved by {results['improvement']:.2f} points",
        'Memory Configuration': f"{memory_size:,} experiences ({memory_label})",
        'Memory Efficiency': f"Average utilization: {results['avg_memory_util']:.1f}%",
        'Catastrophic Forgetting': 'Minimal' if results['improvement'] > 0 else 'Detected - negative improvement',
        'Performance Rating': 'Excellent' if results['avg_last_100'] > 20 else ('Good' if results['avg_last_100'] > 15 else 'Moderate')
    }
    logger.log_experiment_end(results, analysis)
    print(f"✓ Detailed log saved to '{log_file}'")

    return results# ==============================================================================
# COMPREHENSIVE COMPARISON AND VISUALIZATION
# ==============================================================================
def create_comprehensive_analysis(all_results):
    """Create detailed analysis comparing all configurations"""
    
    print("\n" + "=" * 100)
    print(f"{'PART 3: REPLAY MEMORY SIZE ANALYSIS - COMPLETE RESULTS':^100}")
    print("=" * 100)
    
    # Group results by architecture and memory
    by_architecture = {}
    by_memory = {}
    
    for r in all_results:
        arch = r['architecture']
        mem = r['memory_label']
        
        if arch not in by_architecture:
            by_architecture[arch] = []
        by_architecture[arch].append(r)
        
        if mem not in by_memory:
            by_memory[mem] = []
        by_memory[mem].append(r)
    
    # Print summary table
    print(f"\n{'Configuration':<30} {'Memory':>12} {'Best':>6} {'Mean':>8} {'Avg(100)':>9} {'StdDev':>8} {'MemUse%':>8} {'Time(m)':>8}")
    print("─" * 100)
    
    for r in all_results:
        print(f"{r['config_name']:<30} {r['memory_size']:>12,} {r['best_score']:>6} "
              f"{r['mean_score']:>8.2f} {r['avg_last_100']:>9.2f} {r['std_dev']:>8.2f} "
              f"{r['avg_memory_util']:>8.1f} {r['training_time']/60:>8.2f}")
    
    # Find best configurations
    best_overall = max(all_results, key=lambda x: x['avg_last_100'])
    best_by_arch = {arch: max(results, key=lambda x: x['avg_last_100']) 
                    for arch, results in by_architecture.items()}
    best_by_mem = {mem: max(results, key=lambda x: x['avg_last_100']) 
                   for mem, results in by_memory.items()}
    
    print(f"\n{'=' * 100}")
    print(f"BEST CONFIGURATIONS:")
    print(f"  Overall: {best_overall['config_name']} (Avg: {best_overall['avg_last_100']:.2f})")
    for arch, result in best_by_arch.items():
        print(f"  Best {arch}: {result['memory_label']} Memory (Avg: {result['avg_last_100']:.2f})")
    
    # ========== DETAILED COMPARISON TABLES ==========
    
    print(f"\n{'=' * 100}")
    print(f"COMPARISON BY ARCHITECTURE:")
    print(f"{'=' * 100}")
    for arch in ['Baseline', 'Increased', 'Deeper']:
        results = by_architecture[arch]
        print(f"\n{arch} Architecture:")
        print(f"  {'Memory':<15} {'Avg(100)':>10} {'Best':>8} {'StdDev':>10} {'Improve':>10} {'Time(m)':>10}")
        print(f"  {'-'*73}")
        for r in sorted(results, key=lambda x: list(MEMORY_CONFIGS.keys()).index(x['memory_label'])):
            print(f"  {r['memory_label']:<15} {r['avg_last_100']:>10.2f} {r['best_score']:>8} "
                  f"{r['std_dev']:>10.2f} {r['improvement']:>10.2f} {r['training_time']/60:>10.2f}")
    
    print(f"\n{'=' * 100}")
    print(f"COMPARISON BY MEMORY SIZE:")
    print(f"{'=' * 100}")
    for mem_label in ['Small', 'Standard', 'Large']:
        results = by_memory[mem_label]
        mem_size = results[0]['memory_size']
        print(f"\n{mem_label} Memory ({mem_size:,} experiences):")
        print(f"  {'Architecture':<15} {'Avg(100)':>10} {'Best':>8} {'StdDev':>10} {'Improve':>10} {'Time(m)':>10}")
        print(f"  {'-'*73}")
        for r in sorted(results, key=lambda x: ['Baseline', 'Increased', 'Deeper'].index(x['architecture'])):
            print(f"  {r['architecture']:<15} {r['avg_last_100']:>10.2f} {r['best_score']:>8} "
                  f"{r['std_dev']:>10.2f} {r['improvement']:>10.2f} {r['training_time']/60:>10.2f}")
    
    print(f"\n{'=' * 100}")
    print(f"MEMORY EFFICIENCY ANALYSIS:")
    print(f"{'=' * 100}")
    print(f"  {'Config':<30} {'Score/K Mem':>12} {'Score/Min':>12} {'Efficiency':>12}")
    print(f"  {'-'*70}")
    for r in all_results:
        score_per_mem = (r['avg_last_100'] / (r['memory_size'] / 1000))
        score_per_min = r['avg_last_100'] / (r['training_time'] / 60)
        efficiency = (r['avg_last_100'] * 100) / ((r['memory_size'] / 1000) * (r['training_time'] / 60))
        print(f"  {r['config_name']:<30} {score_per_mem:>12.3f} {score_per_min:>12.3f} {efficiency:>12.2f}")
    
    # Create comprehensive visualization
    fig = plt.figure(figsize=(24, 16))
    gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.30, top=0.96, bottom=0.04, left=0.05, right=0.98)
    
    colors_arch = {'Baseline': '#3498db', 'Increased': '#e74c3c', 'Deeper': '#2ecc71'}
    colors_mem = {'Small': '#e67e22', 'Standard': '#9b59b6', 'Large': '#1abc9c'}
    
    # ========== ROW 1: PERFORMANCE BY ARCHITECTURE ==========
    
    # Plot 1: Learning curves by architecture (all memory sizes)
    ax1 = fig.add_subplot(gs[0, 0])
    for arch, results in by_architecture.items():
        for r in results:
            label = f"{arch}-{r['memory_label']}"
            ax1.plot(r['mean_scores'], label=label, color=colors_arch[arch], 
                    linewidth=2, alpha=0.6, linestyle=['--', '-', ':'][list(MEMORY_CONFIGS.keys()).index(r['memory_label'])])
    ax1.set_xlabel('Episode', fontweight='bold', fontsize=10)
    ax1.set_ylabel('Mean Score', fontweight='bold', fontsize=10)
    ax1.set_title('Learning Curves by Architecture', fontweight='bold', fontsize=11, pad=10)
    ax1.legend(fontsize=8, loc='upper left', ncol=2)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Final performance by architecture
    ax2 = fig.add_subplot(gs[0, 1])
    x_pos = 0
    tick_labels = []
    tick_positions = []
    for arch in ['Baseline', 'Increased', 'Deeper']:
        results = by_architecture[arch]
        for i, mem_label in enumerate(['Small', 'Standard', 'Large']):
            r = next(res for res in results if res['memory_label'] == mem_label)
            bar = ax2.bar(x_pos, r['avg_last_100'], color=colors_mem[mem_label], 
                         alpha=0.7, edgecolor='black', linewidth=1.5, width=0.8)
            ax2.text(x_pos, r['avg_last_100'] + 0.3, f"{r['avg_last_100']:.1f}", 
                    ha='center', fontsize=8, fontweight='bold')
            tick_labels.append(f"{arch[0]}-{mem_label[0]}")
            tick_positions.append(x_pos)
            x_pos += 1
        x_pos += 0.5
    ax2.set_xticks(tick_positions)
    ax2.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=8)
    ax2.set_ylabel('Avg Score (Last 100)', fontweight='bold', fontsize=10)
    ax2.set_title('Final Performance: All Configurations', fontweight='bold', fontsize=11, pad=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Plot 3: Memory utilization by architecture
    ax3 = fig.add_subplot(gs[0, 2])
    for arch, results in by_architecture.items():
        for r in results:
            label = f"{arch}-{r['memory_label']}"
            ax3.plot(r['memory_utilization'], label=label, color=colors_arch[arch],
                    linewidth=1.5, alpha=0.6, linestyle=['--', '-', ':'][list(MEMORY_CONFIGS.keys()).index(r['memory_label'])])
    ax3.set_xlabel('Episode', fontweight='bold', fontsize=10)
    ax3.set_ylabel('Memory Usage (%)', fontweight='bold', fontsize=10)
    ax3.set_title('Memory Buffer Utilization Over Time', fontweight='bold', fontsize=11, pad=10)
    ax3.legend(fontsize=7, loc='best', ncol=2)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, 105)
    
    # ========== ROW 2: PERFORMANCE BY MEMORY SIZE ==========
    
    # Plot 4: Learning curves by memory size
    ax4 = fig.add_subplot(gs[1, 0])
    for mem, results in by_memory.items():
        for r in results:
            label = f"{mem}-{r['architecture']}"
            ax4.plot(r['mean_scores'], label=label, color=colors_mem[mem],
                    linewidth=2, alpha=0.6)
    ax4.set_xlabel('Episode', fontweight='bold', fontsize=10)
    ax4.set_ylabel('Mean Score', fontweight='bold', fontsize=10)
    ax4.set_title('Learning Curves by Memory Size', fontweight='bold', fontsize=11, pad=10)
    ax4.legend(fontsize=8, loc='upper left', ncol=2)
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Performance comparison by memory size
    ax5 = fig.add_subplot(gs[1, 1])
    mem_labels = list(MEMORY_CONFIGS.keys())
    for i, mem_label in enumerate(mem_labels):
        results = by_memory[mem_label]
        avgs = [r['avg_last_100'] for r in results]
        arch_names = [r['architecture'] for r in results]
        x_positions = [i*4 + j*1.2 for j in range(len(avgs))]
        bars = ax5.bar(x_positions, avgs, width=1.0, color=colors_mem[mem_label],
                      alpha=0.7, edgecolor='black', linewidth=1.5, label=mem_label)
        for x, val in zip(x_positions, avgs):
            ax5.text(x, val + 0.3, f'{val:.1f}', ha='center', fontsize=8, fontweight='bold')
    ax5.set_xticks([i*4 + 1.2 for i in range(len(mem_labels))])
    ax5.set_xticklabels(mem_labels, fontweight='bold', fontsize=10)
    ax5.set_ylabel('Avg Score (Last 100)', fontweight='bold', fontsize=10)
    ax5.set_title('Memory Size Impact on Performance', fontweight='bold', fontsize=11, pad=10)
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3, axis='y')
    
    # Plot 6: Stability comparison (Standard Deviation)
    ax6 = fig.add_subplot(gs[1, 2])
    x_pos = 0
    for mem_label in mem_labels:
        results = by_memory[mem_label]
        for r in results:
            bar = ax6.bar(x_pos, r['std_dev'], color=colors_mem[mem_label],
                         alpha=0.7, edgecolor='black', linewidth=1.5, width=0.8)
            ax6.text(x_pos, r['std_dev'] + 0.2, f"{r['std_dev']:.1f}",
                    ha='center', fontsize=8, fontweight='bold')
            x_pos += 1
        x_pos += 0.5
    ax6.set_ylabel('Standard Deviation', fontweight='bold', fontsize=10)
    ax6.set_title('Performance Stability (Lower = Better)', fontweight='bold', fontsize=11, pad=10)
    ax6.grid(True, alpha=0.3, axis='y')
    
    # ========== ROW 3: DETAILED METRICS ==========
    
    # Plot 7: Learning speed (improvement)
    ax7 = fig.add_subplot(gs[2, 0])
    x_pos = 0
    for arch in ['Baseline', 'Increased', 'Deeper']:
        results = by_architecture[arch]
        for r in results:
            color = colors_mem[r['memory_label']]
            bar = ax7.bar(x_pos, r['improvement'], color=color,
                         alpha=0.7, edgecolor='black', linewidth=1.5, width=0.8)
            ax7.text(x_pos, r['improvement'] + 0.3, f"{r['improvement']:.1f}",
                    ha='center', fontsize=8, fontweight='bold')
            x_pos += 1
        x_pos += 0.5
    ax7.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax7.set_ylabel('Score Improvement', fontweight='bold', fontsize=10)
    ax7.set_title('Learning Progress (Last 100 - First 100)', fontweight='bold', fontsize=11, pad=10)
    ax7.grid(True, alpha=0.3, axis='y')
    
    # Plot 8: Training efficiency (score per minute)
    ax8 = fig.add_subplot(gs[2, 1])
    x_pos = 0
    for arch in ['Baseline', 'Increased', 'Deeper']:
        results = by_architecture[arch]
        for r in results:
            efficiency = r['avg_last_100'] / (r['training_time'] / 60)
            color = colors_mem[r['memory_label']]
            bar = ax8.bar(x_pos, efficiency, color=color,
                         alpha=0.7, edgecolor='black', linewidth=1.5, width=0.8)
            ax8.text(x_pos, efficiency + 0.02, f"{efficiency:.2f}",
                    ha='center', fontsize=8, fontweight='bold')
            x_pos += 1
        x_pos += 0.5
    ax8.set_ylabel('Score / Minute', fontweight='bold', fontsize=10)
    ax8.set_title('Training Efficiency', fontweight='bold', fontsize=11, pad=10)
    ax8.grid(True, alpha=0.3, axis='y')
    
    # Plot 9: Best scores achieved
    ax9 = fig.add_subplot(gs[2, 2])
    x_pos = 0
    for arch in ['Baseline', 'Increased', 'Deeper']:
        results = by_architecture[arch]
        for r in results:
            color = colors_mem[r['memory_label']]
            bar = ax9.bar(x_pos, r['best_score'], color=color,
                         alpha=0.7, edgecolor='black', linewidth=1.5, width=0.8)
            ax9.text(x_pos, r['best_score'] + 1, f"{r['best_score']}",
                    ha='center', fontsize=8, fontweight='bold')
            x_pos += 1
        x_pos += 0.5
    ax9.set_ylabel('Best Score', fontweight='bold', fontsize=10)
    ax9.set_title('Peak Performance Achieved', fontweight='bold', fontsize=11, pad=10)
    ax9.grid(True, alpha=0.3, axis='y')
    
    # ========== ROW 4: TRADE-OFF ANALYSIS ==========
    
    # Plot 10: Memory size vs Performance scatter
    ax10 = fig.add_subplot(gs[3, 0])
    for arch, results in by_architecture.items():
        mem_sizes = [r['memory_size'] / 1000 for r in results]
        avgs = [r['avg_last_100'] for r in results]
        ax10.scatter(mem_sizes, avgs, s=200, color=colors_arch[arch],
                    alpha=0.7, edgecolor='black', linewidth=2, label=arch)
        ax10.plot(mem_sizes, avgs, color=colors_arch[arch], alpha=0.3, linewidth=2)
    ax10.set_xlabel('Memory Size (K experiences)', fontweight='bold', fontsize=10)
    ax10.set_ylabel('Avg Score (Last 100)', fontweight='bold', fontsize=10)
    ax10.set_title('Memory Size vs Performance Trade-off', fontweight='bold', fontsize=11, pad=10)
    ax10.legend(fontsize=9)
    ax10.grid(True, alpha=0.3)
    ax10.set_xscale('log')
    
    # Plot 11: Memory vs Training Time
    ax11 = fig.add_subplot(gs[3, 1])
    for arch, results in by_architecture.items():
        mem_sizes = [r['memory_size'] / 1000 for r in results]
        times = [r['training_time'] / 60 for r in results]
        ax11.scatter(mem_sizes, times, s=200, color=colors_arch[arch],
                    alpha=0.7, edgecolor='black', linewidth=2, label=arch)
        ax11.plot(mem_sizes, times, color=colors_arch[arch], alpha=0.3, linewidth=2)
    ax11.set_xlabel('Memory Size (K experiences)', fontweight='bold', fontsize=10)
    ax11.set_ylabel('Training Time (minutes)', fontweight='bold', fontsize=10)
    ax11.set_title('Memory Size vs Training Time', fontweight='bold', fontsize=11, pad=10)
    ax11.legend(fontsize=9)
    ax11.grid(True, alpha=0.3)
    ax11.set_xscale('log')
    
    # Plot 12: Summary heatmap
    ax12 = fig.add_subplot(gs[3, 2])
    heatmap_data = []
    for mem_label in mem_labels:
        row = []
        for arch in ['Baseline', 'Increased', 'Deeper']:
            r = next((res for res in all_results 
                     if res['architecture'] == arch and res['memory_label'] == mem_label), None)
            row.append(r['avg_last_100'] if r else 0)
        heatmap_data.append(row)
    
    im = ax12.imshow(heatmap_data, cmap='RdYlGn', aspect='auto')
    ax12.set_xticks(range(3))
    ax12.set_xticklabels(['Baseline', 'Increased', 'Deeper'], fontweight='bold')
    ax12.set_yticks(range(3))
    ax12.set_yticklabels(mem_labels, fontweight='bold')
    
    for i in range(len(mem_labels)):
        for j in range(3):
            text = ax12.text(j, i, f'{heatmap_data[i][j]:.1f}',
                           ha="center", va="center", color="black", fontweight='bold', fontsize=10)
    
    ax12.set_title('Performance Heatmap: Avg Score (Last 100)', fontweight='bold', fontsize=11, pad=10)
    plt.colorbar(im, ax=ax12)
    
    fig.suptitle('PART 3: COMPREHENSIVE REPLAY MEMORY SIZE ANALYSIS', 
                fontsize=16, fontweight='bold')
    
    # Save to buffer and display inline
    from io import BytesIO
    from IPython.display import display, Image as IPImage
    
    # Save comprehensive analysis to charts directory
    charts_dir = 'part3_memory_analysis_charts'
    final_chart_path = os.path.join(charts_dir, 'final_comprehensive_analysis.png')
    plt.savefig(final_chart_path, format='png', dpi=200, bbox_inches='tight')
    
    # Also display inline
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=200, bbox_inches='tight')
    buf.seek(0)
    
    print(f"\n✓ Saved comprehensive analysis: {final_chart_path}")
    try:
        display(IPImage(buf.read()))
    except:
        pass
    
    plt.close(fig)
    buf.close()

# ==============================================================================
# MAIN EXECUTION FOR PART 3
# ==============================================================================
def main_memory_analysis():
    """Run complete memory size analysis"""
    # Create directory for saving all charts
    if not os.path.exists(CHARTS_DIR):
        os.makedirs(CHARTS_DIR)
    print(f"\n✓ Charts will be saved to: {os.path.abspath(CHARTS_DIR)}")
    
    print("\n" + "=" * 100)
    print(f"{'PART 3: REPLAY MEMORY SIZE ANALYSIS':^100}")
    print("=" * 100)
    print(f"\nExperiment Design:")
    print(f"  3 Architectures: Baseline, Increased, Deeper")
    print(f"  3 Memory Sizes: Small (10K), Standard (100K), Large (500K)")
    print(f"  Episodes per Config: 500")
    print(f"  Total Episodes: 4,500")
    print(f"  Chart Directory: {CHARTS_DIR}/")
    print(f"\n{'=' * 100}\n")
    
    all_results = []
    architectures = [
        (BaselineQNet, 'Baseline', 256),
        (IncreasedQNet, 'Increased', 256),
        (DeeperQNet, 'Deeper', 256)
    ]
    
    # Train all configurations
    for model_class, arch_name, hidden_size in architectures:
        for mem_label, mem_size in MEMORY_CONFIGS.items():
            result = train_with_memory_config(
                model_class, arch_name, mem_size, mem_label, hidden_size, CHARTS_DIR
            )
            all_results.append(result)
            
            # Save intermediate results
            with open('part3_memory_results_temp.json', 'w') as f:
                json.dump([{k: v for k, v in r.items() 
                          if k not in ['scores', 'mean_scores', 'memory_utilization']} 
                          for r in all_results], f, indent=2)
    
    # Create comprehensive analysis
    create_comprehensive_analysis(all_results)
    
    # Save final results
    with open('part3_memory_results_final.json', 'w') as f:
        json.dump([{k: v for k, v in r.items() 
                  if k not in ['scores', 'mean_scores', 'memory_utilization']} 
                  for r in all_results], f, indent=2)
    
    # Final cleanup
    try:
        import pygame
        pygame.quit()
    except:
        pass
    
    print("\n" + "=" * 100)
    print(f"{'PART 3 ANALYSIS COMPLETE!':^100}")
    print("=" * 100)
    print(f"\nKey Findings:")
    best = max(all_results, key=lambda x: x['avg_last_100'])
    print(f"  Best Configuration: {best['config_name']}")
    print(f"  Best Performance: {best['avg_last_100']:.2f} avg score")
    print(f"  Memory Size: {best['memory_size']:,} experiences")
    print(f"\nFiles Saved:")
    print(f"  - {CHARTS_DIR}/ (organized chart directory)")
    print(f"    • 90 training progress charts (10 per configuration)")
    print(f"    • 1 final comprehensive analysis chart")
    print(f"    • Charts saved at episodes: 50, 100, 150, 200, 250, 300, 350, 400, 450, 500")
    print(f"  - part3_memory_results_final.json (detailed numerical results)")
    print(f"  - Model checkpoints for all 9 configurations")
    print(f"\n✓ Total Charts: 91 PNG files")
    print(f"✓ Chart Directory: {os.path.abspath(CHARTS_DIR)}")
    print(f"✓ Browse charts: File Explorer → {os.path.abspath(CHARTS_DIR)}")
    print("=" * 100)

if __name__ == '__main__':
    main_memory_analysis()