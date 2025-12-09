"""
Part 1 Final Assessment - Snake AI Training with Deep Q-Learning (DQN)
=======================================================================
This script trains a Deep Q-Learning agent to play Snake game.
It includes live training visualization and comprehensive final analysis.

Author: Shahzad Sadruddin
Student ID: 2513806
Date: December 2025
"""

# ==============================================================================
# IMPORTS
# ==============================================================================
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=UserWarning)

import torch                      # PyTorch for neural networks
import random                     # For random sampling
import numpy as np               # Numerical computations
from collections import deque    # For replay memory
from game import SnakeGameAI, Direction, Point  # Snake game environment
from model import Linear_QNet, QTrainer          # Q-Network and trainer
import matplotlib.pyplot as plt                   # Plotting
import os
from IPython.display import display, Image, clear_output
import shutil
import time                                       # For timing experiments
from datetime import datetime                     # For timestamps

# Clear console
os.system('cls' if os.name == 'nt' else 'clear')

# Configure matplotlib for non-interactive backend (save only, no display)
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

# ==============================================================================
# HYPERPARAMETERS AND CONFIGURATION
# ==============================================================================
MAX_MEMORY = 100_000      # Maximum replay memory size
BATCH_SIZE = 1000         # Number of experiences sampled for training
LR = 0.001               # Learning rate for optimizer
MAX_EPISODES = 500       # Total number of training episodes
METRICS_WINDOW = 100     # Window size for calculating rolling averages
CHARTS_DIR = 'part1_charts'  # Directory for saving all charts


def reset_directory(dir_path):
    shutil.rmtree(dir_path, ignore_errors=True) # Delete directory and contents
    os.makedirs(dir_path) # Recreate empty directory

# Example usage
reset_directory(CHARTS_DIR)

# ==============================================================================
# AGENT CLASS
# ==============================================================================
class Agent:
    """
    DQN Agent for Snake AI
    
    Implements Deep Q-Learning with experience replay and epsilon-greedy exploration.
    """
    def __init__(self):
        self.n_games = 0
        self.epsilon = 0  # Exploration rate
        self.gamma = 0.9  # Discount factor
        self.memory = deque(maxlen=MAX_MEMORY)  # Replay memory
        self.model = Linear_QNet(11, 256, 3)  # Input: 11 states, Hidden: 256, Output: 3 actions
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)
    
    def get_state(self, game):
        """Extract 11-dimensional state representation from game"""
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
        """Store experience in replay memory"""
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        """Train on random batch from replay memory"""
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
        """Select action using epsilon-greedy strategy"""
        # Exploration decreases as training progresses
        self.epsilon = 120 - self.n_games
        final_move = [0, 0, 0]
        if random.randint(0, 200) < self.epsilon:
            # Random move (exploration)
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            # Model prediction (exploitation)
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1

        return final_move


def plot_live_training(scores, mean_scores, current_episode, record):
    """
    Create live training dashboard with 4 detailed plots showing current progress
    
    Args:
        scores: List of episode scores
        mean_scores: List of cumulative mean scores
        current_episode: Current episode number
        record: Best score achieved so far
    
    Saves:
        part1_charts/part1_training_ep{episode}.png - Live training dashboard with episode number
    """
    plt.clf()  # Clear any existing plots
    
    # Create figure with custom grid layout
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.8, 2.2, 2.2], hspace=0.45, wspace=0.35)
    
    # Calculate current statistics
    ax_banner = fig.add_subplot(gs[0, :])
    ax_banner.axis('off')
    current_score = scores[-1] if scores else 0
    current_mean = mean_scores[-1] if mean_scores else 0
    recent_avg = sum(scores[-100:]) / len(scores[-100:]) if len(scores) >= 100 else current_mean
    
    banner_text = (
        f"SNAKE AI - LIVE TRAINING PROGRESS\n"
        f"Episode: {current_episode}/{MAX_EPISODES}  |  "
        f"Current Score: {current_score}  |  "
        f"Mean Score: {current_mean:.2f}  |  "
        f"Record: {record}  |  "
        f"Avg(Last 100): {recent_avg:.2f}"
    )
    ax_banner.text(0.5, 0.5, banner_text, ha='center', va='center', 
                  fontsize=14, fontweight='bold', 
                  bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # Plot 1: Score and Mean Score Line Chart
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
    recent_start = max(0, len(scores) - 100)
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
    
    # Save the live training dashboard with episode number
    os.makedirs(CHARTS_DIR, exist_ok=True)
    chart_filename = f'part1_training_ep{current_episode:03d}.png'
    chart_path = os.path.join(CHARTS_DIR, chart_filename)
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close(fig)  # Close figure to free memory
    print( "_"*70)
    print(f'✓ Chart saved: {chart_filename}')
    print ("_" * 70)

def plot_final_analysis(scores, mean_scores, avg_scores_per_100):
    """
    Create comprehensive final analysis with 5 detailed charts
    
    Args:
        scores: List of all episode scores
        mean_scores: List of cumulative mean scores
        avg_scores_per_100: List of 100-episode rolling averages
    
    Displays:
        Chart inline in Jupyter notebook
    Saves:
        part1_final_analysis.png - Comprehensive training analysis
    """
    fig = plt.figure(figsize=(20, 11))
    gs = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.35)
    
    # Plot 1: Complete Score Timeline
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(scores, color='#3498db', alpha=0.5, linewidth=1, label='Episode Scores')
    ax1.plot(mean_scores, color='#e74c3c', linewidth=2.5, label='Mean Score')
    ax1.set_xlabel('Episode', fontweight='bold', fontsize=11)
    ax1.set_ylabel('Score', fontweight='bold', fontsize=11)
    ax1.set_title('Complete Training Timeline', fontweight='bold', fontsize=12, pad=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Statistics Box
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    stats_text = (
        f"FINAL STATISTICS\n\n"
        f"Total Episodes: {len(scores)}\n"
        f"Best Score: {max(scores)}\n"
        f"Mean Score: {np.mean(scores):.2f}\n"
        f"Median: {np.median(scores):.2f}\n"
        f"Std Dev: {np.std(scores):.2f}\n"
        f"Last 100 Avg: {sum(scores[-100:])/100:.2f}\n"
        f"First 100 Avg: {sum(scores[:100])/100:.2f}\n"
        f"Improvement: {sum(scores[-100:])/100 - sum(scores[:100])/100:.2f}"
    )
    ax2.text(0.1, 0.5, stats_text, fontsize=11, fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Plot 3: Performance by 100-episode windows
    ax3 = fig.add_subplot(gs[1, 0])
    windows = [sum(scores[i:i+100])/100 for i in range(0, len(scores), 100) if i+100 <= len(scores)]
    ax3.plot(range(1, len(windows)+1), windows, marker='o', markersize=8, 
            linewidth=2.5, color='#9b59b6')
    ax3.set_xlabel('Window (x100 episodes)', fontweight='bold', fontsize=11)
    ax3.set_ylabel('Average Score', fontweight='bold', fontsize=11)
    ax3.set_title('Performance per 100 Episodes', fontweight='bold', fontsize=12, pad=12)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Score Distribution Histogram
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.hist(scores, bins=30, color='#1abc9c', alpha=0.7, edgecolor='black')
    ax4.axvline(x=np.mean(scores), color='red', linestyle='--', linewidth=2, label='Mean')
    ax4.axvline(x=np.median(scores), color='orange', linestyle='--', linewidth=2, label='Median')
    ax4.set_xlabel('Score', fontweight='bold', fontsize=11)
    ax4.set_ylabel('Frequency', fontweight='bold', fontsize=11)
    ax4.set_title('Score Distribution', fontweight='bold', fontsize=12, pad=12)
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Plot 5: Cumulative Performance
    ax5 = fig.add_subplot(gs[1, 2])
    cumulative = [sum(scores[:i+1])/(i+1) for i in range(len(scores))]
    ax5.plot(cumulative, color='#e67e22', linewidth=2)
    ax5.fill_between(range(len(cumulative)), 0, cumulative, alpha=0.3, color='#e67e22')
    ax5.set_xlabel('Episode', fontweight='bold', fontsize=11)
    ax5.set_ylabel('Cumulative Mean', fontweight='bold', fontsize=11)
    ax5.set_title('Cumulative Average Progress', fontweight='bold', fontsize=12, pad=12)
    ax5.grid(True, alpha=0.3)
    
    fig.suptitle('FINAL TRAINING ANALYSIS - SNAKE AI', fontsize=14, fontweight='bold', y=0.995)
    
    # Save final analysis charts
    os.makedirs(CHARTS_DIR, exist_ok=True)
    chart_path = os.path.join(CHARTS_DIR, 'part1_final_analysis.png')
    plt.savefig(chart_path, dpi=200, bbox_inches='tight')
    plt.close(fig)  # Close figure to free memory
    print(f"✓ Saved final analysis to '{chart_path}'")
   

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
            f.write("="  * 100 + "\n")
            f.write(f"{'PART 1: BASELINE DQN TRAINING - EXPERIMENT LOG':^100}\n")
            f.write("=" * 100 + "\n")
            f.write(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 100 + "\n\n")
    
    def log_experiment_start(self, hyperparams):
        """Log experiment start with hyperparameter configuration"""
        self.start_time = time.time()
        
        with open(self.log_file, 'a') as f:
            f.write("\n" + "=" * 100 + "\n")
            f.write("EXPERIMENT CONFIGURATION\n")
            f.write("=" * 100 + "\n")
            f.write(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("HYPERPARAMETERS:\n")
            for key, value in hyperparams.items():
                f.write(f"  {key}: {value}\n")
            f.write("\n")
    
    def log_training_progress(self, episode, score, record, avg_score, epsilon, observations=""):
        """Log training progress at regular intervals"""
        with open(self.log_file, 'a') as f:
            if episode % 50 == 0:
                f.write(f"\nEpisode {episode}: Score={score}, Record={record}, "
                       f"Avg(100)={avg_score:.2f}, Epsilon={epsilon:.3f}\n")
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
# MAIN TRAINING FUNCTION
# ==============================================================================
def train():
    """
    Main training loop for Snake AI using Deep Q-Learning
    
    Process:
        1. Initialize agent and game environment
        2. For each episode:
           - Get current state
           - Select action using epsilon-greedy policy
           - Execute action and observe reward
           - Store experience in replay memory
           - Train on mini-batches
        3. Track and visualize performance metrics
        4. Generate comprehensive final report
    
    Returns:
        tuple: (plot_scores, plot_mean_scores, avg_scores_per_100)
    """
    # Training configuration
    MAX_EPISODES = 500
    METRICS_WINDOW = 100
    
    # Initialize metrics tracking lists
    plot_scores = []              # Individual episode scores
    plot_mean_scores = []         # Cumulative mean scores
    avg_scores_per_100 = []       # Rolling 100-episode averages
    total_score = 0               # Sum of all scores
    record = 0                    # Best score achieved
    
    # Initialize DQN agent and Snake game environment
    agent = Agent()
    game = SnakeGameAI()
    
    # Initialize experiment logger
    log_file = os.path.join(CHARTS_DIR, 'part1_experiment_log.txt')
    logger = ExperimentLogger(log_file)
    
    # Log hyperparameters
    hyperparams = {
        'Architecture': 'Baseline (2 Hidden Layers)',
        'Input Size': 11,
        'Hidden Size': 256,
        'Output Size': 3,
        'Learning Rate': 0.001,
        'Gamma (Discount Factor)': 0.9,
        'Memory Size': 100000,
        'Batch Size': 1000,
        'Total Episodes': MAX_EPISODES,
        'Epsilon Start': 'Adaptive (high exploration early)',
        'Epsilon Decay': 'Game-based decay',
        'Optimizer': 'Adam',
        'Loss Function': 'MSE'
    }
    logger.log_experiment_start(hyperparams)

    # Print training configuration
    print("=" * 70)
    print(" " * 20 + "STARTING TRAINING")
    print("=" * 70)
    print(f"Configuration:")
    print(f"  - Total Episodes: {MAX_EPISODES}")
    print(f"  - Metrics Window: {METRICS_WINDOW} episodes")
    print(f"  - Memory Size: {MAX_MEMORY:,}")
    print(f"  - Batch Size: {BATCH_SIZE}")
    print(f"  - Learning Rate: {LR}")
    print("=" * 70)
    print()
    
    # Main training loop - continues until MAX_EPISODES reached
    while agent.n_games < MAX_EPISODES:
        # Step 1: Get current state representation (11 features)
        state_old = agent.get_state(game)

        # Step 2: Select action using epsilon-greedy policy
        # Epsilon decreases over time (exploration → exploitation)
        final_move = agent.get_action(state_old)

        # Step 3: Execute action in environment and observe results
        reward, done, score = game.play_step(final_move)
        state_new = agent.get_state(game)

        # Step 4: Train on single experience (short-term memory)
        # Updates Q-values based on immediate experience
        agent.train_short_memory(state_old, final_move, reward, state_new, done)

        # Step 5: Store experience in replay memory for batch training
        agent.remember(state_old, final_move, reward, state_new, done)

        # Episode completion - triggered when game ends (collision or timeout)
        if done:
            # Reset game for next episode
            game.reset()
            agent.n_games += 1
            
            # Step 6: Train on batch of experiences (long-term memory)
            # Samples random mini-batch from replay memory for stable learning
            agent.train_long_memory()

            # Save model if new record achieved
            if score > record:
                record = score
                agent.model.save()

            # Update performance metrics
            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            
            # Calculate rolling average for last 100 episodes
            # Used to smooth out variance and track learning trends
            if agent.n_games >= METRICS_WINDOW:
                avg_last_100 = sum(plot_scores[-METRICS_WINDOW:]) / METRICS_WINDOW
            else:
                avg_last_100 = mean_score
            avg_scores_per_100.append(avg_last_100)
            
            # Print progress EVERY episode for detailed tracking
            print(f'Ep {agent.n_games:3d}/{MAX_EPISODES} | '
                  f'Score: {score:3d} | '
                  f'Record: {record:3d} | '
                  f'Avg(100): {avg_last_100:6.2f} | '
                  f'Mean: {mean_score:6.2f}')
            
            # Log training progress with observations
            observations = ""
            if agent.n_games % 100 == 0:
                if avg_last_100 < 5:
                    observations = "Low performance - agent struggling with basic strategy"
                elif avg_last_100 < 10:
                    observations = "Moderate improvement - learning basic patterns"
                elif avg_last_100 < 20:
                    observations = "Good progress - consistent food collection"
                else:
                    observations = "Strong performance - advanced strategies emerging"
            
            logger.log_training_progress(agent.n_games, score, record, avg_last_100, 
                                        agent.epsilon if hasattr(agent, 'epsilon') else 0, observations)
            
            # Update live training visualization every 25 episodes
            # Saves chart with episode number so all charts are preserved
            if agent.n_games % 25 == 0:
                plot_live_training(plot_scores, plot_mean_scores, agent.n_games, record)
            
            # Print detailed milestone report every 100 episodes
            # Provides comprehensive statistics for each training phase
            if agent.n_games % METRICS_WINDOW == 0:
                milestone_avg = sum(plot_scores[-METRICS_WINDOW:]) / METRICS_WINDOW
                print()
                print("=" * 70)
                print(f"MILESTONE REPORT - Episodes {agent.n_games - METRICS_WINDOW + 1}-{agent.n_games}")
                print("=" * 70)
                print(f"  Average Score (last 100):  {milestone_avg:.2f}")
                print(f"  Best Score (last 100):     {max(plot_scores[-METRICS_WINDOW:])}")
                print(f"  Worst Score (last 100):    {min(plot_scores[-METRICS_WINDOW:])}")
                print(f"  Overall Record:            {record}")
                print(f"  Overall Mean Score:        {mean_score:.2f}")
                print("=" * 70)
                print()
    
    # Close the game window properly before generating charts
    try:
        import pygame
        pygame.quit()
    except:
        pass
    
    # Generate comprehensive final analysis charts
    plot_final_analysis(plot_scores, plot_mean_scores, avg_scores_per_100)
    
    # ===========================================================================
    # FINAL COMPREHENSIVE REPORT
    # ===========================================================================
    print("\n" + "=" * 70)
    print(" " * 20 + "TRAINING COMPLETED!")
    print("=" * 70)
    
    # Calculate key performance metrics
    first_100_avg = sum(plot_scores[:100]) / 100
    last_100_avg = avg_scores_per_100[-1]
    improvement = last_100_avg - first_100_avg
    
    # Display final performance metrics
    print(f"\nFINAL PERFORMANCE METRICS:")
    print(f"  Total Episodes:            {agent.n_games}")
    print(f"  Final Score:               {plot_scores[-1]}")
    print(f"  Best Score:                {record}")
    print(f"  Overall Average Score:     {mean_score:.2f}")
    print(f"  Average (last 100):        {last_100_avg:.2f}")
    print(f"  Average (first 100):       {first_100_avg:.2f}")
    print(f"  Improvement:               {improvement:.2f}")
    
    # Display statistical distribution of scores
    print(f"\nSCORE DISTRIBUTION:")
    print(f"  Mean:                      {np.mean(plot_scores):.2f}")
    print(f"  Median:                    {np.median(plot_scores):.2f}")
    print(f"  Std Dev:                   {np.std(plot_scores):.2f}")
    print(f"  Min:                       {min(plot_scores)}")
    print(f"  Max:                       {max(plot_scores)}")
    
    # Display performance breakdown by 100-episode windows
    print(f"\nAVERAGE SCORES PER 100 EPISODES:")
    for i in range(0, len(avg_scores_per_100), 100):
        if i + 100 <= len(avg_scores_per_100):
            period_avg = avg_scores_per_100[i + 99]
            print(f"  Episodes {i+1}-{i+100}:         {period_avg:.2f}")
    
    print(f"✓ Game window closed")
    print(f"✓ All charts saved to '{CHARTS_DIR}/' directory")
    print("=" * 70)
    
    # Log final results and analysis
    results = {
        'total_episodes': agent.n_games,
        'best_score': record,
        'mean_score': mean_score,
        'worst_score': min(plot_scores),
        'avg_last_100': last_100_avg,
        'avg_first_100': first_100_avg,
        'improvement': improvement,
        'std_dev': np.std(plot_scores)
    }
    
    # Generate analysis observations
    analysis = {
        'Training Stability': 'Stable' if np.std(plot_scores[-100:]) < np.std(plot_scores[:100]) else 'Variable',
        'Learning Progress': f'Improved by {improvement:.2f} points from first to last 100 episodes',
        'Exploration': f'Final epsilon around {agent.epsilon if hasattr(agent, "epsilon") else "N/A"}',
        'Memory Usage': f'{len(agent.memory)}/{agent.memory.maxlen} experiences stored',
        'Performance': 'Strong' if last_100_avg > 15 else ('Moderate' if last_100_avg > 10 else 'Needs Improvement'),
        'Catastrophic Forgetting': 'Not observed' if improvement > 0 else 'Possible regression detected'
    }
    
    logger.log_experiment_end(results, analysis)
    print(f"\n✓ Detailed experiment log saved to '{log_file}'")

    return plot_scores, plot_mean_scores, avg_scores_per_100

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == '__main__':
    """
    Entry point of the script
    Runs the complete training pipeline and saves results
    """
    train()