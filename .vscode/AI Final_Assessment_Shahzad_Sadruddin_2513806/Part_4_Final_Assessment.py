"""
Part 4 Final Assessment - Environment Complexity Analysis with Wall Obstacles
===============================================================================
This script introduces static wall obstacles to increase environment difficulty.
Repeats all experiments from Parts 1-3 with the modified environment:
1. Baseline training (Part 1 equivalent)
2. Architecture comparison (Part 2 equivalent)  
3. Memory size analysis (Part 3 equivalent)

Total experiments: (1 + 3 + 9) configurations × 500 episodes = 6,500 episodes

Author: Shahzad Sadruddin
Student ID: 2513806
Date: December 2025
"""

# ==============================================================================
# IMPORTS - Reuse existing modules
# ==============================================================================
import torch
import random
import numpy as np
import time
import json
from collections import deque
from game import SnakeGameAI, Direction, Point
import os
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime
import shutil

# Import neural network architectures from Part 2
from Part_2_Final_Assessment import BaselineQNet, IncreasedQNet, DeeperQNet

# Import agent from Part 3
from Part_3_Final_Assessment import MemoryAgent

warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=UserWarning)

os.system('cls' if os.name == 'nt' else 'clear')

# ==============================================================================
# CONFIGURATION
# ==============================================================================
CHARTS_DIR = 'Part_4_chart'
EXPERIMENT_LOG = 'part4_experiment_log.txt'

# Hyperparameters (same as previous parts for fair comparison)
MAX_MEMORY_BASELINE = 100_000
BATCH_SIZE = 1000
LR = 0.001
MAX_EPISODES = 500
METRICS_WINDOW = 50

# Memory configurations for Part 3 equivalent
MEMORY_CONFIGS = {
    'Small': 10_000,
    'Standard': 100_000,
    'Large': 500_000
}

def reset_directory(dir_path):
    """Clear and recreate directory"""
    shutil.rmtree(dir_path, ignore_errors=True)
    os.makedirs(dir_path)

reset_directory(CHARTS_DIR)

# ==============================================================================
# ENHANCED GAME WITH WALL OBSTACLES
# ==============================================================================
class SnakeGameAIWithWalls(SnakeGameAI):
    """Extended Snake game with static wall obstacles"""
    
    def __init__(self, w=640, h=480, wall_config='cross'):
        self.wall_config = wall_config
        self.walls = []  # Initialize empty walls list first
        self.wall_positions = set()  # Cache wall positions for fast lookup
        super().__init__(w, h)  # Now safe to call parent init which calls reset() -> _place_food()
        self.walls = self._create_walls()  # Create walls after parent init
        # Cache wall positions as set of tuples for O(1) lookup
        self.wall_positions = {(wall.x, wall.y) for wall in self.walls}
        self.reset()  # Reset game to position snake away from walls
        self._update_ui()  # Update display to show walls
    
    def reset(self):
        """Override reset to position snake away from walls"""
        self.direction = Direction.RIGHT
        
        # Position snake in top-left corner (away from center cross walls)
        self.head = Point(60, 60)  # Safe starting position further from center
        self.snake = [self.head]  # Start with just the head
        
        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0
        
    def _create_walls(self):
        """Create static wall obstacles based on configuration"""
        walls = []
        wall_set = set()  # Track unique positions
        BLOCK_SIZE = 20
        
        if self.wall_config == 'cross':
            # Horizontal wall in center (longer)
            center_y = (self.h // 2 // BLOCK_SIZE) * BLOCK_SIZE
            for x in range(self.w // 6, 5 * self.w // 6, BLOCK_SIZE):
                x_aligned = (x // BLOCK_SIZE) * BLOCK_SIZE
                if (x_aligned, center_y) not in wall_set:
                    walls.append(Point(x_aligned, center_y))
                    wall_set.add((x_aligned, center_y))
            
            # Vertical wall in center (longer)
            center_x = (self.w // 2 // BLOCK_SIZE) * BLOCK_SIZE
            for y in range(self.h // 6, 5 * self.h // 6, BLOCK_SIZE):
                y_aligned = (y // BLOCK_SIZE) * BLOCK_SIZE
                if (center_x, y_aligned) not in wall_set:
                    walls.append(Point(center_x, y_aligned))
                    wall_set.add((center_x, y_aligned))
        
        return walls
    
    def is_collision(self, pt=None):
        """Override to include wall collisions - STRICT checking"""
        if pt is None:
            pt = self.head
            
        # Boundary collision
        if pt.x > self.w - 20 or pt.x < 0 or pt.y > self.h - 20 or pt.y < 0:
            return True
            
        # Self collision - check all snake body parts
        for i in range(1, len(self.snake)):
            if pt.x == self.snake[i].x and pt.y == self.snake[i].y:
                return True
            
        # Wall collision - use cached wall positions for fast O(1) lookup
        if hasattr(self, 'wall_positions') and (pt.x, pt.y) in self.wall_positions:
            return True
            
        return False
    
    def play_step(self, action):
        """Override play_step to enforce wall collision BEFORE any movement"""
        import pygame
        
        self.frame_iteration += 1
        
        # Handle pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()
        
        # Move snake
        self._move(action)
        self.snake.insert(0, self.head)
        
        # Check if game over IMMEDIATELY after move (BEFORE eating food)
        reward = 0
        game_over = False
        
        # STRICT collision check - game ends if hit wall
        if self.is_collision():
            game_over = True
            reward = -10
            return reward, game_over, self.score
        
        # Check if food eaten - use explicit coordinate comparison
        if self.head.x == self.food.x and self.head.y == self.food.y:
            self.score += 1
            reward = 10
            self._place_food()
        else:
            self.snake.pop()
        
        # Update UI and clock
        self._update_ui()
        if hasattr(self, 'clock'):
            from game import SPEED
            self.clock.tick(SPEED)  # Use same speed as parent class (10000 for fast training)
        
        # Game over if took too long
        if self.frame_iteration > 100 * len(self.snake):
            game_over = True
            reward = -10
        
        return reward, game_over, self.score
    
    def _update_ui(self):
        """Override to draw walls on top of parent's fancy snake rendering"""
        import pygame
        
        # First, call parent's _update_ui which handles fancy snake (cobra head, colored body, red tail)
        # and food (apple image) rendering
        super()._update_ui()
        
        # Now add walls on top
        GRAY = (128, 128, 128)
        WHITE = (255, 255, 255)
        BLOCK_SIZE = 20
        
        if hasattr(self, 'walls') and self.walls:
            for wall in self.walls:
                pygame.draw.rect(self.display, GRAY,
                               pygame.Rect(wall.x, wall.y, BLOCK_SIZE, BLOCK_SIZE))
        
        # Update score text to show walls info - OVERRIDE parent's score display
        if not hasattr(self, 'font') or self.font is None:
            if not pygame.font.get_init():
                pygame.font.init()
            self.font = pygame.font.SysFont('arial', 25)
        
        # Draw black background rectangle behind score text to ensure visibility
        BLACK = (0, 0, 0)
        pygame.draw.rect(self.display, BLACK, pygame.Rect(0, 0, 350, 35))
        
        text = self.font.render(f"Score: {self.score} | Walls: Cross", True, WHITE)
        self.display.blit(text, [5, 5])
        pygame.display.flip()
    
    def _place_food(self):
        """Override to avoid placing food on walls - STRICT checking"""
        BLOCK_SIZE = 20
        max_attempts = 1000
        attempts = 0

        # Use cached wall positions if available
        wall_positions = getattr(self, 'wall_positions', set())

        while attempts < max_attempts:
            x = random.randint(0, (self.w-BLOCK_SIZE)//BLOCK_SIZE)*BLOCK_SIZE
            y = random.randint(0, (self.h-BLOCK_SIZE)//BLOCK_SIZE)*BLOCK_SIZE
            food_pos = Point(x, y)

            # Check if food position is valid (not on snake or walls)
            is_valid = True

            # Check snake
            for snake_part in self.snake:
                if food_pos.x == snake_part.x and food_pos.y == snake_part.y:
                    is_valid = False
                    break

            # Check walls using set for efficiency
            if is_valid and (food_pos.x, food_pos.y) in wall_positions:
                is_valid = False

            if is_valid:
                self.food = food_pos
                return  # Successfully placed food

            attempts += 1

        # Fallback: find any safe position away from walls and snake
        for x in range(20, self.w - 20, BLOCK_SIZE):
            for y in range(20, self.h - 20, BLOCK_SIZE):
                pos = Point(x, y)
                on_snake = any(pos.x == s.x and pos.y == s.y for s in self.snake)
                on_wall = (pos.x, pos.y) in wall_positions
                if not on_snake and not on_wall:
                    self.food = pos
                    return

        # Last resort (should never happen)
        self.food = Point(40, 40)# ==============================================================================
# EXPERIMENT LOGGER
# ==============================================================================
class ExperimentLogger:
    """Systematic logging of all experiments"""
    
    def __init__(self, log_file):
        self.log_file = log_file
        self.experiments = []
        
        # Initialize log file
        with open(log_file, 'w') as f:
            f.write("=" * 100 + "\n")
            f.write(f"{'PART 4: ENVIRONMENT COMPLEXITY ANALYSIS - EXPERIMENT LOG':^100}\n")
            f.write("=" * 100 + "\n")
            f.write(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Environment: Snake Game with Static Wall Obstacles\n")
            f.write("=" * 100 + "\n\n")
    
    def log_experiment_start(self, exp_type, config_name, hyperparams):
        """Log experiment start"""
        with open(self.log_file, 'a') as f:
            f.write("\n" + "=" * 100 + "\n")
            f.write(f"EXPERIMENT: {exp_type} - {config_name}\n")
            f.write("=" * 100 + "\n")
            f.write(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("HYPERPARAMETERS:\n")
            for key, value in hyperparams.items():
                f.write(f"  {key}: {value}\n")
            f.write("\n")
    
    def log_training_progress(self, episode, score, record, avg_score, observations):
        """Log training progress"""
        with open(self.log_file, 'a') as f:
            if episode % 100 == 0:
                f.write(f"\nEpisode {episode}: Score={score}, Record={record}, "
                       f"Avg(100)={avg_score:.2f}\n")
                if observations:
                    f.write(f"  Observations: {observations}\n")
    
    def log_experiment_end(self, results, analysis):
        """Log experiment completion"""
        with open(self.log_file, 'a') as f:
            f.write("\n" + "-" * 100 + "\n")
            f.write("FINAL RESULTS:\n")
            f.write("-" * 100 + "\n")
            
            f.write(f"  Total Episodes: {results['total_episodes']}\n")
            f.write(f"  Best Score: {results['best_score']}\n")
            f.write(f"  Mean Score: {results['mean_score']:.2f}\n")
            f.write(f"  Avg Last 100: {results['avg_last_100']:.2f}\n")
            f.write(f"  Avg First 100: {results['avg_first_100']:.2f}\n")
            f.write(f"  Improvement: {results['improvement']:.2f}\n")
            f.write(f"  Std Dev: {results['std_dev']:.2f}\n")
            f.write(f"  Training Time: {results['training_time']/60:.2f} minutes\n\n")
            
            f.write("ANALYSIS & OBSERVATIONS:\n")
            for obs_type, obs_text in analysis.items():
                f.write(f"  {obs_type}: {obs_text}\n")
            
            f.write("\n" + "=" * 100 + "\n")
            f.write(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 100 + "\n\n")
        
        self.experiments.append({
            'results': results,
            'analysis': analysis
        })

# Note: Neural network architectures and Agent class are imported from Part_2 and Part_3
# This eliminates code duplication and ensures consistency across experiments

# ==============================================================================
# TRAINING FUNCTION
# ==============================================================================

def train_configuration(model_class, config_name, memory_size, hidden_size, 
                       logger, exp_type=""):
    """Train a single configuration with walls - Reuses MemoryAgent from Part 3"""
    
    start_time = time.time()
    
    # Hyperparameters for logging
    hyperparams = {
        'Architecture': model_class(11, hidden_size, 3).get_name(),
        'Memory Size': f"{memory_size:,} experiences",
        'Batch Size': BATCH_SIZE,
        'Learning Rate': LR,
        'Episodes': MAX_EPISODES,
        'Wall Configuration': 'Cross',
        'Environment': 'Snake with Static Walls'
    }
    
    logger.log_experiment_start(exp_type, config_name, hyperparams)
    
    # Initialize - Using MemoryAgent from Part 3
    agent = MemoryAgent(model_class, hidden_size)
    agent.memory = deque(maxlen=memory_size)  # Override memory size
    game = SnakeGameAIWithWalls(wall_config='cross')
    
    scores = []
    mean_scores = []
    total_score = 0
    record = 0
    
    print(f"\n{'='*80}")
    print(f"  Training: {config_name} with Cross walls")
    print(f"{'='*80}")
    
    # Training loop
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

            scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            mean_scores.append(mean_score)
            
            # Print progress every episode
            avg_50 = sum(scores[-50:]) / min(len(scores), 50)
            print(f"Ep {agent.n_games:3d}/{MAX_EPISODES} | Score: {score:3d} | "
                  f"Record: {record:3d} | Avg(50): {avg_50:6.2f} | Mean: {mean_score:6.2f}")
            
            # Observations for logging
            observations = None
            if agent.n_games % 100 == 0:
                avg_100 = sum(scores[-100:]) / 100
                observations = analyze_training_stability(scores, agent.n_games)
                logger.log_training_progress(agent.n_games, score, record, avg_100, observations)
            
            # Save chart every 50 episodes (like Part 2 and Part 3)
            if agent.n_games % 50 == 0:
                save_training_chart(scores, mean_scores, config_name, agent.n_games, record)
    
    # Calculate results
    training_time = time.time() - start_time
    worst_score = min(scores)
    results = {
        'config_name': config_name,
        'architecture': model_class(11, hidden_size, 3).get_name(),
        'memory_size': memory_size,
        'wall_config': 'cross',
        'total_episodes': MAX_EPISODES,
        'best_score': record,
        'worst_score': worst_score,
        'mean_score': mean_score,
        'avg_last_100': sum(scores[-100:]) / 100,
        'avg_first_100': sum(scores[:100]) / 100,
        'improvement': sum(scores[-100:]) / 100 - sum(scores[:100]) / 100,
        'std_dev': np.std(scores),
        'training_time': training_time,
        'scores': scores,
        'mean_scores': mean_scores
    }
    
    # Print tabular summary after 500 episodes
    print("\n" + "="*100)
    print(f"{'TRAINING COMPLETE - 500 EPISODES SUMMARY':^100}")
    print("="*100)
    print(f"{'Model Name':<40} {'Avg Score':>12} {'Best Score':>12} {'Worst Score':>12} {'Training Time':>15}")
    print("-"*100)
    print(f"{config_name:<40} {mean_score:>12.2f} {record:>12} {worst_score:>12} {training_time/60:>12.2f} min")
    print("="*100 + "\n")
    
    # Analysis
    analysis = {
        'Training Stability': analyze_stability(scores),
        'Exploration': analyze_exploration(scores, agent.n_games),
        'Learning Progress': analyze_learning_progress(scores),
        'Catastrophic Forgetting': check_catastrophic_forgetting(scores),
        'Wall Adaptation': analyze_wall_adaptation(scores)
    }
    
    logger.log_experiment_end(results, analysis)
    
    # Cleanup
    try:
        import pygame
        pygame.quit()
    except:
        pass
    
    return results

# ==============================================================================
# ANALYSIS FUNCTIONS
# ==============================================================================

def analyze_training_stability(scores, episode):
    """Analyze training stability"""
    if episode < 100:
        return "Insufficient data"
    
    recent = scores[-100:]
    std = np.std(recent)
    
    if std < 5:
        return "Very stable"
    elif std < 10:
        return "Stable"
    elif std < 15:
        return "Moderate variance"
    else:
        return "High variance - possible instability"

def analyze_stability(scores):
    """Detailed stability analysis"""
    windows = [scores[i:i+100] for i in range(0, len(scores), 100) if len(scores[i:i+100]) == 100]
    stds = [np.std(w) for w in windows]
    
    if len(stds) > 1:
        if max(stds) / min(stds) > 2:
            return "Inconsistent - high variance fluctuations"
        else:
            return f"Consistent - avg std: {np.mean(stds):.2f}"
    return "Stable throughout training"

def analyze_exploration(scores, episodes):
    """Analyze exploration vs exploitation"""
    early = scores[:100]
    late = scores[-100:]
    
    early_var = np.std(early)
    late_var = np.std(late)
    
    if late_var < early_var * 0.5:
        return "Good exploration -> exploitation transition"
    elif late_var > early_var:
        return "Possible over-exploration or instability"
    else:
        return "Balanced exploration-exploitation"

def analyze_learning_progress(scores):
    """Analyze learning progress"""
    if len(scores) < 300:
        return "Insufficient episodes"
    
    early = np.mean(scores[:100])
    mid = np.mean(scores[200:300])
    late = np.mean(scores[-100:])
    
    if late > mid > early:
        return f"Consistent improvement: {early:.1f} -> {mid:.1f} -> {late:.1f}"
    elif late > early:
        return f"Overall improvement: {early:.1f} -> {late:.1f}"
    else:
        return f"No improvement or regression: {early:.1f} -> {late:.1f}"

def check_catastrophic_forgetting(scores):
    """Check for catastrophic forgetting"""
    if len(scores) < 200:
        return "Not enough data"
    
    windows = [scores[i:i+50] for i in range(0, len(scores)-50, 50)]
    avgs = [np.mean(w) for w in windows]
    
    drops = []
    for i in range(1, len(avgs)):
        if avgs[i] < avgs[i-1] * 0.7:
            drops.append(i)
    
    if drops:
        return f"Detected at windows: {drops} - performance dropped >30%"
    return "No significant forgetting detected"

def analyze_wall_adaptation(scores):
    """Analyze adaptation to walls"""
    early = scores[:100]
    late = scores[-100:]
    
    early_avg = np.mean(early)
    late_avg = np.mean(late)
    
    if late_avg > early_avg * 2:
        return f"Excellent adaptation - {(late_avg/early_avg-1)*100:.0f}% improvement"
    elif late_avg > early_avg * 1.5:
        return f"Good adaptation - {(late_avg/early_avg-1)*100:.0f}% improvement"
    elif late_avg > early_avg:
        return f"Moderate adaptation - {(late_avg/early_avg-1)*100:.0f}% improvement"
    else:
        return "Poor adaptation - struggled with walls"

# ==============================================================================
# VISUALIZATION FUNCTIONS
# ==============================================================================

def save_training_chart(scores, mean_scores, config_name, episode, record):
    """Save training progress chart"""
    os.makedirs(CHARTS_DIR, exist_ok=True)
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Scores and mean
    ax1.plot(scores, alpha=0.5, label='Score')
    ax1.plot(mean_scores, linewidth=2, label='Mean Score')
    ax1.axhline(y=record, color='r', linestyle='--', label=f'Record: {record}')
    ax1.set_xlabel('Episode', fontweight='bold')
    ax1.set_ylabel('Score', fontweight='bold')
    ax1.set_title(f'{config_name} - Training Progress', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Recent performance
    recent = scores[-100:] if len(scores) > 100 else scores
    ax2.bar(range(len(recent)), recent, alpha=0.7)
    ax2.axhline(y=np.mean(recent), color='r', linestyle='--', label=f'Avg: {np.mean(recent):.1f}')
    ax2.set_xlabel('Recent Episodes', fontweight='bold')
    ax2.set_ylabel('Score', fontweight='bold')
    ax2.set_title('Last 100 Episodes', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Plot 3: Moving average
    if len(scores) >= 50:
        moving_avg = [np.mean(scores[max(0, i-49):i+1]) for i in range(len(scores))]
        ax3.plot(moving_avg, linewidth=2, color='purple')
        ax3.fill_between(range(len(moving_avg)), moving_avg, alpha=0.3)
        ax3.set_xlabel('Episode', fontweight='bold')
        ax3.set_ylabel('Moving Average', fontweight='bold')
        ax3.set_title('Moving Average (50 episodes)', fontweight='bold')
        ax3.grid(True, alpha=0.3)
    
    # Plot 4: Distribution
    ax4.hist(scores, bins=20, alpha=0.7, edgecolor='black')
    ax4.axvline(x=np.mean(scores), color='r', linestyle='--', label=f'Mean: {np.mean(scores):.1f}')
    ax4.axvline(x=record, color='g', linestyle='--', label=f'Best: {record}')
    ax4.set_xlabel('Score', fontweight='bold')
    ax4.set_ylabel('Frequency', fontweight='bold')
    ax4.set_title('Score Distribution', fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    fig.suptitle(f'Episode {episode}/{MAX_EPISODES} | With Wall Obstacles', 
                fontsize=14, fontweight='bold')
    
    filename = f"{config_name.replace(' ', '_')}_ep{episode:03d}.png"
    plt.savefig(os.path.join(CHARTS_DIR, filename), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("\n" + "-" * 80)
    print(f"[OK] Chart saved: {filename}")
    print("-" * 80 + "\n")

# ==============================================================================
# COMPREHENSIVE COMPARISON
# ==============================================================================

def create_comprehensive_comparison(all_results, logger):
    """Create detailed comparison of all experiments"""
    
    print("\n" + "="*100)
    print(f"{'PART 4: COMPREHENSIVE ENVIRONMENT COMPLEXITY ANALYSIS':^100}")
    print("="*100)
    
    # Group by experiment type
    part1_results = [r for r in all_results if 'Part1' in r['config_name']]
    part2_results = [r for r in all_results if 'Part2' in r['config_name']]
    part3_results = [r for r in all_results if 'Part3' in r['config_name']]
    
    # Summary table
    print(f"\n{'Configuration':<40} {'Best':>6} {'Mean':>8} {'Avg(100)':>9} {'Improve':>9} {'StdDev':>8} {'Time(m)':>8}")
    print("-"*100)
    for r in all_results:
        print(f"{r['config_name']:<40} {r['best_score']:>6} {r['mean_score']:>8.2f} "
              f"{r['avg_last_100']:>9.2f} {r['improvement']:>9.2f} "
              f"{r['std_dev']:>8.2f} {r['training_time']/60:>8.2f}")
    
    # Best configurations
    best_overall = max(all_results, key=lambda x: x['avg_last_100'])
    print(f"\n{'='*100}")
    print(f"BEST OVERALL: {best_overall['config_name']} (Avg: {best_overall['avg_last_100']:.2f})")
    
    if part2_results:
        best_arch = max(part2_results, key=lambda x: x['avg_last_100'])
        print(f"BEST ARCHITECTURE: {best_arch['architecture']} (Avg: {best_arch['avg_last_100']:.2f})")
    
    if part3_results:
        best_mem = max(part3_results, key=lambda x: x['avg_last_100'])
        print(f"BEST MEMORY SIZE: {best_mem['memory_size']:,} (Avg: {best_mem['avg_last_100']:.2f})")
    
    # Create comparison charts
    create_comparison_charts(all_results, part1_results, part2_results, part3_results)
    
    # Save results to JSON
    results_json = [{k: v for k, v in r.items() if k not in ['scores', 'mean_scores']} 
                   for r in all_results]
    with open('part4_results.json', 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"\n[OK] Results saved to part4_results.json")
    print(f"[OK] All charts saved to {CHARTS_DIR}/")
    print(f"[OK] Experiment log saved to {EXPERIMENT_LOG}")
    print("="*100)

def create_comparison_charts(all_results, part1, part2, part3):
    """Create comprehensive comparison charts"""
    
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.30)
    
    # Chart 1: All learning curves
    ax1 = fig.add_subplot(gs[0, :])
    for r in all_results:
        ax1.plot(r['mean_scores'], label=r['config_name'], alpha=0.7, linewidth=1.5)
    ax1.set_xlabel('Episode', fontweight='bold')
    ax1.set_ylabel('Mean Score', fontweight='bold')
    ax1.set_title('All Configurations - Learning Curves', fontweight='bold', fontsize=12)
    ax1.legend(loc='upper left', fontsize=8, ncol=3)
    ax1.grid(True, alpha=0.3)
    
    # Chart 2: Part 2 - Architecture comparison
    if part2:
        ax2 = fig.add_subplot(gs[1, 0])
        names = [r['architecture'] for r in part2]
        avgs = [r['avg_last_100'] for r in part2]
        bars = ax2.bar(range(len(names)), avgs, color=['#3498db', '#e74c3c', '#2ecc71'])
        for i, (bar, val) in enumerate(zip(bars, avgs)):
            ax2.text(i, val+0.5, f'{val:.1f}', ha='center', fontweight='bold')
        ax2.set_xticks(range(len(names)))
        ax2.set_xticklabels(names, rotation=15, ha='right')
        ax2.set_ylabel('Avg Score (Last 100)', fontweight='bold')
        ax2.set_title('Architecture Comparison (with Walls)', fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
    
    # Chart 3: Part 3 - Memory comparison
    if part3:
        ax3 = fig.add_subplot(gs[1, 1])
        # Group by memory size
        mem_groups = {}
        for r in part3:
            mem_size = r['memory_size']
            if mem_size not in mem_groups:
                mem_groups[mem_size] = []
            mem_groups[mem_size].append(r['avg_last_100'])
        
        x_pos = 0
        for mem_size, avgs in sorted(mem_groups.items()):
            for avg in avgs:
                ax3.bar(x_pos, avg, width=0.8, alpha=0.7)
                ax3.text(x_pos, avg+0.5, f'{avg:.1f}', ha='center', fontsize=8)
                x_pos += 1
            x_pos += 0.5
        
        ax3.set_ylabel('Avg Score (Last 100)', fontweight='bold')
        ax3.set_title('Memory Size Impact (with Walls)', fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='y')
    
    # Chart 4: Stability comparison
    ax4 = fig.add_subplot(gs[1, 2])
    names = [r['config_name'][:20] for r in all_results]
    stds = [r['std_dev'] for r in all_results]
    ax4.barh(range(len(names)), stds, alpha=0.7)
    ax4.set_yticks(range(len(names)))
    ax4.set_yticklabels(names, fontsize=7)
    ax4.set_xlabel('Standard Deviation', fontweight='bold')
    ax4.set_title('Training Stability (Lower = Better)', fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='x')
    
    # Chart 5: Improvement comparison
    ax5 = fig.add_subplot(gs[2, 0])
    improvements = [r['improvement'] for r in all_results]
    colors = ['g' if i > 0 else 'r' for i in improvements]
    ax5.bar(range(len(all_results)), improvements, color=colors, alpha=0.7)
    ax5.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax5.set_ylabel('Score Improvement', fontweight='bold')
    ax5.set_title('Learning Progress (Last 100 - First 100)', fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='y')
    
    # Chart 6: Training time comparison
    ax6 = fig.add_subplot(gs[2, 1])
    times = [r['training_time']/60 for r in all_results]
    ax6.bar(range(len(all_results)), times, alpha=0.7, color='orange')
    ax6.set_ylabel('Training Time (minutes)', fontweight='bold')
    ax6.set_title('Training Duration', fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='y')
    
    # Chart 7: Best scores
    ax7 = fig.add_subplot(gs[2, 2])
    best_scores = [r['best_score'] for r in all_results]
    ax7.bar(range(len(all_results)), best_scores, alpha=0.7, color='green')
    for i, val in enumerate(best_scores):
        ax7.text(i, val+1, str(val), ha='center', fontsize=8)
    ax7.set_ylabel('Best Score', fontweight='bold')
    ax7.set_title('Peak Performance Achieved', fontweight='bold')
    ax7.grid(True, alpha=0.3, axis='y')
    
    # Chart 8: Efficiency (Score/Time)
    ax8 = fig.add_subplot(gs[3, 0])
    efficiency = [r['avg_last_100']/(r['training_time']/60) for r in all_results]
    ax8.bar(range(len(all_results)), efficiency, alpha=0.7, color='purple')
    ax8.set_ylabel('Score per Minute', fontweight='bold')
    ax8.set_title('Training Efficiency', fontweight='bold')
    ax8.grid(True, alpha=0.3, axis='y')
    
    # Chart 9: Performance heatmap
    ax9 = fig.add_subplot(gs[3, 1:])
    # Create performance matrix
    configs = [r['config_name'][:25] for r in all_results]
    metrics = ['Avg(100)', 'Best', 'Improve', 'Stability']
    matrix = []
    for r in all_results:
        row = [
            r['avg_last_100'],
            r['best_score'],
            r['improvement'],
            -r['std_dev']  # Negative for color scaling (lower std = better)
        ]
        matrix.append(row)
    
    # Normalize for heatmap
    matrix = np.array(matrix)
    normalized = (matrix - matrix.min(axis=0)) / (matrix.max(axis=0) - matrix.min(axis=0) + 1e-10)
    
    im = ax9.imshow(normalized.T, cmap='RdYlGn', aspect='auto')
    ax9.set_xticks(range(len(configs)))
    ax9.set_xticklabels(configs, rotation=45, ha='right', fontsize=7)
    ax9.set_yticks(range(len(metrics)))
    ax9.set_yticklabels(metrics, fontweight='bold')
    ax9.set_title('Performance Heatmap (Normalized)', fontweight='bold')
    plt.colorbar(im, ax=ax9)
    
    fig.suptitle('PART 4: ENVIRONMENT COMPLEXITY - COMPREHENSIVE ANALYSIS\nSnake AI with Static Wall Obstacles', 
                fontsize=14, fontweight='bold')
    
    filepath = os.path.join(CHARTS_DIR, 'part4_final_comprehensive_comparison.png')
    plt.savefig(filepath, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"\n[OK] Comprehensive comparison chart saved: {filepath}")

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

def main():
    """Run complete Part 4 analysis"""
    
    os.makedirs(CHARTS_DIR, exist_ok=True)
    logger = ExperimentLogger(EXPERIMENT_LOG)
    
    print("\n" + "="*100)
    print(f"{'PART 4: ENVIRONMENT COMPLEXITY ANALYSIS':^100}")
    print(f"{'Static Wall Obstacles in Snake Game':^100}")
    print("="*100)
    print(f"\nExperiment Plan:")
    print(f"  - Part 1 Equivalent: Baseline training with walls")
    print(f"  - Part 2 Equivalent: 3 architectures with walls")
    print(f"  - Part 3 Equivalent: 3 architectures x 3 memory sizes with walls")
    print(f"  Total: 13 configurations x 500 episodes = 6,500 episodes")
    print(f"  Charts Directory: {CHARTS_DIR}/")
    print(f"  Experiment Log: {EXPERIMENT_LOG}")
    print("="*100 + "\n")
    
    all_results = []
    
    # Part 1 Equivalent: Baseline with walls
    print("\n" + "="*100)
    print("PART 1 EQUIVALENT: Baseline Training with Walls")
    print("="*100)
    result = train_configuration(
        BaselineQNet, "Part1-Baseline-Walls", MAX_MEMORY_BASELINE, 256,
        logger, exp_type="Part 1 - Baseline"
    )
    all_results.append(result)
    
    # Part 2 Equivalent: Architecture comparison with walls
    print("\n" + "="*100)
    print("PART 2 EQUIVALENT: Architecture Comparison with Walls")
    print("="*100)
    
    architectures = [
        (BaselineQNet, "Part2-Baseline-Walls", 256),
        (IncreasedQNet, "Part2-Increased-Walls", 256),
        (DeeperQNet, "Part2-Deeper-Walls", 256)
    ]
    
    for model_class, config_name, hidden_size in architectures:
        result = train_configuration(
            model_class, config_name, MAX_MEMORY_BASELINE, hidden_size,
            logger, exp_type="Part 2 - Architecture"
        )
        all_results.append(result)
    
    # Part 3 Equivalent: Memory size analysis with walls
    print("\n" + "="*100)
    print("PART 3 EQUIVALENT: Memory Size Analysis with Walls")
    print("="*100)
    
    for model_class, arch_name, hidden_size in architectures:
        for mem_label, mem_size in MEMORY_CONFIGS.items():
            config_name = f"Part3-{arch_name.split('-')[1]}-{mem_label}-Walls"
            result = train_configuration(
                model_class, config_name, mem_size, hidden_size,
                logger, exp_type="Part 3 - Memory"
            )
            all_results.append(result)
    
    # Final cleanup
    try:
        import pygame
        pygame.quit()
    except:
        pass
    
    # Create comprehensive comparison
    create_comprehensive_comparison(all_results, logger)
    
    print("\n" + "="*100)
    print(f"{'PART 4 ANALYSIS COMPLETE!':^100}")
    print("="*100)
    print(f"\nTotal Experiments: {len(all_results)}")
    print(f"Total Episodes: {len(all_results) * MAX_EPISODES}")
    print(f"Charts Directory: {os.path.abspath(CHARTS_DIR)}")
    print(f"Experiment Log: {os.path.abspath(EXPERIMENT_LOG)}")
    print(f"\n{'='*100}\n")

if __name__ == '__main__':
    main()
