import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid threading issues

def plot(scores, mean_scores):
    plt.clf()
    plt.title('Training Progress')
    plt.xlabel('Number of Games')
    plt.ylabel('Score')
    plt.plot(scores, label='Score', alpha=0.6)
    plt.plot(mean_scores, label='Mean Score', linewidth=2)
    plt.ylim(ymin=0)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save plot instead of displaying interactively
    plt.savefig('training_progress.png', dpi=100, bbox_inches='tight')
    plt.close()
