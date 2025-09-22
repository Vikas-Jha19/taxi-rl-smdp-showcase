import gradio as gr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import gymnasium as gym
from pathlib import Path
from PIL import Image
import time
import io
import base64
from matplotlib.figure import Figure
import seaborn as sns

# Set up professional styling
plt.style.use('default')
sns.set_palette("husl")

class TaxiRLShowcase:
    def __init__(self):
        self.env = gym.make('Taxi-v3', render_mode='rgb_array')
        self.load_models()
        
    def load_models(self):
        """Load trained models and performance graphs"""
        models_path = Path("models")
        graphs_path = Path("graphs")
        
        try:
            # Load trained models
            self.smdp_qtable = np.load(models_path / "best_smdp_q_table.npy")
            self.smdp_rewards = np.load(models_path / "best_smdp_rewards.npy")
            self.intra_qtable_U = np.load(models_path / "best_intra_q_table_U.npy")
            self.intra_qtable_O = np.load(models_path / "best_intra_q_table_O.npy")
            self.intra_rewards = np.load(models_path / "best_intra_rewards.npy")
            
            # Try loading alternative models
            try:
                self.smdp_alt_qtable = np.load(models_path / "best_smdp_alt_q_table.npy")
                self.smdp_alt_rewards = np.load(models_path / "best_smdp_alt_rewards.npy")
                self.intra_alt_qtable_U = np.load(models_path / "best_intra_alt_q_table_U.npy")
                self.intra_alt_rewards = np.load(models_path / "best_intra_alt_rewards.npy")
                self.has_alt_models = True
                print("✅ Alternative models found!")
            except:
                self.has_alt_models = False
                print("ℹ️ Alternative models not found, using original only")
            
            # Load performance graphs
            self.load_performance_graphs(graphs_path)
                
            print("✅ Models loaded successfully!")
            print(f"📊 SMDP Q-table shape: {self.smdp_qtable.shape}")
            print(f"📊 Intra U-table shape: {self.intra_qtable_U.shape}")
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            return False
        return True
    
    def load_performance_graphs(self, graphs_path):
        """Load pre-generated performance comparison graphs"""
        try:
            # Load performance comparison images
            self.smdp_best_curve = str(graphs_path / "SMDP Best Run Reward Curve.png")
            self.intra_best_curve = str(graphs_path / "Intra-Option Best Run Reward Curve.png")
            self.smdp_navigation_vs_alt = str(graphs_path / "SMDP Performance Navigation Options vs Alternate Options.png")
            self.intra_navigation_vs_alt = str(graphs_path / "Intra-Option Performance Navigation Options vs Alternate Options.png")
            self.overall_comparison = str(graphs_path / "SMDP vs Intra-Option Q-Learning Performance Comparison (Best Runs).png")
            
            # Check if files exist
            self.has_performance_graphs = all([
                Path(self.smdp_best_curve).exists(),
                Path(self.intra_best_curve).exists(),
                Path(self.overall_comparison).exists()
            ])
            
            if self.has_performance_graphs:
                print("📊 Performance graphs loaded successfully!")
            else:
                print("⚠️ Some performance graphs not found")
                
        except Exception as e:
            print(f"⚠️ Could not load performance graphs: {e}")
            self.has_performance_graphs = False

# Initialize
try:
    showcase = TaxiRLShowcase()
    models_loaded = True
except:
    models_loaded = False

def decode_state(state):
    """Decode Taxi-v3 state into components"""
    taxi_row = state // 100
    state = state - taxi_row * 100
    taxi_col = state // 20
    state = state - taxi_col * 20
    pass_loc = state // 4
    dest_idx = state % 4
    return taxi_row, taxi_col, pass_loc, dest_idx

def encode_state(taxi_row, taxi_col, pass_loc, dest_idx):
    """Encode components back to state"""
    return taxi_row * 100 + taxi_col * 20 + pass_loc * 4 + dest_idx

def create_policy_grid_heatmap(qtable, current_taxi_row=None, current_taxi_col=None, 
                               current_pass_loc=None, current_dest_idx=None, algorithm=""):
    """Create grid-based policy heatmap visualization"""
    
    # Create figure with professional styling
    fig, ax = plt.subplots(figsize=(14, 10))
    fig.patch.set_facecolor('#f8f9fa')
    
    # Define grid dimensions (5x5 taxi grid)
    grid_height = 5
    grid_width = 5
    
    # Create the main heatmap data structure
    if current_pass_loc is not None and current_dest_idx is not None:
        policy_grid = np.zeros((grid_height, grid_width))
        action_grid = np.full((grid_height, grid_width), '', dtype=object)
        qvalue_grid = np.zeros((grid_height, grid_width))
        
        # Fill the grid with policies for each taxi position
        for taxi_row in range(5):
            for taxi_col in range(5):
                state = encode_state(taxi_row, taxi_col, current_pass_loc, current_dest_idx)
                
                if state < len(qtable):
                    q_values = qtable[state][:6]  # Only primitive actions
                    best_action = np.argmax(q_values)
                    best_qvalue = q_values[best_action]
                    
                    qvalue_grid[taxi_row, taxi_col] = best_qvalue
                    
                    # Determine action text
                    action_names = ["Go South", "Go North", "Go East", "Go West", "Pickup", "Dropoff"]
                    action_grid[taxi_row, taxi_col] = action_names[best_action]
                    policy_grid[taxi_row, taxi_col] = best_action
    else:
        # Show overall policy for a default case
        policy_grid = np.zeros((grid_height, grid_width))
        action_grid = np.full((grid_height, grid_width), '', dtype=object)
        qvalue_grid = np.zeros((grid_height, grid_width))
        
        # Use passenger at R (0) and destination at G (1) as default
        default_pass_loc = 0
        default_dest_idx = 1
        
        for taxi_row in range(5):
            for taxi_col in range(5):
                state = encode_state(taxi_row, taxi_col, default_pass_loc, default_dest_idx)
                
                if state < len(qtable):
                    q_values = qtable[state][:6]
                    best_action = np.argmax(q_values)
                    best_qvalue = q_values[best_action]
                    
                    qvalue_grid[taxi_row, taxi_col] = best_qvalue
                    
                    # Action mapping
                    action_names = ["Go South", "Go North", "Go East", "Go West", "Pickup", "Dropoff"]
                    action_grid[taxi_row, taxi_col] = action_names[best_action]
                    policy_grid[taxi_row, taxi_col] = best_action
    
    # Create the heatmap based on Q-values
    im = ax.imshow(qvalue_grid, cmap='RdYlGn', aspect='equal', alpha=0.8)
    
    # Add text annotations for each cell
    for i in range(grid_height):
        for j in range(grid_width):
            # Add action text
            action_text = action_grid[i, j]
            qvalue = qvalue_grid[i, j]
            
            # Highlight current taxi position
            if (current_taxi_row == i and current_taxi_col == j):
                # Add border for current position
                rect = patches.Rectangle((j-0.45, i-0.45), 0.9, 0.9, 
                                       linewidth=4, edgecolor='red', facecolor='none')
                ax.add_patch(rect)
                
                # Bold text for current position
                ax.text(j, i-0.15, action_text, ha='center', va='center',
                       fontweight='bold', fontsize=11, color='red')
                ax.text(j, i+0.15, f'{qvalue:.2f}', ha='center', va='center',
                       fontweight='bold', fontsize=10, color='red')
            else:
                # Regular text
                ax.text(j, i-0.15, action_text, ha='center', va='center',
                       fontweight='bold', fontsize=10, color='black')
                ax.text(j, i+0.15, f'{qvalue:.2f}', ha='center', va='center',
                       fontsize=9, color='darkblue')
    
    # Add location markers
    locations = [(0, 0), (0, 4), (3, 0), (4, 4)]  # R, G, B, Y
    location_names = ['R', 'G', 'B', 'Y']
    location_colors = ['red', 'green', 'blue', 'gold']
    
    for idx, ((row, col), name, color) in enumerate(zip(locations, location_names, location_colors)):
        # Add location marker
        circle = patches.Circle((col, row), 0.2, facecolor=color, alpha=0.7, edgecolor='black')
        ax.add_patch(circle)
        ax.text(col, row, name, ha='center', va='center', fontweight='bold', color='white')
        
        # Highlight current passenger location and destination
        if current_pass_loc == idx:
            ax.text(col, row-0.35, '👤', ha='center', va='center', fontsize=16)
        if current_dest_idx == idx:
            ax.text(col, row+0.35, '🎯', ha='center', va='center', fontsize=16)
    
    # Professional styling
    ax.set_title(f'Q-values and Policy learned by {algorithm}', 
                fontweight='bold', fontsize=16, pad=20)
    
    ax.set_xlabel('Taxi Column Position', fontweight='bold', fontsize=12)
    ax.set_ylabel('Taxi Row Position', fontweight='bold', fontsize=12)
    
    # Set ticks
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(['0', '1', '2', '3', '4'])
    ax.set_yticklabels(['0', '1', '2', '3', '4'])
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Q-value', rotation=270, labelpad=15, fontweight='bold')
    
    # Add grid
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which="minor", color="black", linestyle='-', linewidth=2)
    ax.tick_params(which="minor", size=0)
    
    # Add legend for actions
    legend_elements = [
        patches.Patch(color='#ff9999', label='South'),
        patches.Patch(color='#99ff99', label='North'),
        patches.Patch(color='#9999ff', label='East'),
        patches.Patch(color='#ffff99', label='West'),
        patches.Patch(color='#ff99ff', label='Pickup'),
        patches.Patch(color='#99ffff', label='Dropoff')
    ]
    
    legend = ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.15, 0.5),
                      title="Actions", title_fontsize=12)
    legend.get_title().set_fontweight('bold')
    
    # Add current state info
    if current_pass_loc is not None and current_dest_idx is not None:
        pass_names = ['R', 'G', 'B', 'Y', 'In Taxi']
        dest_names = ['R', 'G', 'B', 'Y']
        
        info_text = f"Current State:\n"
        info_text += f"Passenger: {pass_names[current_pass_loc]}\n"
        info_text += f"Destination: {dest_names[current_dest_idx]}"
        
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes, 
               verticalalignment='top', fontsize=11,
               bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
    
    plt.tight_layout()
    
    # Convert to image
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight', facecolor='#f8f9fa')
    buf.seek(0)
    img = Image.open(buf)
    plt.close()
    
    return img

def get_algorithm_qtable(algorithm_name):
    """Get the appropriate Q-table based on algorithm selection"""
    if algorithm_name == "SMDP Q-Learning (Original)":
        return showcase.smdp_qtable
    elif algorithm_name == "SMDP Q-Learning (Alternative)" and showcase.has_alt_models:
        return showcase.smdp_alt_qtable
    elif algorithm_name == "Intra-Option Q-Learning (Original)":
        return showcase.intra_qtable_U
    elif algorithm_name == "Intra-Option Q-Learning (Alternative)" and showcase.has_alt_models:
        return showcase.intra_alt_qtable_U
    else:
        return showcase.intra_qtable_U

# Global variables to store episode state
current_episode_state = None
episode_data = {"step": 0, "states": [], "actions": [], "rewards": [], "q_values": []}

def start_new_episode(algorithm, max_steps):
    """Start a new episode and store initial state"""
    global current_episode_state, episode_data
    
    if not models_loaded:
        return "❌ Models not loaded", None, None, gr.update(interactive=False)
    
    # Get Q-table
    qtable = get_algorithm_qtable(algorithm)
    
    # Reset environment
    state, _ = showcase.env.reset()
    
    # Store episode state
    current_episode_state = {
        "env_state": state,
        "qtable": qtable,
        "algorithm": algorithm,
        "max_steps": max_steps,
        "total_reward": 0,
        "terminated": False,
        "truncated": False
    }
    
    # Reset episode data
    episode_data = {
        "step": 0,
        "states": [state],
        "actions": [],
        "rewards": [],
        "q_values": [qtable[state] if state < len(qtable) else np.zeros(6)]
    }
    
    # Get initial taxi frame
    taxi_frame = showcase.env.render()
    taxi_img = Image.fromarray(taxi_frame)
    
    # Get initial state components
    taxi_row, taxi_col, pass_loc, dest_idx = decode_state(state)
    
    # Create policy grid heatmap
    policy_heatmap = create_policy_grid_heatmap(qtable, taxi_row, taxi_col, 
                                               pass_loc, dest_idx, algorithm)
    
    episode_info = f"""
    ## Episode Initialized
    **Algorithm:** {algorithm}
    **Initial State:** Taxi at ({taxi_row}, {taxi_col})
    **Passenger:** {['R', 'G', 'B', 'Y', 'In Taxi'][pass_loc]}
    **Destination:** {['R', 'G', 'B', 'Y'][dest_idx]}
    
    The grid shows the learned policy for this specific passenger-destination combination.
    Click "Execute Next Step" to observe agent decision-making.
    """
    
    return episode_info, taxi_img, policy_heatmap, gr.update(interactive=True)

def take_next_step():
    """Execute one step in the episode"""
    global current_episode_state, episode_data
    
    if current_episode_state is None:
        return "❌ No episode running", None, None, gr.update(interactive=False)
    
    if current_episode_state["terminated"] or current_episode_state["truncated"]:
        return "✅ Episode completed", None, None, gr.update(interactive=False)
    
    # Get current state
    state = current_episode_state["env_state"]
    qtable = current_episode_state["qtable"]
    
    # Select action using learned policy (greedy)
    q_values = qtable[state] if state < len(qtable) else np.zeros(6)
    action = np.argmax(q_values[:6])
    
    # Execute action
    next_state, reward, terminated, truncated, _ = showcase.env.step(action)
    
    # Update episode state
    current_episode_state["env_state"] = next_state
    current_episode_state["total_reward"] += reward
    current_episode_state["terminated"] = terminated
    current_episode_state["truncated"] = truncated
    
    # Store step data
    episode_data["actions"].append(action)
    episode_data["rewards"].append(reward)
    episode_data["states"].append(next_state)
    episode_data["q_values"].append(qtable[next_state] if next_state < len(qtable) else np.zeros(6))
    episode_data["step"] += 1
    
    # Get updated taxi frame
    taxi_frame = showcase.env.render()
    taxi_img = Image.fromarray(taxi_frame)
    
    # Get updated state components
    taxi_row, taxi_col, pass_loc, dest_idx = decode_state(next_state)
    
    # Create updated policy heatmap with new taxi position highlighted
    policy_heatmap = create_policy_grid_heatmap(qtable, taxi_row, taxi_col, 
                                               pass_loc, dest_idx, 
                                               current_episode_state["algorithm"])
    
    # Create step information
    action_names = ['South ↓', 'North ↑', 'East →', 'West ←', 'Pickup 📋', 'Dropoff 📤']
    
    if terminated:
        episode_info = f"""
        ## Episode Complete
        **Step:** {episode_data["step"]}
        **Action Taken:** {action_names[action]}
        **Reward:** {reward}
        **Total Reward:** {current_episode_state["total_reward"]}
        **Status:** SUCCESS - Passenger delivered successfully
        """
        button_update = gr.update(interactive=False)
    elif truncated:
        episode_info = f"""
        ## Episode Truncated
        **Step:** {episode_data["step"]}
        **Action Taken:** {action_names[action]}
        **Reward:** {reward}
        **Total Reward:** {current_episode_state["total_reward"]}
        **Status:** Maximum steps reached
        """
        button_update = gr.update(interactive=False)
    else:
        episode_info = f"""
        ## Step {episode_data["step"]}
        **Action Taken:** {action_names[action]} (Q-value: {q_values[action]:.3f})
        **Reward:** {reward}
        **Cumulative Reward:** {current_episode_state["total_reward"]}
        **New Position:** Taxi at ({taxi_row}, {taxi_col})
        
        Grid updated to show policy from new taxi position.
        """
        button_update = gr.update(interactive=True)
    
    return episode_info, taxi_img, policy_heatmap, button_update

def plot_learning_curves():
    """Generate learning curves comparison"""
    if not models_loaded:
        return None
        
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.patch.set_facecolor('#f8f9fa')
    
    # SMDP Original
    ax = axes[0, 0]
    smdp_rewards = showcase.smdp_rewards
    ax.plot(smdp_rewards[:2000], alpha=0.3, color='#1f77b4', label='Raw Rewards')
    if len(smdp_rewards) >= 100:
        smooth = np.convolve(smdp_rewards, np.ones(100)/100, mode='valid')
        ax.plot(range(99, len(smooth) + 99), smooth[:2000], color='#1f77b4', linewidth=3, label='100-Episode Average')
    ax.set_title('SMDP Q-Learning (Original)', fontweight='bold', fontsize=14)
    ax.set_xlabel('Episodes')
    ax.set_ylabel('Reward')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Intra-Option Original
    ax = axes[0, 1]
    intra_rewards = showcase.intra_rewards
    ax.plot(intra_rewards[:2000], alpha=0.3, color='#ff7f0e', label='Raw Rewards')
    if len(intra_rewards) >= 100:
        smooth = np.convolve(intra_rewards, np.ones(100)/100, mode='valid')
        ax.plot(range(99, len(smooth) + 99), smooth[:2000], color='#ff7f0e', linewidth=3, label='100-Episode Average')
    ax.set_title('Intra-Option Q-Learning (Original)', fontweight='bold', fontsize=14)
    ax.set_xlabel('Episodes')
    ax.set_ylabel('Reward')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Alternative algorithms (if available)
    if showcase.has_alt_models:
        # SMDP Alternative
        ax = axes[1, 0]
        smdp_alt_rewards = showcase.smdp_alt_rewards
        ax.plot(smdp_alt_rewards[:2000], alpha=0.3, color='#2ca02c', label='Raw Rewards')
        if len(smdp_alt_rewards) >= 100:
            smooth = np.convolve(smdp_alt_rewards, np.ones(100)/100, mode='valid')
            ax.plot(range(99, len(smooth) + 99), smooth[:2000], color='#2ca02c', linewidth=3, label='100-Episode Average')
        ax.set_title('SMDP Q-Learning (Alternative)', fontweight='bold', fontsize=14)
        ax.set_xlabel('Episodes')
        ax.set_ylabel('Reward')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Intra-Option Alternative
        ax = axes[1, 1]
        intra_alt_rewards = showcase.intra_alt_rewards
        ax.plot(intra_alt_rewards[:2000], alpha=0.3, color='#d62728', label='Raw Rewards')
        if len(intra_alt_rewards) >= 100:
            smooth = np.convolve(intra_alt_rewards, np.ones(100)/100, mode='valid')
            ax.plot(range(99, len(smooth) + 99), smooth[:2000], color='#d62728', linewidth=3, label='100-Episode Average')
        ax.set_title('Intra-Option Q-Learning (Alternative)', fontweight='bold', fontsize=14)
        ax.set_xlabel('Episodes')
        ax.set_ylabel('Reward')
        ax.grid(True, alpha=0.3)
        ax.legend()
    else:
        # Hide unused subplots
        axes[1, 0].set_visible(False)
        axes[1, 1].set_visible(False)
    
    plt.tight_layout()
    return fig

# Create professional Gradio interface
with gr.Blocks(title="Taxi RL: SMDP vs Intra-Option Q-Learning", theme=gr.themes.Soft()) as demo:
    
    gr.Markdown("""
    # Taxi Environment: SMDP vs Intra-Option Q-Learning
    
    **Hierarchical Reinforcement Learning Analysis and Demonstration**
    
    Interactive visualization of trained RL agents with comprehensive performance analysis and real-time policy demonstration.
    """)
    
    if not models_loaded:
        gr.Markdown("❌ **Error**: Could not load trained models. Please verify model files are in the models/ directory.")
    else:
        gr.Markdown("✅ **All trained models loaded successfully**")
    
    with gr.Tab("Real-Time Agent Simulation"):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Simulation Configuration")
                
                # Create algorithm choices based on available models
                algorithm_choices = [
                    "SMDP Q-Learning (Original)",
                    "Intra-Option Q-Learning (Original)"
                ]
                
                if showcase.has_alt_models:
                    algorithm_choices.extend([
                        "SMDP Q-Learning (Alternative)",
                        "Intra-Option Q-Learning (Alternative)"
                    ])
                
                algorithm = gr.Dropdown(
                    choices=algorithm_choices,
                    value="Intra-Option Q-Learning (Original)",
                    label="Algorithm & Action Space"
                )
                
                max_steps = gr.Slider(50, 200, 100, label="Maximum Episode Steps")
                
                start_btn = gr.Button("Start New Episode", variant="primary")
                step_btn = gr.Button("Execute Next Step", variant="secondary", interactive=False)
                
                gr.Markdown("""
                ### Key Features:
                - **Policy Grid Visualization**: Optimal actions for each taxi position
                - **Real-time Position Tracking**: Current taxi location highlighted
                - **Q-value Analysis**: Numerical values displayed for each grid cell
                - **Context-Sensitive Display**: Policy specific to current passenger/destination scenario
                - **Step-by-step Execution**: Observe individual agent decisions
                """)
                
            with gr.Column(scale=2):
                episode_output = gr.Markdown("Configure simulation parameters and click 'Start New Episode' to begin.")
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Environment State")
                        taxi_visual = gr.Image(label="Taxi Environment", height=300)
                    
                    with gr.Column():
                        gr.Markdown("#### Learned Policy Visualization")
                        policy_heatmap = gr.Image(label="Q-values and Policy Grid", height=300)
        
        # Connect interface elements
        start_btn.click(
            fn=start_new_episode,
            inputs=[algorithm, max_steps],
            outputs=[episode_output, taxi_visual, policy_heatmap, step_btn]
        )
        
        step_btn.click(
            fn=take_next_step,
            inputs=[],
            outputs=[episode_output, taxi_visual, policy_heatmap, step_btn]
        )
    
    with gr.Tab("Training Performance Analysis"):
        gr.Markdown("### Learning Curves and Performance Metrics")
        
        if showcase.has_performance_graphs:
            with gr.Tab("Overall Comparison"):
                gr.Markdown("#### SMDP vs Intra-Option Q-Learning Performance Comparison")
                gr.Image(showcase.overall_comparison, label="Algorithm Comparison")
            
            with gr.Tab("SMDP Analysis"):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### SMDP Best Run Performance")
                        gr.Image(showcase.smdp_best_curve, label="SMDP Learning Curve")
                    
                    with gr.Column():
                        gr.Markdown("#### SMDP Navigation vs Alternative Options")
                        if Path(showcase.smdp_navigation_vs_alt).exists():
                            gr.Image(showcase.smdp_navigation_vs_alt, label="SMDP Options Comparison")
            
            with gr.Tab("Intra-Option Analysis"):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Intra-Option Best Run Performance")
                        gr.Image(showcase.intra_best_curve, label="Intra-Option Learning Curve")
                    
                    with gr.Column():
                        gr.Markdown("#### Intra-Option Navigation vs Alternative Options")
                        if Path(showcase.intra_navigation_vs_alt).exists():
                            gr.Image(showcase.intra_navigation_vs_alt, label="Intra-Option Options Comparison")
        else:
            gr.Markdown("**Generating dynamic learning curves from training data:**")
            plot_btn = gr.Button("Generate Learning Curves", variant="primary")
            learning_plot = gr.Plot()
            
            plot_btn.click(
                fn=plot_learning_curves,
                outputs=learning_plot
            )
    
    with gr.Tab("Model Performance Summary"):
        if models_loaded:
            gr.Markdown("## Training Results Summary")
            
            # Original Action Space Performance Table
            gr.Markdown("### Original Action Space Performance:")
            
            original_data = [
                ["SMDP Q-Learning", f"{np.mean(showcase.smdp_rewards[-100:]):.3f}", f"{len(showcase.smdp_rewards):,}", "Moderate" if np.mean(showcase.smdp_rewards[-100:]) > -10 else "Low"],
                ["Intra-Option Q-Learning", f"{np.mean(showcase.intra_rewards[-100:]):.3f}", f"{len(showcase.intra_rewards):,}", "High" if np.mean(showcase.intra_rewards[-100:]) > 0 else "Moderate"]
            ]
            
            original_table = gr.Dataframe(
                value=original_data,
                headers=["Algorithm", "Final Avg Reward (100 episodes)", "Total Training Episodes", "Convergence Quality"],
                datatype=["str", "str", "str", "str"],
                interactive=False,
                wrap=True
            )
            
            # Alternative Action Space Performance Table (if available)
            if showcase.has_alt_models:
                gr.Markdown("### Alternative Action Space Performance:")
                
                alternative_data = [
                    ["SMDP Q-Learning (Alt)", f"{np.mean(showcase.smdp_alt_rewards[-100:]):.3f}", f"{len(showcase.smdp_alt_rewards):,}", "Moderate" if np.mean(showcase.smdp_alt_rewards[-100:]) > -10 else "Low"],
                    ["Intra-Option Q-Learning (Alt)", f"{np.mean(showcase.intra_alt_rewards[-100:]):.3f}", f"{len(showcase.intra_alt_rewards):,}", "High" if np.mean(showcase.intra_alt_rewards[-100:]) > 0 else "Moderate"]
                ]
                
                alternative_table = gr.Dataframe(
                    value=alternative_data,
                    headers=["Algorithm", "Final Avg Reward (100 episodes)", "Total Training Episodes", "Convergence Quality"],
                    datatype=["str", "str", "str", "str"],
                    interactive=False,
                    wrap=True
                )
            
            # Key Findings Section
            gr.Markdown("### Key Findings:")
            
            # Determine best performing algorithm
            smdp_final = np.mean(showcase.smdp_rewards[-100:])
            intra_final = np.mean(showcase.intra_rewards[-100:])
            best_algorithm = "Intra-Option Q-Learning" if intra_final > smdp_final else "SMDP Q-Learning"
            performance_diff = abs(intra_final - smdp_final)
            
            findings_data = [
                ["Best Performing Algorithm", best_algorithm],
                ["Performance Difference", f"{performance_diff:.3f} average reward difference"],
                ["Sample Efficiency", "Intra-Option Q-Learning typically converges faster"],
                ["Environment", "OpenAI Gym Taxi-v3 (500 states, 6 actions)"],
                ["SMDP Approach", "Hierarchical options + primitive actions"],
                ["Intra-Option Approach", "Concurrent option and primitive learning"],
                ["Training Episodes", f"{len(showcase.smdp_rewards):,} episodes per algorithm"],
                ["Hyperparameter Optimization", "Extensive grid search applied"]
            ]
            
            findings_table = gr.Dataframe(
                value=findings_data,
                headers=["Metric", "Value/Description"],
                datatype=["str", "str"],
                interactive=False,
                wrap=True
            )
            
            # Technical Implementation Details
            gr.Markdown("### Technical Implementation Details:")
            
            tech_details = [
                ["Framework", "OpenAI Gymnasium + NumPy + Matplotlib"],
                ["State Space", "500 discrete states"],
                ["Action Space", "6 primitive actions (4 movements + pickup/dropoff)"],
                ["SMDP Features", "Temporal abstraction with navigation options"],
                ["Intra-Option Features", "Frequent updates during option execution"],
                ["Q-table Size", f"SMDP: {showcase.smdp_qtable.shape}, Intra-Option: {showcase.intra_qtable_U.shape}"],
                ["Training Strategy", "Epsilon-greedy with decay"],
                ["Performance Metric", "Average reward over 100 episodes"]
            ]
            
            tech_table = gr.Dataframe(
                value=tech_details,
                headers=["Component", "Specification"],
                datatype=["str", "str"],
                interactive=False,
                wrap=True
            )
            
            # Performance Analysis
            gr.Markdown("### Performance Analysis:")
            
            with gr.Row():
                with gr.Column():
                    gr.Markdown(f"""
                    **SMDP Q-Learning Results:**
                    - Final Average: {smdp_final:.3f}
                    - Training Stability: {"Good" if smdp_final > -20 else "Needs Improvement"}
                    - Convergence: {"Achieved" if smdp_final > -50 else "Partial"}
                    """)
                
                with gr.Column():
                    gr.Markdown(f"""
                    **Intra-Option Q-Learning Results:**
                    - Final Average: {intra_final:.3f}
                    - Training Stability: {"Excellent" if intra_final > 0 else "Good"}
                    - Convergence: {"Full Convergence" if intra_final > 0 else "Partial"}
                    """)
            
            # Deployment Information
            gr.Markdown("### Deployment Architecture:")
            
            deployment_info = [
                ["Frontend Framework", "Gradio Interactive Interface"],
                ["Backend Processing", "Pre-trained model loading and simulation"],
                ["Visualization Engine", "Matplotlib + PIL for policy grids"],
                ["Model Storage", "NumPy binary format (.npy files)"],
                ["Performance Graphs", "Pre-generated PNG visualizations"],
                ["Hosting Platform", "Optimized for Hugging Face Spaces"],
                ["Real-time Features", "Step-by-step episode execution"],
                ["Policy Visualization", "Grid-based heatmap with Q-values"]
            ]
            
            deployment_table = gr.Dataframe(
                value=deployment_info,
                headers=["Component", "Technology/Description"],
                datatype=["str", "str"],
                interactive=False,
                wrap=True
            )

if __name__ == "__main__":
    demo.launch()
