# Taxi Environment: SMDP vs Intra-Option Q-Learning

**🚀 [Live Interactive Demo](https://huggingface.co/spaces/vikasjha19/taxi-rl-smdp-showcase)**

A comprehensive comparison of hierarchical reinforcement learning algorithms with real-time visualization and performance analysis.

## Overview

This project implements and compares two advanced reinforcement learning algorithms:
- **SMDP Q-Learning** with temporal abstraction
- **Intra-Option Q-Learning** with enhanced sample efficiency

Both algorithms are applied to the OpenAI Gymnasium Taxi-v3 environment with interactive visualization.

## Key Features

- **Real-time Agent Simulation**: Step-by-step episode execution with live policy updates  
- **Policy Grid Visualization**: Q-value heatmaps showing learned strategies for each taxi position  
- **Performance Analysis**: Comprehensive training curves and statistical comparisons  
- **Pre-trained Models**: 40,000+ episodes of training data for immediate demonstration  
- **Professional Interface**: Academic-quality presentation with detailed technical analysis  

## Live Demo

👉 [Try it now](https://huggingface.co/spaces/vikasjha19/taxi-rl-smdp-showcase)

## Algorithms

### SMDP Q-Learning
- Hierarchical structure with 4 navigation options + 6 primitive actions  
- Temporal abstraction for efficient long-term planning  
- Semi-Markov Decision Process implementation  

### Intra-Option Q-Learning
- Enhanced learning through frequent updates during option execution  
- Dual policy learning (options + primitives)  
- Superior sample efficiency and convergence  

## Results

| Algorithm              | Final Average Reward | Episodes | Performance |
|------------------------|----------------------|----------|-------------|
| SMDP Q-Learning        | -58.36               | 40,000   | Moderate    |
| Intra-Option Q-Learning| 3.03                 | 40,000   | High        |

**Key Finding**: Intra-Option Q-Learning achieves positive rewards and demonstrates superior learning efficiency.

## Technical Details

- **Environment**: OpenAI Gymnasium Taxi-v3 (500 states, 6 actions)  
- **Training**: Extensive hyperparameter optimization via grid search  
- **Interface**: Gradio-based web application with real-time visualization  
- **Deployment**: Hosted on Hugging Face Spaces for public access  

## Usage

### Online (Recommended)
Visit the live demo:  
[https://huggingface.co/spaces/vikasjha19/taxi-rl-smdp-showcase](https://huggingface.co/spaces/vikasjha19/taxi-rl-smdp-showcase)

### Local Installation
```bash
git clone https://github.com/vikasjha19/taxi-rl-smdp-showcase.git
cd taxi-rl-smdp-showcase
pip install -r requirements.txt
python app.py
```

## Project Structure

```text
taxi-rl-smdp-showcase/
├── app.py             # Main Gradio application
├── requirements.txt   # Dependencies
├── models/            # Pre-trained Q-tables and rewards
├── graphs/            # Performance comparison visualizations
└── README.md          # Documentation
```

## Technologies

- **Python 3.8+**  
- **Gradio 4.44.0** – Web interface  
- **OpenAI Gymnasium** – RL environment  
- **NumPy** – Numerical computations  
- **Matplotlib** – Visualization  
- **Hugging Face Spaces** – Deployment  

## Interface Features

1. **Real-Time Simulation Tab**
   - Algorithm selection (4 variants available)  
   - Step-by-step episode execution  
   - Live policy grid with Q-values  
   - Current taxi position highlighting  

2. **Performance Analysis Tab**
   - Pre-generated training curves  
   - Algorithm comparison graphs  
   - Statistical performance metrics  

3. **Model Summary Tab**
   - Detailed performance tables  
   - Technical implementation details  
   - Research findings and conclusions  

## Applications

- **Research**: Baseline for hierarchical RL algorithm development  
- **Education**: Understanding temporal abstraction in reinforcement learning  
- **Benchmarking**: Standardized evaluation of RL algorithms  
- **Portfolio**: Demonstration of advanced ML/AI implementation skills  

## Author

**Vikas Jha**  
- **Demo**: [https://huggingface.co/spaces/vikasjha19/taxi-rl-smdp-showcase](https://huggingface.co/spaces/vikasjha19/taxi-rl-smdp-showcase)  
- **GitHub**: [Vikas-Jha19](https://github.com/Vikas-Jha19)  

## License

Apache 2.0 License – See LICENSE file for details.

---

**⭐ Star this repository if you find it useful!**  

**🚀 Try the live demo**: [https://huggingface.co/spaces/vikasjha19/taxi-rl-smdp-showcase](https://huggingface.co/spaces/vikasjha19/taxi-rl-smdp-showcase)

