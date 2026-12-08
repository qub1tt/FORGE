"""
utils.py – Utility functions cho FORGE.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def create_directory(path: str, sub_dirs: list):
    """Create sub-directories if they do not exist."""
    for sub_dir in sub_dirs:
        full = os.path.join(path, sub_dir)
        if os.path.exists(full):
            print(f'{full} already exists')
        else:
            os.makedirs(full, exist_ok=True)
            print(f'{full} created')


def plot_learning_curve(episodes, records, title, ylabel, figure_file):
    """Plot a learning curve and save it as PNG."""
    plt.figure()
    plt.plot(episodes, records, linestyle='-', color='r')
    plt.title(title)
    plt.xlabel('Episode')
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(figure_file)
    plt.close()
