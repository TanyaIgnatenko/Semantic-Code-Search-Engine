import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.bonus_experiments import compare_function_names_vs_bodies

def run_bonus_experiments():
    compare_function_names_vs_bodies()

if __name__ == "__main__":
    run_bonus_experiments()