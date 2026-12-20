"""Q-learning + budget evaluation (needs score_customers.py first):  python train_agent.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import agent
agent.main()
