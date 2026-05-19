import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import warnings
warnings.filterwarnings('ignore')

import argparse
import sys
from src.train import train_model
from src.evaluate import evaluate_model
from demo.demo_script import run_demo

def main():
    parser = argparse.ArgumentParser(description="Image Forgery and Deepfake Detection CNN Project")
    parser.add_argument('--train', action='store_true', help='Execute complete Neural Network Training process')
    parser.add_argument('--evaluate', action='store_true', help='Print Confusion Matrices without retaining model data')
    parser.add_argument('--demo', action='store_true', help='Launch Presentation View for 3 test images')
    
    args = parser.parse_args()

    # Default action if no flags are passed shows help snippet logically
    if not len(sys.argv) > 1:
        print("\n" + "="*50)
        print("🎓 Final Year Project Control Center")
        print("="*50)
        print("Commands Available:")
        print("  python main.py --train    (Begin Training model from scratch)")
        print("  python main.py --evaluate (Trigger test evaluations)")
        print("  python main.py --demo     (Run the demo scripts against unseen images)\n")
        return

    if args.train:
        train_model()
    if args.evaluate:
        evaluate_model()
    if args.demo:
        run_demo()

if __name__ == "__main__":
    main()
