"""Runs the full offline training pipeline:    fetch historical data --> build training data --> train models"""

from training.fetch_historical_data import fetch_historical_data
from training.build_training_data import build_base_training_data, build_defensive_training_data
from training.train_base_model import train_base_model
from training.train_defensive_model import train_defensive_model
from config import REFETCH

def main():
    if REFETCH:
        # refetch historical data
        fetch_historical_data()

    # build training data
    build_base_training_data()
    build_defensive_training_data()

    # train models
    train_base_model()
    train_defensive_model()

if __name__ == "__main__":
    main()