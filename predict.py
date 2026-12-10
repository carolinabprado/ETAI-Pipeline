"""
Week 10 (11_deployment): predict a CSV from the terminal with the model saved by main.py.
No training: the saved file is the whole fitted pipeline (cleaning rules come from the config,
everything learned -- imputer medians, encoders, selection, model -- comes from the file).

Run from the project folder (macOS, Linux and Windows):
    python main.py                                                  # train, evaluate, save models/model.joblib
    python predict.py data/compas_new_people.csv predictions.csv    # predict
    python predict.py data/adult_new.csv predictions/adult.csv --config config_adult.yaml
"""
import argparse

import joblib
import pandas as pd
import yaml

from src.predict import predict

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict a CSV with the model saved by main.py.")
    parser.add_argument("input", help="CSV with the same columns as the training data (no target needed)")
    parser.add_argument("output", nargs="?", default="predictions.csv", help="where to write the predictions")
    parser.add_argument("--config", default="config.yaml", help="the config the model was trained with")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    pipeline = joblib.load(config["output"]["model_path"])
    threshold = (config.get("predict") or {}).get("threshold", 0.5)
    predictions = predict(pd.read_csv(args.input), pipeline, config, threshold)
    predictions.to_csv(args.output, index=False)
    print(f"{len(predictions)} rows predicted -> {args.output}")