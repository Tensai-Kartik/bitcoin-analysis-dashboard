import os

def load_model_report():
    path = os.path.join("outputs", "model_report.txt")
    with open(path, "r") as f:
        return f.read()
