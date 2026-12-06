"""Train DF, or continue a saved50k model into a new200k run directory."""

from scripts.sequence_training import train

if __name__ == "__main__":
    train("df")
