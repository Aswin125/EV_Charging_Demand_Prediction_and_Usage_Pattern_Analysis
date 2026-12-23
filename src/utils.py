import pandas as pd
import numpy
import seaborn as sns
import matplotlib.pyplot as plt
from dotenv import load_dotenv
load_dotenv()
from pathlib import Path
import os

# Below fuction updates the cleaned dataset
def update_dataset(dataset, path):
    dataset.to_csv(f'{path}', index = False)
    return "Done"


def save_fig(name):
    output = r"C:\Users\Aswin\GUVI\EV Charging Demand Prediction\notebook\output"

    # Ensure .png extension only once
    if not name.endswith(".png"):
        name = name + ".png"

    save_path = os.path.join(output, name)

    plt.tight_layout()

    # Skip saving if file already exists
    if os.path.exists(save_path):
        print(f"File exists, skipping: {save_path}")
        return

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    print(f"Saved: {save_path}")


