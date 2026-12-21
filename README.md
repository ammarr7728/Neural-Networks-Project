# Chest X-Ray Pneumonia Classification

A team project for the AIE231 Neural Networks course at Alamein International University. The project builds and evaluates deep-learning models that classify chest X-ray images into two classes: **NORMAL** and **PNEUMONIA**.

> **Educational use only:** This project is not a medical device and must not be used for clinical diagnosis or treatment decisions.

## 1. Problem and Dataset

The task is binary chest X-ray image classification. The main objective is to identify Pneumonia cases, so **Pneumonia Recall** is the primary evaluation metric.

- **Dataset:** [hf-vision/chest-xray-pneumonia](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia)
- **Classes:** NORMAL and PNEUMONIA
- **Input:** Chest X-ray images
- **Preprocessing:** Image validation, duplicate checking, grayscale conversion, resizing to 224 × 224, and pixel scaling.
- **Data splitting:** Patient/group-aware splitting is implemented to reduce leakage between training, validation, and test sets.

The raw dataset is not stored in this repository. See the data pipeline and notebooks for the dataset preparation workflow.

## 2. Project Structure

```text
Neural-Networks-Project/
├── configs/                 # Experiment configuration
├── data/                    # Local data/output location
├── experiments/             # Experiment logs and outputs
├── models/                  # Model-related code and artifacts
├── notebooks/               # Project notebooks
├── report/                  # Report materials
├── results/                 # Evaluation summaries and results
├── src/                     # Data, model, training and evaluation code
├── streamlit_app/            # Interactive prediction demo
├── tests/                   # Unit tests
├── .github/workflows/        # GitHub Actions CI
├── final_evaluation.md      # Final evaluation summary
├── requirements.txt         # Core project dependencies
└── README.md
```

## 3. Quick Start: Run the Demo

These instructions start the interactive Streamlit application from a fresh clone. No Google Drive mount or local model file is required. On its first run, the app downloads its model artifact from the public GitHub Release.

### Prerequisites

- Python 3.10 or 3.11 recommended
- Git
- Internet connection

### Step 1: Clone the Repository

```bash
git clone https://github.com/ammarr7728/Neural-Networks-Project.git
cd Neural-Networks-Project
```

### Step 2: Create a Virtual Environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Demo Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r streamlit_app/requirements.txt
```

### Step 4: install clodflare

```bash
wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /content/cloudflared
chmod +x /content/cloudflared
```

### Step 5: Run the Application

Run this command from the repository root:

```bash
import os
import time
import subprocess

os.chdir("/content/Neural-Networks-Project")


subprocess.Popen(
    ["python", "-m", "streamlit", "run", "streamlit_app/app.py"],
    stdout=open("/content/streamlit.log", "w"),
    stderr=subprocess.STDOUT
)

import requests

for i in range(30):
    try:
        if requests.get("http://127.0.0.1:8501", timeout=2).status_code == 200:
            break
    except:
        time.sleep(2)
else:
    print("Streamlit لم يبدأ. راجع /content/streamlit.log")
    raise RuntimeError("Streamlit startup failed")

subprocess.Popen(
    ["/content/cloudflared", "tunnel", "--url", "http://127.0.0.1:8501"],
    stdout=open("/content/cloudflare.log", "w"),
    stderr=subprocess.STDOUT
)

for i in range(30):
    time.sleep(2)
    with open("/content/cloudflare.log", "r") as f:
        log = f.read()

    import re
    urls = re.findall(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", log)

    if urls:
        print("Your public link:")
        print(urls[-1])
        break
else:
    print("Cloudflare /content/cloudflare.log")
```

### In Case it didn't work you can access the website directly through : 

```bash
from IPython.display import display, HTML

display(HTML("""
<a href="https://neural-networks-project-k5y36sluedzfrxftk2qz9c.streamlit.app/" target="_blank">
Open Chest X-Ray App
</a>
"""))
```
### Step 5: Test a Prediction

1. Open the local URL printed in the terminal (normally `http://localhost:8501`).
2. Upload a JPG, JPEG, or PNG chest X-ray image.
3. Click **Predict**.
4. View the predicted class and prediction score.

The first prediction may take longer because the model artifact must be downloaded and loaded.

## 4. Run Unit Tests

From the repository root:

```bash
python -m pip install pytest numpy pandas
python -m pytest tests/ -v
```

GitHub Actions also runs the test suite on pushes and pull requests to the main branch.

See the **Actions** tab for the latest test status:

https://github.com/ammarr7728/Neural-Networks-Project/actions

## 5. Training and Reproducibility

The training pipeline is implemented in `src/train.py` and reads its settings from `configs/config.yaml`.

The configured random seeds are:

- 42
- 123
- 2026

The training script expects the dataset to be prepared in the directory structure described by `src/data.py` and the configured dataset path.

The raw dataset is not included in this repository. Therefore, training is not a one-command operation immediately after cloning.

After downloading and preparing the dataset, update the dataset path in the configuration file and run:

```bash
python -m pip install -r requirements.txt
python -m src.train --config configs/config.yaml
```

Training may require significant time and computational resources. For the live presentation, use the Streamlit demo instead of starting a full training run.

## 6. Final Evaluation

The final evaluation is documented in [final_evaluation.md](final_evaluation.md).

It includes:

- Selected CNN checkpoint
- Validation-selected classification threshold
- Test-set performance metrics
- Confusion matrix
- Evaluation conclusions

**Primary Metric: Pneumonia Recall**

The final reported results are:

| Metric | Result |
|---|---:|
| Accuracy | 81.91% |
| Precision | 87.91% |
| Pneumonia Recall | 87.50% |
| F1-score | 87.70% |
| AUC | 89.21% |
| Specificity | 66.23% |

The selected evaluation checkpoint is:

`models/best_model_seed_123.keras`

## 7. Demo and Evaluation Model Note

The current Streamlit demo downloads `model_C.keras` from [GitHub Release v1.0](https://github.com/ammarr7728/Neural-Networks-Project/releases/tag/v1.0). This is the VGG16 deployment checkpoint.

However, `final_evaluation.md` identifies `models/best_model_seed_123.keras` as the selected CNN evaluation checkpoint.

These are different checkpoints. The Streamlit demo is currently a separate interactive demonstration and its predictions must not be presented as outputs from the CNN checkpoint evaluated in `final_evaluation.md`.

This distinction should be resolved before claiming that the live demo uses the final evaluated model.

## 8. Experiments and Limitations

The repository contains experiment code, result summaries, and evaluation files used to compare model configurations and random seeds.

The project investigates:

- CNN-based image classification
- Data preprocessing and augmentation
- Model training and evaluation
- Random seed reproducibility
- Model performance and error analysis

The final presentation and report should explain the model selection process, key experiments, threshold choice, false positives, false negatives, and lessons learned.

The model is an academic prototype. Dataset limitations, domain shift, and incorrect predictions mean it is not suitable for standalone clinical use.

## 9. Team

Developed by :
- Ammar mohamed
- Sondos Ahmed
- Abdelrahman Khalid
- Shada Shabaan
- Reem Walid
- Jana Hassan
