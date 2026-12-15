# Satellite Land Classification | Robert Beckham, MBA

**Applied AI Engineering ┬╖ Computer Vision ┬╖ Business Intelligence**

A working interactive AI portfolio demonstration based on the IBM AI Engineering capstone coursework, connecting deep learning inference with business-oriented reporting and performance analytics. The application uses a saved course CNNΓÇôVision Transformer checkpoint to distinguish agricultural from non-agricultural satellite imagery.

## Executive overview

The project demonstrates how satellite imagery can be transformed into classification results, measurable performance indicators and actionable information for analyst review.

Potential business applications include agricultural monitoring, land-use analysis and automation of repetitive image screening. These are illustrative use cases, not validated production capabilities.

## Verified performance

The application was successfully launched and tested locally on Windows using Python 3.12. Both the original and upgraded interfaces reproduced 50 correct classifications on a balanced sample of course images.

| Metric | Observed sample result |
|---|---:|
| Images evaluated | 50 |
| Correct predictions | 50 |
| Incorrect predictions | 0 |
| Accuracy | 100% |
| Macro precision | 100% |
| Macro recall | 100% |
| Macro F1 | 100% |

### Confusion matrix

| Actual / Predicted | Non-agricultural | Agricultural |
|---|---:|---:|
| Non-agricultural | 25 | 0 |
| Agricultural | 0 | 25 |

These results demonstrate functional inference on course samples, not independent held-out validation. Model probabilities are uncalibrated and should not be interpreted as guarantees of correctness.

## Interactive application

| Tab | Purpose |
|---|---|
| Executive overview | Business objectives, sample performance and potential use cases |
| AI demonstration | Upload satellite imagery for interactive classification and probability reporting |
| Model performance | Batch evaluation, confusion matrix, per-class metrics and CSV results export |
| Technical architecture | Explain the hybrid deep learning workflow |
| About the developer | Professional background and applied AI engineering context |

## Technical architecture

```mermaid
flowchart TD
    A[Satellite image] --> B[64 x 64 RGB input and ImageNet normalization]
    B --> C[Six CNN stages]
    C --> D[768-dimensional token embedding]
    D --> E[Three transformer blocks with six attention heads]
    E --> F[Binary classifier and softmax]
    F --> G[Agricultural or non-agricultural]
    G --> H[Streamlit reporting and batch evaluation]
```

At this input resolution, the CNN produces one spatial feature token plus the class token, limiting spatial attention. The inference implementation was reconstructed for compatibility with the saved checkpoint; weights were loaded strictly on CPU.

## Technology stack and demonstrated competencies

- **Python 3.12:** application development and reproducible local environment.
- **PyTorch:** checkpoint loading, deep learning inference and computer vision.
- **CNN and Vision Transformer:** hybrid feature extraction and classification architecture.
- **Pillow:** image handling.
- **pandas:** batch results, confusion matrices and performance reporting.
- **Streamlit:** interactive application and executive dashboard.
- **Git and GitHub:** source control and portfolio documentation.

## Repository structure

```text
satellite-land-classification-ai/
Γö£ΓöÇΓöÇ app.py             # Interactive Streamlit application
Γö£ΓöÇΓöÇ model.py           # Model architecture and inference
Γö£ΓöÇΓöÇ evaluate.py        # Batch evaluation
Γö£ΓöÇΓöÇ requirements.txt   # Python dependencies
Γö£ΓöÇΓöÇ README.md          # Project documentation
ΓööΓöÇΓöÇ .gitignore         # Local files and restricted assets excluded
```

## Local setup (Windows / Python 3.12)

Clone or extract the repository and open its folder in VS Code. Create a `models` folder and place your existing, authorized `pytorch_cnn_vit_ai_capstone_model_state_dict.pth` checkpoint inside it. The checkpoint is not distributed with this repository.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal (typically `http://localhost:8501`). Use **AI demonstration** to upload a JPG or PNG, or **Model performance** to evaluate an authorized ZIP containing `class_0_non_agri/` and `class_1_agri/` image folders.

For command-line evaluation, place your existing authorized sample ZIP in the project folder:

```powershell
.\.venv\Scripts\python.exe evaluate.py models/pytorch_cnn_vit_ai_capstone_model_state_dict.pth satellite_sample_images.zip
```

## About the developer

**Robert Beckham, MBA** ΓÇö Analytics and operations leader with more than 20 years of experience in telecommunications and analytics, including sales operations, marketing performance, business intelligence, executive reporting and data-driven decision-making. Holds an MBA in Supply Chain Management and a BS in Computer Science.

This portfolio demonstrates the integration of applied AI engineering with business analytics, performance measurement and executive communication.

[Connect on LinkedIn](https://www.linkedin.com/in/robert-beckham-mba-bba90619)

## Attribution, limitations and publication status

Based on IBM Skills Network / Coursera **AI Capstone Project with Deep Learning** coursework. This project uses course-supplied architecture and a saved course checkpoint; it does not claim independent training of the evaluated model. Original course notebooks, images and weights are not included.

- The 50-image evaluation is a functionality check, not an independent benchmark.
- The model has not been validated for operational land-use decisions.
- Review course terms and model, data and derived-code permissions before public distribution.
- Do not commit the course checkpoint or dataset.
- A public live demo is not yet available and requires authorized model weights and suitable hosting.

This is an educational portfolio demonstration.

## Application screenshots

### Executive overview
Business-oriented dashboard connecting artificial
intelligence with actionable insights.

![Executive overview](screenshots/executive-overview.png)

### AI demonstration
Interactive satellite image classification using a
hybrid CNNΓÇôVision Transformer model.

![AI demonstration](screenshots/ai-demonstration.png)

### Model performance
Batch evaluation, confusion matrix, precision,
recall and F1 scores across 50 course sample images.
These results do not represent independent validation.

![Model performance](screenshots/model-performance.png)

### Technical architecture
Deep learning inference pipeline from image
preprocessing through binary classification.

![Technical architecture](screenshots/technical-architecture.png)

### About the developer
Connecting analytics leadership, business strategy
and applied AI engineering.

![About the developer](screenshots/about-developer.png)