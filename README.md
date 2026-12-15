# Satellite Land Classification | Robert Beckham, MBA

A local interactive computer vision portfolio demonstration based on IBM AI Engineering capstone coursework. The app uses a saved course CNN–Vision Transformer checkpoint to classify agricultural versus non-agricultural satellite images.

## Windows setup (Python 3.12)

Extract this project, open its folder in VS Code, and open a PowerShell terminal. Copy your existing `pytorch_cnn_vit_ai_capstone_model_state_dict.pth` into the `models` folder. Keep the checkpoint private unless redistribution permission is confirmed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal. Upload a JPG or PNG, or use the Batch evaluation tab with your existing `satellite_sample_images.zip`.

## Architecture

64×64 RGB input, ImageNet normalization, six CNN stages, 768-dimensional token embedding, three transformer blocks with six attention heads, binary softmax output. At this resolution the CNN produces one spatial feature token plus the class token, limiting spatial attention. The inference implementation was reconstructed for compatibility with the saved checkpoint; weights were loaded strictly on CPU.

## Verification

The command-line evaluation ran successfully on 50 course images (25 per class), with 50 correct predictions. This is a functionality check, not an independent held-out benchmark. Scores are not calibrated confidence estimates. The Streamlit interface has not been browser-tested in the build environment.

```powershell
.\.venv\Scripts\python.exe evaluate.py models/pytorch_cnn_vit_ai_capstone_model_state_dict.pth satellite_sample_images.zip
```

## Attribution and publication

Based on IBM Skills Network / Coursera AI Capstone Project with Deep Learning. This project uses course-supplied architecture and a saved course checkpoint, not a claim of independently training the evaluated model. Original course notebooks, images and weights are not included. Review course terms and model/data permissions before publishing any derived code or assets. A public live demo requires authorized weights and hosting. Do not commit the checkpoint or course dataset. This is an educational demonstration, not an operational land-use assessment tool.
