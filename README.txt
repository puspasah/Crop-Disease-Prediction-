CROP DISEASE PREDICTION - STARTER PROJECT

1. Open this folder in VS Code.
2. Activate your environment in PowerShell: .\venv\Scripts\Activate.ps1
3. Install packages: python -m pip install -r requirements.txt
4. Put your trained complete model file at model/full_model_b5.pth
5. Run: python app.py
6. Open: http://127.0.0.1:5000

IMPORTANT MODEL NOTE:
The supplied backend expects a complete PyTorch model object saved from the notebook.
Your notebook includes a save step for /kaggle/working/full_model_b5.pth. Download that file
from Kaggle and place it in this project's model folder with the exact name full_model_b5.pth.
The web page can start without the model, but prediction requires the model file.

The starter keeps the original Python backend's disease guides, translations, 38 labels,
nearby agriculture-help API, and image prediction logic. The included HTML/CSS/JS files
provide the matching page elements and upload/nearby-help interactions.
