=============================================
Team 87: Wildfire Prediction Project
=============================================

🌲 Repository Overview
---------------------
This repository contains tools for predicting wildfires using machine learning models.

📂 Repository Contents
---------------------
- /Clustering                      # Folder containing cluster experiment (unused in visuals)
- /Data/CA_Wildfire_Data.csv       # Primary wildfire dataset
- clean_up.py                      # Data cleaning/preprocessing script
- neural_net.py                    # Neural network training script
- Shap.ipynb                       # Random Forest/XGBoost models + SHAP analysis
- Visual_ML_Model.ipynb            # Main dashboard notebook
- requirements.txt                 # Dependency list

⚙️ Installation
--------------
Install dependencies with:
> pip install -r requirements.txt

🤖 Model Training
----------------
🔹 Neural Network:
   > python neural_net.py

🔹 Random Forest/XGBoost + SHAP:
   > jupyter notebook Shap.ipynb

📊 Visual Dashboard
------------------
Interactive wildfire prediction interface

📂 File Structure
----------------
.
├── Clustering/
├── neural_net.py
├── Shap.ipynb
├── Visual_ML_Model.ipynb
├── requirements.txt
└── Data/
    └── CA_Wildfire_Data.csv

🖥️ Running the Dashboard
-----------------------
Choose one method:

Method 1: Jupyter Notebook
1. Open Visual_ML_Model.ipynb
2. Run all cells
3. Interact with dashboard in notebook

Method 2: Voila Deployment
1. Navigate to project directory
2. Run:
   > voila Visual_ML_Model.ipynb
3. Access at http://localhost:8866

❗ Important Notes
----------------
- All input fields must be completed for predictions
- Requires Python 3.8+ environment
- Ensure all dependencies are installed first
