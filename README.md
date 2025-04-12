# Team87_Project
This is the repo for team 87's wildfire prediction project.
This repository contains:
- Data folder: Contains the file `CA_Wildfire_Data.csv`, which holds the wildfire data for model predictions.
- Clean_up.py: A script to  clean and prepare the data
- neural_net.py: A script to train a neural network.
- Shap.ipynb: A Jupyter notebook to train Random Forest and XGBoost models and do SHAP analysis
- Visual_ML_Model.ipynb:The main Jupyter Notebook that includes the dashboard and visualization components.

Requirements
Install dependencies with:
```bash
pip install -r requirements.txt
```

## Neural Network vs. Random Forest & XGBoost with SHAP Analysis

## How to Use 

🔹 Train the Neural Network

To train the neural network, run:

```bash
python neural_net.py
```

If you would like to run the scalability experiment of this model, run:

```bash
python neural_net.py --scalability
```

🔹 Train Random Forest, XGBoost, and Run SHAP Analysis 
To train the Random Forest and XGBoost models and perform SHAP analysis, run the following:
bash
jupyter notebook Shap.ipynb


📁 Project Structure
```bash
.
├── Clustering            # Folder containing experiment (unused in visuals)
├── neural_net.py         # Train neural network
├── Shap.ipynb            # Random Forest, XGBoost, SHAP analysis
├── README.md             # Project instructions
└── requirements.txt      # (Optional) Dependency list
```

# Visual ML Model Dashboard

The Visual ML Model Dashboard is an interactive dashboard designed to predict wildfire events based on California wildfire data. This repository contains a Jupyter Notebook that hosts the interactive dashboard along with additional scripts and data files required to run the model.

## Folder Structure


## Files Description

- **Visual_ML_Model.ipynb**  
  The Jupyter Notebook that contains the full code for building the interactive dashboard. The notebook includes sections for data visualization and user input, which enables predictions based on the provided wildfire data.

## Running the Dashboard

You can run the dashboard using one of the two methods described below.

### Method 1: Running the Notebook Directly

1. **Open the Notebook:**  
   Start the Jupyter Notebook application from your command line or Anaconda Navigator, and open `Visual_ML_Model.ipynb`.

2. **Execute All Cells:**  
   Run all the cells in the notebook. The cells at the bottom will display the interactive visualization.  
   **Note:** Make sure to enter all required fields in the interactive dashboard to generate the prediction.

3. **Interact with the Dashboard:**  
   Once all cells are executed, you can use the dashboard directly within the Jupyter Notebook interface.

   *Example Screenshot:*  
   ![image](https://github.gatech.edu/ephillips62/Team87_Project/assets/93353/094dc3b5-daf5-42b8-a1d9-25db64a6d638)


### Method 2: Running with Voila

1. **Navigate to the Project Folder:**  
   Open a command prompt (or terminal) and change to the directory containing the `Visual_ML_Model.ipynb` file.

2. **Run the Dashboard Using Voila:**  
   Execute the following command:
   ```bash
   voila Visual_ML_Model.ipynb
    ```
   This will open up a web browser running at localhost:8866 and render the visualization as an html file.
3.	The user will now be able to interact with the visualization. All fields need to be entered for the prediction to be generated.

*Example Screenshot:*  
![image](https://github.gatech.edu/ephillips62/Team87_Project/assets/93353/ab7c45b6-d26f-4e89-8d16-2d51da53f1e6)
