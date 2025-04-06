# Fire Damage Classification with Clustering Enhancement

This repository contains a set of Python scripts that analyze fire damage data using machine learning techniques, with a focus on how clustering can enhance neural network classification performance.

## Overview

The scripts implement a methodology to improve damage classification by incorporating unsupervised clustering information into supervised learning models. The analysis demonstrates how identifying natural clusters in the data can provide additional features that enhance neural network performance for fire damage classification.

## Files Description

- **clustering.py**: Performs clustering analysis on the full multi-class dataset (No Damage, Affected, Minor, Major, Destroyed). Uses K-means clustering with PCA dimensionality reduction and visualizes relationship between clusters and damage classes.

- **clustering_binary.py**: Similar to `clustering.py` but focuses on binary classification, using only "No Damage" and "Destroyed" classes. This simplifies the problem for clearer demonstration of clustering benefits.

- **nn_comparison_test.py**: Runs a thorough statistical comparison between neural networks with and without cluster-derived features. Includes cross-validation, statistical significance testing, and comprehensive visualization of performance differences.

## Requirements

```
pandas>=1.3.0
numpy>=1.20.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=0.24.0
scipy>=1.7.0
```

The scripts also import a custom module named `Clean_up`, which is expected to be in the parent directory. This module appears to handle data loading and preprocessing with a function called `Data_load()` that returns labels and features.

## Features

- **Dimensionality Reduction**: Uses PCA to reduce feature dimensions while preserving 95% variance
- **Cluster Optimization**: Determines optimal number of clusters using silhouette scores
- **Feature Engineering**: Creates cluster-based features to enhance neural network performance
- **Statistical Validation**: Uses paired t-tests to verify significance of performance improvements
- **Comprehensive Visualization**: Generates plots for cluster composition, feature importance, confusion matrices, and performance metrics

## Output

Each script creates its own output directory:
- `images/` for multi-class clustering results
- `images_binary/` for binary classification results
- `nn_comparison/` for statistical comparison results

Output includes:
- Visualizations (PCA plots, cluster heatmaps, confusion matrices, ROC curves)
- Classification reports
- Summary of statistical tests
- Engineered datasets with cluster assignments

## Usage

Run the scripts in this order:

1. First, ensure the `Clean_up` module is accessible in the parent directory
2. Run clustering analysis: `python clustering.py`
3. Run binary classification analysis: `python clustering_binary.py`
4. Run statistical comparison: `python nn_comparison_test.py`

## Results Interpretation

The key finding is whether adding cluster information as features improves neural network performance. Look for:

- Higher accuracy, precision, recall, F1, and AUC scores for the cluster-enhanced model
- Statistical significance (p < 0.05) in the comparison tests
- Patterns in how clusters relate to damage classes

## Notes

- The code assumes that input features are already preprocessed and one-hot encoded
- The binary classification scripts filter the data to focus only on "No Damage" (0) and "Destroyed" (4) classes
- Early stopping is used during neural network training to prevent overfitting