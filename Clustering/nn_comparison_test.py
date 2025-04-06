import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
import warnings
import os
import sys
from scipy import stats
warnings.filterwarnings('ignore')

# Create images directory if it doesn't exist
os.makedirs("nn_comparison", exist_ok=True)
print("Created nn_comparison directory for saving results")

# Import Clean_up module from parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import Clean_up

# -------------------- DATA LOADING --------------------
print("Loading data...")
# Clean_up.Data_load() returns a tuple of (labels, features)
df_label, df_features = Clean_up.Data_load()

print(f"Label shape: {df_label.shape}")
print(f"Features shape: {df_features.shape}")

# Convert numeric damage labels back to categorical for analysis
damage_col = df_label.columns[0]
print(f"Damage column name: {damage_col}")

# Map numeric values back to categorical for better understanding
damage_mapping_reverse = {
    0: "No Damage",
    1: "Affected (1-9%)",
    2: "Minor (10-25%)",
    3: "Major (26-50%)",
    4: "Destroyed (>50%)"
}

# -------------------- FILTER FOR BINARY CLASSIFICATION --------------------
print("\n-------------------- FILTERING FOR BINARY CLASSIFICATION --------------------")

# Keep only "No Damage" (0) and "Destroyed" (4) categories
binary_mask = (df_label[damage_col] == 0) | (df_label[damage_col] == 4)
df_label_binary = df_label.loc[binary_mask].copy()
df_features_binary = df_features.loc[binary_mask].copy()

# Create a binary target (0 for "No Damage", 1 for "Destroyed")
y_binary = np.where(df_label_binary[damage_col] == 4, 1, 0)

print(f"Binary class distribution:")
print(f"No Damage: {sum(y_binary == 0)}")
print(f"Destroyed: {sum(y_binary == 1)}")
print(f"Retained {len(df_label_binary)} of {len(df_label)} samples")

# -------------------- PREPARE DATA FOR CLUSTERING --------------------
print("\n-------------------- PREPARE DATA FOR CLUSTERING --------------------")

# Ensure numeric data
X_processed = df_features_binary.copy()

# Check for non-numeric columns and remove them
non_numeric_cols = X_processed.select_dtypes(exclude=['number']).columns
if len(non_numeric_cols) > 0:
    print(f"Removing {len(non_numeric_cols)} non-numeric columns for clustering")
    X_processed = X_processed.select_dtypes(include=['number'])

# Handle any remaining NaN values
X_processed = X_processed.fillna(X_processed.mean())

print(f"Processed data shape for clustering: {X_processed.shape}")

# Check for columns with zero variance
variances = X_processed.var()
zero_var_cols = variances[variances == 0].index.tolist()
if zero_var_cols:
    print(f"Removing {len(zero_var_cols)} columns with zero variance")
    X_processed = X_processed.drop(columns=zero_var_cols)

# Scale the features
print("Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_processed)

# Dimensionality reduction for better clustering
print("Performing dimensionality reduction...")
pca_95 = PCA(n_components=0.95)  # Keep 95% of variance
X_pca_95 = pca_95.fit_transform(X_scaled)
print(f"Reduced dimensions from {X_scaled.shape[1]} to {X_pca_95.shape[1]} features (95% variance)")

# -------------------- K-MEANS CLUSTERING --------------------
print("\n-------------------- K-MEANS CLUSTERING --------------------")

# Use the dimensionality-reduced data for clustering
X_cluster = X_pca_95

# K-Means Clustering with k=5 (based on your previous image)
k = 5  # Using 5 clusters as shown in your image
print(f"Performing K-means clustering with {k} clusters")
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_cluster)

# Check distribution of clusters
cluster_counts = np.bincount(cluster_labels)
print("Cluster distribution:")
for i, count in enumerate(cluster_counts):
    print(f"Cluster {i}: {count} samples ({count/len(cluster_labels)*100:.2f}%)")

# -------------------- NEURAL NETWORK COMPARISON --------------------
print("\n-------------------- NEURAL NETWORK COMPARISON --------------------")

# Function to evaluate and report model performance
def evaluate_model(X_train, X_test, y_train, y_test, model_name):
    # Initialize and train the model
    mlp = MLPClassifier(
        hidden_layer_sizes=(50, 25),
        activation='relu',
        solver='adam',
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        learning_rate_init=0.001,
        n_iter_no_change=10,
        random_state=42
    )
    
    mlp.fit(X_train, y_train)
    
    # Get predictions
    y_pred = mlp.predict(X_test)
    y_pred_proba = mlp.predict_proba(X_test)[:, 1]  # Probability of the positive class
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    auc = roc_auc_score(y_test, y_pred_proba)
    
    # Create confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Print results
    print(f"\n{model_name} Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"AUC: {auc:.4f}")
    
    # Create and save confusion matrix plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=["No Damage", "Destroyed"], 
                yticklabels=["No Damage", "Destroyed"])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.savefig(f"nn_comparison/confusion_matrix_{model_name.replace(' ', '_')}.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Calculate and save ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'AUC = {auc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend(loc='lower right')
    plt.savefig(f"nn_comparison/roc_curve_{model_name.replace(' ', '_')}.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'confusion_matrix': cm,
        'model': mlp
    }

# Function to run cross-validation for more robust comparison
def run_cross_validation(X, y, model_name, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    accuracies = []
    precisions = []
    recalls = []
    f1s = []
    aucs = []
    
    for train_index, test_index in skf.split(X, y):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        mlp = MLPClassifier(
            hidden_layer_sizes=(50, 25),
            activation='relu',
            solver='adam',
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            learning_rate_init=0.001,
            n_iter_no_change=10,
            random_state=42
        )
        
        mlp.fit(X_train, y_train)
        
        y_pred = mlp.predict(X_test)
        y_pred_proba = mlp.predict_proba(X_test)[:, 1]
        
        accuracies.append(accuracy_score(y_test, y_pred))
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        aucs.append(roc_auc_score(y_test, y_pred_proba))
    
    print(f"\n{model_name} Cross-Validation Results (n={n_splits}):")
    print(f"Accuracy: {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")
    print(f"Precision: {np.mean(precisions):.4f} ± {np.std(precisions):.4f}")
    print(f"Recall: {np.mean(recalls):.4f} ± {np.std(recalls):.4f}")
    print(f"F1 Score: {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
    print(f"AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    
    return {
        'accuracy': np.mean(accuracies),
        'accuracy_std': np.std(accuracies),
        'precision': np.mean(precisions),
        'precision_std': np.std(precisions),
        'recall': np.mean(recalls),
        'recall_std': np.std(recalls),
        'f1': np.mean(f1s),
        'f1_std': np.std(f1s),
        'auc': np.mean(aucs),
        'auc_std': np.std(aucs)
    }

# -------------------- PREPARE INPUTS FOR BOTH MODELS --------------------

# 1. Split the data without cluster information
X_train_no_cluster, X_test_no_cluster, y_train, y_test = train_test_split(
    X_pca_95, y_binary, test_size=0.3, random_state=42, stratify=y_binary
)

# 2. Create one-hot encoded cluster features
cluster_features = np.zeros((X_cluster.shape[0], k))
for i, cluster in enumerate(cluster_labels):
    cluster_features[i, cluster] = 1

# 3. Combine PCA features with cluster features
X_with_clusters = np.hstack((X_pca_95, cluster_features))

# 4. Split the data with cluster information
X_train_with_cluster, X_test_with_cluster, y_train_cluster, y_test_cluster = train_test_split(
    X_with_clusters, y_binary, test_size=0.3, random_state=42, stratify=y_binary
)

# -------------------- EVALUATE BOTH MODELS --------------------

# 1. Evaluate model without clusters
results_no_cluster = evaluate_model(X_train_no_cluster, X_test_no_cluster, y_train, y_test, 
                                   "Neural Network without Clusters")

# 2. Evaluate model with clusters
results_with_cluster = evaluate_model(X_train_with_cluster, X_test_with_cluster, y_train_cluster, y_test_cluster, 
                                     "Neural Network with Clusters")

# 3. Run cross-validation for more robust comparison
cv_results_no_cluster = run_cross_validation(X_pca_95, y_binary, "Neural Network without Clusters", n_splits=5)
cv_results_with_cluster = run_cross_validation(X_with_clusters, y_binary, "Neural Network with Clusters", n_splits=5)

# -------------------- STATISTICAL SIGNIFICANCE TEST --------------------
print("\n-------------------- STATISTICAL SIGNIFICANCE TEST --------------------")

# Run models multiple times on different splits for statistical testing
n_iterations = 10
acc_no_cluster = []
acc_with_cluster = []

for i in range(n_iterations):
    # Create different random splits
    X_train_nc, X_test_nc, y_train_nc, y_test_nc = train_test_split(
        X_pca_95, y_binary, test_size=0.3, random_state=i, stratify=y_binary
    )
    
    X_train_wc, X_test_wc, y_train_wc, y_test_wc = train_test_split(
        X_with_clusters, y_binary, test_size=0.3, random_state=i, stratify=y_binary
    )
    
    # Train and evaluate both models
    mlp_nc = MLPClassifier(hidden_layer_sizes=(50, 25), activation='relu', solver='adam', 
                          max_iter=300, early_stopping=True, random_state=42)
    mlp_nc.fit(X_train_nc, y_train_nc)
    acc_no_cluster.append(accuracy_score(y_test_nc, mlp_nc.predict(X_test_nc)))
    
    mlp_wc = MLPClassifier(hidden_layer_sizes=(50, 25), activation='relu', solver='adam', 
                          max_iter=300, early_stopping=True, random_state=42)
    mlp_wc.fit(X_train_wc, y_train_wc)
    acc_with_cluster.append(accuracy_score(y_test_wc, mlp_wc.predict(X_test_wc)))

# Paired t-test
t_stat, p_value = stats.ttest_rel(acc_with_cluster, acc_no_cluster)
print(f"Paired t-test results:")
print(f"t-statistic: {t_stat:.4f}")
print(f"p-value: {p_value:.4f}")
if p_value < 0.05:
    print("The difference in performance is statistically significant (p < 0.05)")
else:
    print("The difference in performance is not statistically significant (p >= 0.05)")

# -------------------- VISUALIZE COMPARISON --------------------
print("\n-------------------- VISUALIZING COMPARISON --------------------")

# Create comparison bar charts
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC']
model1_values = [cv_results_no_cluster['accuracy'], cv_results_no_cluster['precision'], 
                cv_results_no_cluster['recall'], cv_results_no_cluster['f1'], 
                cv_results_no_cluster['auc']]
model1_errors = [cv_results_no_cluster['accuracy_std'], cv_results_no_cluster['precision_std'], 
                cv_results_no_cluster['recall_std'], cv_results_no_cluster['f1_std'], 
                cv_results_no_cluster['auc_std']]

model2_values = [cv_results_with_cluster['accuracy'], cv_results_with_cluster['precision'], 
                cv_results_with_cluster['recall'], cv_results_with_cluster['f1'], 
                cv_results_with_cluster['auc']]
model2_errors = [cv_results_with_cluster['accuracy_std'], cv_results_with_cluster['precision_std'], 
                cv_results_with_cluster['recall_std'], cv_results_with_cluster['f1_std'], 
                cv_results_with_cluster['auc_std']]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.figure(figsize=(12, 8)), plt.axes()
rects1 = ax.bar(x - width/2, model1_values, width, yerr=model1_errors, 
                label='Without Clusters', alpha=0.7, capsize=5)
rects2 = ax.bar(x + width/2, model2_values, width, yerr=model2_errors, 
                label='With Clusters', alpha=0.7, capsize=5)

ax.set_ylabel('Score')
ax.set_title('Performance Comparison: Neural Networks With vs Without Clusters')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()

# Add value labels on top of bars
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

autolabel(rects1)
autolabel(rects2)

plt.tight_layout()
plt.savefig("nn_comparison/performance_comparison.png", dpi=300, bbox_inches='tight')
plt.close()

# -------------------- SAVE DETAILED RESULTS --------------------
print("\n-------------------- SAVING DETAILED RESULTS --------------------")

# Combine all results into a summary
summary = {
    'Single Split Test': {
        'Without Clusters': {
            'Accuracy': results_no_cluster['accuracy'],
            'Precision': results_no_cluster['precision'],
            'Recall': results_no_cluster['recall'],
            'F1 Score': results_no_cluster['f1'],
            'AUC': results_no_cluster['auc']
        },
        'With Clusters': {
            'Accuracy': results_with_cluster['accuracy'],
            'Precision': results_with_cluster['precision'],
            'Recall': results_with_cluster['recall'],
            'F1 Score': results_with_cluster['f1'],
            'AUC': results_with_cluster['auc']
        }
    },
    'Cross-Validation': {
        'Without Clusters': {
            'Accuracy': f"{cv_results_no_cluster['accuracy']:.4f} ± {cv_results_no_cluster['accuracy_std']:.4f}",
            'Precision': f"{cv_results_no_cluster['precision']:.4f} ± {cv_results_no_cluster['precision_std']:.4f}",
            'Recall': f"{cv_results_no_cluster['recall']:.4f} ± {cv_results_no_cluster['recall_std']:.4f}",
            'F1 Score': f"{cv_results_no_cluster['f1']:.4f} ± {cv_results_no_cluster['f1_std']:.4f}",
            'AUC': f"{cv_results_no_cluster['auc']:.4f} ± {cv_results_no_cluster['auc_std']:.4f}"
        },
        'With Clusters': {
            'Accuracy': f"{cv_results_with_cluster['accuracy']:.4f} ± {cv_results_with_cluster['accuracy_std']:.4f}",
            'Precision': f"{cv_results_with_cluster['precision']:.4f} ± {cv_results_with_cluster['precision_std']:.4f}",
            'Recall': f"{cv_results_with_cluster['recall']:.4f} ± {cv_results_with_cluster['recall_std']:.4f}",
            'F1 Score': f"{cv_results_with_cluster['f1']:.4f} ± {cv_results_with_cluster['f1_std']:.4f}",
            'AUC': f"{cv_results_with_cluster['auc']:.4f} ± {cv_results_with_cluster['auc_std']:.4f}"
        }
    },
    'Statistical Test': {
        't-statistic': t_stat,
        'p-value': p_value,
        'Significant': p_value < 0.05
    },
    'Performance Difference': {
        'Accuracy': f"{cv_results_with_cluster['accuracy'] - cv_results_no_cluster['accuracy']:.4f}",
        'Precision': f"{cv_results_with_cluster['precision'] - cv_results_no_cluster['precision']:.4f}",
        'Recall': f"{cv_results_with_cluster['recall'] - cv_results_no_cluster['recall']:.4f}",
        'F1 Score': f"{cv_results_with_cluster['f1'] - cv_results_no_cluster['f1']:.4f}",
        'AUC': f"{cv_results_with_cluster['auc'] - cv_results_no_cluster['auc']:.4f}"
    }
}

# Save to CSV
with open("nn_comparison/results_summary.txt", "w") as f:
    f.write("NEURAL NETWORK PERFORMANCE COMPARISON\n")
    f.write("With vs. Without Cluster Information\n")
    f.write("====================================\n\n")
    
    f.write("SINGLE SPLIT TEST\n")
    f.write("-----------------\n")
    f.write("                 | Without Clusters | With Clusters \n")
    f.write("-------------------------------------------------\n")
    for metric in ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC']:
        f.write(f"{metric:18} | {summary['Single Split Test']['Without Clusters'][metric]:.4f} | {summary['Single Split Test']['With Clusters'][metric]:.4f}\n")
    
    f.write("\nCROSS-VALIDATION RESULTS\n")
    f.write("----------------------\n")
    f.write("                 | Without Clusters | With Clusters \n")
    f.write("-------------------------------------------------\n")
    for metric in ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC']:
        f.write(f"{metric:18} | {summary['Cross-Validation']['Without Clusters'][metric]} | {summary['Cross-Validation']['With Clusters'][metric]}\n")
    
    f.write("\nPERFORMANCE DIFFERENCE (With Clusters - Without Clusters)\n")
    f.write("-----------------------------------------------------\n")
    for metric in ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC']:
        f.write(f"{metric:18} | {summary['Performance Difference'][metric]}\n")
    
    f.write("\nSTATISTICAL SIGNIFICANCE\n")
    f.write("-----------------------\n")
    f.write(f"t-statistic: {summary['Statistical Test']['t-statistic']:.4f}\n")
    f.write(f"p-value: {summary['Statistical Test']['p-value']:.4f}\n")
    f.write(f"Significant difference: {'Yes' if summary['Statistical Test']['Significant'] else 'No'}\n")

print("Analysis complete! Results saved to the nn_comparison directory.")