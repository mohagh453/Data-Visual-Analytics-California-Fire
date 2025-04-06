import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
import warnings
import os
import sys
warnings.filterwarnings('ignore')

# Create images directory if it doesn't exist
os.makedirs("images_binary", exist_ok=True)
print("Created images_binary directory for saving figures")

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

# Create a copy with categorical labels for visualization
df_label_categorical = df_label.copy()
df_label_categorical[damage_col] = df_label_categorical[damage_col].map(damage_mapping_reverse)

print("\nOriginal damage distribution:")
print(df_label_categorical[damage_col].value_counts())

# -------------------- FILTER FOR BINARY CLASSIFICATION --------------------
print("\n-------------------- FILTERING FOR BINARY CLASSIFICATION --------------------")

# Keep only "No Damage" (0) and "Destroyed" (4) categories
binary_mask = (df_label[damage_col] == 0) | (df_label[damage_col] == 4)
df_label_binary = df_label.loc[binary_mask].copy()
df_features_binary = df_features.loc[binary_mask].copy()
df_label_categorical_binary = df_label_categorical.loc[binary_mask].copy()

print("\nBinary damage distribution:")
print(df_label_categorical_binary[damage_col].value_counts())
print(f"Retained {len(df_label_binary)} of {len(df_label)} samples")

# -------------------- FEATURE ENGINEERING --------------------
print("\n-------------------- FEATURE ENGINEERING --------------------")

# Since our features are already one-hot encoded, we'll focus on creating derived features
df_engineered = df_features_binary.copy()

# -------------------- PREPARE DATA FOR CLUSTERING --------------------
print("\n-------------------- PREPARE DATA FOR CLUSTERING --------------------")

# Ensure numeric data - the features should already be numeric from Clean_up.py
X_processed = df_engineered.copy()

# Check for non-numeric columns and remove them
non_numeric_cols = X_processed.select_dtypes(exclude=['number']).columns
if len(non_numeric_cols) > 0:
    print(f"Removing {len(non_numeric_cols)} non-numeric columns for clustering")
    X_processed = X_processed.select_dtypes(include=['number'])

# Handle any remaining NaN values
X_processed = X_processed.fillna(X_processed.mean())

print(f"Processed data shape for clustering: {X_processed.shape}")

# Check for columns with zero variance (these can cause issues with clustering)
variances = X_processed.var()
zero_var_cols = variances[variances == 0].index.tolist()
if zero_var_cols:
    print(f"Removing {len(zero_var_cols)} columns with zero variance")
    X_processed = X_processed.drop(columns=zero_var_cols)

# Scale the features - this is critical for clustering
print("Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_processed)

# Dimensionality reduction for better clustering (critical for high-dimensional data)
print("Performing dimensionality reduction...")
# Determine the number of components to keep 95% of variance
pca_95 = PCA(n_components=0.95)  # Keep 95% of variance
X_pca_95 = pca_95.fit_transform(X_scaled)
print(f"Reduced dimensions from {X_scaled.shape[1]} to {X_pca_95.shape[1]} features (95% variance)")

# Also create a 2D PCA projection for visualization
pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_scaled)
print(f"2D PCA explained variance: {pca_2d.explained_variance_ratio_}")

# Visualize data with PCA - colored by damage type
plt.figure(figsize=(10, 8))

# Combine PCA results with damage labels
pca_df = pd.DataFrame({
    'PC1': X_pca_2d[:, 0],
    'PC2': X_pca_2d[:, 1],
    'Damage': df_label_categorical_binary[damage_col].values
})

for damage_type in pca_df['Damage'].unique():
    subset = pca_df[pca_df['Damage'] == damage_type]
    plt.scatter(subset['PC1'], subset['PC2'], label=damage_type, alpha=0.7)

plt.legend()
plt.title('PCA of Fire Damage Data (No Damage vs Destroyed)')
plt.xlabel(f'Principal Component 1 ({pca_2d.explained_variance_ratio_[0]:.2%} variance)')
plt.ylabel(f'Principal Component 2 ({pca_2d.explained_variance_ratio_[1]:.2%} variance)')
plt.savefig("images_binary/pca_visualization.png", dpi=300, bbox_inches='tight')
plt.close()
print("PCA visualization saved as images_binary/pca_visualization.png")

# -------------------- K-MEANS CLUSTERING --------------------
print("\n-------------------- K-MEANS CLUSTERING --------------------")

# Use the dimensionality-reduced data for clustering
X_cluster = X_pca_95

# K-Means Clustering
max_k = min(10, X_cluster.shape[0] // 10)  # Limit max clusters based on data size
silhouette_scores = []
kmeans_models = {}

# Evaluate different numbers of clusters
for k in range(2, max_k + 1):
    print(f"Evaluating k={k}")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_cluster)
    
    # Check how many unique clusters were actually created
    unique_clusters = np.unique(cluster_labels)
    print(f"  Number of unique clusters created: {len(unique_clusters)}")
    
    if len(unique_clusters) < 2:
        print("  Warning: K-means created only one cluster, skipping silhouette score.")
        silhouette_scores.append(-1)  # Use -1 to indicate invalid score
        continue
    
    try:
        # Calculate silhouette score with error handling
        # Use a smaller sample for silhouette scoring with larger datasets
        sample_size = min(1000, X_cluster.shape[0])
        score = silhouette_score(X_cluster, cluster_labels, sample_size=sample_size)
        silhouette_scores.append(score)
        kmeans_models[k] = kmeans
        print(f"  Silhouette score: {score:.4f}")
    except Exception as e:
        print(f"  Error calculating silhouette score: {str(e)}")
        silhouette_scores.append(-1)  # Use -1 to indicate error

# Only plot if we have valid scores
valid_scores = [(k, score) for k, score in zip(range(2, max_k + 1), silhouette_scores) if score >= 0]
if valid_scores:
    ks, scores = zip(*valid_scores)
    plt.figure(figsize=(10, 6))
    plt.plot(ks, scores, 'o-', linewidth=2)
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Score vs. Number of Clusters')
    plt.grid(True)
    plt.savefig("images_binary/silhouette_scores.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Silhouette scores plot saved as images_binary/silhouette_scores.png")
    
    # Choose best k from valid scores
    best_idx = np.argmax(scores)
    best_k = ks[best_idx]
    print(f"Best number of clusters: {best_k} with score {scores[best_idx]:.4f}")
    
    # Use the best model if available
    if best_k in kmeans_models:
        best_kmeans = kmeans_models[best_k]
        
        # Get cluster labels from the best model
        # We need to re-run the model on our dataset to ensure we have labels for all points
        cluster_labels = best_kmeans.predict(X_cluster)
        
        # Add cluster labels to engineered dataframe
        df_engineered['Cluster'] = cluster_labels
        
        # Visualize the clusters on PCA plot
        plt.figure(figsize=(12, 10))
        plt.scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], c=cluster_labels, cmap='viridis', alpha=0.8)
        
        # Project cluster centers to 2D PCA space
        centers = best_kmeans.cluster_centers_
        # We need to project the centers from the PCA95 space to the PCA2D space
        # This requires inverse transform to the original space, then transform to 2D
        
        # If we want to try to visualize the centers (approximate), we can do:
        # First get centers in the original feature space using the PCA95 model
        try:
            # This is an approximation since we can't perfectly reverse the PCA transformation
            if hasattr(pca_95, 'inverse_transform'):
                centers_original_approx = pca_95.inverse_transform(centers)
                # Now project to 2D
                centers_pca_2d = pca_2d.transform(centers_original_approx)
                plt.scatter(centers_pca_2d[:, 0], centers_pca_2d[:, 1], c='red', s=200, alpha=0.8, marker='X')
        except Exception as e:
            print(f"Could not project cluster centers to 2D: {str(e)}")
        
        plt.title(f'K-Means Clustering Results (k={best_k})')
        plt.xlabel('PCA Component 1')
        plt.ylabel('PCA Component 2')
        plt.colorbar(label='Cluster')
        plt.savefig("images_binary/cluster_pca.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("Cluster PCA visualization saved as images_binary/cluster_pca.png")
        
        # Visualize how clusters relate to damage classes with heatmap
        plt.figure(figsize=(12, 8))
        
        # Create a crosstab of clusters vs. damage
        cluster_damage_df = pd.DataFrame({
            'Cluster': cluster_labels,
            'Damage': df_label_categorical_binary[damage_col].values
        })
        crosstab = pd.crosstab(cluster_damage_df['Cluster'], cluster_damage_df['Damage'])
        
        # Normalize by row
        crosstab_norm = crosstab.div(crosstab.sum(axis=1), axis=0)
        sns.heatmap(crosstab_norm, annot=True, cmap='YlGnBu', fmt='.2f')
        plt.title('Cluster Composition by Damage Type')
        plt.ylabel('Cluster')
        plt.xlabel('Damage Type')
        plt.savefig("images_binary/cluster_damage_heatmap.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("Cluster damage composition heatmap saved as images_binary/cluster_damage_heatmap.png")
        
        # -------------------- NEURAL NETWORK WITH CLUSTER INFORMATION --------------------
        print("\n-------------------- NEURAL NETWORK WITH CLUSTER INFORMATION --------------------")
        
        # Create one-hot encoded cluster features
        cluster_features = np.zeros((X_cluster.shape[0], best_k))
        for i, cluster in enumerate(cluster_labels):
            cluster_features[i, cluster] = 1
        
        # Stack with PCA features
        X_with_clusters = np.hstack((X_pca_95, cluster_features))
        
        # Get the target values
        y = df_label_binary[damage_col].values
        
        # Map target to binary (0 for "No Damage", 1 for "Destroyed")
        y_binary = np.where(y == 4, 1, 0)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_with_clusters, y_binary, test_size=0.3, random_state=42, stratify=y_binary
        )
        
        print(f"Training neural network with {X_train.shape[1]} features (PCA + clusters)")
        
        # Train neural network with early stopping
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
        
        # Evaluate the classifier
        y_pred = mlp.predict(X_test)
        print("\nNeural Network Classification Report:")
        report = classification_report(
            y_test, y_pred, 
            target_names=["No Damage", "Destroyed (>50%)"]
        )
        print(report)
        
        # Visualize confusion matrix
        plt.figure(figsize=(10, 8))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=["No Damage", "Destroyed (>50%)"], 
                    yticklabels=["No Damage", "Destroyed (>50%)"])
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Confusion Matrix (Neural Network with Clusters)')
        plt.savefig("images_binary/nn_with_clusters_confusion.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("Neural network with clusters confusion matrix saved as images_binary/nn_with_clusters_confusion.png")
        
        # Train neural network without clustering for comparison
        X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(
            X_pca_95, y_binary, test_size=0.3, random_state=42, stratify=y_binary
        )
        
        mlp_orig = MLPClassifier(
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
        
        print("Training neural network without cluster features")
        mlp_orig.fit(X_train_orig, y_train_orig)
        y_pred_orig = mlp_orig.predict(X_test_orig)
        print("\nNeural Network without Clusters Classification Report:")
        report2 = classification_report(
            y_test_orig, y_pred_orig, 
            target_names=["No Damage", "Destroyed (>50%)"]
        )
        print(report2)
        
        # Visualize confusion matrix for neural network without clusters
        plt.figure(figsize=(10, 8))
        cm_orig = confusion_matrix(y_test_orig, y_pred_orig)
        sns.heatmap(cm_orig, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=["No Damage", "Destroyed (>50%)"], 
                    yticklabels=["No Damage", "Destroyed (>50%)"])
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Confusion Matrix (Neural Network without Clusters)')
        plt.savefig("images_binary/nn_without_clusters_confusion.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("Neural network without clusters confusion matrix saved as images_binary/nn_without_clusters_confusion.png")
        
        # Compare performances
        with open("images_binary/classification_reports.txt", "w") as f:
            f.write("Neural Network with Clusters:\n")
            f.write(report)
            f.write("\n\nNeural Network without Clusters:\n")
            f.write(report2)
        print("Classification reports saved to images_binary/classification_reports.txt")
        
        # -------------------- FEATURE IMPORTANCE BY CLUSTER --------------------
        print("\n-------------------- FEATURE IMPORTANCE BY CLUSTER --------------------")
        
        # We can still analyze feature importance by using the original features
        # We'll calculate feature importance for each cluster by comparing to the overall mean
        
        # Create a plot with one subplot per cluster
        plt.figure(figsize=(15, best_k * 2.5))
        
        # Create a mapping of features to analyze (original features, not PCA components)
        # This is useful for interpretation
        feature_names = X_processed.columns  # Original feature names
        
        for cluster_idx in range(best_k):
            # Get data points in this cluster
            cluster_mask = cluster_labels == cluster_idx
            cluster_size = cluster_mask.sum()
            
            if cluster_size == 0:
                print(f"Cluster {cluster_idx} is empty, skipping analysis")
                continue
                
            print(f"\nCluster {cluster_idx} ({cluster_size} samples):")
            
            # Damage distribution
            damage_dist = cluster_damage_df.loc[cluster_mask, 'Damage'].value_counts(normalize=True)
            print(f"  Damage distribution: {damage_dist.head(3).to_dict()}")
            
            # Analyze original features to see which are most characteristic of this cluster
            # We'll access the original scaled features to avoid PCA transformation issues
            cluster_values = X_scaled[cluster_mask]
            overall_values = X_scaled
            
            # Calculate the difference between cluster mean and overall mean for each feature
            # Divide by standard deviation to get standardized difference (z-score)
            cluster_means = np.mean(cluster_values, axis=0)
            overall_means = np.mean(overall_values, axis=0)
            overall_stds = np.std(overall_values, axis=0)
            
            # Avoid division by zero
            overall_stds = np.where(overall_stds == 0, 1, overall_stds)
            
            # Calculate standardized difference
            feature_z_scores = (cluster_means - overall_means) / overall_stds
            
            # Get top features by absolute importance
            top_feature_indices = np.argsort(np.abs(feature_z_scores))[-5:][::-1]  # Top 5 features
            top_feature_scores = feature_z_scores[top_feature_indices]
            top_feature_names = [feature_names[i] for i in top_feature_indices]
            
            # Print the top features
            print("  Top distinctive features:")
            for name, score in zip(top_feature_names, top_feature_scores):
                print(f"    {name}: {score:.4f}")
            
            # Create a subplot for this cluster
            plt.subplot(best_k, 1, cluster_idx + 1)
            colors = ['g' if s > 0 else 'r' for s in top_feature_scores]
            plt.barh(range(len(top_feature_names)), np.abs(top_feature_scores), color=colors)
            plt.yticks(range(len(top_feature_names)), top_feature_names)
            plt.title(f'Cluster {cluster_idx} - Feature Importance')
            plt.xlabel('Relative Importance (green=higher, red=lower than average)')
            plt.grid(axis='x', linestyle='--', alpha=0.6)
        
        plt.tight_layout()
        plt.savefig("images_binary/cluster_feature_importance.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("Feature importance visualization saved as images_binary/cluster_feature_importance.png")
        
        # -------------------- SAVE RESULTS --------------------
        print("\n-------------------- SAVE RESULTS --------------------")
        
        # Add cluster assignments back to original data
        df_engineered['Cluster'] = cluster_labels
        
        # Save engineered dataset with cluster assignments
        df_engineered.to_csv('images_binary/clustering_results.csv', index=False)
        print("Clustering results saved to images_binary/clustering_results.csv")
    else:
        print("No valid clustering model found")
else:
    print("Could not find valid clustering. Try reducing dimensionality further or using a different clustering approach.")

print("\nAll analysis and visualizations complete!")