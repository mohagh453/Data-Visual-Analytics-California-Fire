import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import recall_score, f1_score, classification_report
import numpy as np
import pandas as pd
from Clean_up import Data_load

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Load dataset
df_label, df_feature = Data_load()
print("Original class distribution:")
print(df_label.value_counts())
y = df_label.values.squeeze()
X = df_feature.values

# Split into train, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)
y_train = y_train.astype(int)
y_val = y_val.astype(int)
y_test = y_test.astype(int)

# Compute class weights
print("\nTraining class distribution:")
print(pd.Series(y_train).value_counts().sort_index())
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weights = torch.FloatTensor(class_weights)

# Convert to tensors
X_train = torch.FloatTensor(X_train)
y_train = torch.LongTensor(y_train)
X_val = torch.FloatTensor(X_val)
y_val = torch.LongTensor(y_val)
X_test = torch.FloatTensor(X_test)
y_test = torch.LongTensor(y_test)

# Create DataLoaders
class IrisDataset(torch.utils.data.Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

train_dataset = IrisDataset(X_train, y_train)
val_dataset = IrisDataset(X_val, y_val)
test_dataset = IrisDataset(X_test, y_test)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32)

# Define neural network
class NeuralNet(nn.Module):
    def __init__(self, input_size, num_classes):
        super(NeuralNet, self).__init__()
        self.layer1 = nn.Linear(input_size, 32)
        self.layer2 = nn.Linear(32, 32)
        self.layer3 = nn.Linear(32, 32)
        self.output = nn.Linear(32, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.relu(self.layer3(x))
        x = self.output(x)
        return x

# Initialize model
input_size = X_train.shape[1]
num_classes = len(np.unique(y))
model = NeuralNet(input_size, num_classes)

# Loss and optimizer
#criterion = nn.CrossEntropyLoss(weight=class_weights)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training loop
num_epochs = 50
for epoch in range(num_epochs):
    # Training phase
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    train_preds = []
    train_targets = []

    for batch_idx, (data, targets) in enumerate(train_loader):
        outputs = model(data)
        loss = criterion(outputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * data.size(0)
        _, predicted = torch.max(outputs.data, 1)
        train_correct += (predicted == targets).sum().item()
        train_total += targets.size(0)
        train_preds.append(predicted.detach().cpu())
        train_targets.append(targets.detach().cpu())

    train_preds = torch.cat(train_preds)
    train_targets = torch.cat(train_targets)
    train_recall = recall_score(train_targets.numpy(), train_preds.numpy(), average='macro')
    train_f1 = f1_score(train_targets.numpy(), train_preds.numpy(), average='macro')
    train_loss = train_loss / train_total
    train_acc = train_correct / train_total

    # Validation phase
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    val_preds = []
    val_targets = []

    with torch.no_grad():
        for data, targets in val_loader:
            outputs = model(data)
            loss = criterion(outputs, targets)
            val_loss += loss.item() * data.size(0)
            _, predicted = torch.max(outputs.data, 1)
            val_correct += (predicted == targets).sum().item()
            val_total += targets.size(0)
            val_preds.append(predicted.detach().cpu())
            val_targets.append(targets.detach().cpu())

    val_preds = torch.cat(val_preds)
    val_targets = torch.cat(val_targets)
    val_recall = recall_score(val_targets.numpy(), val_preds.numpy(), average='macro')
    val_f1 = f1_score(val_targets.numpy(), val_preds.numpy(), average='macro')
    val_loss = val_loss / val_total
    val_acc = val_correct / val_total

    print(f'Epoch [{epoch + 1:3}/{num_epochs}] | '
          f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Train Recall: {train_recall:.4f} | Train F1: {train_f1:.4f} | '
          f'Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val Recall: {val_recall:.4f} | Val F1: {val_f1:.4f}')

# Final test evaluation with detailed reporting
model.eval()
test_preds = []
test_targets = []
test_correct = 0
test_total = 0

with torch.no_grad():
    for data, targets in test_loader:
        outputs = model(data)
        _, predicted = torch.max(outputs.data, 1)
        test_preds.append(predicted.cpu())
        test_targets.append(targets.cpu())
        test_total += targets.size(0)
        test_correct += (predicted == targets).sum().item()

test_preds = torch.cat(test_preds).numpy()
test_targets = torch.cat(test_targets).numpy()

print("\n=== Final Test Results ===")
print(f"Overall Test Accuracy: {100 * test_correct / test_total:.2f}%")

print("\n=== Class Distribution in Test Set ===")
class_counts = pd.Series(test_targets).value_counts().sort_index()
print(class_counts.to_string())

print("\n=== Detailed Classification Report ===")
print(classification_report(
    test_targets,
    test_preds,
    target_names=[f'Damage Level {cls}' for cls in np.unique(y)],
    digits=4
))