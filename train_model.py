import pandas as pd
import pickle
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import os

# Ensure model directory exists
os.makedirs('model', exist_ok=True)

# Load habit log
df = pd.read_csv('data/habit_log.csv')

# Encode features
feature_encoders = {}
for col in ['location', 'weather', 'mood', 'activity']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    feature_encoders[col] = le

# Encode target (habits)
habit_encoder = LabelEncoder()
df['habit_triggered'] = habit_encoder.fit_transform(df['habit_triggered'])

# Save encoders
with open('model/habit_encoder.pkl', 'wb') as f:
    pickle.dump(habit_encoder, f)
with open('model/feature_encoders.pkl', 'wb') as f:
    pickle.dump(feature_encoders, f)

# Prepare training data
X = df[['location', 'weather', 'mood', 'activity']].values.astype(np.float32)
y = df['habit_triggered'].values

# Define model
class HabitPredictor(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )
    def forward(self, x):
        return self.net(x)

input_dim = X.shape[1]
output_dim = len(habit_encoder.classes_)
model = HabitPredictor(input_dim, output_dim)

# Training setup
dataset = TensorDataset(torch.tensor(X), torch.tensor(y))
loader = DataLoader(dataset, batch_size=8, shuffle=True)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Train
for epoch in range(50):
    for batch_X, batch_y in loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

# Save model
torch.save(model.state_dict(), 'model/habit_predictor.pt')

print("✅ Model and encoder saved successfully.")
