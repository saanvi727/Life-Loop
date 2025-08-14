import torch
import torch.nn as nn
import pickle
import numpy as np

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

# Load model and encoder
model_path = "model/habit_predictor.pt"
encoder_path = "model/habit_encoder.pkl"

def load_model():
    input_dim = 4
    output_dim = len(pickle.load(open(encoder_path, 'rb')).classes_)
    model = HabitPredictor(input_dim, output_dim)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    return model

def predict_habit(model, encoder, context_dict, feature_encoders):
    x = np.array([[ 
        feature_encoders['location'].transform([context_dict['location']])[0],
        feature_encoders['weather'].transform([context_dict['weather']])[0],
        feature_encoders['mood'].transform([context_dict['mood']])[0],
        feature_encoders['activity'].transform([context_dict['activity']])[0],
    ]], dtype=np.float32)

    with torch.no_grad():
        output = model(torch.tensor(x))
        probs = torch.softmax(output, dim=1).numpy().flatten()
        top_indices = probs.argsort()[-3:][::-1]
        return [(encoder.inverse_transform([i])[0], float(probs[i])) for i in top_indices]
