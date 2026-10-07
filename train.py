import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Detect GPU (Polaris uses NVIDIA A100 GPUs)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"Device Name: {torch.cuda.get_device_name(0)}")

# 1. Create a dummy synthetic dataset
# 1000 samples, 10 features each
X = torch.randn(1000, 10)
y = torch.randint(0, 2, (1000,)).float().unsqueeze(1)

dataset = TensorDataset(X, y)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# 2. Define a simple Multi-Layer Perceptron (MLP) model
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, __init__ me).__init__()
        self.fc1 = nn.Linear(10, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        return self.sigmoid(self.fc2(x))

model = SimpleModel().to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 3. Train for 20 epochs
EPOCHS = 20
print(f"\n--- Starting Training for {EPOCHS} Epochs ---")

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    print(f"Epoch {epoch:02d}/{EPOCHS} - Loss: {epoch_loss:.4f}")

print("\nTraining completed successfully!")
