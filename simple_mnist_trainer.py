import os
# Set the environment variable to handle OpenMP issues before importing torch
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import os

# Check if CUDA is available and set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Initial GPU Memory allocated: {torch.cuda.memory_allocated()/1024**2:.2f} MB")
    print(f"Initial GPU Memory reserved: {torch.cuda.memory_reserved()/1024**2:.2f} MB")

# Define transformations for the dataset
transform_train = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Load MNIST dataset
train_dataset = torchvision.datasets.MNIST(
    root='./data', train=True, download=True, transform=transform_train
)

test_dataset = torchvision.datasets.MNIST(
    root='./data', train=False, download=True, transform=transform_test
)

# Create data loaders
batch_size = 64
train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True
)

test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=batch_size, shuffle=False
)

# Define the neural network
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout2d(0.25)
        self.dropout2 = nn.Dropout2d(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)

# Initialize the network and move to device
model = Net().to(device)

print(f"After model initialization - GPU Memory allocated: {torch.cuda.memory_allocated()/1024**2:.2f} MB")
print(f"After model initialization - GPU Memory reserved: {torch.cuda.memory_reserved()/1024**2:.2f} MB")

# Define loss function and optimizer
criterion = nn.NLLLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Lists to store training metrics
train_losses = []
train_accuracies = []
test_accuracies = []

def calculate_accuracy(loader):
    """Calculate accuracy on the given loader"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    return 100 * correct / total

def plot_training_progress():
    """Plot training progress"""
    fig, ax = plt.subplots(2, 2, figsize=(12, 10))

    # Plot training loss
    ax[0, 0].plot(train_losses, label='Training Loss')
    ax[0, 0].set_title('Training Loss Over Epochs')
    ax[0, 0].set_xlabel('Epoch')
    ax[0, 0].set_ylabel('Loss')
    ax[0, 0].grid(True)

    # Plot training accuracy
    ax[0, 1].plot(train_accuracies, label='Training Accuracy', color='orange')
    ax[0, 1].set_title('Training Accuracy Over Epochs')
    ax[0, 1].set_xlabel('Epoch')
    ax[0, 1].set_ylabel('Accuracy (%)')
    ax[0, 1].grid(True)

    # Plot test accuracy
    ax[1, 0].plot(test_accuracies, label='Test Accuracy', color='green')
    ax[1, 0].set_title('Test Accuracy Over Epochs')
    ax[1, 0].set_xlabel('Epoch')
    ax[1, 0].set_ylabel('Accuracy (%)')
    ax[1, 0].grid(True)

    # Combined plot
    ax[1, 1].plot(train_accuracies, label='Training Accuracy', color='orange')
    ax[1, 1].plot(test_accuracies, label='Test Accuracy', color='green')
    ax[1, 1].set_title('Training vs Test Accuracy')
    ax[1, 1].set_xlabel('Epoch')
    ax[1, 1].set_ylabel('Accuracy (%)')
    ax[1, 1].legend()
    ax[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig('training_progress.png')
    plt.show()

def visualize_predictions(num_images=8):
    """Visualize model predictions on test set"""
    model.eval()
    dataiter = iter(test_loader)
    images, labels = next(dataiter)
    images, labels = images.to(device), labels.to(device)

    outputs = model(images)
    _, predicted = torch.max(outputs, 1)

    # Move to CPU for visualization
    images = images.cpu()
    labels = labels.cpu()
    predicted = predicted.cpu()

    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    axes = axes.ravel()

    for i in range(num_images):
        img = images[i]
        true_label = labels[i]
        pred_label = predicted[i]

        # Denormalize the image for display
        img = img * 0.3081 + 0.1307

        axes[i].imshow(img.squeeze(), cmap='gray')
        axes[i].set_title(f'True: {true_label}, Pred: {pred_label}')
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig('predictions.png')
    plt.show()

# Training loop
num_epochs = 5
print(f"Starting training on {device}...")
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', leave=False)

    for batch_idx, (data, target) in enumerate(progress_bar):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(output.data, 1)
        total += target.size(0)
        correct += (predicted == target).sum().item()

        # Update progress bar
        progress_bar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Acc': f'{100 * correct / total:.2f}%'
        })

        # Report VRAM usage periodically
        if batch_idx % 500 == 0 and torch.cuda.is_available():
            print(f"  Batch {batch_idx}: GPU Memory allocated: {torch.cuda.memory_allocated()/1024**2:.2f} MB, "
                  f"reserved: {torch.cuda.memory_reserved()/1024**2:.2f} MB")

    # Calculate epoch metrics
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total

    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_acc)

    # Calculate test accuracy
    test_acc = calculate_accuracy(test_loader)
    test_accuracies.append(test_acc)

    print(f'Epoch [{epoch+1}/{num_epochs}] '
          f'Train Loss: {epoch_loss:.4f} '
          f'Train Acc: {epoch_acc:.2f}% '
          f'Test Acc: {test_acc:.2f}%')

print("Training completed!")
print(f"Final GPU Memory allocated: {torch.cuda.memory_allocated()/1024**2:.2f} MB")
print(f"Final GPU Memory reserved: {torch.cuda.memory_reserved()/1024**2:.2f} MB")

# Final visualizations (need to recreate test_loader for visualization)
print("Generating visualizations...")
plot_training_progress()
visualize_predictions()

# Clean up GPU memory
del train_loader, test_loader
torch.cuda.empty_cache()
print(f"After cleanup - GPU Memory allocated: {torch.cuda.memory_allocated()/1024**2:.2f} MB")
print(f"After cleanup - GPU Memory reserved: {torch.cuda.memory_reserved()/1024**2:.2f} MB")

# Save the trained model
torch.save(model.state_dict(), 'mnist_model.pth')
print("Model saved as 'mnist_model.pth'")