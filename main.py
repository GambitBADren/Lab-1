
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision import datasets
from torch.utils.data import DataLoader


BATCH_SIZE = 64
TEST_BATCH_SIZE = 1000
NUM_EPOCHS = 10
LEARNING_RATE = 0.01
MOMENTUM = 0.5
SEED = 42
OUT_DIR = "results"
DATA_DIR = "./data"

os.makedirs(OUT_DIR, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)



transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=TEST_BATCH_SIZE, shuffle=False)



class MLP(nn.Module):
    """Многослойный персептрон: 784 -> 128 -> 64 -> 10, активация ReLU."""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)



def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, total = 0.0, 0
    for images, labels in loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        total += images.size(0)
    return total_loss / total


def evaluate(model, loader, criterion):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            loss_sum += criterion(outputs, labels).item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return loss_sum / total, correct / total


criterion = nn.CrossEntropyLoss()


#ЭКСПЕРИМЕНТ 1
def experiment_1():

    print("ЭКСПЕРИМЕНТ 1. Обучение MLP на MNIST (10 эпох, batch=64)")


    model = MLP()
    optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)

    # Тест до обучения
    loss0, acc0 = evaluate(model, test_loader, criterion)
    print(f"До обучения: потеря={loss0:.4f}, точность={acc0*100:.2f}% "
          f"({int(round(acc0*10000))}/10000)")

    history_loss, history_acc = [], []
    for epoch in range(NUM_EPOCHS):
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        test_loss, test_acc = evaluate(model, test_loader, criterion)
        history_loss.append(test_loss)
        history_acc.append(test_acc)
        print(f"Эпоха {epoch+1:2d}: потеря={test_loss:.4f}, "
              f"точность={test_acc*100:.2f}% ({int(round(test_acc*10000))}/10000)")

    # График потерь
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, NUM_EPOCHS + 1), history_loss, marker="o")
    plt.xlabel("Эпоха")
    plt.ylabel("Средняя потеря (Negative log likelihood)")
    plt.title("Зависимость потерь от числа эпох обучения")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_loss_vs_epochs.png"), dpi=150)
    plt.close()

    # График точности
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, NUM_EPOCHS + 1), [a * 100 for a in history_acc], marker="o", color="green")
    plt.xlabel("Эпоха")
    plt.ylabel("Точность, %")
    plt.title("Зависимость точности от числа эпох обучения")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_accuracy_vs_epochs.png"), dpi=150)
    plt.close()

    return model, history_loss, history_acc


# ЭКСПЕРИМЕНТ 2
def experiment_2():
    print()

    print("ЭКСПЕРИМЕНТ 2. Зависимость точности от размера batch (1 эпоха)")


    batch_values = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4098]
    batch_sizes, accuracies = [], []

    for batch in batch_values:
        train_loader_b = DataLoader(train_dataset, batch_size=batch, shuffle=True)
        test_loader_b = DataLoader(test_dataset, batch_size=TEST_BATCH_SIZE, shuffle=False)

        torch.manual_seed(SEED)  # обнуляем прогресс обучения — новая модель
        model = MLP()
        optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)

        train_epoch(model, train_loader_b, optimizer, criterion)
        _, acc = evaluate(model, test_loader_b, criterion)

        batch_sizes.append(batch)
        accuracies.append(acc)
        print(f"batch={batch:5d}  точность={acc*100:.2f}%")

    # График
    plt.figure(figsize=(8, 5))
    plt.plot(batch_sizes, [a * 100 for a in accuracies], marker="o")
    plt.xscale("log", base=2)
    plt.xlabel("Размер batch (лог. шкала)")
    plt.ylabel("Точность, %")
    plt.title("Зависимость точности модели от размера batch (1 эпоха)")
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_accuracy_vs_batch.png"), dpi=150)
    plt.close()

    best_idx = int(np.argmax(accuracies))
    print(f"\nНаилучший результат: batch={batch_sizes[best_idx]}, "
          f"точность={accuracies[best_idx]*100:.2f}%")
    return batch_sizes, accuracies


#ПРОВЕРКА МОДЕЛИ
def check_model(model):
    print()

    print("ПРОВЕРКА МОДЕЛИ НА ТОЧЕЧНЫХ ДАННЫХ")


    model.eval()

    # --- Случайные изображения из датасета ---
    indices = [0, 1]
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    with torch.no_grad():
        for ax, idx in zip(axes, indices):
            img, label = test_dataset[idx]
            pred = model(img.unsqueeze(0)).argmax(1).item()
            ax.imshow(img.squeeze(), cmap="gray")
            ax.set_title(f"Истина: {label}, Предсказано: {pred}")
            ax.axis("off")
            print(f"Из датасета (индекс {idx}): истина={label}, предсказано={pred}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_predictions_dataset.png"), dpi=150)
    plt.close()


    own_dir = os.path.join(OUT_DIR, "own_digits")
    if os.path.isdir(own_dir):
        from PIL import Image
        files = sorted(f for f in os.listdir(own_dir)
                       if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
        if files:
            print("\nСобственные изображения из Paint:")
            for f in files:
                path = os.path.join(own_dir, f)
                img = Image.open(path).convert("L").resize((28, 28))
                arr = np.array(img, dtype=np.float32) / 255.0
                arr = (arr - 0.1307) / 0.3081
                tensor = torch.tensor(arr).unsqueeze(0).unsqueeze(0)
                with torch.no_grad():
                    pred = model(tensor).argmax(1).item()
                print(f"  {f} -> предсказано: {pred}")
        else:
            print(f"\nПапка {own_dir} пуста — положите туда PNG-изображения цифр 28x28.")
    else:
        os.makedirs(own_dir, exist_ok=True)
        print(f"\nСоздана папка {own_dir}. Положите туда свои изображения цифр (28x28, PNG).")



def main():
    model, history_loss, history_acc = experiment_1()
    batch_sizes, accuracies = experiment_2()
    check_model(model)

    print()

    print("ГОТОВО. Графики сохранены в папку:", OUT_DIR)



if __name__ == "__main__":
    main()