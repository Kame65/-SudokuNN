import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader

# =========================
# Dataset
# =========================
class SudokuDataset(Dataset):#datasetの作成
    def __init__(self, csv_path):#コンストラクタ, pathを引数
        df = pd.read_csv(csv_path, header=None, dtype=str, nrows=100000)#10万個のデータを得る

        problems = np.array([[int(c) for c in s] for s in df[0].values])
        answers  = np.array([[int(c) for c in s] for s in df[1].values])

        self.problems = problems.reshape(-1, 9, 9)
        self.answers  = answers.reshape(-1, 9, 9)

    def __len__(self):
        return len(self.problems)

    def __getitem__(self, idx):
        board_x = self.problems[idx]
        board_t = self.answers[idx]

        # one-hot (9,9,9)
        x = np.eye(9)[board_x - 1]
        x[board_x == 0] = 0
        x = x.transpose(2, 0, 1)  # (C,H,W)

        # target (0~8)
        t = board_t - 1

        # mask (空白だけ学習)
        mask = (board_x == 0).astype(np.float32)

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(t, dtype=torch.long),
            torch.tensor(mask, dtype=torch.float32)
        )

# =========================
# Model
# =========================
class SudokuCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(9, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 9, kernel_size=3, padding=1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.conv3(x)
        return x

# =========================
# Training
# =========================
def train():
    BATCH_SIZE = 64
    EPOCH_SIZE = 10

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    dataset = SudokuDataset("Dataset/train.csv")#相対パスなのでmyProject0から実行を行う必要がある。
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = SudokuCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)#lrは重みの変化率
    criterion = nn.CrossEntropyLoss(reduction='none')



    for epoch in range(EPOCH_SIZE):
        total_loss = 0
        total_correct = 0
        total_mask = 0

        for x, t, mask in loader:
            x = x.to(device)
            t = t.to(device)
            mask = mask.to(device)

            optimizer.zero_grad()

            output = model(x)  # (B,9,9,9)

            loss = criterion(output, t)  # (B,9,9)
            loss = (loss * mask).sum() / mask.sum()

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # accuracy
            pred = torch.argmax(output, dim=1)
            correct = ((pred == t) * mask.bool()).sum().item()

            total_correct += correct
            total_mask += mask.sum().item()

        acc = total_correct / total_mask
        print(f"Epoch {epoch+1} | Loss: {total_loss:.4f} | Acc: {acc:.4f}")

if __name__ == "__main__":
    train()
