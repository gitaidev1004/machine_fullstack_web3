"""
notebooks/06_pytorch_basics.py
PyTorch 기초 실습 — 간단한 회귀 신경망
실행: python notebooks/06_pytorch_basics.py
"""
import numpy as np
import os

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    print("PyTorch 미설치. 설치 후 실행하세요:")
    print("  pip install torch")
    exit(1)

print(f"PyTorch 버전: {torch.__version__}")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"사용 디바이스: {device}")

# ─── 1. 데이터 준비
np.random.seed(42)
torch.manual_seed(42)

X_np = np.random.randn(1000, 5).astype(np.float32)
y_np = (X_np[:, 0] * 2 + X_np[:, 1] - X_np[:, 2]
        + np.random.randn(1000).astype(np.float32) * 0.1)

X_t = torch.from_numpy(X_np)
y_t = torch.from_numpy(y_np).unsqueeze(1)  # (1000,) → (1000, 1)

dataset    = TensorDataset(X_t, y_t)
train_size = int(len(dataset) * 0.8)
test_size  = len(dataset) - train_size
train_ds, test_ds = torch.utils.data.random_split(
    dataset, [train_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False)
print(f"훈련: {train_size}개, 테스트: {test_size}개")

# ─── 2. 모델 정의
class RegressionNet(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)

model = RegressionNet(input_dim=5).to(device)
print(model)

# ─── 3. 손실함수 & 옵티마이저
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, patience=5, factor=0.5, verbose=True
)

# ─── 4. 학습 루프
EPOCHS     = 50
best_val   = float("inf")
train_losses, val_losses = [], []

for epoch in range(1, EPOCHS + 1):
    # 훈련
    model.train()
    train_loss = 0.0
    for X_b, y_b in train_loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        pred = model(X_b)
        loss = criterion(pred, y_b)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # 검증
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for X_b, y_b in test_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            val_loss += criterion(model(X_b), y_b).item()

    train_loss /= len(train_loader)
    val_loss   /= len(test_loader)
    scheduler.step(val_loss)
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    if epoch % 10 == 0:
        print(f"Epoch {epoch:3d} | Train MSE: {train_loss:.4f} | Val MSE: {val_loss:.4f}")

print(f"\n최종 Val MSE: {val_losses[-1]:.4f}")

# ─── 5. 모델 저장 및 로드
os.makedirs("model/saved", exist_ok=True)
torch.save(model.state_dict(), "model/saved/pt_regression.pth")

loaded = RegressionNet(input_dim=5)
loaded.load_state_dict(torch.load("model/saved/pt_regression.pth", map_location="cpu"))
loaded.eval()
print("PyTorch 모델 저장/로드 완료")

# 샘플 예측
sample = X_t[:3].to("cpu")
with torch.no_grad():
    sample_pred = loaded(sample).flatten().numpy()
print(f"샘플 예측: {sample_pred.round(3)}")
print(f"샘플 실제: {y_np[:3].round(3)}")

# ─── 6. 학습 곡선 시각화
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train MSE")
    plt.plot(val_losses,   label="Val MSE")
    plt.xlabel("Epoch"); plt.ylabel("MSE")
    plt.title("PyTorch Training Curve"); plt.legend()
    plt.tight_layout()
    os.makedirs("notebooks", exist_ok=True)
    plt.savefig("notebooks/pt_training_curve.png", dpi=150)
    print("저장: notebooks/pt_training_curve.png")
except Exception as e:
    print(f"시각화 오류(무시 가능): {e}")

print("\n✅ PyTorch 기초 실습 완료!")
