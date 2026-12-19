"""Fit both tendon lengths and export predictions for the Manim container."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "tendon"


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    rows = np.genfromtxt(ROOT / "csv/tendon_length_20x20.csv", delimiter=",", names=True)
    data = torch.tensor(np.column_stack([
        rows[name] for name in ("theta", "phi", "straight", "curved")
    ]), dtype=torch.float32)
    mean, std = data.mean(0), data.std(0)
    x, y = ((data - mean) / std).split(2, dim=1)

    model = nn.Sequential(
        nn.Linear(2, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, 2),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(2500):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(weights=model.state_dict(), mean=mean, std=std), OUTPUT / "model.pt")

    with torch.no_grad():
        rmse = ((model(x) - y).square().mean(0).sqrt() * std[2:])
        print("Training RMSE (straight, curved):", rmse.tolist())
        theta, phi = [torch.linspace(v.min(), v.max(), 61) for v in data[:, :2].T]
        grid = torch.stack(torch.meshgrid(theta, phi, indexing="ij"), dim=-1)
        lengths = model((grid - mean[:2]) / std[:2]) * std[2:] + mean[2:]
        np.savez(OUTPUT / "predictions.npz", theta=theta.numpy(), phi=phi.numpy(),
                 straight=lengths[..., 0].numpy(), curved=lengths[..., 1].numpy())


if __name__ == "__main__":
    main()
