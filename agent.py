import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mine_sweeper import Mine_sweeper


class MinesweeperCNN(nn.Module):
    def __init__(self, in_channels=12, hidden_channels=64):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)]
            + [
                nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
                for _ in range(7)
            ]
        )
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def forward(self, x):
        for conv in self.layers:
            x = F.relu(conv(x))
        return self.head(x).squeeze(1)


def generate_dataset(num_samples=20000, map_size=(9, 9), mines=10, frontier_weight=5.0):
    env = Mine_sweeper(map_size=map_size, mines=mines)
    states = np.zeros((num_samples, 12, map_size[0], map_size[1]), dtype=np.float32)
    targets = np.zeros((num_samples, map_size[0], map_size[1]), dtype=np.float32)
    weights = np.zeros((num_samples, map_size[0], map_size[1]), dtype=np.float32)

    idx = 0
    while idx < num_samples:
        state, done = env.reset()
        mine_truth = (env.board == -1).astype(np.float32)

        while not done and idx < num_samples:
            hidden = (~env.mask).astype(np.float32)
            cell_weights = hidden.copy()
            frontier = env.get_near_squares()
            if len(frontier) > 0:
                cell_weights[frontier[:, 0], frontier[:, 1]] = frontier_weight

            states[idx] = state
            targets[idx] = mine_truth
            weights[idx] = cell_weights
            idx += 1

            valid = env.get_valid_moves()
            safe_valid = [rc for rc in valid if env.board[rc[0], rc[1]] != -1]
            if not safe_valid:
                break
            r, c = random.choice(safe_valid)
            state, _, done, _ = env.step(int(r), int(c))

    return (
        torch.from_numpy(states),
        torch.from_numpy(targets),
        torch.from_numpy(weights),
    )


def predict_mine_probs(model, env, device, use_symmetry=True):
    model.eval()
    base = torch.from_numpy(env.encode_board()).to(device)

    with torch.no_grad():
        if use_symmetry:
            aligned = []
            for k_pair in [(0, 2), (1, 3)]:
                views = []
                for k in k_pair:
                    r = torch.rot90(base, k, dims=[1, 2])
                    views.append(r)
                    views.append(torch.flip(r, dims=[2]))
                batch = torch.stack(views, dim=0)
                preds = torch.sigmoid(model(batch))

                for idx, k in enumerate(k_pair):
                    aligned.append(torch.rot90(preds[2 * idx], -k, dims=[0, 1]))
                    aligned.append(
                        torch.rot90(torch.flip(preds[2 * idx + 1], dims=[1]), -k, dims=[0, 1])
                    )
            return torch.stack(aligned, dim=0).mean(dim=0).cpu().numpy()
        return torch.sigmoid(model(base.unsqueeze(0))).squeeze(0).cpu().numpy()


def choose_best_move_fast(model, env, device, use_symmetry=True, allow_non_frontier=True):
    mine_probs = predict_mine_probs(model, env, device, use_symmetry=use_symmetry)
    candidates = np.argwhere(~env.mask) if allow_non_frontier else env.get_valid_moves()
    best_r, best_c = min(candidates, key=lambda rc: mine_probs[rc[0], rc[1]])
    return int(best_r), int(best_c), float(mine_probs[best_r, best_c]), mine_probs


def evaluate(model, num_games=100, map_size=(9, 9), mines=10, device="cpu", allow_non_frontier=True):
    env = Mine_sweeper(map_size=map_size, mines=mines)
    wins = 0
    for _ in range(num_games):
        _, done = env.reset()
        while not done:
            r, c, _, _ = choose_best_move_fast(
                model, env, device, use_symmetry=True, allow_non_frontier=allow_non_frontier
            )
            _, _, done, won = env.step(r, c)
            if won:
                wins += 1
    return (wins / num_games) * 100.0


def train_on_bucket(model, optimizer, states, targets, weights, batch_size, device):
    perm = torch.randperm(states.size(0))
    total_loss = 0.0
    batches = 0

    for i in range(0, states.size(0), batch_size):
        idx = perm[i : i + batch_size]
        bx = states[idx].to(device)
        by = targets[idx].to(device)
        bw = weights[idx].to(device)

        k = random.randint(0, 3)
        bx = torch.rot90(bx, k, dims=[2, 3])
        by = torch.rot90(by, k, dims=[1, 2])
        bw = torch.rot90(bw, k, dims=[1, 2])
        if random.random() < 0.5:
            bx = torch.flip(bx, dims=[3])
            by = torch.flip(by, dims=[2])
            bw = torch.flip(bw, dims=[2])

        logits = model(bx)
        raw_loss = F.binary_cross_entropy_with_logits(logits, by, reduction="none")
        loss = (raw_loss * bw).sum() / bw.sum().clamp(min=1.0)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        batches += 1

    return total_loss / max(batches, 1)


def train_model(save_path="minesweeper_cnn_v3.pth", epochs=15, device="cpu"):
    ds_9 = generate_dataset(num_samples=15000, map_size=(9, 9), mines=10, frontier_weight=5.0)
    ds_16 = generate_dataset(num_samples=20000, map_size=(16, 16), mines=40, frontier_weight=5.0)
    ds_30 = generate_dataset(num_samples=25000, map_size=(16, 30), mines=99, frontier_weight=5.0)

    model = MinesweeperCNN(in_channels=12, hidden_channels=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        l1 = train_on_bucket(model, optimizer, *ds_9, batch_size=256, device=device)
        l2 = train_on_bucket(model, optimizer, *ds_16, batch_size=128, device=device)
        l3 = train_on_bucket(model, optimizer, *ds_30, batch_size=64, device=device)
        scheduler.step()
        print(f"Epoch {epoch:02d}/{epochs} | 9x9: {l1:.4f} | 16x16: {l2:.4f} | 16x30: {l3:.4f}")

    torch.save(model.state_dict(), save_path)
    return model


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = "minesweeper_cnn_v3.pth"

    model = MinesweeperCNN(in_channels=12, hidden_channels=64).to(device)
    try:
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"Loaded pre-trained weights from {weights_path}")
    except FileNotFoundError:
        print(f"{weights_path} not found. Training from scratch...")
        model = train_model(save_path=weights_path, epochs=15, device=device)

    t0 = time.perf_counter()
    wr_9 = evaluate(model, num_games=100, map_size=(9, 9), mines=10, device=device, allow_non_frontier=True)
    wr_16 = evaluate(model, num_games=100, map_size=(16, 16), mines=40, device=device, allow_non_frontier=True)
    wr_30 = evaluate(model, num_games=100, map_size=(16, 30), mines=99, device=device, allow_non_frontier=True)

    print(f"\nBeginner     (9x9,  10 mines) -> Win Rate: {wr_9:.1f}%")
    print(f"Intermediate (16x16, 40 mines) -> Win Rate: {wr_16:.1f}%")
    print(f"Expert       (16x30, 99 mines) -> Win Rate: {wr_30:.1f}%")
    print(f"Evaluated in {time.perf_counter() - t0:.2f}s")
