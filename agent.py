import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mine_sweeper import Mine_sweeper


class MinesweeperCNN(nn.Module):
    def __init__(self, in_channels=12, hidden_channels=64, use_leaky=False):
        super().__init__()
        self.use_leaky = use_leaky
        self.layers = nn.ModuleList(
            [nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)]
            + [
                nn.Conv2d(hidden_channels, s, kernel_size=3, padding=1)
                for _ in range(7) # Fixed 7 more layers
            ]
        )
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def forward(self, x):
        for conv in self.layers:
            if self.use_leaky:
                x = F.leaky_relu(conv(x), negative_slope=0.01)
            else:
                x = F.relu(conv(x))
        return self.head(x).squeeze(1)


def predict_mine_probs(model, env, device):
    model.eval()
    base = torch.from_numpy(env.encode_board()).to(device)

    with torch.no_grad():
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


def choose_move(model, env, device, allow_non_frontier=True):
    mine_probs = predict_mine_probs(model, env, device)

    # Full-board escape considers ALL hidden cells (~env.mask), not just frontier cells
    if allow_non_frontier:
        candidates = np.argwhere(~env.mask)
    else:
        candidates = env.get_valid_moves()

    best_r, best_c = min(candidates, key=lambda rc: mine_probs[rc[0], rc[1]])
    return int(best_r), int(best_c)


def evaluate(model, num_games=100, map_size=(16, 30), mines=99, device="cpu", allow_non_frontier=True):
    env = Mine_sweeper(map_size=map_size, mines=mines)
    wins = 0
    for _ in range(num_games):
        _, done = env.reset()
        while not done:
            r, c = choose_move(model, env, device, allow_non_frontier=allow_non_frontier)
            _, _, done, won = env.step(r, c)
            if won:
                wins += 1
    return (wins / num_games) * 100.0


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Adjust filenames here to match the .pth files in your folder
    MODELS_TO_TEST = [
        ("v3 (ReLU)", "minesweeper_cnn_v3.pth", False),
        ("v4 (LeakyReLU)", "minesweeper_cnn_relu_v2.pth", True),
    ]

    for label, path, use_leaky in MODELS_TO_TEST:
        try:
            model = MinesweeperCNN(in_channels=12, hidden_channels=64, use_leaky=use_leaky).to(device)
            model.load_state_dict(torch.load(path, map_location=device))
        except FileNotFoundError:
            print(f"[Skip] Could not find {path}")
            continue

        print(f"\n=== Testing {label} ({path}) WITH Non-Frontier Escape ===")
        t0 = time.perf_counter()
        wr_9 = evaluate(model, num_games=100, map_size=(9, 9), mines=10, device=device, allow_non_frontier=True)
        wr_16 = evaluate(model, num_games=100, map_size=(16, 16), mines=40, device=device, allow_non_frontier=True)
        wr_30 = evaluate(model, num_games=100, map_size=(16, 30), mines=99, device=device, allow_non_frontier=True)

        print(f"Beginner     (9x9,  10 mines) -> Win Rate: {wr_9:.1f}%")
        print(f"Intermediate (16x16, 40 mines) -> Win Rate: {wr_16:.1f}%")
        print(f"Expert       (16x30, 99 mines) -> Win Rate: {wr_30:.1f}%")
        print(f"Done in {time.perf_counter() - t0:.2f}s")
