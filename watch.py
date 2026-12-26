import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mine_sweeper import Mine_sweeper

NUM_COLORS = {
    1: (220, 80, 40),
    2: (40, 160, 40),
    3: (40, 40, 220),
    4: (160, 40, 40),
    5: (30, 30, 140),
    6: (150, 150, 30),
    7: (20, 20, 20),
    8: (110, 110, 110),
}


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


def choose_best_move_escape(model, env, device):
    """8-way symmetry prediction + full-board non-frontier escape (~env.mask)."""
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
        mine_probs = torch.stack(aligned, dim=0).mean(dim=0).cpu().numpy()

    candidates = np.argwhere(~env.mask)
    best_r, best_c = min(candidates, key=lambda rc: mine_probs[rc[0], rc[1]])
    return int(best_r), int(best_c), float(mine_probs[best_r, best_c]), mine_probs


def render_board(env, mine_probs, next_move=None, cell_size=36, status_text=""):
    h, w = env.map_size_r, env.map_size_c
    canvas = np.full((h * cell_size + 45, w * cell_size, 3), 35, dtype=np.uint8)

    for r in range(h):
        for c in range(w):
            x1, y1 = c * cell_size, r * cell_size + 45
            x2, y2 = x1 + cell_size, y1 + cell_size

            if env.mask[r, c]:
                val = env.board[r, c]
                if val == -1:
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 230), -1)
                    cv2.circle(canvas, (x1 + cell_size // 2, y1 + cell_size // 2), cell_size // 4, (0, 0, 0), -1)
                else:
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (215, 215, 215), -1)
                    if val > 0:
                        cv2.putText(
                            canvas,
                            str(val),
                            (x1 + cell_size // 3, y1 + int(cell_size * 0.72)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            NUM_COLORS.get(val, (0, 0, 0)),
                            2,
                        )
            else:
                p = float(np.clip(mine_probs[r, c], 0.0, 1.0))
                b = 40
                g = int(190 * (1.0 - p))
                red = int(220 * p)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (b, g, red), -1)

                if env.game_over and env.board[r, c] == -1:
                    cv2.circle(canvas, (x1 + cell_size // 2, y1 + cell_size // 2), cell_size // 5, (255, 255, 255), -1)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), (70, 70, 70), 1)

            if next_move == (r, c):
                cv2.rectangle(canvas, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (255, 255, 0), 3)

    cv2.putText(canvas, status_text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return canvas


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MinesweeperCNN(in_channels=12, hidden_channels=64).to(device)
    model.load_state_dict(torch.load("minesweeper_cnn_v3.pth", map_location=device))
    model.eval()

    # Standard Expert (16x30, 99 mines) - or try (25, 25), mines=125
    env = Mine_sweeper(map_size=(16, 16), mines=50)
    win_name = "Minesweeper CNN v3 (39% Expert) - Space: Pause | N: Next Step | Q: Quit"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    STEP_DELAY_MS = 400
    paused = False

    while True:
        _, done = env.reset()
        step_num = 0
        while not done:
            step_num += 1
            r, c, risk, probs = choose_best_move_escape(model, env, device)
            img = render_board(
                env,
                probs,
                next_move=(r, c),
                status_text=f"Step {step_num} | Click ({r},{c}) | Risk: {risk * 100:.1f}% {'[PAUSED]' if paused else ''}",
            )
            cv2.imshow(win_name, img)

            while True:
                wait_ms = 0 if paused else STEP_DELAY_MS
                key = cv2.waitKey(wait_ms) & 0xFF
                if key == ord("q") or key == 27:
                    cv2.destroyAllWindows()
                    raise SystemExit
                elif key == ord(" "):
                    paused = not paused
                    img_p = render_board(
                        env,
                        probs,
                        next_move=(r, c),
                        status_text=f"Step {step_num} | Click ({r},{c}) | Risk: {risk * 100:.1f}% {'[PAUSED]' if paused else ''}",
                    )
                    cv2.imshow(win_name, img_p)
                elif key == ord("n") or not paused:
                    break

            _, _, done, won = env.step(r, c)

        _, _, _, probs = (
            choose_best_move_escape(model, env, device)
            if not won
            else (0, 0, 0, np.zeros((env.map_size_r, env.map_size_c)))
        )
        end_img = render_board(
            env,
            probs,
            status_text=f"{'EXPERT WON!' if won else 'HIT MINE'} in {step_num} steps (Next game in 3s...)",
        )
        cv2.imshow(win_name, end_img)
        if (cv2.waitKey(3000) & 0xFF) in (ord("q"), 27):
            break

    cv2.destroyAllWindows()
