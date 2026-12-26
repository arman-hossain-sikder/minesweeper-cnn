# Minesweeper CNN (PyTorch)

A size-invariant, 8-layer **Fully Convolutional Network (FCN)** trained via supervised learning in PyTorch to solve Minesweeper across **Beginner (`9×9`)**, **Intermediate (`16×16`)**, and **Expert (`16×30`)** boards with zero hardcoded game rules.

## Benchmark Results (100-Game Evaluation)

| Architecture / Setup | Beginner (`9×9`, 10) | Intermediate (`16×16`, 40) | Expert (`16×30`, 99) |
| :--- | :---: | :---: | :---: |
| Baseline 5×5 Patch FNN *(prior experiment)* | 87.0% | — | — |
| 9-Channel CNN (`LeakyReLU`, Frontier-Only) | 94.0% | 75.0% | 26.0% |
| 12-Channel CNN (`ReLU`, Frontier-Only) | 95.0% | 85.0% | 32.0% |
| **12-Channel CNN (`ReLU` + Non-Frontier Escape)** | **99.0%** | **85.0%** | **39.0%** |

## How It Works

* **12-Channel Spatial Representation `(12, H, W)`:** Encodes the full board into 12 stacked binary masks—unrevealed cells (`Ch 0`), one-hot revealed numbers `1–8` (`Ch 1–8`), revealed empty `0`s (`Ch 9`), an in-bounds board mask (`Ch 10`), and global remaining mine density (`Ch 11`).
* **Purely Convolutional Architecture:** Uses eight `3×3` convolutional layers (`padding=1`, `64` hidden channels, `17×17` receptive field) followed by a `1×1` convolutional decision head—allowing the exact same weights to generalize across any board height and width without `Linear` layers.
* **8-Way Dihedral Symmetry:** Trained with random `90°` rotations and horizontal flips, and evaluated by averaging predictions across all 8 symmetry orientations in batched forward passes.
* **Non-Frontier Trap Escape:** Evaluates every hidden tile (`~mask`) rather than locking onto frontier cells, letting the agent escape unavoidable `50/50` frontier coin-flips by opening safer unrevealed regions.

## Project Structure

* `mine_sweeper.py` — Vectorized Minesweeper environment using `scipy.signal.convolve2d` and `binary_dilation`.
* `agent.py` — `MinesweeperCNN` model, multi-scale dataset generator, frontier-weighted BCE training loop, and batched evaluation.
* `gui_watch.py` — Live OpenCV visualizer rendering real-time green-to-red mine probability heatmaps (`Space` to pause, `N` to step, `Q` to quit).
* `minesweeper_cnn_v3.pth` — Pre-trained model weights (`99% / 85% / 39%`).

## Quick Start

```bash
pip install torch numpy scipy opencv-python
python gui_watch.py
```
