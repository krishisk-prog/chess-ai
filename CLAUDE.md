# Chess AI: Beginner-to-Expert Learning Engine

## Project Overview
A chess AI that starts as a beginner (knows only piece movement, piece values, check/checkmate/draw) and learns to become an expert over multiple games via TDLeaf(lambda) reinforcement learning.

## Tech Stack
- **Language**: Python 3.10+
- **Chess logic**: python-chess
- **Neural network**: PyTorch (CUDA)
- **Expert opponent**: Stockfish (auto-installed via `stockfish` PyPI package)
- **Web UI**: Flask + chessboard.js + chess.js
- **Plotting**: matplotlib

## Architecture
- **Evaluation**: Blended hand-crafted (material + piece-square tables) + CNN value network (5 conv layers, ~1.2M params)
- **Search**: Minimax with alpha-beta pruning + quiescence search
- **Learning**: TDLeaf(lambda) from game results + imitation learning from opponent moves
- **Blend weight** gradually shifts from 100% hand-crafted to 100% neural as the AI improves

## Project Structure
```
chess-ai/
├── config.py              # All tunable constants (search depth, hyperparameters, paths)
├── main.py                # CLI: train / play / stats
├── engine/                # Chess engine (eval, search, move ordering)
├── learning/              # Neural network, TDLeaf trainer, experience buffer, Elo tracker
├── modes/                 # Automated (vs Stockfish) and manual (web UI) modes
├── web/                   # Flask templates + static assets (JS, CSS)
├── models/                # Saved model checkpoints (gitignored)
├── data/                  # PGN games + training log (gitignored)
└── tests/                 # pytest test suite
```

## Key Commands
```bash
pip install -r requirements.txt        # Install dependencies
python main.py train --games 100       # Train against Stockfish
python main.py train --games 200 --resume  # Resume training
python main.py play --port 5000        # Play in browser at localhost:5000
python main.py stats                   # Show training progress
pytest tests/                          # Run test suite
```

## Documentation Rules
- **Every action must be documented** — all changes, decisions, and rationale should be recorded
- **Documentation and plan files must be < 500 lines** to keep context manageable
- When a file exceeds 500 lines, split it into multiple files with the original containing links to the subsection files
- **All plans must be saved in `.claude/plans/`** in the project folder, with meaningful names that reflect the plan's purpose (e.g., `ai_chess_learner_plan.md`, not `plan1.md`)

## Conventions
- All evaluations are in **centipawns** from the side-to-move's perspective
- Neural network outputs are in **[-1, 1]** (tanh), scaled to centipawns when blended
- Board tensors are **12x8x8** (6 piece types x 2 colors, binary planes)
- Config constants live in `config.py` — do not hardcode values elsewhere
- Games are saved as PGN files in `data/games/`
- Model checkpoints are saved as `.pt` files in `models/`

## Runtime Artifacts (gitignored)
- `models/` — PyTorch checkpoints
- `data/games/` — PGN files from training/play
- `data/training_log.json` — Elo history

## Plan
See `.claude/plans/ai_chess_learner_plan.md` for the full implementation plan.
