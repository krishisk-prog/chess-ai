# Chess AI: Beginner-to-Expert Learning Engine

## Context

Build a chess AI that starts with only beginner-level knowledge (piece movement, piece values, check/checkmate/draw) and progressively learns to play at expert level through game experience. The AI operates in two modes:

1. **Automated mode** — plays against Stockfish (auto-installed), learns from both its own and opponent's moves, and from game results
2. **Manual mode** — plays against a human via a web browser UI, and learns from those games too

**Tech stack**: Python, PyTorch (CUDA), python-chess, Stockfish, Flask + chessboard.js

---

## Architecture Overview

The learning system is built around **TDLeaf(lambda)** — a temporal difference learning algorithm designed for game-tree search. This is the same approach KnightCap used to go from 1650 to 2150 Elo in just 308 games. It integrates naturally with minimax search and works incrementally (learns after every game).

**Core idea**: The AI starts with a hand-crafted "beginner" evaluation (material + piece-square tables). A neural network is trained alongside it via TDLeaf(lambda). A blend weight gradually shifts from 100% hand-crafted to 100% neural as the network improves.

```
Board State → [Board Encoding (12x8x8)] → [CNN Value Network] → evaluation score
                                                    ↕
                                           [Blended with hand-crafted eval]
                                                    ↓
                                         [Alpha-Beta Search (depth 3-6)]
                                                    ↓
                                              Best Move Selected
                                                    ↓
                                         [TDLeaf(λ) updates network after game]
```

**Learning from opponent moves**: When Stockfish makes a move, we record the position and Stockfish's evaluation. These (position, evaluation) pairs are used as a supervised signal to train the value network alongside TDLeaf — satisfying the requirement to learn from the opponent's moves.

---

## Project Structure

```
chess-ai/
├── requirements.txt
├── config.py                        # All tunable constants
├── main.py                          # CLI entry point (train / play / stats)
├── engine/
│   ├── __init__.py
│   ├── board_utils.py               # Board → tensor encoding, game phase detection
│   ├── evaluation.py                # Hand-crafted beginner eval (material + PST)
│   ├── move_ordering.py             # MVV-LVA move ordering for alpha-beta
│   ├── search.py                    # Minimax + alpha-beta + quiescence search
│   └── player.py                    # ChessAI class (ties eval + search together)
├── learning/
│   ├── __init__.py
│   ├── neural_eval.py               # PyTorch CNN value network + BlendedEvaluation
│   ├── td_leaf.py                   # TDLeaf(λ) training algorithm
│   ├── experience.py                # Game storage (PGN) + replay buffer
│   ├── trainer.py                   # Training orchestrator + progress plotting
│   └── elo_tracker.py               # Elo estimation from game results
├── modes/
│   ├── __init__.py
│   ├── automated.py                 # AI vs Stockfish training loop
│   └── web_server.py                # Flask server for human vs AI
├── web/
│   ├── templates/
│   │   └── index.html               # Game page with chessboard.js
│   └── static/
│       ├── css/style.css
│       └── js/game.js               # Frontend: drag-drop, API calls, eval display
├── models/                          # Saved checkpoints (generated at runtime)
├── data/
│   ├── games/                       # PGN files (generated at runtime)
│   └── training_log.json            # Elo history (generated at runtime)
└── tests/
    ├── test_evaluation.py
    ├── test_search.py
    ├── test_neural_eval.py
    ├── test_td_leaf.py
    └── test_web_server.py
```

---

## Phase 1: Core Chess Engine (The "Beginner" AI)

**Goal**: A functional engine that plays at beginner level using only the specified knowledge.

### 1.1 — Project setup
- `requirements.txt`: python-chess, torch, flask, flask-cors, stockfish (PyPI package — bundles the binary), matplotlib, numpy, pytest
- `config.py`: Central config for search depth, piece values, TDLeaf hyperparameters, neural network sizes, paths, Stockfish settings

### 1.2 — `engine/board_utils.py`
- `board_to_tensor(board)` → 12x8x8 float tensor (6 piece types x 2 colors, binary planes)
- `board_to_feature_vector(board)` → flattened 768-dim vector (NNUE-style, for Phase 2)
- `get_game_phase(board)` → float 0.0–1.0 based on remaining material (for king table selection)

### 1.3 — `engine/evaluation.py`
- **Material counting**: Pawn=100, Knight=320, Bishop=330, Rook=500, Queen=900, King=20000 (centipawns)
- **Piece-square tables**: From Tomasz Michniewski's Simplified Evaluation Function (published on chessprogramming.org). Gives positional bonuses (knights in center, pawns advancing, king safety)
- `evaluate(board)` → centipawn score from side-to-move's perspective
- Handles checkmate (return -30000), stalemate/draw (return 0)

### 1.4 — `engine/move_ordering.py`
- `order_moves(board, moves, captures_only=False)` → sorted move list
- MVV-LVA ordering (Most Valuable Victim, Least Valuable Attacker) for captures
- Promotions and checks prioritized
- Critical for alpha-beta efficiency — good ordering effectively doubles search depth

### 1.5 — `engine/search.py`
- `AlphaBetaSearch` class with configurable eval function and depth
- Iterative deepening (search depth 1, 2, ... up to max)
- Negamax alpha-beta with principal variation tracking (PV is essential — TDLeaf trains on PV leaf positions)
- Quiescence search: extends capture-only lines beyond the main depth to avoid the horizon effect
- Returns `SearchResult(move, score, pv, nodes_searched)`

### 1.6 — `engine/player.py`
- `ChessAI` class: combines evaluation function + search
- `select_move(board)` → best move
- `update_eval_fn(fn)` → swap evaluation function (used when blending in neural network)

---

## Phase 2: Learning Infrastructure

**Goal**: Neural network + TDLeaf(lambda) so the AI can learn from games.

### 2.1 — `learning/neural_eval.py`

**ChessValueNetwork** (PyTorch, CUDA-enabled):
- Input: 12x8x8 binary tensor
- 5 convolutional layers: 12→32→64→128→128→128 channels, 3x3 kernels, padding=1, BatchNorm + ReLU after each
  - Layers 1-2: Feature extraction (low-level piece patterns)
  - Layers 3-5: Higher-level positional understanding (piece interactions, pawn structure, king safety)
  - Deeper network captures more complex spatial relationships on the board
- Value head: flatten (128×8×8=8192) → FC 8192→512→128→1 → tanh
- Output: single scalar in [-1, 1] (win probability from White's perspective)
- `evaluate_board(board)` → float (flips sign for Black's turn)
- ~1.2M parameters (trainable on GPU in seconds per batch)

**BlendedEvaluation**:
- Combines hand-crafted eval and neural eval with a tunable blend weight
- `blend_weight=0.0` → 100% hand-crafted (beginner), `1.0` → 100% neural (learned)
- Weight increases by 0.001 per game played (configurable)
- Neural output scaled from [-1,1] to centipawn range for compatibility

### 2.2 — `learning/td_leaf.py`

**TDLeafTrainer** — the core learning algorithm:

1. During a game, at each AI move, minimax search produces a principal variation (PV)
2. The neural network evaluates the PV leaf position → this is the "backed-up" evaluation `r_t`
3. After the game ends, temporal differences are computed: `d_t = r_{t+1} - r_t`
4. The final game result (+1 win, -1 loss, 0 draw) is the terminal target
5. Lambda-weighted returns are computed backwards: `target_t = Σ λ^(j-t) × d_j`
6. Network weights updated via gradient of `Σ target_t × r_t`

Also includes `train_from_opponent_moves()`: supervised learning on (position, Stockfish_eval) pairs to learn from the expert's choices.

**Key hyperparameters** (from KnightCap paper): alpha=0.01, lambda=0.7, discount=1.0

### 2.3 — `learning/experience.py`
- `GameRecord` dataclass: positions, PV leaf positions, moves, result, opponent info
- `ExperienceBuffer`: FIFO buffer (100k positions) for experience replay
- Saves games as PGN files to `data/games/`
- `sample_positions(batch_size)` for replay training

### 2.4 — `learning/elo_tracker.py`
- Standard Elo formula: `E = 1/(1 + 10^((R_opp - R_ai)/400))`, `R_new = R + K(S - E)`
- K=32 for updates
- `should_increase_difficulty()`: returns True if win rate > 65% over last 20 games
- Saves history to `data/training_log.json`

---

## Phase 3: Automated Learning Mode

**Goal**: AI vs Stockfish training loop with progressive difficulty.

### 3.1 — `modes/automated.py`

**AutomatedTrainer** class — the main training loop:

```
For each game:
  1. Alternate AI color (White/Black) each game
  2. Play full game: AI uses alpha-beta search, Stockfish via UCI
  3. Record AI positions + PV leaf positions (for TDLeaf)
  4. Record Stockfish positions + evaluations (for imitation learning)
  5. After game: run TDLeaf(λ) weight update
  6. After game: run imitation learning on opponent positions
  7. Update Elo estimate
  8. If win rate > 65% over 20 games → increase Stockfish Elo by 50
  9. Increment blend weight (shift toward neural eval)
  10. Every 10 games: experience replay + save checkpoint
```

**Stockfish setup**: Uses the `stockfish` PyPI package (auto-installs binary). Starts at Elo 1320 (lowest), increments by 50 as AI improves. Uses `UCI_LimitStrength` + `UCI_Elo` for precise difficulty control.

### 3.2 — `learning/trainer.py`

**TrainingOrchestrator**: High-level wrapper with:
- `run_training_session(num_games)` — runs the full loop
- `plot_progress()` — matplotlib chart: Elo over time + rolling win rate
- `print_summary()` — current Elo, peak Elo, games played, Stockfish level

---

## Phase 4: Manual Learning Mode (Web UI)

**Goal**: Browser-based chess interface for human vs AI, with learning.

### 4.1 — `modes/web_server.py` (Flask)

API endpoints:
- `POST /api/new_game` — start game, choose AI color
- `POST /api/move` — submit human move, receive AI's response move
- `GET /api/evaluation` — get AI's current position evaluation + thinking info
- `GET /api/stats` — get AI learning statistics (Elo, games played)

After each completed game, runs the same TDLeaf(λ) learning as automated mode.
Saves model checkpoint every 5 games.

### 4.2 — `web/templates/index.html`

Layout:
- Chessboard (480px, chessboard.js with drag-and-drop)
- Info panel: status, evaluation bar, AI progress stats, move history
- Controls: "Play as White", "Play as Black", "Undo"

### 4.3 — `web/static/js/game.js`

Frontend logic:
- chessboard.js for board rendering + drag-and-drop
- chess.js for client-side move validation
- Fetch API to communicate with Flask backend
- Updates evaluation display and move history after each move

### 4.4 — `web/static/css/style.css`
- Clean layout: board left, info panel right
- Evaluation bar (gradient green/red)
- Move history scrollable list

---

## Phase 5: Advanced Learning (Future Upgrade Path)

Not in initial scope, but designed to be added later:

- **Policy network head**: Predict move probabilities (not just position value). Guides search toward promising moves instead of examining all legal moves.
- **MCTS**: Replace minimax with Monte Carlo Tree Search + PUCT formula. Uses policy network for exploration guidance and value network for leaf evaluation.
- **Self-play**: AI plays against older versions of itself (AlphaZero-style). No external engine needed.
- **Deeper residual network**: Scale from 5 conv layers to 10-20 residual blocks with skip connections for even stronger positional understanding.

---

## CLI Interface

```bash
# Automated training (AI vs Stockfish)
python main.py train --games 100

# Resume training from last checkpoint
python main.py train --games 200 --resume

# Play against AI in browser
python main.py play --port 5000
# Then open http://localhost:5000

# Show training progress
python main.py stats
```

---

## Build Order (file-by-file implementation sequence)

| Step | File | Test |
|------|------|------|
| 1 | `requirements.txt` | `pip install -r requirements.txt` |
| 2 | `config.py` | Import check |
| 3 | `engine/__init__.py` + `engine/board_utils.py` | Unit test tensor encoding |
| 4 | `engine/evaluation.py` | Test starting position ~0, mate = -30000, material advantage detected |
| 5 | `engine/move_ordering.py` | Test captures ordered before quiet moves |
| 6 | `engine/search.py` | Test finds mate-in-1, doesn't hang pieces |
| 7 | `engine/player.py` | Play a test game AI vs random to completion |
| 8 | `learning/neural_eval.py` | Test output in [-1,1], blended eval at weight=0 matches hand-crafted |
| 9 | `learning/td_leaf.py` | Test that network weights change after training on a game |
| 10 | `learning/experience.py` | Test game record save/load PGN |
| 11 | `learning/elo_tracker.py` | Test Elo updates, difficulty escalation |
| 12 | `modes/automated.py` | Run 5 games vs Stockfish, verify Elo tracking and checkpoint saving |
| 13 | `learning/trainer.py` | Run 20-game training batch, verify progress plot generated |
| 14 | `modes/web_server.py` + `web/` | Test new_game + move endpoints; open in browser and play a game |
| 15 | `main.py` | Test all CLI commands work |

---

## Verification Plan

1. **Phase 1**: Run `python -c "from engine.player import ChessAI; ..."` to play AI vs random moves — AI should win easily (captures pieces, avoids losing them)
2. **Phase 2**: Run TDLeaf training on 2 synthetic game positions, verify network params change
3. **Phase 3**: Run `python main.py train --games 20` — verify:
   - Games complete without errors
   - PGN files saved to `data/games/`
   - Checkpoint saved to `models/latest.pt`
   - Elo history in `data/training_log.json`
   - `python main.py stats` shows progress
4. **Phase 4**: Run `python main.py play`, open browser, play a full game — verify:
   - Board renders, drag-and-drop works
   - AI responds with legal moves
   - Evaluation bar updates
   - After game ends, model is updated
5. **End-to-end**: Train 100 games automated, then play manually — the AI should play noticeably better than at game 1
