# Minesweeper Solver: Final Presentation Framework

戴佳文，齐奕婷，王安瑞

---

## 1. Introduction
- ​**Project Motivation**​  
  - Minesweeper as a NP-complete problem  
  - Challenges: Partial observability, decision-making under uncertainty  
- ​**Objective**​  
  - Compare multiple AI approaches to solve Minesweeper  
  - Hybrid methods for improved performance  

---

## 2. Implemented Methods

baseline: random selection(does not perform any inference)

---

### logic-based solver
- **Basic Structure**:
  - `class Sentence()` : mine_cnt in a set of cells
  - `known_mines()` : if #_of_cells = mine_cnt, return all of the cells
- **Basic Methods**:
  - `make_safe_move()`: Chooses a known safe cell
  - `make_flag()`: Marks a confirmed mine
  - `make_SmartRandom_move()`: Randomly select a cell that has not been inferred to be a mine
  - `add_knowledge()`: Updates the knowledge base & logical reasoning

- **Variant Strategies**:
  ```python
  "logicRevealOnly": Safe cell → Random safe cell
  "logicRevealFirst": Safe cell → Mark mine → Random safe cell
  "logicFlagFirst": Mark mine → Safe cell → Random safe cell
  "logicRevealFlag": Dynamically prioritizes uncovering or marking based on remaining mines
  ```
---

### Sample methods
- it is hard to enumerate all possible states. Complexity: $ O(2^n) $
- sample: we generate a large number of possible mine configurations(If a configuration violates any constraint, it is rejected) and calculate the probability of mines in each cell

---

### constraint programming combined with probabilistic method
- assume mines are uniformly distributed over unrevealed squares
- identify known safe or mine squares first
- Partitioning strategy  
- Models the problem as a constraint satisfaction problem
- Key Steps:
```python
1. _components(): Identifies independent regions
2. _get_areas(): Divides constrained regions
3. _count_models(): Calculates the number of valid solutions
4. _combine_components(): Merges probability results
```

---

### DQN
- State representation: 9×9 board → `(9, 9, 1)` tensor

| Cell Type       | Raw Value | Normalized Value | Description         |
| --------------- | --------- | ---------------- | ------------------- |
| Unrevealed      | 'U'       | -0.125           | Hidden cells        |
| Empty (0)       | 0         | 0.0              | No adjacent mines   |
| Number (1-8)    | 1-8       | 0.125-1.0        | Adjacent mine count |
| Mine (revealed) | 'B'       | -0.25            | Exploded mine       |

---

- Pure Convolutional Design
  - Translation Invariance and local pattern
  - 3x3 kernel
- Exploration rate(ε) decays with time

---

### Hybrid approach: logic + DQN

| Feature                 | Pure DQN Method                                     | Hybrid Logic-DQN Method                                                                                                                               |
|-------------------------|-----------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|
| **System Overview** | Relies solely on the DQN for decision-making. | Operates on a hierarchical decision-making principle where Logic AI is consulted first, and DQN serves as a fallback.                           |
| **Primary Components** | - Deep Q-Network (DQN)                     | - Enhanced Logic AI (Primary Decision Maker) <br>  - Safe Move Detection <br>  - Constraint Programming (CP) <br>  - Bayesian Probability Inference <br>  - Smart Random Selection <br> - Enhanced DQN (Secondary Decision Maker) |
| **Decision Flow** | Action is chosen based on Q-values from the DQN. | 1. Logic AI attempts safe move. <br> 2. Logic AI attempts probability-based move (weighted). <br> 3. Enhanced DQN selects action as fallback. |

---

| Feature                 | Pure DQN Method                                     | Hybrid Logic-DQN Method                                                                                                                               |
|-------------------------|-----------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|
| **State Representation**| Single-channel 2D grid.                     | 5-channel enhanced state.                                                                                                                      |
| **State Channels** | - Channel 0: Base Game State (Unrevealed, Empty, Number, Mine) | - Channel 0: Base Game State <br> - Channel 1: Known Mines (from Logic AI) <br> - Channel 2: Known Safes (from Logic AI) <br> - Channel 3: Uncertainty Map <br> - Channel 4: Probability Map (from Logic AI) |

---

| Feature                 | Pure DQN Method                                     | Hybrid Logic-DQN Method                                                                                                                               |
|-------------------------|-----------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Network Architecture**| Single stream of convolutional layers.     | Dual-stream processing for base state and logic features.                                                                                      |
| **Base State Stream** | 7 Conv2D layers (64 filters, 3x3 kernel) followed by an output Conv2D layer and Flatten. | 7 Conv2D layers (64 filters, 3x3 kernel) for base state (Channel 0).                                                                           |
| **Logic Features Stream**| N/A                                                 | 3 Conv2D layers (32 filters, 3x3 kernel) for logic features (Channels 1-4).                                                                    |
| **Feature Fusion** | N/A                                                 | Base stream and logic stream outputs are concatenated and then processed by a final Conv2D layer.                                             |

---


## 3. Experimental Setup
- ​**Evaluation Metrics**​  
  - Win rate | Avg. moves
- ​**Test Configurations**​  
  - Board sizes: 9×9 (Beginner), 16×16 (Intermediate), 30×16 (Expert)  
  - Mine numbers: 10,40,99

---

## 4. Results & Analysis 

### Board Size: 6×6 (4 mines)
| Strategy         | Win Rate     | Reveal Win % | Flag Win % | Steps on Win | Steps % (Win) | Steps on Fail | Steps % (Fail) | Steps (Total) | Steps % (Total) | Avg Time  |
|------------------|--------------|--------------|------------|--------------|---------------|---------------|----------------|---------------|-----------------|-----------|
| Random           | 0.00%        | 0.00%        | 0.00%      | 0            | 0.00%         | 7.3           | 20.17%         | 7.3           | 20.17%          | 0.00s     |
| Logicrevealonly  | 65.82%       | 65.82%       | 0.00%      | 32           | 88.89%        | 9.2           | 25.53%         | 24.2          | 67.23%          | 0.00s     |
| Logicrevealfirst | 66.78%       | **66.64%** | 0.14%      | **32.3** | **89.61%** | **9.3** | **25.93%** | **24.6** | **68.46%** | 0.00s     |
| Logicflagfirst   | 66.18%       | 0.38%        | 65.80%     | 27.1         | 75.33%        | 8.8           | 24.42%         | 20.9          | 58.11%          | 0.00s     |
| Logicrevealflag  | 66.62%       | 3.72%        | 62.90%     | 27.1         | 75.36%        | 8.8           | 24.55%         | 21            | 58.40%          | 0.00s     |
| Cp_prob          | 80.44%       | 4.70%        | **75.74%** | 27           | 75.04%        | 2.9           | 7.96%          | 22.3          | 61.92%          | 0.00s     |
| Sampled_prob     | 78.00%       | 9.00%        | 69.00%     | 27.2         | 75.68%        | 6.5           | 18.18%         | 22.7          | 63.03%          | **1.80s** |
| Hybrid Method    | **80.90%** |        |      |           |         |            |          | 7.5           | 20.83%          |      |

---

### Board Size: 9×9 (10 mines)
| Strategy         | Win Rate   | Reveal Win %   | Flag Win %   | Steps on Win | Steps % (Win)   | Steps on Fail   | Steps % (Fail)   | Steps (Total)   | Steps % (Total)   | Avg Time   |
|------------------|------------|----------------|--------------|--------------|-----------------|-----------------|------------------|-----------------|-------------------|------------|
| Random           | 0.00%      | 0.00%          | 0.00%        | 0            | 0.00%           | 7.4             | 9.18%            | 7.4             | 9.18%             | 0.00s      |
| Logicrevealonly  | 59.60%     | 59.60%         | 0.00%        | 71           | 87.65%          | 17.7            | 21.85%           | 49.5            | 61.07%            | 0.00s      |
| Logicrevealfirst | 60.04%     | **59.64%** | 0.40%        | **72.3** | **89.29%** | **20.9** | **25.80%** | 51.8            | 63.92%            | 0.00s      |
| Logicflagfirst   | 59.78%     | 0.92%          | 58.86%       | 69.3         | 85.50%          | 19.9            | 24.63%           | 49.4            | 61.02%            | 0.00s      |
| Logicrevealflag  | 58.88%     | 3.52%          | 55.36%       | 69.1         | 85.27%          | 20.1            | 24.77%           | 48.9            | 60.39%            | 0.00s      |
| Cp_prob          | 73.74% | 5.12%          | **68.62%** | 69.6         | 85.98%          | 8               | 9.90%            | **53.5** | **66.00%** | 0.00s      |
| Sampled_prob     | 67.00%     | 5.00%          | 62.00%       | 71           | 87.69%          | 10.7            | 13.21%           | 51.1            | 63.11%            | **1.42s** |
| DQN         | 34.9%      |                |              |              |                 |                 |                  | 11.4            | 14.1%             |            |
| Hybrid Method        | **74.9%**      |                |              |              |                 |                 |                  | 16.4            | 25.63%             |            |

---
### Board Size: 16×16 (40 mines)

| Strategy         | Win Rate   | Reveal Win %   | Flag Win %   | Steps on Win | Steps % (Win)   | Steps on Fail   | Steps % (Fail)   | Steps (Total)   | Steps % (Total)   | Avg Time   |
|------------------|------------|----------------|--------------|--------------|-----------------|-----------------|------------------|-----------------|-------------------|------------|
| Random           | 0.00%      | 0.00%          | 0.00%        | 0            | 0.00%           | 6.3             | 2.46%            | 6.3             | 2.46%             | 0.00s      |
| Logicrevealonly  | 29.52%     | 29.52%         | 0.00%        | 216          | 84.38%          | 70              | 27.33%           | 113.1           | 44.17%            | 0.00s      |
| Logicrevealfirst | 29.70%     | 29.02%         | 0.68%        | 232.2       | 90.53%          | **79.9** | **31.23%** | 125             | 48.84%            | 0.00s      |
| Logicflagfirst   | 30.12%     | 1.56%          | 28.56%       | 242.8       | 95.12%          | 78.1            | 30.50%           | 127.9           | 49.97%            | 0.00s      |
| Logicrevealflag  | 29.88%     | 5.28%          | 24.60%       | 243          | 94.92%          | 79.6            | 31.11%           | 128.4           | 50.17%            | 0.00s      |
| Logicrevealflag2  |      |           |        | 216.5          |         |            |           |           |            |      |
| Cp_prob          | **58.28%** | **10.80%** | **47.48%** | 244.2        | 95.38%          | 45.6            | 17.81%           | **161.3** | **63.02%** | 0.01s      |
| Sampled_prob     | 31.00%     | 5.00%          | 26.00%       | **244.9** | **95.68%** | 40.5            | 15.83%           | 103.9           | 40.58%            | **2.79s** |

---

### Board Size: 16×30 (99 mines)

| Strategy         | Win Rate   | Reveal Win %   | Flag Win %   | Steps on Win | Steps % (Win)   | Steps on Fail   | Steps % (Fail)   | Steps (Total)   | Steps % (Total)   | Avg Time   |
|------------------|------------|----------------|--------------|--------------|-----------------|-----------------|------------------|-----------------|-------------------|------------|
| Random           | 0.00%      | 0.00%          | 0.00%        | 0            | 0.00%           | 4.8             | 1.01%            | 4.8             | 1.01%             | 0.00s      |
| Logicrevealonly  | 0.70%      | 0.70%          | 0.00%        | 381          | 79.38%          | 65.6            | 13.66%           | 67.8            | 14.12%            | 0.00s      |
| Logicrevealfirst | 0.68%      | 0.64%          | 0.04%        | 465.7        | 97.02%          | 79.9            | 16.64%           | 82.5            | 17.19%            | 0.00s      |
| Logicflagfirst   | **0.74%** | 0.12%          | **0.62%** | **476.8** | **99.34%** | 79.7            | 16.61%           | 82.7            | 17.23%            | 0.00s      |
| Logicrevealflag  | 0.58%      | 0.22%          | 0.36%        | 473          | 98.55%          | **82.5** | **17.18%** | 84.7            | 17.65%            | 0.00s      |
| Cp_prob          | **26.00%** | **11.98%** | **14.02%** | 475          | 98.97%          | **142.8** | **29.74%** | **229.2** | **47.74%** | 0.08s      |
| Sampled_prob     | 0.00%      | 0.00%          | 0.00%        | 0            | 0.00%           | 64.1            | 13.35%           | 64.1            | 13.35%            | **5.77s** |

---

## 5. Contributions​
- The common methods for solving mine-sweeper were reproduced.
- Implement some small tricks on logic method.
- Achieve hybrid DQN.  


