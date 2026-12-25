---
marp: true
theme: uncover
size: 16:9
paginate: true
style: |
  /* Target the slide container directly */
  section {
    font-family: 'Arial', sans-serif;
    font-size: 32px;
    padding: 60px;
  }

  /* Chinese specific text can be targeted with a class */
  .chinese {
    font-family: 'Song', 'STSong', 'NSimSun', serif;
  }

  /* Style Headings */
  h1, h2, h3 {
    text-align: center;
    margin-bottom: 10px;
  }

  h1 {
    font-size: 2.5em; /* Make H1 larger */
  }

  /* Style Paragraphs */
  p {
    line-height: 1.5;
    text-align: left;
  }

  /* Style Links */
  a {
    color: #ffeb3b; /* Yellow links */
  }

  /* Style Code Blocks */
  pre {
    background-color: #333;
    border-radius: 5px;
    padding: 1em;
  }
  code {
    color: #f8f8f2; /* Light code text */
    font-family: 'Courier New', monospace;
  }

  /* Style Lists */
  ul {
    list-style-type: square; /* Change bullet style */
  }

  /* Style Images */
  .slide-image {
    max-width: 100%;
    height: auto;
    display: block;
    margin: 20px auto;
    border-radius: 8px;
    box-shadow: 0 4px 8px rgba(0,0,0,0.1);
  }

  .small-image {
    max-width: 97%;
    height: auto;
    display: block;
    margin: 15px auto;
  }

  /* Compact Table Styling */
  table {
    font-size: 1em;
    margin: 8px auto;
    border-collapse: collapse;
    width: 100%;
    line-height: 1.2;
  }
  
  th, td {
    padding: 3px 5px;
    border: 1px solid #ddd;
    text-align: center;
  }
  
  th {
    background-color: #f5f5f5;
    font-weight: bold;
    font-size: 1em;
  }
  
  td:first-child, th:first-child {
    text-align: left;
    font-weight: bold;
    min-width: 100px;
  }

---
## Minesweeper Solver

<div style="text-align: center;" class="chinese">
  <strong>戴佳文 齐奕婷 王安瑞</strong>
</div>
<br>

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

---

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
| **Approach** | Uses only deep learning for all decisions | Uses rule-based logic first, then deep learning as backup |
| **Main Components** | Deep Q-Network only | Logic AI + Enhanced DQN |
| **How It Works** | DQN chooses actions based on learned patterns | 1. Try safe logical move <br> 2.Probability-based move <br> 3.Use DQN if needed |

---

| Feature                 | Pure DQN Method                                     | Hybrid Logic-DQN Method                                                                                                                               |
|-------------------------|-----------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|
| **State Input**| Single game board | Game board + logic information |
| **Input Channels** | 1 channel: board state only | 5 channels: board + mines + safe cells + uncertainty + probabilities |

---

| Feature                 | Pure DQN Method                                     | Hybrid Logic-DQN Method                                                                                                                               |
|-------------------------|-----------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Network Design**| One processing stream | Two separate processing streams |
| **Processing** | 7 layers for board analysis | Board stream (7 layers) + Logic stream (3 layers) |
| **Output** | Direct decision from board analysis | Combined decision from both streams |

---


## 3. Experimental Setup
- ​**Evaluation Metrics**​  
  - Win rate | Avg. moves
- ​**Test Configurations**​  
  - Board sizes: 9×9 (Beginner), 16×16 (Intermediate), 30×16 (Expert)  
  - Mine numbers: 10,40,99

---

### 4. Results & Analysis 
#### Board Size: 6×6 (4 mines)

<div align="center">
  <img src="6.png" alt="Results for 6×6 board with 4 mines" class="small-image">
</div>

---

### Board Size: 9×9 (10 mines)

<div align="center">
  <img src="9.png" alt="Results for 9×9 board with 10 mines" class="small-image">
</div>

---
### Board Size: 16×16 (40 mines)

<div align="center">
  <img src="16.png" alt="Results for 16×16 board with 40 mines" class="small-image">
</div>

---

### Board Size: 16×30 (99 mines)

<div align="center">
  <img src="16_2.png" alt="Results for 16×30 board with 99 mines" class="small-image">
</div>

---

## 5. Contributions​
- The common methods for solving mine-sweeper were reproduced.
- Implement some small tricks on logic method.
- Achieve hybrid DQN.  


