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
    margin-bottom: 30px;
  }

  h1 {
    font-size: 2.5em; /* Make H1 larger */
  }

  /* Style Paragraphs */
  p {
    line-height: 1.6;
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
---

# Minesweeper

<div style="text-align: center;" class="chinese">
  <strong>戴佳文 齐奕婷 王安瑞</strong>
</div>
<br>

<img src="./img/minesweeper_first_page.png" width="600" />

---


<!-- _class: invert -->
## 1. Problem Background and Formulation

---

## Motivation for study

- **AI Challenge:** Requires decision-making under partial observability, integrating:
  - **Logical Deduction** (derived from numerical clues)
  - **Probabilistic Inference** (necessary when ambiguity requires guessing)

- **Theoretical Relevance:** The associated consistency problem is **NP-complete**

---

## Game Rules

- **Core Mechanism:**  
  The game is played on a grid $G$, where a subset of cells $c_{i,j}$ contain hidden mines, initially unknown to the agent.

<img src="./img/Minesweeper_9x9_example.png" />

---

- **Agent Actions:**  
  - `Reveal(c_{i,j})`: Uncover a hidden cell.
  - `Flag(c_{i,j})`: Mark $c_{i,j}$ as a suspected mine

- **Termination Conditions:**  
  - **Win:** All safe cells are revealed.  
  - **Loss:** A mine is revealed through `Reveal(c_{i,j})`.

<img src="./img/Minesweeper_9x9_example.png" />

---

## Game Setup

- **Grid Structure:**  
  A rectangular grid $G$ with width $W$ and height $H$.

- **Mine Distribution:**  
  A total of $M$ mines are placed uniformly at random across the $W \times H$ cells prior to the first move.

- **Project Objective:**
  Develop an AI agent that plays Minesweeper with the highest possible win rate across different difficulty levels.



---

<!-- _class: invert -->
## 2. Proposed Solution

---

### 1. Logic 
   - Identifies all guaranteed safe cells and mines based on current board state using constraint propagation and potentially derived rules.
   - Handles the deterministic part of the game rapidly.
---

### 2. Bayesian Network
   - **Nodes**: Each unknown tile is a random variable (mine or no mine).
   - **Known information**: After a tile is revealed, its number is known.
   - **Building the graph**: Each tile creates **conditional dependencies** with its 8 surrounding tiles.
   - **Inference**: Given the known numbers, use Bayesian inference to calculate the probability of each unopened tile containing a mine.
   - **Decision**: Choose the tile with the **lowest mine probability** to uncover.
---

### 3. Reinforcement Learning 
   - State: Features derived from the current ambiguous board state.
   - Action: Select which hidden cell to reveal.
   - Reward: positive reward for surviving the guess, punish for hitting a mine.
   - **RL Method:** We'll use Deep Q-Networks (DQN) to learn a policy `π(guess |state)` that selects the cell most likely to be safe, potentially learning better heuristics than simple probability alone.
---
### 4. Hybrid Approaches

---
<!-- _class: invert -->
## 3. Comparative Experiments 
---

**Experimental Design**  
   - **Baselines**  
     - Random play, greedy‐heuristic (lowest-probability), existing public solvers  
   - **Evaluation Metrics**  
     - Win rate, average moves, computation time  
   - **Variants**  
     - Board sizes: 8×8, 16×16, 30×16  
     - Difficulty levels: Beginner, Intermediate, Expert  
---

## 4. Expected Outcomes & Contributions 
<!-- _class: invert -->

---
- **Expected Outcomes**  
  - win‐rate improvement
  - Real-time inference speed  

- **Theoretical Contributions**  
  - Novel integration of multiple methods  
  - Compare performance of different approaches


