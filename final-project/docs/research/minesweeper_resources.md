Here are several open-source code repositories and resources related to using AI methods to solve Minesweeper, categorized by the approaches they often use:

**1. Constraint Satisfaction Problems (CSP) & Logic-Based Solvers:**

* These solvers typically represent the Minesweeper grid state as a set of logical constraints (e.g., "the sum of mines in the neighbours of cell (x,y) must equal the number revealed in cell (x,y)") and use inference to deduce safe or mined cells.
* **`JohnnyDeuss/minesweeper-solver`**: (Python) This solver uses constraint programming combined with probabilistic methods to find the exact probability of a square containing a mine. It divides the boundary into components and areas for efficiency.
    * URL: `https://github.com/JohnnyDeuss/minesweeper-solver`
* **`SavinRazvan/minesweeper`**: (Python/Jupyter Notebook) Implements an AI using propositional logic and knowledge-based inference. It uses `Sentence` objects to represent logical statements about cell sets and mine counts.
    * URL: `https://github.com/SavinRazvan/minesweeper`
* **`zschreib1/minesweeper-ai`**: (Python) Developed as part of Harvard's CS50 AI course, this also uses propositional logic and knowledge representation to infer moves. It clearly separates game logic (`minesweeper.py`) from the GUI (`runner.py`).
    * URL: `https://github.com/zschreib1/minesweeper-ai`
* **`MoosaSaadat/minesweeper`**: (Python) Another CS50 AI project using propositional logic and inference. It includes features like AI auto-play and visualizing the AI's inferences.
    * URL: `https://github.com/MoosaSaadat/minesweeper`
* **`reaganmcf/MineSweeper`**: (Python/Pygame) Implements logic-based agents with varying levels of sophistication (basic, advanced, etc.) to solve the game.
    * URL: `https://github.com/reaganmcf/MineSweeper`
* **`luckytoilet/MSolver`**: (Java) This project, detailed in a blog post, uses heuristics, probability, and specific endgame tricks alongside basic logical deduction.
    * Blog Post: `https://luckytoilet.wordpress.com/2012/12/23/2125/`
    * URL: `https://github.com/luckytoilet/MSolver`

**2. Reinforcement Learning (RL) & Neural Networks:**

* These approaches often train an agent to learn a policy (which move to make) based on the current board state, typically using rewards for safe moves and penalties for hitting mines.
* **`sdlee94/Minesweeper-AI-Reinforcement-Learning`**: (Python, likely uses ML libraries like TensorFlow/Keras) Implements a Deep Q-Learning Network (DQN) to train an agent to play Minesweeper. Adapts concepts from reinforcement learning tutorials.
    * URL: `https://github.com/sdlee94/Minesweeper-AI-Reinforcement-Learning`
* **arXiv:2105.04120 - Fast constraint satisfaction problem and learning-based algorithm for solving Minesweeper**: This paper discusses combining CSP with machine learning (MDP, classification models, deep Q-learning) for solving Minesweeper. While not a direct code link, it describes relevant algorithms.
    * URL: `https://arxiv.org/abs/2105.04120`
* **arXiv:2212.10446 - Neural Network Learner for Minesweeper**: This paper proposes and evaluates different neural network architectures for solving Minesweeper, comparing them to deterministic CSP solvers.
    * URL: `https://arxiv.org/pdf/2212.10446`

**3. Multi-Strategy Agents & Probabilistic Solvers:**

* These often combine basic deterministic logic with probabilistic reasoning or heuristics for situations where logic alone isn't sufficient (guessing is required).
* **`alchucam/MinesweeperAI`**: (Python) Uses a three-phase approach: basic BFS for obvious moves, assumption/propagation using Minimum Remaining Values (MRV) heuristic, and finally, probabilistic guessing based on mine density in unresolved areas.
    * URL: `https://github.com/alchucam/MinesweeperAI`
* **`mame/minesweeper-spoiled-by-ai`**: (JavaScript/Web) A semi-automatic solver that handles the logical deductions locally, leaving the "luck" part (guessing) to the human player. Highlights the difference between solvable states and those requiring guessing.
    * URL: `https://github.com/mame/minesweeper-spoiled-by-ai`

**4. Tutorials and Basic Algorithms:**

* **GeeksforGeeks - Minesweeper Solver**: Provides explanations and code snippets (C++, Java, Python) for basic Minesweeper solving logic, primarily focusing on identifying guaranteed safe cells or mines based on neighbouring numbers.
    * URL: `https://www.geeksforgeeks.org/minesweeper-solver/`
* **Stack Overflow - Minesweeper solving algorithm**: Discusses various algorithmic approaches, including basic counting, probability, and the subset rule.
    * URL: `https://stackoverflow.com/questions/1738128/minesweeper-solving-algorithm`

When exploring these repositories, look at their README files for instructions on setup, usage, and details about the specific AI algorithms implemented. Many are associated with educational projects (like CS50 AI) and provide good explanations of the underlying logic.