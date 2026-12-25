# **Artificial Intelligence Approaches for Solving Minesweeper: A Synthesis of Logical, Probabilistic, and Learning-Based Methods**

## **1\. Introduction**

### **1.1. Minesweeper: An Enduring AI Benchmark**

Minesweeper, a single-player computer game first released in 1992, presents players with a grid of covered squares, some concealing hidden mines.1 The objective is to uncover all squares that do not contain mines without detonating any hidden mines.1 Clicking on a safe square reveals a number indicating how many of its adjacent neighbors (including diagonals) contain mines.2 This simple ruleset gives rise to a game requiring a complex interplay of logical deduction, probabilistic reasoning, arithmetic, memory, and spatial reasoning based on the board state.1 Despite its apparent simplicity, playing Minesweeper optimally is a challenging task, with average human performance being far from perfect.4

Its characteristics make Minesweeper a compelling and enduring benchmark for Artificial Intelligence (AI) research.8 It serves as a canonical example of a problem involving sequential decision-making under uncertainty and with incomplete information.1 Agents must navigate the grid, making choices based on limited clues, mirroring challenges found in numerous real-world scenarios.1 The need to infer hidden states (mine locations) from partial observations makes it an ideal testbed for evaluating algorithms designed for probabilistic reasoning and planning.1

### **1.2. The Computational Complexity Landscape**

The inherent difficulty of Minesweeper is not merely anecdotal; it is formally grounded in computational complexity theory. Several key results highlight the game's computational hardness:

* **Consistency:** Determining whether a given partially revealed Minesweeper board configuration is consistent, meaning it could have arisen from some valid placement of mines in the hidden squares, is NP-complete.2  
* **Inference:** Determining whether a specific hidden square can be logically deduced to be safe or to contain a mine, given a consistent board configuration, is co-NP-complete.6  
* **Infinite Boards:** For Minesweeper played on an infinite grid, the consistency problem becomes Turing-complete.6  
* **Limited Moves:** A variant called "Minesweeper with Limited Moves," which asks if a player can win with probability p using at most k clicks, is PSPACE-complete, even when guaranteeing a win (p=1).2

These complexity results underscore that finding optimal strategies or even verifying board states is computationally intractable in the worst case.10 This inherent difficulty provides a strong theoretical justification for the exploration of sophisticated AI paradigms. Simple brute-force search or naive greedy strategies are insufficient for solving non-trivial Minesweeper instances. Consequently, researchers have turned to advanced techniques capable of handling combinatorial complexity, such as Constraint Satisfaction Problem (CSP) formulations and Propositional Logic (SAT) solvers, methods adept at managing uncertainty like Bayesian Networks, and adaptive approaches like Machine Learning and Reinforcement Learning to learn effective heuristics and policies directly from experience.12 The established hardness results motivate the necessity of these more powerful algorithmic tools.

### **1.3. Overview of AI Paradigms Applied**

This report synthesizes academic research, drawn from the provided literature, on various AI techniques employed to develop Minesweeper-playing agents. The primary paradigms examined include:

1. **Logical Deduction Approaches:** Utilizing CSP formulations and SAT solvers to determine safe and mined squares based on logical constraints.  
2. **Probabilistic Reasoning Approaches:** Employing Bayesian Networks and other probabilistic inference methods to handle uncertainty and guide decisions when logical deduction is insufficient.  
3. **Learning-Based Approaches:** Exploring Reinforcement Learning (RL) and Supervised Learning (SL) techniques to train agents through experience or imitation.  
4. **Hybrid and Combined Approaches:** Integrating multiple paradigms, such as logic and probability or logic and learning, to leverage their respective strengths.

The subsequent sections delve into each of these paradigms, detailing the specific methodologies, key findings, performance characteristics, and computational considerations reported in the literature. A comparative analysis synthesizes these findings, highlighting the strengths, weaknesses, and underlying principles governing the application of AI to this classic game. The very nature of Minesweeper, demanding both rigorous logical steps when information is sufficient and reasoned probabilistic guesses when it is not 1, inherently suggests that a single AI approach might not be universally optimal. Logical solvers excel at guaranteed deductions but falter in ambiguity. Probabilistic methods manage ambiguity but can be computationally intensive. Learning methods adaptively find strategies but lack guarantees. This duality motivates the investigation of diverse techniques and the potential advantages of combining them.

## **2\. Logical Deduction Approaches**

Logical deduction forms the bedrock of skilled Minesweeper play. When the numbers revealed on uncovered squares provide sufficient information, the locations of adjacent mines or safe squares can be determined with certainty. AI approaches leveraging logical inference aim to automate this process, often drawing upon established frameworks like Constraint Satisfaction Problems (CSP) and Propositional Satisfiability (SAT).

### **2.1. Constraint Satisfaction Problem (CSP) Formulations**

Minesweeper can be naturally modeled as a CSP.7 In this formulation:

* **Variables:** Each hidden square on the board is a variable.3  
* **Domains:** The domain for each variable is typically {mine, safe}.3  
* **Constraints:** Each revealed number clue imposes a constraint on its neighboring hidden variables. The constraint dictates that the number of neighboring variables assigned the value 'mine' must exactly equal the clue number.3

CSP solvers represent a prominent deterministic approach to solving Minesweeper, sometimes considered the "state-of-the-art" among methods that do not involve guessing.7 One detailed implementation strategy involves first applying logic inference rules to simplify the constraints (represented as equations, e.g., x1​+x2​+x3​=2 for a '2' clue adjacent to hidden squares x1​,x2​,x3​).7 For instance, if one equation's variables are a subset of another's, subtraction can yield simpler, equivalent constraints. Following simplification, interdependent constraints (those sharing variables) are grouped together using techniques like the Disjoint Set data structure, forming independent subproblems. CSP techniques are then applied within each group to find mine assignments consistent with the local constraints.7 While powerful, finding all solutions within a group can have a worst-case complexity exponential in the number of variables in that group, O(2n).7

Alternative CSP-based methods also exist, such as the DSScsp (dependents from the independent set using deterministic solution search) method proposed to accelerate the enumeration of all valid solutions for a CSP-modeled Minesweeper game.12

Comparisons between CSP solvers and learning-based approaches indicate that while CSP provides deterministic guarantees when applicable, neural network learners can achieve competitive win rates, particularly on easier game levels, although potentially at a slower execution speed.10

### **2.2. Propositional Logic and SAT Solvers**

An alternative but closely related logical approach involves encoding the Minesweeper problem into Propositional Logic and utilizing SAT solvers.14 The core idea is to translate the game's state and rules into a Boolean formula, such that satisfying assignments to the formula correspond to valid mine placements.

The encoding process typically involves:

1. **Variables:** Assigning a Boolean variable to each covered square adjacent to at least one revealed number clue (the "frontier"). The variable is true if the square contains a mine, and false otherwise.6  
2. **Constraints:** Translating each number clue into a set of Boolean clauses. For an uncovered square s with numeric clue N, let Vs​ be the set of Boolean variables corresponding to its hidden neighbors. The constraint is that exactly N variables in Vs​ must be true. This exact-count constraint is converted into Conjunctive Normal Form (CNF), the standard input for most SAT solvers.6 For example, if a clue is '1' and adjacent hidden squares are represented by variables x and y, the constraint "exactly one of x,y is true" translates to the CNF formula (x∨y)∧(¬x∨¬y).6  
3. **Inference:** To determine the status of a specific hidden square β (represented by variable xβ​), the system constructs a base formula F representing the conjunction of all constraints derived from the current board state. It then queries a SAT solver twice 6:  
   * Is F∧xβ​ satisfiable? (Can the board be consistent if β is a mine?)  
   * Is F∧¬xβ​ satisfiable? (Can the board be consistent if β is safe?) If F∧xβ​ is unsatisfiable (UNSAT), then square β must be safe. If F∧¬xβ​ is UNSAT, then square β must contain a mine. The solver can then update the board state based on these deductions and iterate.6

Modern SAT solvers, such as MiniSat 17, are highly optimized and often prove very efficient for this task, typically outperforming ad-hoc search algorithms developed specifically for Minesweeper.17 This demonstrates a practical benefit of mapping the problem onto a well-understood framework with mature, powerful tools. The success of SAT/CSP solvers highlights a broader trend in AI: leveraging general-purpose reasoning engines for specific problem domains often yields better results than bespoke solutions due to the extensive optimization invested in these general tools.

Furthermore, AI techniques grounded in logical deduction have been used not just to play Minesweeper but also to design variants. For instance, the "Bullets" puzzle, a paper-and-pencil version, was generated using AI analysis based on human-like reasoning steps to ensure puzzles are fully deducible and avoid the guessing required in standard Minesweeper, addressing what some consider a design flaw.14

### **2.3. Computational Hardness and Phase Transitions**

While SAT and CSP solvers can be practically effective, the underlying logical problems remain computationally hard in the worst case, as established by the co-NP-completeness of the inference problem.6 However, empirical studies reveal a more nuanced picture of average-case complexity, characterized by a phase transition phenomenon analogous to that observed in random SAT problems.6

Research using the SAT reduction methodology has shown that as the density of mines (ρ) increases, the ability to solve the game purely by logical inference undergoes a sharp transition.6 Below a critical density threshold (empirically found to be around ρ≈0.2−0.3 for the studied configurations), most instances can be solved largely by inference. Above this threshold, the fraction of mines that can be flagged by inference drops rapidly towards zero.6

Crucially, the computational hardness of performing inference appears to peak precisely at this critical density.6 Hardness can be measured by metrics related to the SAT solver's effort, such as the size of the minimal unsatisfiable subformula (MUS) or grouped MUS (GMUS) required to prove a deduction. These measures peak near the phase transition, indicating that inferences in this regime require considering larger, more complex combinations of constraints.6

This phase transition behavior helps reconcile the theoretical worst-case complexity with the observed practical effectiveness of logical solvers. While worst-case instances might be intractable, many instances encountered in typical gameplay, especially at lower mine densities, fall below the critical threshold and are amenable to efficient logical solving. The hardness is concentrated in a specific parameter range.

Furthermore, the study of polynomial-time inference algorithms, such as k-set search (which considers combinations of k constraints), shows that their performance degrades significantly compared to a full SAT solver as the mine density approaches the critical point.6 This suggests that increasingly complex, non-local deductions become necessary near the phase transition, posing a barrier for simpler inference methods.

The existence of this phase transition and the inherent possibility of ambiguity (states where multiple mine placements are consistent, preventing further logical deduction) underscore the fundamental limitation of purely logical approaches.6 When faced with ambiguity, these solvers cannot proceed without making an arbitrary guess, motivating the need for probabilistic methods to provide a principled way of handling such situations.

## **3\. Probabilistic Reasoning Approaches**

While logical deduction is powerful for determining certainties, Minesweeper frequently presents situations where the available clues are insufficient to uniquely determine the status of all hidden squares. In such cases of ambiguity, players or agents must resort to guessing. Probabilistic reasoning provides a formal framework for making informed guesses by quantifying the likelihood of mines being present in specific locations.

### **3.1. Handling Uncertainty: Beyond Logical Deduction**

The necessity for probabilistic reasoning arises directly from the limits of logical inference.1 When multiple configurations of mines are consistent with the revealed numbers, logical solvers based on CSP or SAT cannot make further guaranteed deductions (Insight 2.3). To continue playing, the agent must select a hidden square to uncover, introducing the risk of hitting a mine. Probabilistic methods aim to manage this risk by calculating the probability of each hidden square containing a mine, allowing the agent to choose the square with the lowest probability of being fatal, thereby minimizing risk.4 Minesweeper's inherent blend of deterministic deduction and probabilistic inference makes it an excellent domain for developing and evaluating AI algorithms capable of handling uncertainty.1 These methods provide a principled mechanism to move beyond the impasse faced by purely logical systems when confronted with ambiguity.

### **3.2. Bayesian Networks (BNs) and Probabilistic Graphical Models (PGMs)**

Bayesian Networks (BNs), a type of Probabilistic Graphical Model (PGM), offer a structured way to represent the probabilistic relationships between variables in the Minesweeper game.5 A common BN model for Minesweeper includes:

* **Variables:** Two types of variables for each square (i,j):  
  * Xi,j​: A binary variable representing the hidden state (1 if mine, 0 if safe).5  
  * Yi,j​: A variable representing the observed number clue when square (i,j) is uncovered. Its state space ranges from 0 to the maximum number of neighbors (typically 8).5  
* **Structure:** The graph structure encodes dependencies. Each observation variable Yi,j​ has the hidden state variables X of its neighboring squares as its parents.5 The Xi,j​ variables are typically assumed to be independent a priori (representing the initial random placement of mines), though a global constraint on the total number of mines can introduce dependencies.  
* **Conditional Probability Tables (CPTs):** The CPT for an observation variable Yi,j​ defines the probability P(Yi,j​∣parents(Yi,j​)). In standard Minesweeper, this relationship is deterministic: the value of Yi,j​ is exactly the sum of the mine indicators (X variables) in its neighborhood. The CPT reflects this deterministic sum function.5

More generally, PGMs are tools for modeling complex probabilistic relationships and performing inference.21 While BNs are common, other PGM structures like factor graphs or cluster graphs could potentially be applied, especially given their use in related constraint satisfaction tasks like Sudoku.21 Some research also explores BNs with CPTs representing noisy relationships, such as noisy addition or noisy-l-out-of-k functions.20 This could model scenarios with imperfect sensors, although the primary focus in most Minesweeper applications appears to be on the uncertainty arising from the hidden mine locations themselves, assuming perfect observation upon clicking a safe square. The fidelity of these models primarily addresses the combinatorial uncertainty given accurate but incomplete information.

### **3.3. Belief Tracking and Inference**

Given a probabilistic model like a BN, the core task is inference: computing the probability of hidden variables (mine locations) given the observed evidence (revealed numbers). This often involves belief tracking, which means maintaining and updating a representation of the agent's current beliefs about the state of the world (the possible mine configurations) as new information is acquired.22

* **Exact Inference:** Standard BN inference algorithms, such as variable elimination or junction tree propagation (used in 20), can compute exact posterior probabilities. However, the computational cost of exact inference depends on the structure of the graph, often scaling exponentially with parameters like the treewidth of the graph derived from the BN.5  
* **Approximate Inference: Beam Tracking:** Due to the potential cost of exact inference, approximate methods are valuable. Beam Tracking is one such algorithm applied successfully to Minesweeper.22 It works by decomposing the belief state based on causal relevance and maintaining beliefs across several "beams" (subsets of variables). Instead of enforcing global consistency (which can be expensive), it uses local consistency checks. For problems like Minesweeper with bounded causal width, beam tracking runs efficiently (exponential only in the width) while providing an approximation of the true belief state.22  
* **Decision Making:** Once probabilities are computed (either exactly or approximately), they guide the agent's actions. A common greedy policy, used with beam tracking in 22, is to:  
  1. Prioritize certain moves: If inference indicates a square is certainly safe (probability of mine \= 0\) or certainly mined (probability of mine \= 1), reveal or flag it accordingly.  
  2. Make probabilistic guesses: If no certain moves exist, select the hidden, unflagged square with the lowest calculated probability of containing a mine and reveal it.22 This policy directly uses the probabilistic beliefs to make the least risky move when guessing is unavoidable. Beam tracking with this policy was reported to achieve state-of-the-art performance at the time.22

### **3.4. Efficiency Considerations: Rank-One Decomposition (ROD)**

To address the computational cost of inference in BNs with specific CPT structures, techniques like Rank-One Decomposition (ROD) have been explored.5 ROD aims to simplify inference by decomposing large CPTs, particularly those representing functions like addition (as found in the Minesweeper BN), into a product of smaller factors, potentially involving auxiliary variables.5

However, empirical studies specifically applying ROD to the local neighbor-sum CPTs in the Minesweeper BN model did not find the expected computational savings.5 Using standard junction tree inference with the lazy propagation algorithm, the total table size (a measure of computational complexity) after graph triangulation was comparable or even slightly worse with ROD compared to the standard approach.5 This was attributed to the possibility that ROD introduced more complex graph structures requiring more fill-in edges during triangulation.5

It was suggested that ROD might be more beneficial if applied differently, for instance, by finding minimal decompositions tailored to the specific observed value of the number clue (e.g., observing a '0' might allow for a simpler decomposition than observing a '3'), or when applied to auxiliary nodes representing global constraints like the total mine count.5 Further research explored ROD for noisy-l-out-of-k functions in a generalized Minesweeper context, finding significant computational speedups (orders of magnitude) were possible, but this came at the cost of reduced precision in the resulting probabilities.20

These findings illustrate a crucial aspect of applying probabilistic methods: while they provide powerful tools for handling uncertainty, their practical application often involves significant computational trade-offs. Exact methods can be costly, and techniques designed to improve efficiency may not always succeed or may introduce approximations that impact accuracy. The choice between exact and approximate inference, and the specific optimization techniques employed, depends heavily on the desired balance between computational resources and the required precision of the probabilistic beliefs.

## **4\. Learning-Based Approaches**

Beyond explicit logical and probabilistic modeling, machine learning offers powerful alternative paradigms for developing Minesweeper agents. Reinforcement Learning (RL) allows agents to learn optimal strategies through trial-and-error interaction with the game environment, while Supervised Learning (SL) enables agents to learn by imitating expert behavior or recognizing patterns from labeled data.

### **4.1. Reinforcement Learning (RL) for Minesweeper**

RL approaches typically frame Minesweeper as a sequential decision-making problem, often modeled as a Markov Decision Process (MDP) or, more accurately given the hidden mines, a Partially Observable MDP (POMDP).12 The agent learns a policy – a mapping from states (observed board configurations) to actions (clicking or flagging squares) – that maximizes cumulative reward over time.

Deep Q-Networks (DQN), a prominent deep RL algorithm, have been successfully applied.24 Key components of a DQN-based Minesweeper agent include:

* **Function Approximation:** Deep neural networks, particularly Convolutional Neural Networks (CNNs), are used to approximate the action-value function (Q-function). CNNs are well-suited due to their ability to capture spatial patterns in the grid-based input.24 A typical architecture might involve several convolutional layers followed by fully connected layers, outputting Q-values for each possible action (e.g., clicking each square).24  
* **State Encoding:** The current state of the Minesweeper grid must be encoded numerically for the neural network. One effective method is one-hot encoding (also called full encoding), where the grid is represented as a multi-channel tensor. Different channels encode the revealed number (0-8) or the status of a square (e.g., unknown/covered). For a 6x6 grid, this might result in a 10x6x6 input tensor.24  
* **Reward Function:** Designing an appropriate reward function is crucial for guiding the RL agent's learning. A well-designed function might include 1:  
  * Large positive reward for winning the game (e.g., \+number of cells).  
  * Large negative reward for losing (e.g., \-number of cells).  
  * Small positive reward for making progress (uncovering a safe square, e.g., \+1).  
  * Small negative penalties for potentially suboptimal actions like guessing blindly (clicking a hidden square surrounded by only hidden squares) or redundant actions (clicking an already revealed square) (e.g., \-0.5). Some work also proposes novel reward structures specifically for Minesweeper within a modified DQN framework.12  
* **Performance:** DQN agents trained with such setups have demonstrated strong performance. On a 6x6 grid with 4 mines, a DQN agent achieved an average win rate of 93.3%, significantly outperforming reported human averages and baseline algorithms like Single-Point solvers or CSP-based solvers.24

Minesweeper has also served as a domain for research into explaining RL agent behavior. The SVERL framework used Shapley values to analyze which state features (grid squares) contributed most significantly to an RL agent's performance in Minesweeper, revealing that squares critical for deducing mine locations had high positive contributions, while unopened squares potentially containing mines could have negative contributions due to the associated risk.25

### **4.2. Supervised Learning (SL) for Pattern Recognition**

Supervised Learning provides an alternative path where agents learn from labeled examples rather than direct environmental interaction.

* **Approach:** SL models, often using similar CNN architectures as DQN 24, are trained to predict the optimal action for a given board state. The training data can come from various sources:  
  * Expert human play.  
  * Outputs of other solvers (e.g., using results from a CSP formulation to train a classification model 12).  
  * Large datasets of solved game states generated through simulation.10  
* **Multirelational Learning:** An alternative SL approach uses Inductive Logic Programming (ILP) or multirelational learning systems (like Mio).4 These systems learn logical rules or strategies from structured representations of game states and background knowledge (e.g., predicates defining adjacency, counts of marked neighbors). This approach was shown to induce strategies that beat the average winning rate of non-expert human players.4  
* **Performance:** SL agents also achieve high performance. A CNN-based SL agent reached a 91.2% win rate on the 6x6 grid task.24 Neural network learners trained on large game datasets were found to compete well with deterministic CSP solvers, especially on beginner and intermediate difficulty levels, although they could be considerably slower in execution time.10

The success of both RL and SL demonstrates that learning algorithms can effectively capture the complex spatial patterns, logical constraints, and probabilistic heuristics required for high-level Minesweeper play.4 They can achieve performance levels exceeding average humans and sometimes even specialized deterministic solvers, suggesting they learn powerful, potentially non-obvious strategies directly from data or experience.

### **4.3. Comparative Performance: RL vs. SL**

Direct comparisons between RL (DQN) and SL methods using the same architecture and task reveal interesting trade-offs.24 In one study on a 6x6 grid:

* **Win Rate:** DQN achieved a slightly higher peak average win rate (93.3%) compared to SL (91.2%).  
* **Training Efficiency:** SL demonstrated significantly faster and more stable learning. The SL agent reached a stable win rate above 90% after approximately 500,000 training steps, whereas the DQN agent required around 1.5 million steps to reach a similar level.24

The authors attributed the faster and more stable convergence of SL to the nature of the learning signal; SL receives direct feedback on the correct action at each step, aligning with means-ends analysis, while RL relies on potentially sparse and delayed reward signals requiring extensive exploration.24 This highlights a common trade-off in learning: RL's exploration might uncover slightly superior policies, but SL converges much more rapidly and reliably when suitable supervisory data is available.

### **4.4. Minesweeper in Modern Machine Learning Benchmarks**

Reflecting its value as a challenging structured problem, Minesweeper has recently been incorporated into benchmarks for evaluating modern deep learning models designed for graph-structured data, such as Graph Neural Networks (GNNs) and Graph Transformers (GTs).

* **Graph Representation:** The Minesweeper grid is naturally represented as a graph where each square is a node, and edges connect adjacent squares.26 Node features typically encode the revealed number clue or indicate if the square is hidden.26  
* **Task:** The standard task in these benchmarks is node classification: predicting whether each hidden node (square) corresponds to a mine.26 Performance is often measured using accuracy or ROC AUC, especially given the potential for class imbalance.26  
* **Benchmark Inclusion:** Minesweeper appears in benchmarks like OpenGSL (focused on Graph Structure Learning) 26 and others evaluating GNNs/GTs on heterophilous or challenging graph datasets.27  
* **Characteristics & Findings:** The Minesweeper datasets used in these benchmarks are often characterized by high class imbalance (few mines compared to safe squares).26 Empirical results from OpenGSL suggest that many sophisticated Graph Structure Learning (GSL) methods, designed to optimize the graph topology itself, struggle on this imbalanced Minesweeper dataset, often failing to outperform a vanilla GCN baseline.26 Only one GSL method (GEN) showed improvement over GCN in that study.26 The Spexphormer paper also uses Minesweeper to compare its Graph Transformer variant against other GNNs and GTs.27

The continued use of Minesweeper in these advanced ML benchmarks underscores its enduring relevance. It provides a testbed with clear spatial locality, partial observability, and potentially challenging data characteristics (like imbalance), pushing the evaluation of modern graph representation learning techniques beyond standard citation networks or molecular datasets.

## **5\. Hybrid and Combined Approaches**

Recognizing that no single AI paradigm perfectly captures all aspects of optimal Minesweeper play, researchers have explored hybrid approaches that combine techniques from different categories. The motivation is typically to synergize the strengths of multiple methods – for example, combining the logical certainty of deductive methods with the uncertainty handling of probabilistic methods or the adaptive learning capabilities of ML – to create more robust and effective solvers.8

### **5.1. Motivation: Synergizing Strengths**

Purely logical solvers (CSP/SAT) guarantee correctness when deductions are possible but fail when faced with ambiguity.6 Purely probabilistic solvers handle ambiguity gracefully but can be computationally expensive, and may involve approximations.5 Learning-based solvers achieve high win rates through pattern recognition and policy optimization but lack logical guarantees, can be sample-inefficient, and may not always find provably safe moves even when they exist.16

Hybrid approaches aim to mitigate these individual weaknesses by integrating components. For instance, a logical solver can be augmented with a probabilistic component to handle guesses, or a learning algorithm can be guided by constraints derived from logical analysis. This design philosophy seeks to build systems that are both logically sound when possible and probabilistically informed when necessary, potentially enhanced by learned heuristics.

### **5.2. Case Study: Logic Inference \+ CSP \+ Sampling**

One example of a hybrid approach combines logical inference, CSP, and probabilistic sampling.7 This solver operates in stages:

1. **Logic Inference:** Simplifies constraints derived from number clues.  
2. **CSP Grouping:** Identifies independent subproblems (groups of interdependent constraints).  
3. **Sampling:** When exact CSP solving within a group is too computationally expensive (due to the potential O(2n) complexity), it uses random sampling to estimate the probability of mine configurations within that group. This probabilistic estimation guides the choice of the next move when no logically certain move is available.

This combination leverages logic and CSP for deterministic steps and resorts to sampling (a probabilistic technique) to approximate the solution in complex, ambiguous situations where exhaustive logical search is infeasible within time limits (e.g., 5 seconds per move).7 The reported performance shows strong win rates on intermediate and difficult levels compared to other cited algorithms, demonstrating the effectiveness of this synergy. However, it also highlights remaining trade-offs, as the approach was potentially slower than expert humans on hard levels and performed less well on simple levels compared to algorithms with guaranteed safe first moves.7 This illustrates how combining methods can address specific weaknesses (like CSP complexity) but may introduce new performance characteristics.

### **5.3. Case Study: CSP \+ Learning**

Another hybrid strategy involves integrating CSP with learning-based methods, specifically within an MDP framework.12 The approach involves:

1. **Dual Modeling:** Representing the game simultaneously as a CSP and an MDP.  
2. **Heuristic Generation:** Using the CSP formulation to derive heuristics. While the snippets lack detail, these heuristics could represent probabilities derived from analyzing consistent solutions within the CSP, or flags indicating provably safe/mined cells.  
3. **Informed Learning:** Implementing machine learning methods (a classification model trained on CSP results, and a modified DQN) that utilize these CSP-derived heuristics.

The authors claim that this combined approach, particularly the MDP-based classification model and the modified deep Q-learning informed by CSP heuristics, yielded the best overall accuracy on the Minesweeper games tested, considering different mine densities.12 This suggests that incorporating logical structure and deductions derived from a CSP model can effectively guide or improve the performance of learning algorithms like DQN, potentially leading to more accurate and robust policies than learning from rewards alone. This provides evidence for the potential superiority of hybrid systems that intelligently combine the strengths of logical reasoning and adaptive learning.

These case studies demonstrate that hybrid designs are a promising direction. By identifying the limitations of one paradigm (e.g., computational cost of CSP, ambiguity for logic, sample inefficiency for RL) and augmenting it with techniques from another (sampling for CSP, logic for learning), researchers aim to create solvers that are more effective across a wider range of game situations. The success reported in 12 suggests that such integration can indeed lead to state-of-the-art performance.

## **6\. Comparative Analysis and Synthesis**

The diverse range of AI techniques applied to Minesweeper highlights the multifaceted nature of the game itself. Each paradigm – logical, probabilistic, learning-based, and hybrid – brings distinct strengths to bear on the problem while also exhibiting characteristic weaknesses. Synthesizing the findings allows for a clearer understanding of these trade-offs and the overall landscape of AI Minesweeper solvers.

### **6.1. Cross-Paradigm Comparison**

* **Logical/CSP Approaches:** These methods excel at providing guaranteed correct moves when sufficient information is available. By encoding game rules as constraints or logical formulas, solvers based on CSP or SAT can rigorously deduce the status of hidden squares.6 Their primary strength lies in this logical certainty. However, their main weakness is their inability to handle inherent ambiguity; when multiple mine placements are consistent, they cannot proceed without guessing.6 Furthermore, while often efficient in practice below the critical mine density, they face worst-case exponential complexity (NP/co-NP-complete).6  
* **Probabilistic Approaches:** Bayesian Networks and belief tracking methods are specifically designed to address the ambiguity that stumps logical solvers.1 They provide a principled framework for quantifying uncertainty and making the least risky guess based on probabilities.22 Their strength is this robust handling of incomplete information. However, exact probabilistic inference can be computationally expensive, often depending on the graph's treewidth.5 This necessitates the use of approximations (like Beam Tracking or ROD-based approximations) which may trade precision for speed or efficiency gains may not always materialize.5  
* **Learning-Based Approaches (RL/SL):** These methods demonstrate the ability to achieve very high, often superhuman, win rates by learning complex spatial patterns and decision policies directly from experience (RL) or labeled data (SL).4 Their strength lies in adaptive optimization and pattern recognition. However, RL methods like DQN can be highly sample-inefficient and exhibit unstable training dynamics.24 Both RL and SL lack the inherent logical guarantees of deductive methods. While achieving high win rates, learned agents might be slower in execution than optimized deterministic solvers, especially NNs compared to CSP.10  
* **Hybrid Approaches:** These aim to combine the advantages of multiple paradigms, such as using logic to guide learning or probabilistic sampling to augment CSP.7 Their potential strength lies in achieving a better balance of logical soundness, uncertainty management, and performance. The primary challenge lies in the complexity of effectively integrating different frameworks and managing the potential introduction of new trade-offs.7

This comparison reveals that no single approach constitutes a "silver bullet" for Minesweeper. The best strategy depends heavily on the specific objectives (e.g., prioritizing guaranteed safety vs. maximizing win rate vs. minimizing computation time) and the characteristics of the game instance being played (e.g., its mine density relative to the phase transition point). Logic is best for certainty, probability for ambiguity, learning for high performance via adaptation, and hybrids for potentially balancing these aspects.

### **6.2. Summary Comparison Table**

The following table summarizes the key characteristics of the major AI paradigms applied to Minesweeper, based on the reviewed literature:

| Approach Type | Key Techniques/Models | Strengths | Weaknesses | Key References (Snippets) |
| :---- | :---- | :---- | :---- | :---- |
| **Logic / CSP** | SAT Solvers (e.g., MiniSat), CSP Solvers, Logic Inference | Provides logical guarantees, finds certain moves, efficient below critical density | Fails on ambiguity, worst-case complexity (NP/co-NP-complete), hardness peak at phase transition | 6 |
| **Probabilistic / BN** | Bayesian Networks, Belief Tracking (e.g., Beam Tracking) | Principled handling of uncertainty/ambiguity, calculates guess probabilities | Cost of exact inference (treewidth dependent), approximations may lose precision, ROD efficiency unclear | 5 |
| **Reinforcement Learning** | DQN, MDP/POMDP formulation, CNNs | Can achieve high/superhuman win rates, learns policies via exploration | Sample inefficiency, training instability, no logical guarantees, reward function design critical | 12 |
| **Supervised Learning** | CNNs, NNs, Multirelational Learning (ILP) | Faster/stabiler training than RL (if data available), learns complex patterns | Requires training data, no logical guarantees, potentially slower execution than deterministic solvers | 4 |
| **Hybrid Approaches** | Logic+CSP+Sampling, CSP+Learning (MDP/DQN) | Combines strengths (e.g., logic \+ probability/learning), potentially SOTA | Integration complexity, potential for new trade-offs | 7 |

### **6.3. Minesweeper as an AI Testbed: Lessons Learned**

The persistent study of Minesweeper across different eras of AI research underscores its value as a rich testbed. Its appeal stems from several factors:

* **Integration Challenge:** It naturally combines deterministic logical reasoning with probabilistic inference, forcing the development of algorithms that can handle both.  
* **Partial Observability:** The hidden mines create a partially observable environment, a common challenge in real-world AI applications.  
* **Complexity:** It possesses well-defined computational complexity (NP/co-NP/PSPACE-complete), providing a formal basis for its difficulty and motivating advanced algorithms.  
* **Emergent Behavior:** Simple rules lead to complex game states and require sophisticated strategies.  
* **Phase Transitions:** It exhibits phase transition phenomena, offering insights into average-case complexity and algorithmic hardness.  
* **Modern Relevance:** Its grid structure lends itself naturally to modern graph-based machine learning (GNNs, GTs), providing a benchmark with spatial locality and potentially challenging data characteristics like imbalance.26

Studying AI approaches for Minesweeper yields valuable lessons. It highlights the tension between theoretical worst-case complexity and practical algorithmic performance, often mediated by factors like instance parameters (mine density) and phase transitions. It demonstrates the absolute necessity of principled uncertainty management when logical deduction reaches its limits. It showcases the power of machine learning to extract complex heuristics and achieve high performance levels, while also revealing trade-offs regarding efficiency and guarantees. Finally, the emergence of successful hybrid systems suggests that integrating different reasoning paradigms – logical, probabilistic, and learned – is often crucial for building robust and high-performing AI agents in complex domains. There appears to be a convergence of techniques, where methods borrow concepts across paradigm boundaries (e.g., probabilistic sampling augmenting logic, logical constraints guiding learning), indicating a move towards more integrated AI systems.

## **7\. Conclusion and Future Directions**

### **7.1. Recap of Major Findings**

This report has synthesized research findings on the application of diverse AI paradigms to the game of Minesweeper. Logical approaches, utilizing CSP and SAT solvers, provide rigorous methods for deducing safe and mined squares but are limited by ambiguity and worst-case complexity, although practical performance is often good below a critical mine density phase transition. Probabilistic methods, particularly Bayesian Networks and belief tracking algorithms like Beam Tracking, offer principled ways to handle the inherent uncertainty and make informed guesses when logic fails, though they face challenges related to computational cost and potential approximation errors. Learning-based approaches, including Reinforcement Learning (DQN) and Supervised Learning (CNNs, ILP), have demonstrated the ability to achieve high, even superhuman, win rates by learning complex spatial patterns and policies, albeit with trade-offs in sample efficiency, training stability, and logical guarantees. Hybrid approaches seek to combine the strengths of these paradigms, showing promise for robust performance by integrating, for example, logical constraints with learning or probabilistic sampling with CSP. The continued use of Minesweeper in modern GNN and Graph Transformer benchmarks further attests to its value as a testbed for structured reasoning and learning under uncertainty. A key takeaway is that no single paradigm reigns supreme; the optimal approach depends on the specific performance criteria and game context.

### **7.2. Open Challenges and Future Directions**

Despite significant progress, several challenges and avenues for future research remain:

* **Efficient Inference:** Developing more efficient exact or approximate probabilistic inference techniques tailored to Minesweeper's structure remains an open area. Exploring alternative PGM structures or improved decomposition methods like ROD, potentially focusing on minimal decompositions conditioned on observations as suggested in 5, could yield benefits.  
* **RL Efficiency and Stability:** Improving the sample efficiency, training stability, and convergence speed of RL agents like DQN for Minesweeper is crucial for scaling them to larger boards and more complex variants. Research into better exploration strategies, reward shaping, or incorporating domain knowledge could be beneficial.24  
* **Sophisticated Hybrid Systems:** Designing more advanced hybrid systems that seamlessly and optimally integrate logical deduction, probabilistic reasoning, and learned components is a key challenge. This includes developing principled ways to determine when to trust logic, when to rely on probability, and how to best leverage learned heuristics.7  
* **Exploiting Phase Transitions:** Further investigation into the Minesweeper phase transition could lead to algorithms that adapt their strategy based on the estimated proximity to the critical density, perhaps switching between more cautious logical approaches and more aggressive probabilistic or learned methods.6  
* **Scalability:** Most research focuses on standard board sizes. Scaling solvers – whether logical, probabilistic, or learning-based – to handle extremely large grids or variants with different topologies or neighbor definitions presents significant computational and modeling challenges.  
* **Graph ML for Minesweeper:** Given the recent use of Minesweeper in GNN/GT benchmarks, further work is needed to understand how best to apply these models. This includes developing architectures better suited to the grid structure, addressing the class imbalance problem effectively, and interpreting what features these complex models learn.26  
* **Transfer to Real-World Problems:** Translating the insights and algorithms developed for Minesweeper to real-world applications involving spatial reasoning, planning under uncertainty, and resource discovery (analogous to finding mines) remains an important long-term goal.

In conclusion, Minesweeper continues to be a fertile ground for AI research, pushing the boundaries of logical reasoning, probabilistic inference, machine learning, and their integration. Addressing the remaining challenges promises not only better Minesweeper solvers but also more capable AI systems for tackling complex, uncertain environments.

#### **引用的著作**

1. Training a Minesweeper Agent Using a Convolutional Neural Network \- MDPI, 访问时间为 四月 23, 2025， [https://www.mdpi.com/2076-3417/15/5/2490](https://www.mdpi.com/2076-3417/15/5/2490)  
2. Minesweeper with Limited Moves | Request PDF \- ResearchGate, 访问时间为 四月 23, 2025， [https://www.researchgate.net/publication/361522455\_Minesweeper\_with\_Limited\_Moves](https://www.researchgate.net/publication/361522455_Minesweeper_with_Limited_Moves)  
3. (PDF) An Interactive Constraint-Based Approach to Minesweeper \- ResearchGate, 访问时间为 四月 23, 2025， [https://www.researchgate.net/publication/221604962\_An\_Interactive\_Constraint-Based\_Approach\_to\_Minesweeper](https://www.researchgate.net/publication/221604962_An_Interactive_Constraint-Based_Approach_to_Minesweeper)  
4. (PDF) Learning Minesweeper with Multirelational Learning \- ResearchGate, 访问时间为 四月 23, 2025， [https://www.researchgate.net/publication/220812024\_Learning\_Minesweeper\_with\_Multirelational\_Learning](https://www.researchgate.net/publication/220812024_Learning_Minesweeper_with_Multirelational_Learning)  
5. Applying Bayesian networks in the game of Minesweeper, 访问时间为 四月 23, 2025， [https://staff.utia.cas.cz/vomlel/vomlel-ova-cze-jap-2009.pdf](https://staff.utia.cas.cz/vomlel/vomlel-ova-cze-jap-2009.pdf)  
6. drops.dagstuhl.de, 访问时间为 四月 23, 2025， [https://drops.dagstuhl.de/storage/00lipics/lipics-vol157-fun2021/LIPIcs.FUN.2021.12/LIPIcs.FUN.2021.12.pdf](https://drops.dagstuhl.de/storage/00lipics/lipics-vol157-fun2021/LIPIcs.FUN.2021.12/LIPIcs.FUN.2021.12.pdf)  
7. (PDF) A Minesweeper Solver Using Logic Inference, CSP and ..., 访问时间为 四月 23, 2025， [https://www.researchgate.net/publication/328160544\_A\_Minesweeper\_Solver\_Using\_Logic\_Inference\_CSP\_and\_Sampling](https://www.researchgate.net/publication/328160544_A_Minesweeper_Solver_Using_Logic_Inference_CSP_and_Sampling)  
8. (PDF) Implementation of Artificial Intelligence Methodologies Using ..., 访问时间为 四月 23, 2025， [https://www.researchgate.net/publication/388351227\_Implementation\_of\_Artificial\_Intelligence\_Methodologies\_Using\_Search\_Strategies\_on\_Minesweeper\_Game](https://www.researchgate.net/publication/388351227_Implementation_of_Artificial_Intelligence_Methodologies_Using_Search_Strategies_on_Minesweeper_Game)  
9. Learning Minesweeper with Multirelational Learning \- IJCAI, 访问时间为 四月 23, 2025， [https://www.ijcai.org/Proceedings/03/Papers/079.pdf](https://www.ijcai.org/Proceedings/03/Papers/079.pdf)  
10. Neural Network Learner for Minesweeper \- arXiv, 访问时间为 四月 23, 2025， [https://arxiv.org/pdf/2212.10446](https://arxiv.org/pdf/2212.10446)  
11. Multi-Armed Bandits for Minesweeper: Profiting from Exploration-Exploitation Synergy \- arXiv, 访问时间为 四月 23, 2025， [https://arxiv.org/pdf/2007.12824](https://arxiv.org/pdf/2007.12824)  
12. \[2105.04120\] Fast constraint satisfaction problem and learning-based algorithm for solving Minesweeper \- arXiv, 访问时间为 四月 23, 2025， [https://arxiv.org/abs/2105.04120](https://arxiv.org/abs/2105.04120)  
13. \[PDF\] Minesweeper is Difficult Indeed\! \- Semantic Scholar, 访问时间为 四月 23, 2025， [https://www.semanticscholar.org/paper/Minesweeper-is-Difficult-Indeed\!-Thieme-Basten/df0b9f7ce752100973544f53c1fb470f18d6dc88](https://www.semanticscholar.org/paper/Minesweeper-is-Difficult-Indeed!-Thieme-Basten/df0b9f7ce752100973544f53c1fb470f18d6dc88)  
14. The Bullets Puzzle: A Paper-and-Pencil Minesweeper \- AAAI, 访问时间为 四月 23, 2025， [https://cdn.aaai.org/ojs/21561/21561-13-25574-1-2-20220628.pdf](https://cdn.aaai.org/ojs/21561/21561-13-25574-1-2-20220628.pdf)  
15. 访问时间为 一月 1, 1970， [https://ojs.aaai.org/index.php/AAAI/article/view/11433/11292](https://ojs.aaai.org/index.php/AAAI/article/view/11433/11292)  
16. (PDF) Neural Network Learner for Minesweeper \- ResearchGate, 访问时间为 四月 23, 2025， [https://www.researchgate.net/publication/366462449\_Neural\_Network\_Learner\_for\_Minesweeper](https://www.researchgate.net/publication/366462449_Neural_Network_Learner_for_Minesweeper)  
17. cl-informatik.uibk.ac.at, 访问时间为 四月 23, 2025， [http://cl-informatik.uibk.ac.at/teaching/ws12/cl/material/ln.pdf](http://cl-informatik.uibk.ac.at/teaching/ws12/cl/material/ln.pdf)  
18. Logic (MSc) Notes for the Lecture in the Winter Term 2010/2011, 访问时间为 四月 23, 2025， [http://cl-informatik.uibk.ac.at/teaching/ws10/logic/material/ln.pdf](http://cl-informatik.uibk.ac.at/teaching/ws10/logic/material/ln.pdf)  
19. \[PDF\] Applying Bayesian networks in the game of Minesweeper ∗ | Semantic Scholar, 访问时间为 四月 23, 2025， [https://www.semanticscholar.org/paper/Applying-Bayesian-networks-in-the-game-of-%E2%88%97-Vomlelov%C3%A1/e122a509dbc9b1198d95ac72770770a1aa0d84cc](https://www.semanticscholar.org/paper/Applying-Bayesian-networks-in-the-game-of-%E2%88%97-Vomlelov%C3%A1/e122a509dbc9b1198d95ac72770770a1aa0d84cc)  
20. Rank of tensors of \-out-of-k functions:An application in probabilistic inference \- CiteSeerX, 访问时间为 四月 23, 2025， [https://citeseerx.ist.psu.edu/document?repid=rep1\&type=pdf\&doi=d5762bda71e4f6728b9e4fe288122763b749ac10](https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=d5762bda71e4f6728b9e4fe288122763b749ac10)  
21. (PDF) Incremental Inference on Higher-Order Probabilistic Graphical Models Applied to Constraint Satisfaction Problems \- ResearchGate, 访问时间为 四月 23, 2025， [https://www.researchgate.net/publication/358919572\_Incremental\_Inference\_on\_Higher-Order\_Probabilistic\_Graphical\_Models\_Applied\_to\_Constraint\_Satisfaction\_Problems](https://www.researchgate.net/publication/358919572_Incremental_Inference_on_Higher-Order_Probabilistic_Graphical_Models_Applied_to_Constraint_Satisfaction_Problems)  
22. ml.rwth-aachen.de, 访问时间为 四月 23, 2025， [https://ml.rwth-aachen.de/\~hector.geffner/www.dtic.upf.edu/\~hgeffner/JAIR14-belief-tracking.pdf](https://ml.rwth-aachen.de/~hector.geffner/www.dtic.upf.edu/~hgeffner/JAIR14-belief-tracking.pdf)  
23. Influence of selective pressure on quality of solutions and speed of evolutionary mastermind | Request PDF \- ResearchGate, 访问时间为 四月 23, 2025， [https://www.researchgate.net/publication/261452460\_Influence\_of\_selective\_pressure\_on\_quality\_of\_solutions\_and\_speed\_of\_evolutionary\_mastermind](https://www.researchgate.net/publication/261452460_Influence_of_selective_pressure_on_quality_of_solutions_and_speed_of_evolutionary_mastermind)  
24. (PDF) Training a Minesweeper Agent Using a Convolutional Neural ..., 访问时间为 四月 23, 2025， [https://www.researchgate.net/publication/389344480\_Training\_a\_Minesweeper\_Agent\_Using\_a\_Convolutional\_Neural\_Network](https://www.researchgate.net/publication/389344480_Training_a_Minesweeper_Agent_Using_a_Convolutional_Neural_Network)  
25. (PDF) Explaining Reinforcement Learning with Shapley Values, 访问时间为 四月 23, 2025， [https://www.researchgate.net/publication/371490323\_Explaining\_Reinforcement\_Learning\_with\_Shapley\_Values](https://www.researchgate.net/publication/371490323_Explaining_Reinforcement_Learning_with_Shapley_Values)  
26. proceedings.neurips.cc, 访问时间为 四月 23, 2025， [https://proceedings.neurips.cc/paper\_files/paper/2023/file/39f8ef62e061042cca8c8f46d7e0e31b-Paper-Datasets\_and\_Benchmarks.pdf](https://proceedings.neurips.cc/paper_files/paper/2023/file/39f8ef62e061042cca8c8f46d7e0e31b-Paper-Datasets_and_Benchmarks.pdf)  
27. NeurIPS Poster Even Sparser Graph Transformers, 访问时间为 四月 23, 2025， [https://nips.cc/virtual/2024/poster/95681](https://nips.cc/virtual/2024/poster/95681)  
28. NeurIPS Poster OpenGSL: A Comprehensive Benchmark for Graph Structure Learning, 访问时间为 四月 23, 2025， [https://neurips.cc/virtual/2023/poster/73412](https://neurips.cc/virtual/2023/poster/73412)  
29. \[2306.10280\] OpenGSL: A Comprehensive Benchmark for Graph Structure Learning \- arXiv, 访问时间为 四月 23, 2025， [https://arxiv.org/abs/2306.10280](https://arxiv.org/abs/2306.10280)  
30. OpenGSL: A Comprehensive Benchmark for Graph Structure Learning \- arXiv, 访问时间为 四月 23, 2025， [https://arxiv.org/pdf/2306.10280](https://arxiv.org/pdf/2306.10280)  
31. arXiv:2302.11640v2 \[cs.LG\] 2 Mar 2024, 访问时间为 四月 23, 2025， [https://arxiv.org/pdf/2302.11640](https://arxiv.org/pdf/2302.11640)