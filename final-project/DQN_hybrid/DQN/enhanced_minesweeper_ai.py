"""
Enhanced Minesweeper AI with Constraint Programming and Bayesian Inference
Based on the advanced methods from experiment6_RandomLogicProb.ipynb
"""

import random
import itertools
import numpy as np
from collections import defaultdict
from copy import deepcopy
from itertools import product
from functools import reduce
from math import factorial
from operator import mul
from scipy.ndimage import label, binary_dilation, generate_binary_structure

try:
    from constraint import Problem, ExactSumConstraint, MaxSumConstraint
    CONSTRAINT_PROGRAMMING_AVAILABLE = True
except ImportError:
    print("Warning: python-constraint not available. Install with: pip install python-constraint")
    CONSTRAINT_PROGRAMMING_AVAILABLE = False


class Sentence:
    """Helper class for representing sentences in the knowledge base"""
    
    def __init__(self, cells, count):
        self.cells = set(cells)
        self.count = count

    def known_mines(self):
        if len(self.cells) == self.count:
            return set(self.cells)
        return set()

    def known_safes(self):
        if self.count == 0:
            return set(self.cells)
        return set()

    def mark_mine(self, cell):
        if cell in self.cells:
            self.cells.remove(cell)
            self.count -= 1

    def mark_safe(self, cell):
        if cell in self.cells:
            self.cells.remove(cell)

    def __repr__(self):
        return f"{self.cells} = {self.count}"


class EnhancedMinesweeperAI:
    """Enhanced Minesweeper AI with constraint programming and Bayesian inference"""
    
    def __init__(self, height, width, num_mines=None):
        self.height = height
        self.width = width
        self.num_mines = num_mines if num_mines is not None else int(height * width * 0.15)
        
        # Game state tracking
        self.moves_made = set()  # For compatibility with existing code
        self.revealed = set()
        self.to_reveal_cnt = height * width - self.num_mines
        self.to_flag_cnt = self.num_mines
        self.flagged = set()
        
        # Logic AI knowledge
        self.mines = set()  # Known mines
        self.safes = set()  # Known safe cells
        self.inference_mines = set()
        self.inference_safes = set()
        self.knowledge = []
        
        # State arrays for constraint programming
        self.state = np.full((height, width), np.nan)  # Revealed cell values
        self.known = np.full((height, width), np.nan)  # Known mine/safe (1/0)
    
    def mark_mine(self, cell):
        """Mark a cell as containing a mine"""
        self.mines.add(cell)
        self.inference_mines.add(cell)
        self.known[cell] = 1
        for sentence in self.knowledge:
            sentence.mark_mine(cell)

    def mark_safe(self, cell):
        """Mark a cell as safe"""
        self.safes.add(cell)
        self.inference_safes.add(cell)
        self.known[cell] = 0
        for sentence in self.knowledge:
            sentence.mark_safe(cell)

    def knowledge_contains(self, sentence):
        """Check if knowledge base already contains a sentence"""
        for s in self.knowledge:
            if s.cells == sentence.cells and s.count == sentence.count:
                return True
        return False
    
    def add_knowledge(self, cell, count):
        """Add knowledge from revealing a cell"""
        self.state[cell] = count
        self.revealed.add(cell)
        self.moves_made.add(cell)  # For compatibility
        self.to_reveal_cnt -= 1
        self.mark_safe(cell)
        
        # Find unknown neighbors
        neighbors = set()
        for i in range(cell[0] - 1, cell[0] + 2):
            for j in range(cell[1] - 1, cell[1] + 2):
                if (i, j) != cell and 0 <= i < self.height and 0 <= j < self.width:
                    if (i, j) not in self.inference_safes and (i, j) not in self.inference_mines:
                        neighbors.add((i, j))
                    elif (i, j) in self.inference_mines:
                        count -= 1
        
        # Add new sentence to knowledge base
        new_sentence = Sentence(neighbors, count)
        if not self.knowledge_contains(new_sentence) and neighbors:
            self.knowledge.append(new_sentence)
            self.update_knowledge()

    def update_knowledge(self):
        """Update knowledge base by inferring new information"""
        while True:
            new_mines = set()
            new_safes = set()
            
            # Extract obvious conclusions from sentences
            for sentence in self.knowledge:
                new_mines |= sentence.known_mines()
                new_safes |= sentence.known_safes()

            if not new_mines and not new_safes:
                break

            # Apply new knowledge
            for cell in new_mines:
                self.mark_mine(cell)
            for cell in new_safes:
                self.mark_safe(cell)

        # Remove empty sentences
        self.knowledge = [s for s in self.knowledge if s.cells]

    def make_safe_move(self):
        """Return a known safe move"""
        for cell in self.inference_safes:
            if cell not in self.revealed:
                return cell
        return None

    def make_random_move(self):
        """Return a random unrevealed move"""
        choices = [(i, j) for i in range(self.height) for j in range(self.width)
                   if (i, j) not in self.revealed]
        if choices:
            return random.choice(choices)
        return None

    def make_smart_random_move(self):
        """Return a random move avoiding known mines"""
        choices = [(i, j) for i in range(self.height) for j in range(self.width)
                   if (i, j) not in self.revealed and (i, j) not in self.inference_mines]
        if choices:
            return random.choice(choices)
        return None
    
    # =====================================================
    # ADVANCED PROBABILITY METHODS FROM NOTEBOOK
    # =====================================================
    
    def bayesian_probabilities(self):
        """Calculate exact Bayesian probabilities by enumerating all possibilities"""
        probs = {}
        candidates = set()
        observations = []

        for sentence in self.knowledge:
            if 0 < sentence.count <= len(sentence.cells):
                observations.append(sentence)
                candidates.update(sentence.cells)

        candidate_list = list(candidates)
        n = len(candidate_list)
        
        if n == 0:
            return {}
            
        probs_count = defaultdict(int)

        # Enumerate all possible mine configurations
        for bits in itertools.product([0, 1], repeat=n):
            assignment = dict(zip(candidate_list, bits))
            # Check if this assignment satisfies all constraints
            if all(sum(assignment[cell] for cell in sentence.cells) == sentence.count 
                   for sentence in observations):
                for i in range(n):
                    probs_count[candidate_list[i]] += bits[i]

        total_valid = sum([1 for bits in itertools.product([0, 1], repeat=n)
                          if all(sum(dict(zip(candidate_list, bits))[cell] for cell in s.cells) == s.count
                                 for s in observations)])

        if total_valid == 0:
            return {}

        for cell in candidate_list:
            probs[cell] = probs_count[cell] / total_valid
        return probs
    
    def bayesian_probabilities_sampled(self, num_samples=100000):
        """Calculate approximate Bayesian probabilities using sampling"""
        probs = {}
        candidates = set()
        observations = []

        for sentence in self.knowledge:
            if 0 < sentence.count <= len(sentence.cells):
                observations.append(sentence)
                candidates.update(sentence.cells)

        candidate_list = list(candidates)
        n = len(candidate_list)

        if n == 0:
            return {}

        probs_count = defaultdict(int)
        total_valid = 0

        for _ in range(num_samples):
            # Generate random mine assignment
            bits = [random.randint(0, 1) for _ in range(n)]
            assignment = dict(zip(candidate_list, bits))

            # Check if assignment satisfies all constraints
            valid = True
            for sentence in observations:
                count = sum(assignment.get(cell, 0) for cell in sentence.cells)
                if count != sentence.count:
                    valid = False
                    break

            if valid:
                total_valid += 1
                for i in range(n):
                    probs_count[candidate_list[i]] += bits[i]

        if total_valid == 0:
            return {}

        for cell in candidate_list:
            probs[cell] = probs_count[cell] / total_valid
        return probs

    def cp_probabilities(self):
        """Calculate exact probabilities using constraint programming"""
        if not CONSTRAINT_PROGRAMMING_AVAILABLE:
            # Fallback to sampled probabilities
            return self.bayesian_probabilities_sampled()
            
        # Initialize probability array
        prob = np.full((self.height, self.width), np.nan)
        prob = self._cp_step(prob)
        
        # Convert to dictionary format
        result = {}
        for i in range(self.height):
            for j in range(self.width):
                if np.isnan(self.state[i, j]) and not np.isnan(prob[i, j]):
                    result[(i, j)] = prob[i, j]
        return result
    
    def _cp_step(self, prob):
        """Core constraint programming step"""
        components, num_components = self._components()
        c_counts = []
        c_probs = []
        
        # Solve each component individually
        for c in range(1, num_components + 1):
            areas, constraints = self._get_areas(components == c)
            
            # Create constraint programming problem
            problem = Problem()
            
            # Add variables for each area
            for v in areas.values():
                problem.addVariable(v, range(len(v) + 1))
            
            # Add constraints
            for constraint in constraints:
                problem.addConstraint(constraint, [v for k, v in areas.items() if constraint in k])
            
            # Limit total mines
            problem.addConstraint(MaxSumConstraint(self.to_flag_cnt), list(areas.values()))

            solutions = problem.getSolutions()
            if not solutions:
                continue
                
            model_count_by_m = {}
            model_prob_by_m = {}
            
            # Count models for each mine configuration
            for solution in solutions:
                m = sum(solution.values())
                model_count = self._count_models(solution)
                model_count_by_m[m] = model_count_by_m.get(m, 0) + model_count
                
                # Calculate probabilities for this solution
                model_prob = np.zeros(prob.shape)
                for area, m_area in solution.items():
                    if len(area) > 0:
                        model_prob[tuple(zip(*area))] = m_area / len(area)
                
                model_prob_by_m[m] = model_prob_by_m.get(m, np.zeros(prob.shape)) + model_count * model_prob
            
            # Normalize probabilities
            model_prob_by_m = {m: model_prob / model_count_by_m[m] 
                              for m, model_prob in model_prob_by_m.items()}
            c_probs.append(model_prob_by_m)
            c_counts.append(model_count_by_m)
        
        prob = self._combine_components(prob, c_probs, c_counts)
        return prob
    
    def _count_models(self, solution):
        """Count how many models are possible for a solution"""
        return reduce(mul, [self.combinations(len(area), m) for area, m in solution.items()], 1)
    
    def _combine_components(self, prob, c_probs, c_counts):
        """Combine probabilities from different components"""
        solution_mask = self.boundary(self.state) & np.isnan(self.known)
        unconstrained_squares = np.isnan(self.state) & ~solution_mask & np.isnan(self.known)
        n = unconstrained_squares.sum(dtype=int)
        
        if c_probs:
            min_mines = sum([min(d.keys()) for d in c_probs])
            max_mines = sum([max(d.keys()) for d in c_probs])
            weights = self._relative_weights(range(min_mines, min(max_mines, self.to_flag_cnt) + 1), n)
            
            total_weight = 0
            total_prob = np.zeros(prob.shape)
            
            # Combine all component combinations
            for c_ms in product(*[d.keys() for d in c_probs]):
                m = sum(c_ms)
                if self.to_flag_cnt - n <= m <= self.to_flag_cnt:
                    comb_prob = reduce(np.add, [c_probs[c][c_m] for c, c_m in enumerate(c_ms)])
                    comb_model_count = reduce(mul, [c_counts[c][c_m] for c, c_m in enumerate(c_ms)])
                    weight = weights[m] * comb_model_count
                    
                    total_weight += weight
                    total_prob += weight * comb_prob
            
            if total_weight > 0:
                total_prob /= total_weight
                prob[solution_mask] = total_prob[solution_mask]
        
        # Handle unconstrained squares
        if n > 0:
            remaining_mines = self.to_flag_cnt - prob[~np.isnan(prob) & np.isnan(self.known)].sum()
            prob[unconstrained_squares] = remaining_mines / n
        
        # Mark certain values
        certain_mask = np.isnan(self.known) & ((prob == 0) | (prob == 1))
        self.known[certain_mask] = prob[certain_mask]
        
        return prob
    
    def _relative_weights(self, ms_solution, n):
        """Compute relative weights for different mine counts"""
        if n == 0:
            return {m: 1 for m in ms_solution}
            
        ms = sorted(ms_solution, reverse=True)
        m = self.to_flag_cnt - ms[0]
        weight = 1
        weights = {}
        
        for m_next_solution in ms:
            m_next = self.to_flag_cnt - m_next_solution
            for m in range(m + 1, m_next + 1):
                if n == m:
                    weight *= 1 / m
                else:
                    weight *= (n - m) / m
            weights[m_next_solution] = weight
            
        return weights
    
    def _get_areas(self, mask):
        """Split masked area into constraint regions"""
        if not CONSTRAINT_PROGRAMMING_AVAILABLE:
            return {}, []
            
        # Find constraint-generating cells (numbered cells adjacent to boundary)
        constraints_mask = self.neighbors(mask) & ~np.isnan(self.state)
        
        constraint_map = {}
        state = deepcopy(self.state)
        
        # Create constraints from numbered cells
        for y in range(self.height):
            for x in range(self.width):
                if constraints_mask[y, x] == 0:
                    continue
                    
                count = 0
                # Count known mines around this cell
                for dy in [-1, 0, 1]:
                    for dx in [-1, 0, 1]:
                        ny, nx = y + dy, x + dx
                        if (dy == 0 and dx == 0) or not (0 <= ny < self.height and 0 <= nx < self.width):
                            continue
                        if self.known[ny, nx] == 1:
                            count += 1
                
                state[y, x] -= count
        
        for (y, x), num in zip(zip(*constraints_mask.nonzero()), state[constraints_mask]):
            constraint_map[(y, x)] = ExactSumConstraint(int(num))
        
        # Group cells by their constraint sets
        applied_constraints = np.empty(self.state.shape, dtype=object)
        for y, x in zip(*mask.nonzero()):
            applied_constraints[y, x] = []
        
        for (y, x), constraint in constraint_map.items():
            for ny, nx in zip(*self.neighbors_xy(x, y, mask.shape).nonzero()):
                if mask[ny, nx]:
                    applied_constraints[ny, nx].append(constraint)
        
        # Create area mapping
        mapping = {}
        for y, x in zip(*mask.nonzero()):
            constraints_set = tuple(sorted(applied_constraints[y, x], key=id))
            if constraints_set not in mapping:
                mapping[constraints_set] = []
            mapping[constraints_set].append((y, x))
        
        mapping = {k: tuple(v) for k, v in mapping.items()}
        constraint_list = list(set(constraint_map.values()))
        
        return mapping, constraint_list
    
    # Helper methods for binary operations
    def dilate(self, bool_ar):
        """Perform binary dilation with connectivity 2"""
        return binary_dilation(bool_ar, structure=generate_binary_structure(2, 2))

    def neighbors(self, bool_ar):
        """Return binary mask of neighboring cells"""
        return bool_ar ^ self.dilate(bool_ar)
    
    def neighbors_xy(self, x, y, shape):
        """Return neighbors of specific cell"""
        return self.neighbors(self.mask_xy(x, y, shape))

    def mask_xy(self, x, y, shape):
        """Create mask for single cell"""
        mask = np.zeros(shape, dtype=bool)
        mask[y, x] = True
        return mask
    
    def boundary(self, state):
        """Return boundary cells adjacent to revealed cells"""
        return self.neighbors(~np.isnan(state))
    
    def combinations(self, n, m):
        """Calculate combinations C(n,m)"""
        if m > n or m < 0:
            return 0
        return factorial(n) / (factorial(n - m) * factorial(m))
    
    def _components(self):
        """Find connected components in the game state"""
        # Find numbered cells next to unknown boundary
        numbers_mask = self.dilate(np.isnan(self.state) & np.isnan(self.known)) & ~np.isnan(self.state)
        structure = np.ones((3, 3), dtype=int)
        labeled, num_components = label(numbers_mask, structure=structure)
        
        # Get boundary sections for each component
        number_boundary_masks = [
            self.neighbors(labeled == c) & np.isnan(self.known) & np.isnan(self.state) 
            for c in range(1, num_components + 1)
        ]
        
        # Merge overlapping components
        i = 0
        while i < len(number_boundary_masks) - 1:
            j = i + 1
            while j < len(number_boundary_masks):
                if (number_boundary_masks[i] & number_boundary_masks[j]).any():
                    number_boundary_masks[i] = number_boundary_masks[i] | number_boundary_masks[j]
                    del number_boundary_masks[j]
                    i -= 1
                    break
                j += 1
            i += 1
        
        # Create final component labeling
        labeled = np.zeros(self.state.shape)
        num_components = len(number_boundary_masks)
        for c, mask in enumerate(number_boundary_masks, 1):
            labeled[mask] = c
        
        # Connect components that share constraints
        i = 1
        while i <= num_components - 1:
            j = i + 1
            while j <= num_components:
                if not np.isnan(self.state[self.dilate(labeled == i) & self.dilate(labeled == j)]).all():
                    labeled[labeled == j] = i
                    labeled[labeled > j] -= 1
                    num_components -= 1
                    i -= 1
                    break
                j += 1
            i += 1
        
        return labeled, num_components
    
    # =====================================================
    # HIGH-LEVEL MOVE SELECTION METHODS
    # =====================================================
    
    def make_enum_prob_move(self):
        """Make move using exact Bayesian probabilities"""
        probs = self.bayesian_probabilities()
        if not probs:
            return self.make_smart_random_move()
        min_prob = min(probs.values())
        candidates = [pos for pos, p in probs.items() if p == min_prob]
        return random.choice(candidates)
    
    def make_sampled_prob_move(self):
        """Make move using sampled Bayesian probabilities"""
        probs = self.bayesian_probabilities_sampled()
        if not probs:
            return self.make_smart_random_move()
        min_prob = min(probs.values())
        candidates = [pos for pos, p in probs.items() if p == min_prob]
        return random.choice(candidates)
    
    def make_cp_prob_move(self):
        """Make move using constraint programming probabilities"""
        probs = self.cp_probabilities()
        if not probs:
            return self.make_smart_random_move()
            
        # First mark any certain cells
        for cell, p in probs.items():
            if p == 1.0:
                self.mark_mine(cell)
            elif p == 0.0:
                self.mark_safe(cell)
        
        # Choose cell with lowest mine probability
        min_prob = min(probs.values())
        candidates = [pos for pos, p in probs.items() if p == min_prob]
        return random.choice(candidates)
    
    def make_flag(self):
        """Return a cell to flag as a mine"""
        for cell in self.inference_mines:
            if cell not in self.flagged and cell not in self.revealed:
                self.flagged.add(cell)
                self.to_flag_cnt -= 1
                return cell
        return None 