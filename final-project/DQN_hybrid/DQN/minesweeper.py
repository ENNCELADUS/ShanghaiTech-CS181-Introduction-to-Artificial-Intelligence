import itertools
import random
from copy import deepcopy

class Sentence():
    """
    Logical statement about a Minesweeper game
    A sentence consists of a set of board cells,
    and a count of the number of those cells which are mines.
    """

    def __init__(self, cells, count):
        self.cells = set(cells)
        self.count = count

    def __eq__(self, other):
        return self.cells == other.cells and self.count == other.count

    def __str__(self):
        return f"{self.cells} = {self.count}"

    def known_mines(self):
        """
        Returns the set of all cells in self.cells known to be mines.
        """
        return self.cells if len(self.cells) == self.count else set([])

    def known_safes(self):
        """
        Returns the set of all cells in self.cells known to be safe.
        """
        return self.cells if self.count == 0  else set([])

    def mark_mine(self, cell):
        """
        Updates internal knowledge representation given the fact that
        a cell is known to be a mine.
        """
        if cell in self.cells:
           self.cells.remove(cell)
           self.count -= 1

    def mark_safe(self, cell):
        """
        Updates internal knowledge representation given the fact that
        a cell is known to be safe.
        """
        if cell in self.cells:
           self.cells.remove(cell)


class MinesweeperAI():
    """
    Minesweeper game player using logical reasoning
    """

    def __init__(self, height=8, width=8):
        # Set initial height and width
        self.height = height
        self.width = width

        # Keep track of which cells have been clicked on
        self.moves_made = set()

        # Keep track of cells known to be safe or mines
        self.mines = set()
        self.safes = set()

        # List of sentences about the game known to be true
        self.knowledge = []

    def mark_mine(self, cell):
        """
        Marks a cell as a mine, and updates all knowledge
        to mark that cell as a mine as well.
        """
        self.mines.add(cell)
        for sentence in self.knowledge:
            sentence.mark_mine(cell)

    def mark_safe(self, cell):
        """
        Marks a cell as safe, and updates all knowledge
        to mark that cell as safe as well.
        """
        self.safes.add(cell)
        for sentence in self.knowledge:
            sentence.mark_safe(cell)

    def knowledge_contains(self, sentence):
        """Check if knowledge already contains this sentence"""
        for s in self.knowledge:
            if s == sentence:
               return True
        return False

    def add_knowledge(self, cell, count):
        """
        Called when the Minesweeper board tells us, for a given
        safe cell, how many neighboring cells have mines in them.
        """
        # Mark the cell as a move that has been made
        self.moves_made.add(cell)  
        # Mark the cell as safe
        self.mark_safe(cell)
        
        # Add a new sentence to the AI's knowledge base
        i, j = cell
        cells = []
        for row in range(max(i-1, 0), min(i+2, self.height)):
            for col in range(max(j-1, 0), min(j+2, self.width)):
                if (row, col) in self.mines:
                   count -= 1  # If some mines in the neighbors are already known
                if (not (row, col) in self.safes) and (not (row, col) in self.mines):
                   cells.append((row, col))
        
        sentence = Sentence(cells, count)
        
        if not self.knowledge_contains(sentence):
            self.knowledge.append(sentence)
            
            # Mark any additional cells as safe or as mines
            sentence1 = deepcopy(sentence)
            for c in sentence1.known_safes():
                self.mark_safe(c)
            for c in sentence1.known_mines():
                self.mark_mine(c)
            
            # Add any new sentences to the AI's knowledge base
            for s in self.knowledge:
                sentence2 = None
                m, n = len(sentence.cells), len(s.cells)
                common = sentence.cells.intersection(s.cells)
                l = len(common)
                
                if sentence == s or l != min(m, n):
                    continue               
                elif l == m:  # sentence.cells is subset of s.cells
                    sentence2 = Sentence(s.cells - sentence.cells, s.count - sentence.count)
                elif l == n:  # s.cells is subset of sentence.cells
                    sentence2 = Sentence(sentence.cells - s.cells, sentence.count - s.count)
                
                if sentence2 and not self.knowledge_contains(sentence2):
                   self.knowledge.append(sentence2)
                   sent = deepcopy(sentence2)
                   for c in sent.known_safes():
                       self.mark_safe(c)
                   for c in sent.known_mines():
                       self.mark_mine(c)
        
        # Clean up empty sentences
        self.knowledge = list(filter(lambda x: len(x.cells) != 0, self.knowledge))

    def make_safe_move(self):
        """
        Returns a safe cell to choose on the Minesweeper board.
        The move must be known to be safe, and not already a move
        that has been made.
        """
        safe_moves = self.safes - self.moves_made
        if len(safe_moves) > 0:
           return safe_moves.pop()
        else:
           return None

    def make_random_move(self):
        """
        Returns a move to make on the Minesweeper board.
        Should choose randomly among cells that:
            1) have not already been chosen, and
            2) are not known to be mines
        """
        moves_mines = self.moves_made.union(self.mines)
        if len(moves_mines) == self.width * self.height:
           return None
        cells = list(set(itertools.product(range(self.height), range(self.width))) - set(moves_mines))
        return random.choice(cells) 