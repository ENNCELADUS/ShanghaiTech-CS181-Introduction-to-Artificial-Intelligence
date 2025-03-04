# searchAgents.py
# ---------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


"""
This file contains all of the agents that can be selected to control Pacman.  To
select an agent, use the '-p' option when running pacman.py.  Arguments can be
passed to your agent using '-a'.  For example, to load a SearchAgent that uses
depth first search (dfs), run the following command:

> python pacman.py -p SearchAgent -a fn=depthFirstSearch

Commands to invoke other search strategies can be found in the project
description.

Please only change the parts of the file you are asked to.  Look for the lines
that say

"*** YOUR CODE HERE ***"

The parts you fill in start about 3/4 of the way down.  Follow the project
description for details.

Good luck and happy searching!
"""

from typing import List, Tuple, Any
from game import Directions
from game import Agent
from game import Actions
import util
import time
import search
import pacman

class GoWestAgent(Agent):
    "An agent that goes West until it can't."

    def getAction(self, state):
        "The agent receives a GameState (defined in pacman.py)."
        if Directions.WEST in state.getLegalPacmanActions():
            return Directions.WEST
        else:
            return Directions.STOP

#######################################################
# This portion is written for you, but will only work #
#       after you fill in parts of search.py          #
#######################################################

class SearchAgent(Agent):
    """
    This very general search agent finds a path using a supplied search
    algorithm for a supplied search problem, then returns actions to follow that
    path.

    As a default, this agent runs DFS on a PositionSearchProblem to find
    location (1,1)

    Options for fn include:
      depthFirstSearch or dfs
      breadthFirstSearch or bfs


    Note: You should NOT change any code in SearchAgent
    """

    def __init__(self, fn='depthFirstSearch', prob='PositionSearchProblem', heuristic='nullHeuristic'):
        # Warning: some advanced Python magic is employed below to find the right functions and problems

        # Get the search function from the name and heuristic
        if fn not in dir(search):
            raise AttributeError(fn + ' is not a search function in search.py.')
        func = getattr(search, fn)
        if 'heuristic' not in func.__code__.co_varnames:
            print('[SearchAgent] using function ' + fn)
            self.searchFunction = func
        else:
            if heuristic in globals().keys():
                heur = globals()[heuristic]
            elif heuristic in dir(search):
                heur = getattr(search, heuristic)
            else:
                raise AttributeError(heuristic + ' is not a function in searchAgents.py or search.py.')
            print('[SearchAgent] using function %s and heuristic %s' % (fn, heuristic))
            # Note: this bit of Python trickery combines the search algorithm and the heuristic
            self.searchFunction = lambda x: func(x, heuristic=heur)

        # Get the search problem type from the name
        if prob not in globals().keys() or not prob.endswith('Problem'):
            raise AttributeError(prob + ' is not a search problem type in SearchAgents.py.')
        self.searchType = globals()[prob]
        print('[SearchAgent] using problem type ' + prob)

    def registerInitialState(self, state):
        """
        This is the first time that the agent sees the layout of the game
        board. Here, we choose a path to the goal. In this phase, the agent
        should compute the path to the goal and store it in a local variable.
        All of the work is done in this method!

        state: a GameState object (pacman.py)
        """
        if self.searchFunction == None: raise Exception("No search function provided for SearchAgent")
        starttime = time.time()
        problem = self.searchType(state) # Makes a new search problem
        self.actions  = self.searchFunction(problem) # Find a path
        if self.actions == None:
            self.actions = []
        totalCost = problem.getCostOfActions(self.actions)
        print('Path found with total cost of %d in %.1f seconds' % (totalCost, time.time() - starttime))
        if '_expanded' in dir(problem): print('Search nodes expanded: %d' % problem._expanded)

    def getAction(self, state):
        """
        Returns the next action in the path chosen earlier (in
        registerInitialState).  Return Directions.STOP if there is no further
        action to take.

        state: a GameState object (pacman.py)
        """
        if 'actionIndex' not in dir(self): self.actionIndex = 0
        i = self.actionIndex
        self.actionIndex += 1
        if i < len(self.actions):
            return self.actions[i]
        else:
            return Directions.STOP

class PositionSearchProblem(search.SearchProblem):
    """
    A search problem defines the state space, start state, goal test, successor
    function and cost function.  This search problem can be used to find paths
    to a particular point on the pacman board.

    The state space consists of (x,y) positions in a pacman game.

    Note: this search problem is fully specified; you should NOT change it.
    """

    def __init__(self, gameState, costFn = lambda x: 1, goal=(1,1), start=None, warn=True, visualize=True):
        """
        Stores the start and goal.

        gameState: A GameState object (pacman.py)
        costFn: A function from a search state (tuple) to a non-negative number
        goal: A position in the gameState
        """
        self.walls = gameState.getWalls()
        self.startState = gameState.getPacmanPosition()
        if start != None: self.startState = start
        self.goal = goal
        self.costFn = costFn
        self.visualize = visualize
        if warn and (gameState.getNumFood() != 1 or not gameState.hasFood(*goal)):
            print('Warning: this does not look like a regular search maze')

        # For display purposes
        self._visited, self._visitedlist, self._expanded = {}, [], 0 # DO NOT CHANGE

    def getStartState(self):
        return self.startState

    def isGoalState(self, state):
        isGoal = state == self.goal

        # For display purposes only
        if isGoal and self.visualize:
            self._visitedlist.append(state)
            import __main__
            if '_display' in dir(__main__):
                if 'drawExpandedCells' in dir(__main__._display): #@UndefinedVariable
                    __main__._display.drawExpandedCells(self._visitedlist) #@UndefinedVariable

        return isGoal

    def getSuccessors(self, state):
        """
        Returns successor states, the actions they require, and a cost of 1.

         As noted in search.py:
             For a given state, this should return a list of triples,
         (successor, action, stepCost), where 'successor' is a
         successor to the current state, 'action' is the action
         required to get there, and 'stepCost' is the incremental
         cost of expanding to that successor
        """

        successors = []
        for action in [Directions.NORTH, Directions.SOUTH, Directions.EAST, Directions.WEST]:
            x,y = state
            dx, dy = Actions.directionToVector(action)
            nextx, nexty = int(x + dx), int(y + dy)
            if not self.walls[nextx][nexty]:
                nextState = (nextx, nexty)
                cost = self.costFn(nextState)
                successors.append( ( nextState, action, cost) )

        # Bookkeeping for display purposes
        self._expanded += 1 # DO NOT CHANGE
        if state not in self._visited:
            self._visited[state] = True
            self._visitedlist.append(state)

        return successors

    def getCostOfActions(self, actions):
        """
        Returns the cost of a particular sequence of actions. If those actions
        include an illegal move, return 999999.
        """
        if actions == None: return 999999
        x,y= self.getStartState()
        cost = 0
        for action in actions:
            # Check figure out the next state and see whether its' legal
            dx, dy = Actions.directionToVector(action)
            x, y = int(x + dx), int(y + dy)
            if self.walls[x][y]: return 999999
            cost += self.costFn((x,y))
        return cost

class StayEastSearchAgent(SearchAgent):
    """
    An agent for position search with a cost function that penalizes being in
    positions on the West side of the board.

    The cost function for stepping into a position (x,y) is 1/2^x.
    """
    def __init__(self):
        self.searchFunction = search.uniformCostSearch
        costFn = lambda pos: .5 ** pos[0]
        self.searchType = lambda state: PositionSearchProblem(state, costFn, (1, 1), None, False)

class StayWestSearchAgent(SearchAgent):
    """
    An agent for position search with a cost function that penalizes being in
    positions on the East side of the board.

    The cost function for stepping into a position (x,y) is 2^x.
    """
    def __init__(self):
        self.searchFunction = search.uniformCostSearch
        costFn = lambda pos: 2 ** pos[0]
        self.searchType = lambda state: PositionSearchProblem(state, costFn)

def manhattanHeuristic(position, problem, info={}):
    "The Manhattan distance heuristic for a PositionSearchProblem"
    xy1 = position
    xy2 = problem.goal
    return abs(xy1[0] - xy2[0]) + abs(xy1[1] - xy2[1])

def euclideanHeuristic(position, problem, info={}):
    "The Euclidean distance heuristic for a PositionSearchProblem"
    xy1 = position
    xy2 = problem.goal
    return ( (xy1[0] - xy2[0]) ** 2 + (xy1[1] - xy2[1]) ** 2 ) ** 0.5

#####################################################
# This portion is incomplete.  Time to write code!  #
#####################################################

class CornersProblem(search.SearchProblem):
    """
    This search problem finds paths through all four corners of a layout.

    You must select a suitable state space and successor function
    """

    def __init__(self, startingGameState: pacman.GameState):
        """
        Stores the walls, pacman's starting position and corners.
        """
        self.walls = startingGameState.getWalls()
        self.startingPosition = startingGameState.getPacmanPosition()
        top, right = self.walls.height-2, self.walls.width-2
        self.corners = ((1,1), (1,top), (right, 1), (right, top))
        for corner in self.corners:
            if not startingGameState.hasFood(*corner):
                print('Warning: no food in corner ' + str(corner))
        self._expanded = 0 # DO NOT CHANGE; Number of search nodes expanded
        # Please add any code here which you would like to use
        # in initializing the problem
        "*** YOUR CODE HERE ***"

    def getStartState(self):
        """
        Returns the start state (in your state space, not the full Pacman state
        space)
        """
        "*** YOUR CODE HERE ***"
        # State represented as: (position, unvisited corners)
        return (self.startingPosition, tuple(self.corners))

    def isGoalState(self, state: Any):
        """
        Returns whether this search state is a goal state of the problem.
        """
        "*** YOUR CODE HERE ***"
        position, unvisited = state
        return not unvisited

    def getSuccessors(self, state: Any):
        """
        Returns successor states, the actions they require, and a cost of 1.

         As noted in search.py:
            For a given state, this should return a list of triples, (successor,
            action, stepCost), where 'successor' is a successor to the current
            state, 'action' is the action required to get there, and 'stepCost'
            is the incremental cost of expanding to that successor
        """

        successors = []
        position, unvisited_corners = state
        
        for action in [Directions.NORTH, Directions.SOUTH, Directions.EAST, Directions.WEST]:
            x, y = position
            dx, dy = Actions.directionToVector(action)
            next_x, next_y = int(x + dx), int(y + dy)
            
            # Check if hits wall
            if not self.walls[next_x][next_y]:
                next_position = (next_x, next_y)
                
                # Check if reached a corner
                new_unvisited = tuple(c for c in unvisited_corners if c != next_position)
                
                new_state = (next_position, new_unvisited)
                successors.append((new_state, action, 1))
        
        self._expanded += 1
        return successors

    def getCostOfActions(self, actions):
        """
        Returns the cost of a particular sequence of actions.  If those actions
        include an illegal move, return 999999.  This is implemented for you.
        """
        if actions == None: return 999999
        x,y= self.startingPosition
        for action in actions:
            dx, dy = Actions.directionToVector(action)
            x, y = int(x + dx), int(y + dy)
            if self.walls[x][y]: return 999999
        return len(actions)


def cornersHeuristic(state: Any, problem: CornersProblem):
    """
        A heuristic for the CornersProblem that you defined.

      state:   The current search state
               (a data structure you chose in your search problem)

      problem: The CornersProblem instance for this layout.

    This function should always return a number that is a lower bound on the
    shortest path from the state to a goal of the problem; i.e.  it should be
    admissible (as well as consistent).
    """
    corners = problem.corners # These are the corner coordinates
    walls = problem.walls # These are the walls of the maze, as a Grid (game.py)

    "*** YOUR CODE HERE ***"
    position, unvisited_corners = state
    
    if len(unvisited_corners) == 0:
        return 0
    
    # Calculate Manhattan distance from current position to each unvisited corner
    total_distance = 0
    current_pos = position
    
    # Greedy approach: always choose the closest corner
    while len(unvisited_corners) > 0:
        min_distance = float('inf')
        closest_corner = None
        
        for corner in unvisited_corners:
            distance = util.manhattanDistance(current_pos, corner)
            if distance < min_distance:
                min_distance = distance
                closest_corner = corner
        
        total_distance += min_distance
        current_pos = closest_corner
        unvisited_corners = tuple(c for c in unvisited_corners if c != closest_corner)
    
    return total_distance

class AStarCornersAgent(SearchAgent):
    "A SearchAgent for FoodSearchProblem using A* and your foodHeuristic"
    def __init__(self):
        self.searchFunction = lambda prob: search.aStarSearch(prob, cornersHeuristic)
        self.searchType = CornersProblem

class FoodSearchProblem:
    """
    A search problem associated with finding the a path that collects all of the
    food (dots) in a Pacman game.

    A search state in this problem is a tuple ( pacmanPosition, foodGrid ) where
      pacmanPosition: a tuple (x,y) of integers specifying Pacman's position
      foodGrid:       a Grid (see game.py) of either True or False, specifying remaining food
    """
    def __init__(self, startingGameState: pacman.GameState):
        self.start = (startingGameState.getPacmanPosition(), startingGameState.getFood())
        self.walls = startingGameState.getWalls()
        self.startingGameState = startingGameState
        self._expanded = 0 # DO NOT CHANGE
        self.heuristicInfo = {} # A dictionary for the heuristic to store information

    def getStartState(self):
        return self.start

    def isGoalState(self, state):
        return state[1].count() == 0

    def getSuccessors(self, state):
        "Returns successor states, the actions they require, and a cost of 1."
        successors = []
        self._expanded += 1 # DO NOT CHANGE
        for direction in [Directions.NORTH, Directions.SOUTH, Directions.EAST, Directions.WEST]:
            x,y = state[0]
            dx, dy = Actions.directionToVector(direction)
            nextx, nexty = int(x + dx), int(y + dy)
            if not self.walls[nextx][nexty]:
                nextFood = state[1].copy()
                nextFood[nextx][nexty] = False
                successors.append( ( ((nextx, nexty), nextFood), direction, 1) )
        return successors

    def getCostOfActions(self, actions):
        """Returns the cost of a particular sequence of actions.  If those actions
        include an illegal move, return 999999"""
        x,y= self.getStartState()[0]
        cost = 0
        for action in actions:
            # figure out the next state and see whether it's legal
            dx, dy = Actions.directionToVector(action)
            x, y = int(x + dx), int(y + dy)
            if self.walls[x][y]:
                return 999999
            cost += 1
        return cost

class AStarFoodSearchAgent(SearchAgent):
    "A SearchAgent for FoodSearchProblem using A* and your foodHeuristic"
    def __init__(self):
        self.searchFunction = lambda prob: search.aStarSearch(prob, foodHeuristic)
        self.searchType = FoodSearchProblem

def foodHeuristic(state: Tuple[Tuple, List[List]], problem: FoodSearchProblem):
    """
    Your heuristic for the FoodSearchProblem goes here.

    This heuristic must be consistent to ensure correctness.  First, try to come
    up with an admissible heuristic; almost all admissible heuristics will be
    consistent as well.

    If using A* ever finds a solution that is worse uniform cost search finds,
    your heuristic is *not* consistent, and probably not admissible!  On the
    other hand, inadmissible or inconsistent heuristics may find optimal
    solutions, so be careful.

    The state is a tuple ( pacmanPosition, foodGrid ) where foodGrid is a Grid
    (see game.py) of either True or False. You can call foodGrid.asList() to get
    a list of food coordinates instead.

    If you want access to info like walls, capsules, etc., you can query the
    problem.  For example, problem.walls gives you a Grid of where the walls
    are.

    If you want to *store* information to be reused in other calls to the
    heuristic, there is a dictionary called problem.heuristicInfo that you can
    use. For example, if you only want to count the walls once and store that
    value, try: problem.heuristicInfo['wallCount'] = problem.walls.count()
    Subsequent calls to this heuristic can access
    problem.heuristicInfo['wallCount']
    """
    position, foodGrid = state
    "*** YOUR CODE HERE ***"
    # Get list of food positions
    food_list = foodGrid.asList()
    
    # If no food left, return 0
    if not food_list:
        return 0
    
    # Calculate Manhattan distances to all food
    max_distance = 0
    for food_pos in food_list:
        distance = util.manhattanDistance(position, food_pos)
        max_distance = max(max_distance, distance)
    
    return max_distance

class ClosestDotSearchAgent(SearchAgent):
    "Search for all food using a sequence of searches"
    def registerInitialState(self, state):
        self.actions = []
        currentState = state
        while(currentState.getFood().count() > 0):
            nextPathSegment = self.findPathToClosestDot(currentState) # The missing piece
            self.actions += nextPathSegment
            for action in nextPathSegment:
                legal = currentState.getLegalActions()
                if action not in legal:
                    t = (str(action), str(currentState))
                    raise Exception('findPathToClosestDot returned an illegal move: %s!\n%s' % t)
                currentState = currentState.generateSuccessor(0, action)
        self.actionIndex = 0
        print('Path found with cost %d.' % len(self.actions))

    def findPathToClosestDot(self, gameState: pacman.GameState):
        """
        Returns a path (a list of actions) to the closest dot, starting from
        gameState.
        """
        # Here are some useful elements of the startState
        startPosition = gameState.getPacmanPosition()
        food = gameState.getFood()
        walls = gameState.getWalls()
        problem = AnyFoodSearchProblem(gameState)

        "*** YOUR CODE HERE ***"
        # Use breadth-first search to find the closest food dot
        return search.bfs(problem)

class AnyFoodSearchProblem(PositionSearchProblem):
    """
    A search problem for finding a path to any food.

    This search problem is just like the PositionSearchProblem, but has a
    different goal test, which you need to fill in below.  The state space and
    successor function do not need to be changed.

    The class definition above, AnyFoodSearchProblem(PositionSearchProblem),
    inherits the methods of the PositionSearchProblem.

    You can use this search problem to help you fill in the findPathToClosestDot
    method.
    """

    def __init__(self, gameState):
        "Stores information from the gameState.  You don't need to change this."
        # Store the food for later reference
        self.food = gameState.getFood()

        # Store info for the PositionSearchProblem (no need to change this)
        self.walls = gameState.getWalls()
        self.startState = gameState.getPacmanPosition()
        self.costFn = lambda x: 1
        self._visited, self._visitedlist, self._expanded = {}, [], 0 # DO NOT CHANGE

    def isGoalState(self, state: Tuple[int, int]):
        """
        The state is Pacman's position. Fill this in with a goal test that will
        complete the problem definition.
        """
        x, y = state
        return self.food[x][y]

def mazeDistance(point1: Tuple[int, int], point2: Tuple[int, int], gameState: pacman.GameState) -> int:
    """
    Returns the maze distance between any two points, using the search functions
    you have already built. The gameState can be any game state -- Pacman's
    position in that state is ignored.

    Example usage: mazeDistance( (2,4), (5,6), gameState)

    This might be a useful helper function for your ApproximateSearchAgent.
    """
    x1, y1 = point1
    x2, y2 = point2
    walls = gameState.getWalls()
    assert not walls[x1][y1], 'point1 is a wall: ' + str(point1)
    assert not walls[x2][y2], 'point2 is a wall: ' + str(point2)
    prob = PositionSearchProblem(gameState, start=point1, goal=point2, warn=False, visualize=False)
    return len(search.bfs(prob))

class ApproximateSearchAgent(Agent):
    """
    Your agent for the mini-contest.
    
    You can use any method you want and search to compute a path.
    """
    def registerInitialState(self, state):
        "This method is called before any moves are made."
        self.startTime = time.time()
        self.actions = []
        self.actionIndex = 0
        
        # Compute an efficient path to collect all food
        self.actions = self.findEfficientPath(state)
        print('Path found with cost %d.' % len(self.actions))
    
    def findEfficientPath(self, gameState):
        """Find an efficient path to collect all food"""
        # Get all food positions
        foodList = gameState.getFood().asList()
        if not foodList:
            return []
        
        # If there are only a few food dots, use a brute force approach
        if len(foodList) <= 8:
            return self.findOptimalPathForSmallFoodSet(foodList, gameState)
        
        # Try different approaches and pick the best one
        paths = []
        
        # 1. TSP-like approach with 2-opt improvement
        paths.append(self.tspApproach(gameState, foodList))
        
        # 2. Cluster-based approach with smaller clusters
        paths.append(self.clusterBasedApproach(gameState, foodList, 3))  # Smaller grid size
        
        # 3. Cluster-based approach with larger clusters
        paths.append(self.clusterBasedApproach(gameState, foodList, 5))  # Larger grid size
        
        # 4. Greedy approach with occasional skipping
        paths.append(self.greedyWithSkipping(gameState, foodList))
        
        # Choose the shortest path
        return min(paths, key=len)
    
    def greedyWithSkipping(self, gameState, foodList):
        """Greedy approach that occasionally skips nearby food to get to denser regions"""
        if not foodList:
            return []
            
        # If there are only a few food dots, use a brute force approach
        if len(foodList) <= 8:
            return self.findOptimalPathForSmallFoodSet(foodList, gameState)
        
        position = gameState.getPacmanPosition()
        path = []
        remaining_food = foodList.copy()
        
        # Calculate food density for each food
        food_density = {}
        for food in foodList:
            nearby_count = sum(1 for f in foodList if self.getMazeDistance(food, f, gameState) <= 5)
            food_density[food] = nearby_count
        
        while remaining_food:
            # Occasionally skip to a high-density region if we're in a sparse area
            if len(remaining_food) > len(foodList) / 2:  # Only in the first half of collection
                current_density = sum(food_density[f] for f in remaining_food if self.getMazeDistance(position, f, gameState) <= 3)
                
                if current_density < 3:  # We're in a sparse region
                    # Find a high-density food that's not too far
                    dense_foods = sorted(remaining_food, key=lambda f: (-food_density[f], self.getMazeDistance(position, f, gameState)))
                    
                    for dense_food in dense_foods[:3]:  # Consider top 3 dense foods
                        if food_density[dense_food] > 5 and self.getMazeDistance(position, dense_food, gameState) < 15:
                            # Go to this dense region
                            problem = PositionSearchProblem(gameState, start=position, goal=dense_food, warn=False, visualize=False)
                            path_segment = search.bfs(problem)
                            path.extend(path_segment)
                            position = dense_food
                            remaining_food.remove(dense_food)
                            break
            
            # Regular greedy approach
            if remaining_food:
                # Find the closest food
                closest_food = min(remaining_food, key=lambda food: self.getMazeDistance(position, food, gameState))
                
                # Find path to this food
                problem = PositionSearchProblem(gameState, start=position, goal=closest_food, warn=False, visualize=False)
                path_segment = search.bfs(problem)
                path.extend(path_segment)
                
                # Update position
                position = closest_food
                remaining_food.remove(closest_food)
        
        return path
    
    def tspApproach(self, gameState, foodList):
        """TSP-like approach with 2-opt improvement"""
        if not foodList:
            return []
            
        # If there are only a few food dots, use a brute force approach
        if len(foodList) <= 8:
            return self.findOptimalPathForSmallFoodSet(foodList, gameState)
        
        # Start with a greedy nearest neighbor tour
        position = gameState.getPacmanPosition()
        tour = [position]
        remaining_food = foodList.copy()
        
        # Use a farthest-insertion heuristic for better initial tours
        if len(foodList) > 20:
            # Start with the farthest food from Pacman
            farthest_food = max(remaining_food, key=lambda food: self.getMazeDistance(position, food, gameState))
            tour.append(farthest_food)
            remaining_food.remove(farthest_food)
            
            # Add the farthest food from the first two points
            if remaining_food:
                second_farthest = max(remaining_food, key=lambda food: min(
                    self.getMazeDistance(position, food, gameState),
                    self.getMazeDistance(farthest_food, food, gameState)
                ))
                tour.append(second_farthest)
                remaining_food.remove(second_farthest)
            
            # Now add the rest using insertion heuristic
            while remaining_food:
                # Find the food that's farthest from the tour
                next_food = max(remaining_food, key=lambda food: min(
                    self.getMazeDistance(tour[i], food, gameState) for i in range(len(tour))
                ))
                
                # Find the best place to insert it in the tour
                best_increase = float('inf')
                best_pos = 0
                
                for i in range(len(tour)):
                    j = (i + 1) % len(tour)
                    # Calculate the increase in tour length if we insert here
                    increase = (self.getMazeDistance(tour[i], next_food, gameState) + 
                               self.getMazeDistance(next_food, tour[j], gameState) - 
                               self.getMazeDistance(tour[i], tour[j], gameState))
                    
                    if increase < best_increase:
                        best_increase = increase
                        best_pos = j
                
                # Insert the food at the best position
                tour.insert(best_pos, next_food)
                remaining_food.remove(next_food)
        else:
            # For smaller food sets, use nearest neighbor
            while remaining_food:
                # Find the closest food
                closest_food = min(remaining_food, key=lambda food: self.getMazeDistance(tour[-1], food, gameState))
                tour.append(closest_food)
                remaining_food.remove(closest_food)
        
        # Apply 2-opt improvement
        improved = True
        max_iterations = 100  # Limit the number of iterations to avoid excessive computation
        iteration = 0
        
        while improved and iteration < max_iterations:
            improved = False
            iteration += 1
            
            for i in range(1, len(tour) - 2):
                for j in range(i + 1, min(i + 10, len(tour) - 1)):  # Limit the range to avoid excessive computation
                    # Calculate current distance
                    current_distance = (self.getMazeDistance(tour[i-1], tour[i], gameState) + 
                                       self.getMazeDistance(tour[j], tour[j+1], gameState))
                    
                    # Calculate new distance if we swap
                    new_distance = (self.getMazeDistance(tour[i-1], tour[j], gameState) + 
                                   self.getMazeDistance(tour[i], tour[j+1], gameState))
                    
                    if new_distance < current_distance:
                        # Reverse the segment between i and j
                        tour[i:j+1] = reversed(tour[i:j+1])
                        improved = True
                        break
                if improved:
                    break
        
        # Convert tour to a path
        path = []
        for i in range(1, len(tour)):
            problem = PositionSearchProblem(gameState, start=tour[i-1], goal=tour[i], warn=False, visualize=False)
            path_segment = search.bfs(problem)
            path.extend(path_segment)
        
        return path
    
    def clusterBasedApproach(self, gameState, foodList, grid_size):
        """Cluster-based approach for finding an efficient path"""
        if not foodList:
            return []
            
        # If there are only a few food dots, use a brute force approach
        if len(foodList) <= 8:
            return self.findOptimalPathForSmallFoodSet(foodList, gameState)
        
        # Simple clustering based on grid regions
        # Group food into clusters
        clusters = {}
        for food in foodList:
            grid_x = food[0] // grid_size
            grid_y = food[1] // grid_size
            grid_pos = (grid_x, grid_y)
            
            if grid_pos not in clusters:
                clusters[grid_pos] = []
            clusters[grid_pos].append(food)
        
        # Find centroids for each cluster
        centroids = {}
        for grid_pos, foods in clusters.items():
            if not foods:
                continue
                
            # Use the food closest to the geometric center as the centroid
            avg_x = sum(f[0] for f in foods) / len(foods)
            avg_y = sum(f[1] for f in foods) / len(foods)
            
            centroid = min(foods, key=lambda f: (f[0]-avg_x)**2 + (f[1]-avg_y)**2)
            centroids[grid_pos] = centroid
        
        # Find the best order to visit clusters using a TSP-like approach
        position = gameState.getPacmanPosition()
        cluster_tour = [position]
        remaining_clusters = list(centroids.keys())
        
        # Greedy nearest neighbor for clusters
        while remaining_clusters:
            # Find the closest cluster
            closest_cluster = min(remaining_clusters, 
                                 key=lambda c: self.getMazeDistance(cluster_tour[-1], centroids[c], gameState))
            cluster_tour.append(centroids[closest_cluster])
            remaining_clusters.remove(closest_cluster)
        
        # Convert cluster tour to a path
        path = []
        current_pos = position
        
        # For each cluster in the tour
        for i in range(1, len(cluster_tour)):
            cluster_centroid = cluster_tour[i]
            
            # Find which cluster this centroid belongs to
            cluster_pos = None
            for pos, centroid in centroids.items():
                if centroid == cluster_centroid:
                    cluster_pos = pos
                    break
            
            if cluster_pos is None:
                continue
                
            # Get all food in this cluster
            cluster_foods = clusters[cluster_pos]
            
            # If the cluster has only one food, just go to it
            if len(cluster_foods) == 1:
                problem = PositionSearchProblem(gameState, start=current_pos, goal=cluster_foods[0], warn=False, visualize=False)
                path_segment = search.bfs(problem)
                path.extend(path_segment)
                current_pos = cluster_foods[0]
                continue
            
            # For clusters with multiple food, solve a mini-TSP
            if len(cluster_foods) <= 8:
                # For small clusters, use brute force
                mini_path = self.findOptimalPathForSmallFoodSet(cluster_foods, gameState, current_pos)
                path.extend(mini_path)
                
                # Update current position to the last food in the cluster
                if mini_path:
                    # Simulate following the path to find the end position
                    for action in mini_path:
                        dx, dy = Actions.directionToVector(action)
                        current_pos = (int(current_pos[0] + dx), int(current_pos[1] + dy))
            else:
                # For larger clusters, use nearest neighbor
                remaining_foods = cluster_foods.copy()
                
                while remaining_foods:
                    # Find the closest food in the cluster
                    closest_food = min(remaining_foods, 
                                      key=lambda f: self.getMazeDistance(current_pos, f, gameState))
                    
                    # Find path to this food
                    problem = PositionSearchProblem(gameState, start=current_pos, goal=closest_food, warn=False, visualize=False)
                    path_segment = search.bfs(problem)
                    path.extend(path_segment)
                    
                    # Update position
                    current_pos = closest_food
                    remaining_foods.remove(closest_food)
        
        return path
    
    def findOptimalPathForSmallFoodSet(self, foodList, gameState, start_pos=None):
        """Find an optimal path through a small set of food dots"""
        import itertools
        
        if not foodList:
            return []
        
        # Use the provided start position or get Pacman's position
        position = start_pos if start_pos is not None else gameState.getPacmanPosition()
        
        # Try all permutations of food dots
        bestPath = []
        shortestLength = float('inf')
        
        # For larger sets, limit the number of permutations we try
        if len(foodList) > 8:
            # Use a greedy approach instead
            remaining_food = foodList.copy()
            current_pos = position
            path = []
            
            while remaining_food:
                # Find the closest food
                closest_food = min(remaining_food, key=lambda food: self.getMazeDistance(current_pos, food, gameState))
                
                # Find path to this food
                problem = PositionSearchProblem(gameState, start=current_pos, goal=closest_food, warn=False, visualize=False)
                path_segment = search.bfs(problem)
                path.extend(path_segment)
                
                # Update position
                current_pos = closest_food
                remaining_food.remove(closest_food)
            
            return path
        
        for perm in itertools.permutations(foodList):
            # Calculate path length for this permutation
            pathLength = 0
            currentPos = position
            path = []
            
            for food in perm:
                # Calculate path to next food
                problem = PositionSearchProblem(gameState, start=currentPos, goal=food, warn=False, visualize=False)
                pathToFood = search.bfs(problem)
                pathLength += len(pathToFood)
                path.extend(pathToFood)
                
                # Update position without modifying the game state
                currentPos = food  # Simplification: food position is the result of following the path
            
            # Update best path if this one is shorter
            if pathLength < shortestLength:
                shortestLength = pathLength
                bestPath = path
        
        return bestPath
    
    def getMazeDistance(self, pos1, pos2, gameState):
        """Returns the maze distance between any two points"""
        # Check if we've already computed this distance
        if not hasattr(self, 'distance_cache'):
            self.distance_cache = {}
            
        if (pos1, pos2) in self.distance_cache:
            return self.distance_cache[(pos1, pos2)]
        if (pos2, pos1) in self.distance_cache:
            return self.distance_cache[(pos2, pos1)]
        
        # For efficiency, use Manhattan distance as an approximation for far-away points
        manhattan_dist = abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
        if manhattan_dist > 10:  # Only compute exact distances for nearby points
            return manhattan_dist
        
        # Compute the exact distance
        problem = PositionSearchProblem(gameState, start=pos1, goal=pos2, warn=False, visualize=False)
        distance = len(search.bfs(problem))
        
        # Cache the result
        self.distance_cache[(pos1, pos2)] = distance
        
        return distance
    
    def getAction(self, state):
        """
        From game.py: 
        The Agent will receive a GameState and must return an action from 
        Directions.{North, South, East, West, Stop}
        """ 
        if self.actionIndex >= len(self.actions):
            return Directions.STOP
        
        action = self.actions[self.actionIndex]
        self.actionIndex += 1
        return action
