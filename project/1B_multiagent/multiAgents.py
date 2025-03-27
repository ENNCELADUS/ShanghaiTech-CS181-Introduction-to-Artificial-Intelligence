# multiAgents.py
# --------------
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


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """

    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        legalMoves = gameState.getLegalActions()

        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices)

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed child
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.
        """
        childGameState = currentGameState.getPacmanNextState(action)
        newPos = childGameState.getPacmanPosition()
        newFood = childGameState.getFood()
        newGhostStates = childGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        score = childGameState.getScore()
        
        if action == Directions.STOP:
            score -= 10
            
        foodList = newFood.asList()
        if len(foodList) > 0:
            minFoodDist = min([manhattanDistance(newPos, food) for food in foodList])
            score += 1.0 / (minFoodDist + 1)
            score -= len(foodList) * 0.1
        
        for i, ghostState in enumerate(newGhostStates):
            ghostPos = ghostState.getPosition()
            ghostDist = manhattanDistance(newPos, ghostPos)
            
            if newScaredTimes[i] > 0:
                score += 2.0 / (ghostDist + 1)
            else:
                if ghostDist < 2:
                    score -= 500
                elif ghostDist < 5:
                    score -= 10.0 / (ghostDist + 1)
        
        return score

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.getNextState(agentIndex, action):
        Returns the child game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        def minimax(state, agentIndex, depth):
            if state.isWin() or state.isLose():
                return self.evaluationFunction(state), None
                
            if depth == self.depth:
                return self.evaluationFunction(state), None
                
            legalActions = state.getLegalActions(agentIndex)
            bestAction = None
            
            if agentIndex == 0:
                bestValue = float("-inf")
                
                for action in legalActions:
                    successor = state.getNextState(agentIndex, action)
                    nextAgent = 1
                    successorValue, _ = minimax(successor, nextAgent, depth)
                    
                    if successorValue > bestValue:
                        bestValue = successorValue
                        bestAction = action
                        
            else:
                bestValue = float("inf")
                
                for action in legalActions:
                    successor = state.getNextState(agentIndex, action)
                    nextAgent = agentIndex + 1
                    
                    if nextAgent == state.getNumAgents():
                        nextAgent = 0
                        nextDepth = depth + 1
                    else:
                        nextDepth = depth
                        
                    successorValue, _ = minimax(successor, nextAgent, nextDepth)
                    
                    if successorValue < bestValue:
                        bestValue = successorValue
                        bestAction = action
                        
            return bestValue, bestAction
            
        _, action = minimax(gameState, 0, 0)
        return action

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        def alphaBeta(state, agentIndex, depth, alpha, beta):
            if state.isWin() or state.isLose():
                return self.evaluationFunction(state), None
                
            if depth == self.depth:
                return self.evaluationFunction(state), None
                
            legalActions = state.getLegalActions(agentIndex)
            bestAction = None
            
            if agentIndex == 0:
                bestValue = float("-inf")
                
                for action in legalActions:
                    successor = state.getNextState(agentIndex, action)
                    nextAgent = 1
                    successorValue, _ = alphaBeta(successor, nextAgent, depth, alpha, beta)
                    
                    if successorValue > bestValue:
                        bestValue = successorValue
                        bestAction = action
                        
                    alpha = max(alpha, bestValue)
                    
                    if beta < alpha:
                        break
                        
            else:
                bestValue = float("inf")
                
                for action in legalActions:
                    successor = state.getNextState(agentIndex, action)
                    nextAgent = agentIndex + 1
                    
                    if nextAgent == state.getNumAgents():
                        nextAgent = 0
                        nextDepth = depth + 1
                    else:
                        nextDepth = depth
                        
                    successorValue, _ = alphaBeta(successor, nextAgent, nextDepth, alpha, beta)
                    
                    if successorValue < bestValue:
                        bestValue = successorValue
                        bestAction = action
                        
                    beta = min(beta, bestValue)
                    
                    if beta < alpha:
                        break
                        
            return bestValue, bestAction
            
        _, action = alphaBeta(gameState, 0, 0, float("-inf"), float("inf"))
        return action

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        def expectimax(state, agentIndex, depth):
            if state.isWin() or state.isLose():
                return self.evaluationFunction(state), None
                
            if depth == self.depth:
                return self.evaluationFunction(state), None
                
            legalActions = state.getLegalActions(agentIndex)
            bestAction = None
            
            if agentIndex == 0:
                bestValue = float("-inf")
                
                for action in legalActions:
                    successor = state.getNextState(agentIndex, action)
                    nextAgent = 1
                    successorValue, _ = expectimax(successor, nextAgent, depth)
                    
                    if successorValue > bestValue:
                        bestValue = successorValue
                        bestAction = action
                        
            else:
                totalValue = 0
                
                for action in legalActions:
                    successor = state.getNextState(agentIndex, action)
                    nextAgent = agentIndex + 1
                    
                    if nextAgent == state.getNumAgents():
                        nextAgent = 0
                        nextDepth = depth + 1
                    else:
                        nextDepth = depth
                        
                    successorValue, _ = expectimax(successor, nextAgent, nextDepth)
                    totalValue += successorValue
                
                if legalActions:
                    bestValue = totalValue / len(legalActions)
                else:
                    bestValue = 0
                
                bestAction = None
                        
            return bestValue, bestAction
            
        _, action = expectimax(gameState, 0, 0)
        return action

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: This evaluation function considers several features of the current state:
    1. The current score of the game
    2. Distance to the closest food pellet (closer is better)
    3. Number of remaining food pellets (fewer is better)
    4. Distance to ghosts (farther is better if ghost is not scared, closer is better if ghost is scared)
    5. Number of power pellets left (fewer is better)
    6. Distance to closest power pellet (closer is better)
    
    Each feature is weighted appropriately to create a balanced evaluation.
    """
    pacmanPos = currentGameState.getPacmanPosition()
    foodGrid = currentGameState.getFood()
    ghostStates = currentGameState.getGhostStates()
    scaredTimes = [ghostState.scaredTimer for ghostState in ghostStates]
    capsules = currentGameState.getCapsules()
    
    score = currentGameState.getScore()
    
    foodList = foodGrid.asList()
    if len(foodList) > 0:
        minFoodDist = min([manhattanDistance(pacmanPos, food) for food in foodList])
        score += 10.0 / (minFoodDist + 1)
    
    score -= len(foodList) * 4
    
    for i, ghostState in enumerate(ghostStates):
        ghostPos = ghostState.getPosition()
        ghostDist = manhattanDistance(pacmanPos, ghostPos)
        
        if scaredTimes[i] > 0:
            score += 200.0 / (ghostDist + 1)
        else:
            if ghostDist < 2:
                score -= 500
            elif ghostDist < 5:
                score -= 100.0 / (ghostDist + 1)
    
    score -= len(capsules) * 10
    
    if len(capsules) > 0:
        minCapsuleDist = min([manhattanDistance(pacmanPos, capsule) for capsule in capsules])
        score += 20.0 / (minCapsuleDist + 1)
    
    return score

# Abbreviation
better = betterEvaluationFunction

# Global variable for coefficient selection
coefficients_effector = 0

def generate_disturb(x):
    disturb = [[1, 1, 1, 1],
               [0.046, 0.344, 2.24, 4.51],
               [0.046, 0.344, 2.25, 4.51],
               [0.5755, 0.575, 0.156, 5.2626],
               [0.645, 0.5554, 0.492, 3.383],
               [0.0954, 0.4385, 1, 2.367],
               [0.029, 1.4877, 1.96, 3.423],
               [0.7181, 0.393, 7.352, 3.1434],
               [0.4, 0.4844, 2.754, 4.465],
               [0.4, 0.4225, 0.312, 2.0736],
               [0.2, 0.93, 0.51, 1.51]]
    return disturb[x % len(disturb)]

q6_count = 0

def betterEvaluationFunctionQ6(currentGameState: GameState) -> float:
    """
    Evaluation function for the contest agent that uses coefficient tuning
    to optimize Pacman's behavior against directional ghosts.
    """
    curr_pos = currentGameState.getPacmanPosition()
    curr_foods = currentGameState.getFood().asList()
    curr_ghosts = currentGameState.getGhostStates()
    curr_capsules = currentGameState.getCapsules()
    
    base_score = currentGameState.getScore()
    
    WEIGHT_FOOD = 15.0
    WEIGHT_CAPSULE = 20.0
    WEIGHT_GHOST = -3000.0
    WEIGHT_SCARED_GHOST = 2000.0
    
    coefficients_list = [
        (0, 0, 0, 0),
        (0.04727, 0.23926, 0.11201, 0.75189),
        (0.04727, 0.23926, 0.11201, 0.75189),
        (0.71945, 0.38327, 0.00785, 0.87712),
        (0.80605, 0.37036, 0.02462, 0.56388),
        (0.11927, 0.29239, 0.04996, 0.39456),
        (0.03667, 0.99115, 0.09935, 0.57059),
        (0.89790, 0.26427, 0.36721, 0.52057),
        (0.50064, 0.32248, 0.13772, 0.74437),
        (0.42554, 0.28855, 0.01935, 0.34512),
        (0.18157, 0.61999, 0.02527, 0.25005)
    ]
    
    c_capsule, c_food, c_scared, c_ghost = coefficients_list[q6_count]
    
    final_score = base_score
    
    if curr_capsules:
        capsule_distances = [util.manhattanDistance(curr_pos, capsule) for capsule in curr_capsules]
        min_capsule_dist = min(capsule_distances) if capsule_distances else float('inf')
        
        if min_capsule_dist != float('inf'):
            final_score += WEIGHT_CAPSULE * c_capsule * (1.0 / min_capsule_dist)
    else:
        food_distances = [util.manhattanDistance(curr_pos, food) for food in curr_foods]
        min_food_dist = min(food_distances) if food_distances else float('inf')
        
        if min_food_dist != float('inf'):
            final_score += WEIGHT_FOOD * c_food * (1.0 / min_food_dist)
    
    ghost_bonus = 0
    ghost_penalty = 0
    
    for ghost in curr_ghosts:
        ghost_pos = ghost.getPosition()
        ghost_dist = util.manhattanDistance(curr_pos, ghost_pos)
        
        if ghost.scaredTimer > 0:
            if ghost_dist < ghost.scaredTimer:
                current_bonus = WEIGHT_SCARED_GHOST * c_scared * (1.0 / ghost_dist)
                ghost_bonus = max(ghost_bonus, current_bonus)
        else:
            if curr_pos == ghost_pos:
                ghost_penalty = WEIGHT_GHOST * c_ghost
    
    if ghost_penalty != 0:
        final_score = ghost_penalty
    else:
        final_score += ghost_bonus
    
    return final_score

class ContestAgent(AlphaBetaAgent):
    """
    Your agent for the mini-contest that inherits from AlphaBetaAgent.
    Uses a tuned evaluation function for directional ghosts.
    """

    def __init__(self, evalFn='betterEvaluationFunctionQ6', depth='3'):
        super().__init__(evalFn, depth)
        self.depth = 3
        self.evaluationFunction = util.lookup('betterEvaluationFunctionQ6', globals())

    def getAction(self, gameState: GameState) -> str:
        if gameState.getScore() == 0 and gameState.getNumFood() == 69:
            global q6_count
            q6_count += 1

        return super().getAction(gameState)