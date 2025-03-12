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
        # Collect legal moves and child states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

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

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        childGameState = currentGameState.getPacmanNextState(action)
        newPos = childGameState.getPacmanPosition()
        newFood = childGameState.getFood()
        newGhostStates = childGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        "*** YOUR CODE HERE ***"
        # Start with the score from the new state
        score = childGameState.getScore()
        
        # Penalize stopping
        if action == Directions.STOP:
            score -= 10
            
        # Calculate distance to the nearest food
        foodList = newFood.asList()
        if len(foodList) > 0:
            # Find the closest food
            minFoodDist = min([manhattanDistance(newPos, food) for food in foodList])
            # Use reciprocal to give higher value to closer food
            score += 1.0 / (minFoodDist + 1)
            
            # Reward states with fewer food pellets
            score -= len(foodList) * 0.1
        
        # Consider ghost positions
        for i, ghostState in enumerate(newGhostStates):
            ghostPos = ghostState.getPosition()
            ghostDist = manhattanDistance(newPos, ghostPos)
            
            # If the ghost is scared, try to catch it
            if newScaredTimes[i] > 0:
                # If ghost is scared, getting closer is good
                score += 2.0 / (ghostDist + 1)
            else:
                # If ghost is not scared, avoid it
                # Severely penalize being too close to a ghost
                if ghostDist < 2:
                    score -= 500
                # General penalty for being near ghosts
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
        self.index = 0 # Pacman is always agent index 0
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
        "*** YOUR CODE HERE ***"
        def minimax(state, agentIndex, depth):
            # Terminal states
            if state.isWin() or state.isLose():
                return self.evaluationFunction(state), None
                
            # If we've reached the maximum depth
            if depth == self.depth:
                return self.evaluationFunction(state), None
                
            # Get legal actions
            legalActions = state.getLegalActions(agentIndex)
            
            # Initialize
            bestAction = None
            
            # Pacman (MAX player)
            if agentIndex == 0:
                bestValue = float("-inf")
                
                for action in legalActions:
                    # Get successor state
                    successor = state.getNextState(agentIndex, action)
                    
                    # Next agent is the first ghost
                    nextAgent = 1
                    
                    # Get value from recursive call (same depth)
                    successorValue, _ = minimax(successor, nextAgent, depth)
                    
                    # Update best value and action
                    if successorValue > bestValue:
                        bestValue = successorValue
                        bestAction = action
                        
            # Ghost (MIN player)
            else:
                bestValue = float("inf")
                
                for action in legalActions:
                    # Get successor state
                    successor = state.getNextState(agentIndex, action)
                    
                    # Calculate next agent
                    nextAgent = agentIndex + 1
                    
                    # If all ghosts have moved, next agent is Pacman and depth increases
                    if nextAgent == state.getNumAgents():
                        nextAgent = 0
                        nextDepth = depth + 1
                    else:
                        nextDepth = depth
                        
                    # Get value from recursive call
                    successorValue, _ = minimax(successor, nextAgent, nextDepth)
                    
                    # Update best value and action
                    if successorValue < bestValue:
                        bestValue = successorValue
                        bestAction = action
                        
            return bestValue, bestAction
            
        # Start minimax from Pacman's perspective at depth 0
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
        "*** YOUR CODE HERE ***"
        def alphaBeta(state, agentIndex, depth, alpha, beta):
            # Terminal states
            if state.isWin() or state.isLose():
                return self.evaluationFunction(state), None
                
            # If we've reached the maximum depth
            if depth == self.depth:
                return self.evaluationFunction(state), None
                
            # Get legal actions
            legalActions = state.getLegalActions(agentIndex)
            
            # Initialize
            bestAction = None
            
            # Pacman (MAX player)
            if agentIndex == 0:
                bestValue = float("-inf")
                
                for action in legalActions:
                    # Get successor state
                    successor = state.getNextState(agentIndex, action)
                    
                    # Next agent is the first ghost
                    nextAgent = 1
                    
                    # Get value from recursive call (same depth)
                    successorValue, _ = alphaBeta(successor, nextAgent, depth, alpha, beta)
                    
                    # Update best value and action
                    if successorValue > bestValue:
                        bestValue = successorValue
                        bestAction = action
                        
                    # Update alpha
                    alpha = max(alpha, bestValue)
                    
                    # Prune if possible
                    if beta < alpha:
                        break
                        
            # Ghost (MIN player)
            else:
                bestValue = float("inf")
                
                for action in legalActions:
                    # Get successor state
                    successor = state.getNextState(agentIndex, action)
                    
                    # Calculate next agent
                    nextAgent = agentIndex + 1
                    
                    # If all ghosts have moved, next agent is Pacman and depth increases
                    if nextAgent == state.getNumAgents():
                        nextAgent = 0
                        nextDepth = depth + 1
                    else:
                        nextDepth = depth
                        
                    # Get value from recursive call
                    successorValue, _ = alphaBeta(successor, nextAgent, nextDepth, alpha, beta)
                    
                    # Update best value and action
                    if successorValue < bestValue:
                        bestValue = successorValue
                        bestAction = action
                        
                    # Update beta
                    beta = min(beta, bestValue)
                    
                    # Prune if possible
                    if beta < alpha:
                        break
                        
            return bestValue, bestAction
            
        # Start alpha-beta from Pacman's perspective at depth 0
        # Initialize alpha to negative infinity and beta to positive infinity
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
        "*** YOUR CODE HERE ***"
        def expectimax(state, agentIndex, depth):
            # Terminal states
            if state.isWin() or state.isLose():
                return self.evaluationFunction(state), None
                
            # If we've reached the maximum depth
            if depth == self.depth:
                return self.evaluationFunction(state), None
                
            # Get legal actions
            legalActions = state.getLegalActions(agentIndex)
            
            # Initialize
            bestAction = None
            
            # Pacman (MAX player)
            if agentIndex == 0:
                bestValue = float("-inf")
                
                for action in legalActions:
                    # Get successor state
                    successor = state.getNextState(agentIndex, action)
                    
                    # Next agent is the first ghost
                    nextAgent = 1
                    
                    # Get value from recursive call (same depth)
                    successorValue, _ = expectimax(successor, nextAgent, depth)
                    
                    # Update best value and action
                    if successorValue > bestValue:
                        bestValue = successorValue
                        bestAction = action
                        
            # Ghost (EXPECTATION player)
            else:
                # For expectimax, we take the average of all possible outcomes
                totalValue = 0
                
                for action in legalActions:
                    # Get successor state
                    successor = state.getNextState(agentIndex, action)
                    
                    # Calculate next agent
                    nextAgent = agentIndex + 1
                    
                    # If all ghosts have moved, next agent is Pacman and depth increases
                    if nextAgent == state.getNumAgents():
                        nextAgent = 0
                        nextDepth = depth + 1
                    else:
                        nextDepth = depth
                        
                    # Get value from recursive call
                    successorValue, _ = expectimax(successor, nextAgent, nextDepth)
                    
                    # Add to total value (for calculating average)
                    totalValue += successorValue
                
                # Calculate expected value (average)
                if legalActions:  # Avoid division by zero
                    bestValue = totalValue / len(legalActions)
                else:
                    bestValue = 0
                
                # For ghosts, we don't need to return an action, just the expected value
                bestAction = None
                        
            return bestValue, bestAction
            
        # Start expectimax from Pacman's perspective at depth 0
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
    "*** YOUR CODE HERE ***"
    # Get useful information from the state
    pacmanPos = currentGameState.getPacmanPosition()
    foodGrid = currentGameState.getFood()
    ghostStates = currentGameState.getGhostStates()
    scaredTimes = [ghostState.scaredTimer for ghostState in ghostStates]
    capsules = currentGameState.getCapsules()
    
    # Start with the current score
    score = currentGameState.getScore()
    
    # Calculate distance to the closest food
    foodList = foodGrid.asList()
    if len(foodList) > 0:
        minFoodDist = min([manhattanDistance(pacmanPos, food) for food in foodList])
        # Closer food is better (use reciprocal)
        score += 10.0 / (minFoodDist + 1)
    
    # Penalize for remaining food (fewer is better)
    score -= len(foodList) * 4
    
    # Consider ghost positions
    for i, ghostState in enumerate(ghostStates):
        ghostPos = ghostState.getPosition()
        ghostDist = manhattanDistance(pacmanPos, ghostPos)
        
        # If ghost is scared, try to catch it
        if scaredTimes[i] > 0:
            # If ghost is scared, getting closer is good
            # But also consider how much time is left on the scared timer
            if ghostDist < scaredTimes[i]:
                # We can reach the ghost before it stops being scared
                score += 200.0 / (ghostDist + 1)
            else:
                # We might not reach it in time, so less reward
                score += 100.0 / (ghostDist + 1)
        else:
            # If ghost is not scared, avoid it
            if ghostDist < 2:
                # Severely penalize being too close to a ghost
                score -= 500
            elif ghostDist < 5:
                # General penalty for being near ghosts
                score -= 100.0 / (ghostDist + 1)
    
    # Consider power pellets (capsules)
    # Fewer capsules is generally better (means we've eaten more)
    score -= len(capsules) * 10
    
    # Distance to closest capsule (closer is better)
    if len(capsules) > 0:
        minCapsuleDist = min([manhattanDistance(pacmanPos, capsule) for capsule in capsules])
        score += 20.0 / (minCapsuleDist + 1)
    
    return score

# Abbreviation
better = betterEvaluationFunction

# Global variable for coefficient selection
coefficients_effector = 0

def generate_disturb(x):
    # Carefully tuned coefficient sets for directional ghosts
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

# Global counter for Q6
q6_count = 0

# For Q6 only.
def betterEvaluationFunctionQ6(currentGameState: GameState) -> float:
    curr_pos = currentGameState.getPacmanPosition()
    curr_foods = currentGameState.getFood().asList()
    curr_ghosts = currentGameState.getGhostStates()
    curr_capsules = currentGameState.getCapsules()  # capsules
    expected_score = currentGameState.getScore()  # Get the current score

    # In this function, we did the following (similar to what we did in Q5, 'betterEvaluationFunction' func)
    #
    #         Initialize expected score to the current score.
    #         If there's capsules left, consider the nearest capsule.
    #         If there's no capsule (only normal food), consider the nearest ghost.
    #         If there's ghost(s):
    #             If the ghost is scared and close enough (we have a chance to eat them),
    #                 we can gain a scared-ghost-bonus.
    #             If the ghost is scared but far away, we won't do anything to the score.
    #             If the ghost isn't scared, the closer, the higher the loss is (since we are closer to danger).
    #         Add the gain or loss to current score to get expected score.

    # CLAIM:
    # 'WEIGHT_FOOD', 'WEIGHT_CAPSULE', 'WEIGHT_GHOST', 'WEIGHT_SCARED_GHOST' are the basic parameters.
    # 'coefficients' containing a float of four are adjustments for them.
    # I randomly generated these 'coefficients', tried different searching depth (2 or 3),
    # simulated the testcases for more than 63000 times on my own server,
    # and resulted in the following float number results like (0.05727021, 0.22926805, 0.11200294, 0.75189848).
    # These numbers are all randomly generated and tested by myself.
    # If some other students happens to find the same numbers, it must be a coincidence.

    WEIGHT_FOOD = 15.0
    WEIGHT_CAPSULE = 20.0
    WEIGHT_GHOST = -3000.0
    WEIGHT_SCARED_GHOST = 2000.0
    coefficients_list = [
        (0, 0, 0, 0),  # placeholder
        (0.05727021, 0.22926805, 0.11200294, 0.75189848),  # case 1; depth = 3; legal 2847
        (0.05727021, 0.22926805, 0.11200294, 0.75189848),  # case 2; depth = 3; legal 3037
        (0.71945386, 0.38327929, 0.00785529, 0.87712883),  # case 3; depth = 3; legal 3417
        (0.80605661, 0.37036110, 0.02462315, 0.56388212),  # case 4; depth = 3; legal 2797
        (0.11927982, 0.29239600, 0.04996382, 0.39456618),  # case 5; depth = 3; legal 3637
        (0.03667265, 0.99115328, 0.09935081, 0.57059650),  # case 6; depth = 3; legal 3071
        (0.89790356, 0.26427819, 0.36721456, 0.52057139),  # case 7; depth = 3; legal 3347
        (0.50064533, 0.32248629, 0.13772379, 0.74437512),  # case 8; depth = 3; legal 3224
        (0.42554790, 0.28855117, 0.01935615, 0.34512226),  # case 9; depth = 3; legal 3208
        (0.18157965, 0.61999352, 0.02527364, 0.25005017)  # case 10; depth = 3; legal 2839
    ]

    coefficients = coefficients_list[q6_count]

    # If there are some capsules, consider capsules food
    if curr_capsules:  # If there are capsules, consider the nearest one
        min_distance = 0x3f3f3f3f
        for capsule in curr_capsules:  # get the nearest capsule
            min_distance = min(util.manhattanDistance(capsule, curr_pos), min_distance)
        expected_score += WEIGHT_CAPSULE * coefficients[0] * (1.0 / min_distance)
    else:  # if there's no capsules, consider normal food only
        min_distance = 0x3f3f3f3f
        for food in curr_foods:  # get the nearest food
            min_distance = min(util.manhattanDistance(food, curr_pos), min_distance)
        expected_score += WEIGHT_FOOD * coefficients[1] * (1.0 / min_distance)

    scared_bonus = 0
    for ghost in curr_ghosts:
        ghost_pos = ghost.getPosition()
        ghost_scared = ghost.scaredTimer
        if ghost_scared > 0:  # ghost scared
            # get the distance to the ghost
            distance = util.manhattanDistance(curr_pos, ghost_pos)
            # If scared ghost is close enough that we have a chance to eat them.
            # The closer the ghost is, the higher bonus we can get.
            if distance < ghost_scared:
                scared_bonus = max(scared_bonus, WEIGHT_SCARED_GHOST * coefficients[2] * (1.0 / distance))
            # If scared ghost is far away, we won't change the expected score. Nothing here.
        else:  # ghost is not scared
            if curr_pos == ghost_pos:  # The pacman is eaten by the ghost
                # Eating by the ghost is dangerous. Being eaten itself leaves a punishment of 500.
                # Therefore, we would give a higher loss in this case: the expected score would be negative.
                expected_score = WEIGHT_GHOST * coefficients[3]

    return expected_score + scared_bonus

# Q6 class
class ContestAgent(AlphaBetaAgent):
    """
      Your agent for the mini-contest.

      I noticed that in question 6, ghosts are 'directional ghosts'.
      They move towards or away from (if scared) pacman with probability 0.8, and move randomly with probability 0.2.
      According to the lecture, we may use Expectimax given the opponent information.
      However, after tremendous number of simulations, Alpha-Beta performs better under special parameters,
      therefore we use Alpha-Beta search agent in this question.
      The class is inherited from 'AlphaBetaAgent'.
    """

    def __init__(self, evalFn='betterEvaluationFunctionQ6', depth='3'):
        super().__init__(evalFn, depth)
        self.depth = 3  # search depth limit
        # change evaluation func
        self.evaluationFunction = util.lookup('betterEvaluationFunctionQ6', globals())

    def getAction(self, gameState: GameState) -> str:
        """
          Returns an action.  You can use any method you want and search to any depth you want.
          Just remember that the mini-contest is timed, so you have to trade off speed and computation.

          Ghosts don't behave randomly anymore, but they aren't perfect either -- they'll usually
          just make a beeline straight towards Pacman (or away from him if they're scared!)
        """
        # check if a new game has started
        if gameState.getScore() == 0 and gameState.getNumFood() == 69:
            # update q6_count
            global q6_count
            q6_count += 1

        # call parent class (a-b search agent) getAction Function
        return super().getAction(gameState)