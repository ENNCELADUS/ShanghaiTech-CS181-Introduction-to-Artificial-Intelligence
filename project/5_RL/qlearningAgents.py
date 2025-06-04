# qlearningAgents.py
# ------------------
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


from game import *
from learningAgents import ReinforcementAgent
from featureExtractors import *
from util import manhattanDistance

import random,util,math

class QLearningAgent(ReinforcementAgent):
    """
      Q-Learning Agent

      Functions you should fill in:
        - computeValueFromQValues
        - computeActionFromQValues
        - getQValue
        - getAction
        - update

      Instance variables you have access to
        - self.epsilon (exploration prob)
        - self.alpha (learning rate)
        - self.discount (discount rate)

      Functions you should use
        - self.getLegalActions(state)
          which returns legal actions for a state
    """
    def __init__(self, **args):
        "You can initialize Q-values here..."
        ReinforcementAgent.__init__(self, **args)
        self.qValues = util.Counter()

    def getQValue(self, state, action):
        """
          Returns Q(state,action)
          Should return 0.0 if we have never seen a state
          or the Q node value otherwise
        """
        return self.qValues[(state, action)]

    def computeValueFromQValues(self, state):
        """
          Returns max_action Q(state,action)
          where the max is over legal actions.  Note that if
          there are no legal actions, which is the case at the
          terminal state, you should return a value of 0.0.
        """
        legalActions = self.getLegalActions(state)
        if not legalActions:
            return 0.0
        
        return max([self.getQValue(state, action) for action in legalActions])

    def computeActionFromQValues(self, state):
        """
          Compute the best action to take in a state.  Note that if there
          are no legal actions, which is the case at the terminal state,
          you should return None.
        """
        legalActions = self.getLegalActions(state)
        if not legalActions:
            return None
            
        # Find the action with the highest Q-value
        bestValue = self.computeValueFromQValues(state)
        bestActions = [action for action in legalActions if self.getQValue(state, action) == bestValue]
        
        # Break ties randomly
        return random.choice(bestActions)

    def getAction(self, state):
        """
          Compute the action to take in the current state.  With
          probability self.epsilon, we should take a random action and
          take the best policy action otherwise.  Note that if there are
          no legal actions, which is the case at the terminal state, you
          should choose None as the action.

          HINT: You might want to use util.flipCoin(prob)
          HINT: To pick randomly from a list, use random.choice(list)
        """
        # Pick Action
        legalActions = self.getLegalActions(state)
        action = None
        if not legalActions:
            return None
            
        # Epsilon-greedy action selection
        if util.flipCoin(self.epsilon):
            # Random action with probability epsilon
            action = random.choice(legalActions)
        else:
            # Best action with probability (1-epsilon)
            action = self.computeActionFromQValues(state)
            
        return action

    def update(self, state, action, nextState, reward: float):
        """
          The parent class calls this to observe a
          state = action => nextState and reward transition.
          You should do your Q-Value update here

          NOTE: You should never call this function,
          it will be called on your behalf
        """
        
        currentQ = self.getQValue(state, action)
        
        nextValue = self.computeValueFromQValues(nextState)
        sample = reward + self.discount * nextValue
        
        self.qValues[(state, action)] = (1 - self.alpha) * currentQ + self.alpha * sample

    def getPolicy(self, state):
        return self.computeActionFromQValues(state)

    def getValue(self, state):
        return self.computeValueFromQValues(state)


class PacmanQAgent(QLearningAgent):
    "Exactly the same as QLearningAgent, but with different default parameters"

    def __init__(self, epsilon=0.05,gamma=0.8,alpha=0.2, numTraining=0, **args):
        """
        These default parameters can be changed from the pacman.py command line.
        For example, to change the exploration rate, try:
            python pacman.py -p PacmanQLearningAgent -a epsilon=0.1

        alpha    - learning rate
        epsilon  - exploration rate
        gamma    - discount factor
        numTraining - number of training episodes, i.e. no learning after these many episodes
        """
        args['epsilon'] = epsilon
        args['gamma'] = gamma
        args['alpha'] = alpha
        args['numTraining'] = numTraining
        self.index = 0  # This is always Pacman
        QLearningAgent.__init__(self, **args)

    def getAction(self, state):
        """
        Simply calls the getAction method of QLearningAgent and then
        informs parent of action for Pacman.  Do not change or remove this
        method.
        """
        action = QLearningAgent.getAction(self,state)
        self.doAction(state,action)
        return action


class ApproximateQAgent(PacmanQAgent):
    """
       ApproximateQLearningAgent

       You should only have to overwrite getQValue
       and update.  All other QLearningAgent functions
       should work as is.
    """
    def __init__(self, extractor='IdentityExtractor', **args):
        self.featExtractor = util.lookup(extractor, globals())()
        PacmanQAgent.__init__(self, **args)
        self.weights = util.Counter()

    def getWeights(self):
        return self.weights

    def getQValue(self, state, action):
        """
          Should return Q(state,action) = w * featureVector
          where * is the dotProduct operator
        """
        features = self.featExtractor.getFeatures(state, action)
        qValue = 0
        
        # Calculate Q(state, action) = w * featureVector
        for feature, value in features.items():
            qValue += self.weights[feature] * value
            
        return qValue

    def update(self, state, action, nextState, reward: float):
        """
           Should update your weights based on transition
        """
        features = self.featExtractor.getFeatures(state, action)
        
        oldQValue = self.getQValue(state, action)
        nextQValue = self.computeValueFromQValues(nextState)
        correction = reward + self.discount * nextQValue - oldQValue
        
        for feature, value in features.items():
            self.weights[feature] += self.alpha * correction * value

    def final(self, state):
        "Called at the end of each game."
        # call the super-class final method
        PacmanQAgent.final(self, state)

        if self.episodesSoFar == self.numTraining:
            pass

class BetterExtractor(FeatureExtractor):
    "Your extractor entry goes here.  Add features for capsuleClassic."
    
    def getFeatures(self, state, action):
        # Initialize with simple features
        features = util.Counter()
        
        # Extract all useful information from the state
        food = state.getFood()
        food_list = food.asList()
        walls = state.getWalls()
        ghosts = state.getGhostPositions()
        ghostStates = state.getGhostStates()
        scared_times = [ghostState.scaredTimer for ghostState in ghostStates]
        capsules = state.getCapsules()
        
        # Compute the location of pacman after the action
        x, y = state.getPacmanPosition()
        dx, dy = Actions.directionToVector(action)
        next_x, next_y = int(x + dx), int(y + dy)
        next_pos = (next_x, next_y)
        
        # Basic features
        features["bias"] = 1.0
        
        # Ghost features
        ghost_one_step = 0
        for g in ghosts:
            if manhattanDistance(next_pos, g) <= 1:
                ghost_one_step += 1
        features["#-of-ghosts-1-step-away"] = ghost_one_step
        
        # Separate scared and non-scared ghosts
        scared_ghosts = []
        unscared_ghosts = []
        for i, ghost in enumerate(ghosts):
            if scared_times[i] > 0:
                scared_ghosts.append(ghost)
            else:
                unscared_ghosts.append(ghost)
        
        # If ghosts are scared, try to chase them
        if scared_ghosts:
            min_distance = float('inf')
            for ghost in scared_ghosts:
                dist = manhattanDistance(next_pos, ghost)
                if dist < min_distance:
                    min_distance = dist
            features["closest-scared-ghost"] = 1.0 / (min_distance + 0.1)
        
        # Avoid non-scared ghosts
        if unscared_ghosts:
            min_distance = float('inf')
            for ghost in unscared_ghosts:
                dist = manhattanDistance(next_pos, ghost)
                if dist < min_distance:
                    min_distance = dist
            if min_distance <= 3:  # Only care about ghosts that are close
                features["closest-ghost"] = -10.0 / (min_distance + 0.1)
        
        # Capsule features
        if next_pos in capsules:
            features["eats-capsule"] = 50.0
        
        # If capsules exist, prioritize getting them
        if capsules:
            min_capsule_dist = float('inf')
            for capsule in capsules:
                dist = manhattanDistance(next_pos, capsule)
                if dist < min_capsule_dist:
                    min_capsule_dist = dist
            features["closest-capsule"] = 10.0 / (min_capsule_dist + 0.1)
        
        # Food features
        if not ghost_one_step or scared_ghosts:  # Only care about food if safe
            # Direct reward for eating food
            if food[next_x][next_y]:
                features["eats-food"] = 10.0
            
            # Distance to closest food
            min_food_dist = float('inf')
            for food_pos in food_list:
                dist = manhattanDistance(next_pos, food_pos)
                if dist < min_food_dist:
                    min_food_dist = dist
            if min_food_dist < float('inf'):
                features["closest-food"] = 1.0 / (min_food_dist + 0.1)
        
        # Discourage stopping
        if action == Directions.STOP:
            features["stop"] = -10.0
        
        # Handle remaining pellets if no capsules
        if not capsules and food_list:
            # Get really aggressive about eating remaining food
            min_food_dist = float('inf')
            for food_pos in food_list:
                dist = manhattanDistance(next_pos, food_pos)
                if dist < min_food_dist:
                    min_food_dist = dist
            if min_food_dist < float('inf'):
                features["closest-food"] = 5.0 / (min_food_dist + 0.1)
        
        # Normalize features
        max_feature = max([abs(val) for val in features.values()]) if features else 1.0
        features.divideAll(max_feature + 1)
        
        return features