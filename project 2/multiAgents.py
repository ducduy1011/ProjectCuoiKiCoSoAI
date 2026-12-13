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
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        if successorGameState.isWin():
            return successorGameState.getScore() + 10000
        if successorGameState.isLose():
            return successorGameState.getScore() - 10000

        distances = _mazeDistances(successorGameState.getWalls(), newPos)
        nearestFood = min((distances[p] for p in newFood.asList()), default=0)
        value = successorGameState.getScore() - 4 * newFood.count()
        value -= 1.5 * nearestFood + 12 * len(successorGameState.getCapsules())

        for ghost in newGhostStates:
            distance = manhattanDistance(newPos, ghost.getPosition())
            if ghost.scaredTimer > distance:
                value += 100 / (distance + 1)
            elif distance <= 1:
                value -= 1000
            else:
                value -= 8 / distance
        if action == Directions.STOP:
            value -= 2
        return value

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

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        return _treeAction(self, gameState, 'minimax')

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        return _treeAction(self, gameState, 'alphabeta')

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
        return _treeAction(self, gameState, 'expectimax')

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: Combine game score, remaining food/capsules, shortest maze
    distance to food, danger from active ghosts, and reachable scared ghosts.
    Distances are cached because walls do not change during a game.
    """
    if currentGameState.isWin():
        return currentGameState.getScore() + 10000
    if currentGameState.isLose():
        return currentGameState.getScore() - 10000

    position = currentGameState.getPacmanPosition()
    food = currentGameState.getFood()
    capsules = currentGameState.getCapsules()
    distances = _mazeDistances(currentGameState.getWalls(), position)
    nearestFood = min((distances[p] for p in food.asList()), default=0)
    value = currentGameState.getScore() - 4 * food.count() - 1.5 * nearestFood
    value -= 20 * len(capsules)

    danger = []
    for ghost in currentGameState.getGhostStates():
        ghostPosition = ghost.getPosition()
        distance = distances.get(ghostPosition,
                                 manhattanDistance(position, ghostPosition))
        if ghost.scaredTimer > distance + 1:
            value += 200 / (distance + 1)
        elif distance <= 1:
            value -= 1000
        else:
            danger.append(distance)
            value -= 40 / distance
            if distance <= 2:
                value -= 200
    if capsules and danger and min(danger) <= 5:
        value -= 2 * min(distances[p] for p in capsules)
    return value

# Abbreviation
better = betterEvaluationFunction


def _treeAction(agent, gameState, mode):
    """Search GameStates; a depth level contains Pacman and every ghost."""
    numberOfAgents = gameState.getNumAgents()

    def value(state, index, depth, alpha, beta):
        if depth >= agent.depth or state.isWin() or state.isLose():
            return agent.evaluationFunction(state)
        actions = state.getLegalActions(index)
        if not actions:
            return agent.evaluationFunction(state)
        nextIndex = (index + 1) % numberOfAgents
        nextDepth = depth + (nextIndex == 0)

        if index == 0:
            result = -float('inf')
            for action in actions:
                child = state.generateSuccessor(index, action)
                result = max(result, value(child, nextIndex, nextDepth, alpha, beta))
                if mode == 'alphabeta':
                    # Strict comparison: the assignment forbids pruning ties.
                    if result > beta:
                        return result
                    alpha = max(alpha, result)
            return result

        if mode == 'expectimax':
            # Each legal ghost action has probability 1 / len(actions).
            total = 0.0
            for action in actions:
                child = state.generateSuccessor(index, action)
                total += value(child, nextIndex, nextDepth, alpha, beta)
            return total / len(actions)

        result = float('inf')
        for action in actions:
            child = state.generateSuccessor(index, action)
            result = min(result, value(child, nextIndex, nextDepth, alpha, beta))
            if mode == 'alphabeta':
                if result < alpha:
                    return result
                beta = min(beta, result)
        return result

    actions = gameState.getLegalActions(0)
    if not actions or gameState.isWin() or gameState.isLose():
        return Directions.STOP
    chosen = actions[0]
    best = -float('inf')
    alpha, beta = -float('inf'), float('inf')
    for action in actions:
        child = gameState.generateSuccessor(0, action)
        result = value(child, 1 % numberOfAgents, int(numberOfAgents == 1),
                       alpha, beta)
        if result > best:
            best, chosen = result, action
        if mode == 'alphabeta':
            alpha = max(alpha, best)
    return chosen


_distanceCache = {}


def _mazeDistances(walls, start):
    """BFS distance on static walls; no game successors are generated here."""
    key = (id(walls), start)
    if key in _distanceCache:
        return _distanceCache[key][1]
    from collections import deque
    distances = {start: 0}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for nx, ny in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
            if (0 <= nx < walls.width and 0 <= ny < walls.height
                    and not walls[nx][ny] and (nx, ny) not in distances):
                distances[nx, ny] = distances[x, y] + 1
                queue.append((nx, ny))
    if len(_distanceCache) >= 256:
        del _distanceCache[next(iter(_distanceCache))]
    # Retain walls with the distances, preventing reuse of its object id.
    _distanceCache[key] = (walls, distances)
    return distances
