"""game/ - Part C - The rival agent: Minimax, Alpha-Beta, evaluation function, games (Labs 7, 8)

  rival_game.py           The reduced game (a local window around the agent) and YOUR evaluation function (features x weights) in RivalGame.evaluate.
  minimax.py            Minimax (Lab 7), written from scratch; counts expanded nodes.
  alphabeta.py          Alpha-Beta with YOUR own move ordering (Lab 8) and the node-count / pruning table.
  play_games.py            Playing games: slip simulator, rival move, many games with Wilson 95% confidence intervals, and the weight tuning grid search.
"""
from .rival_game import manhattan, RivalGame, RIVAL_TYPE_WEIGHTS
from .minimax import minimax, minimax_best_agent_move
from .alphabeta import alpha_beta, alpha_beta_best_agent_move, pruning_table
from .play_games import rival_choose_move, play_one_game, wilson_ci, play_many, summarise, tune_weights, tune_weights_suite
