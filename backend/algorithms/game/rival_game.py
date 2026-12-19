"""game/rival_game.py - The reduced game (a local window around the agent) and YOUR evaluation function (features x weights) in RivalGame.evaluate."""


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class RivalGame:
    """Reduced two-player game on a small window. MAX = our agent, MIN = rival.
    Terminal (agent's view): +1000 agent reaches parcel first; -1000 rival catches agent or reaches parcel."""
    MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    WIN_VALUE, LOSS_VALUE = 1000, -1000

    def __init__(self, window_size, parcel_cell, evaluation_weights, blocked_cells=()):
        self.window_size, self.parcel_cell = window_size, tuple(parcel_cell)
        self.weights, self.blocked_cells = evaluation_weights, set(map(tuple, blocked_cells))
        # a game built with one of the rival's weight sets plays by that rival's rules; our own game (our weights) assumes the worst case: it can be caught AND beaten to the parcel
        self.rival_type = next((k for k, v in RIVAL_TYPE_WEIGHTS.items() if v == evaluation_weights), None)
        self.rival_catches = self.rival_type != "blocker"          # chaser and interceptor win by touching us; the blocker never wins by touching
        self.rival_takes_parcel = self.rival_type in (None, "interceptor")  # only the interceptor wins by reaching the parcel first (our own worst-case game too); chaser ignores it, blocker only delays us

    def legal_moves(self, pos):
        out = []
        for dr, dc in self.MOVES:
            r, c = pos[0] + dr, pos[1] + dc
            if 0 <= r < self.window_size and 0 <= c < self.window_size and (r, c) not in self.blocked_cells:
                out.append((r, c))
        return out

    def is_terminal(self, a, r):
        return a == self.parcel_cell or (self.rival_takes_parcel and r == self.parcel_cell) or (self.rival_catches and a == r)

    def terminal_value(self, a, r):
        return self.LOSS_VALUE if ((self.rival_catches and a == r) or (self.rival_takes_parcel and r == self.parcel_cell)) else self.WIN_VALUE

    def evaluate(self, a, r):
        """Weighted features, higher = better for our agent (the rival picks the move with the LOWEST value).
        race_lead: how much closer the rival is to the parcel than we are.  keep_away: distance to the rival.  progress: our own distance to the parcel.
        mobility: how many of our moves are safe, i.e. do not end next to the rival (so a rival that crowds us lowers it).
        in_way: 0 when the rival stands on one of our shortest ways to the parcel, bigger when it is off our way (used by the blocker)."""
        da, dr_, dar = manhattan(a, self.parcel_cell), manhattan(r, self.parcel_cell), manhattan(a, r)
        w = self.weights; safe = sum(1 for m in self.legal_moves(a) if manhattan(m, r) > 1)
        return (w["race_lead"] * (dr_ - da) + w["keep_away"] * dar + w["progress"] * (-da) + w["mobility"] * safe + w.get("in_way", 0.0) * (dar + dr_ - da))

# Three rivals that really play differently (the rival always picks the move with the LOWEST value of the evaluation above):
#   chaser      - only wants to get close to us: it follows us wherever we go.
#   interceptor - races us to the parcel and tries to get there first (a little of "cut us off": it also likes to stand on our way).
#   blocker     - does not race and does not catch: it walks onto our way and takes away our safe moves, so we must go around it.
#                 It cannot touch us, but it makes the delivery late; a delivery after the deadline (shortest path + 3 turns) is lost, so it can win by delay.
RIVAL_TYPE_WEIGHTS = {
    "chaser":      {"race_lead": 0.0, "keep_away": 3.0, "progress": 0.0, "mobility": 0.0, "in_way": 0.0},
    "interceptor": {"race_lead": 3.0, "keep_away": 0.0, "progress": 0.0, "mobility": 0.0, "in_way": 0.5},
    "blocker":     {"race_lead": 0.0, "keep_away": 0.0, "progress": 0.0, "mobility": 1.5, "in_way": 3.0},
}
