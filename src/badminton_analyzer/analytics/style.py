"""Names and colours shared by the analysis charts, the rally report and the match explorer.

Colours were checked for colour-blind separation with a palette validator. Each category keeps one colour
in every chart: rally endings (winner, out, net, short), winners against errors, and the two players.
"""
from badminton_analyzer.data.shuttleset import MERGED_CLASSES

SURFACE, TEXT, TEXT_2, GRID, NEUTRAL, OTHER = "#ffffff", "#191919", "#666666", "#e6e6e6", "#404040", "#b3b3b3"
ENDING_COLOURS = {"winner": "#257de0", "out": "#f47230", "net": "#00b894", "short": "#f2a600", "other": OTHER}
WINNER_COLOUR, ERROR_COLOUR = ENDING_COLOURS["winner"], ENDING_COLOURS["out"]
PLAYER_COLOURS = ("#6a4ce2", "#008a17")
DENSITY_STEPS = (SURFACE, "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
EVENT_NAMES = {"MS": "Men's singles", "WS": "Women's singles"}
ENDING_NAMES = {"winner": "winner", "out": "out", "net": "into the net", "short": "short of the net",
                "other": "other"}
SHOT_NAMES = {s: s.replace("push_rush", "push/rush") for s in MERGED_CLASSES}
DOUBLES_LONG_SERVICE_M = 0.76  # doubles long service line, from the back boundary line
