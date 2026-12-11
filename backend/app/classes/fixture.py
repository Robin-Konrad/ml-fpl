class Fixture:
    def __init__(self, team_strength, opponent_strength, was_home):
        self.team_strength = team_strength
        self.opponent_strength = opponent_strength
        self.was_home = was_home

    def __str__(self):
        return f"{self.team_strength}, {self.opponent_strength}, {self.was_home}"