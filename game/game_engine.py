
from game.card import Card
from game.deck import Deck
from game.player import Player
from game.action import Action
from game.rules import Rules
from game.scoring import Scoring, Score


class GameEngine:

    def __init__(
        self,
        seed: int | None = None,
        target_score: int = 21
    ):

        if target_score <= 0:
            raise ValueError("Target score must be positive")

        self.seed = seed
        self.target_score = target_score

        self.deck = Deck(seed=seed)

        self.players = [
            Player(i) for i in range(4)
        ]

        self.table: list[Card] = []

        self.match_scores = {
            0: 0,
            1: 0
        }

        self.round_scores: dict[int, Score] = {}

        self.round_number = 0
        self.deal_number = 0
        self.move_number = 0

        self.current_player_id = 0
        self.starting_player_id = 0

        self.last_capture_player_id: int | None = None

        self.round_over = True
        self.match_over = False

        self.winner: int | None = None

        self.history: list[tuple[int, Action]] = []

    def start_match(
        self,
        seed: int | None = None,
        starting_player_id: int = 0
    ):

        # Without arguments this replays the engine's own seed from
        # player 0, exactly as before. Passing a seed starts a new,
        # reproducible deal sequence; passing a starting player chooses
        # who opens the first round (later rounds still rotate).
        if starting_player_id not in range(4):
            raise ValueError(
                "Starting player must be between 0 and 3"
            )

        if seed is not None:
            self.seed = seed

        self.deck = Deck(seed=self.seed)

        self.match_scores = {
            0: 0,
            1: 0
        }

        self.round_scores = {}

        self.round_number = 0
        self.starting_player_id = starting_player_id

        self.winner = None
        self.match_over = False
        self.round_over = True

        self.start_round()

    def start_round(self):

        if self.match_over:
            raise RuntimeError("The match is already over")

        if not self.round_over:
            raise RuntimeError("The current round is not over")

        # Rotate the starting player between rounds
        if self.round_number > 0:

            self.starting_player_id = (
                self.starting_player_id + 1
            ) % 4

        self.round_number += 1

        self.deal_number = 0
        self.move_number = 0

        self.round_over = False
        self.round_scores = {}

        self.last_capture_player_id = None

        self.history.clear()

        # Reset every player
        for player in self.players:
            player.reset()

        # Prepare the deck
        self.deck.reset()
        self.deck.shuffle()

        # Place four initial cards on the table
        self.table = self.deck.deal(4)

        # Select the starting player
        self.current_player_id = self.starting_player_id

        # Distribute the first 12 cards
        self._deal_cards()

    def _deal_cards(self):

        if any(
            player.has_cards()
            for player in self.players
        ):
            raise RuntimeError(
                "Players still have cards"
            )

        if len(self.deck) < 12:
            raise RuntimeError(
                "Not enough cards for a complete deal"
            )

        for offset in range(4):

            player_id = (
                self.starting_player_id + offset
            ) % 4

            cards = self.deck.deal(3)

            self.players[player_id].receive_cards(cards)

        self.deal_number += 1

    @property
    def current_player(self) -> Player:

        return self.players[self.current_player_id]

    def get_legal_actions(self) -> list[Action]:

        if self.match_over or self.round_over:
            return []

        return Rules.get_legal_actions(
            self.current_player.hand,
            self.table
        )

    def _next_player(self):

        self.current_player_id = (
            self.current_player_id + 1
        ) % 4

    def step(self, action: Action) -> dict:

        if self.match_over:
            raise RuntimeError("The match is over")

        if self.round_over:
            raise RuntimeError("The round is over")

        # Validate the action
        legal_actions = self.get_legal_actions()

        if action not in legal_actions:
            raise ValueError("Illegal action")

        player = self.current_player

        # Check if this is the last move of the round
        is_last_move = (
            self.deck.is_empty()
            and sum(
                len(p.hand)
                for p in self.players
            ) == 1
        )

        # Check for Chkobba before modifying the table
        is_chkobba = Rules.is_chkobba(
            action,
            self.table,
            is_last_move
        )

        # Remove the played card from the hand
        played_card = player.play_card(action.card)

        captured_cards = []

        if action.is_capture:

            # Remove captured cards from the table
            for card in action.captured:
                self.table.remove(card)

            # Include the card played by the player
            captured_cards = [
                played_card,
                *action.captured
            ]

            player.capture_cards(captured_cards)

            self.last_capture_player_id = (
                player.player_id
            )

            if is_chkobba:
                player.add_chkobba()

        else:

            # No capture: place the card on the table
            self.table.append(played_card)

        # Record the action
        self.history.append(
            (player.player_id, action)
        )

        self.move_number += 1

        # Information about the executed action
        result = {
            "player_id": player.player_id,
            "team_id": player.team_id,
            "action": action,
            "captured_cards": captured_cards,
            "is_chkobba": is_chkobba,
            "new_deal": False,
            "round_over": False,
            "match_over": False,
            "winner": None
        }

        # Check if every hand is empty
        all_hands_empty = all(
            not p.has_cards()
            for p in self.players
        )

        if all_hands_empty:

            if self.deck.is_empty():

                self._finish_round()

            else:

                self._deal_cards()

                self.current_player_id = (
                    self.starting_player_id
                )

                result["new_deal"] = True

        else:

            self._next_player()

        result["round_over"] = self.round_over
        result["match_over"] = self.match_over
        result["winner"] = self.winner

        return result


    def _finish_round(self):

        # Assign leftover cards to the last capturer
        if self.table:

            if self.last_capture_player_id is None:
                raise RuntimeError(
                    "No player has captured cards"
                )

            last_player = self.players[
                self.last_capture_player_id
            ]

            last_player.capture_cards(self.table)

            self.table.clear()

        # Verify that all 40 cards are accounted for
        captured_cards = [
            card
            for player in self.players
            for card in player.captured
        ]

        if (
            len(captured_cards) != 40
            or len(set(captured_cards)) != 40
        ):
            raise RuntimeError(
                "Invalid final card distribution"
            )

        # Calculate round scores
        self.round_scores = (
            Scoring.calculate_round_scores(
                self.players
            )
        )

        # Update cumulative match scores
        for team_id in range(2):

            self.match_scores[team_id] += (
                self.round_scores[team_id].total
            )

        self.round_over = True

        # Determine whether a team has won
        self.winner = Scoring.get_winner(
            self.match_scores,
            self.target_score
        )

        if self.winner is not None:
            self.match_over = True

    def render(self, show_hands: bool = False):

        print("\n" + "=" * 50)

        print(
            f"Round: {self.round_number} | "
            f"Deal: {self.deal_number} | "
            f"Move: {self.move_number}"
        )

        print(
            f"Match score: "
            f"Team 0 = {self.match_scores[0]} | "
            f"Team 1 = {self.match_scores[1]}"
        )

        print("Remaining deck:", len(self.deck))

        table_cards = ", ".join(
            str(card) for card in self.table
        )

        print(f"Table: [{table_cards}]")

        for player in self.players:

            if show_hands:
                print(player)

            else:
                print(
                    f"Player {player.player_id}: "
                    f"{len(player.hand)} cards"
                )

            print(
                f"  Captured: {len(player.captured)} | "
                f"Chkobbas: {player.chkobbas}"
            )

        if not self.round_over:

            print(
                "Current player:",
                self.current_player_id
            )

        if self.round_over:
            print("Round finished")

        if self.match_over:
            print("Winner: Team", self.winner)

        print("=" * 50)

    def print_round_results(self):

        if not self.round_over or not self.round_scores:

            raise RuntimeError(
                "No completed round to display"
            )

        print(
            f"\n--- Round {self.round_number} results ---"
        )

        for team_id, score in self.round_scores.items():

            print(f"Team {team_id}: {score}")

        print("\nCumulative match scores:")

        for team_id, score in self.match_scores.items():

            print(f"Team {team_id}: {score}")
