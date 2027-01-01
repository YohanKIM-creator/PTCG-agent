"""
This module supports 2 modes:
1) for offline BC:
    Converting .json replays into list of ParsedTrajectory for every player
    and every rollout in BO3

2) for online self-play:
    converts current observations into EncodedStep

Pipeline:
    - load json (load_replay_file(path))
    - parse replay
"""

import json
from collections import Counter, OrderedDict
from dataclasses import dataclass
from enum import IntEnum  # for working with magic numbers
from pathlib import Path
from typing import Any

import numpy as np


class SelectType(IntEnum):
    MAIN = 0 # Normal Turn actions
    CARD = 1
    ATTACHED_CARD = 2
    ENERGY = 4
    SKILL = 5
    COUNT = 8 # Choose number (for example how many cards to draw)
    YES_NO = 9 # Go first or second

class OptionType(IntEnum):
    NUMBER = 0
    YES = 1
    NO = 2
    CARD = 3
    ENERGY_CARD = 5 # ? Difference beetween energy_card and energy
    ENERGY = 6
    PLAY = 7
    ATTACH = 8
    EVOLVE = 9
    ABILITY = 10
    RETREAT = 12
    ATTACK = 13
    END = 14
    SKILL = 15
    # Synthetic option added when minCount == 0 so declining (action=[]) has a selectable target for Q/policy
    PASS_NONE = 16

class AreaType(IntEnum):
    DECK = 1
    HAND = 2
    DISCARD = 3
    ACTIVE = 4
    BENCH = 5
    PRIZE = 6
    STADIUM = 7
    ENERGY = 8
    TOOL = 9
    PRE_EVOLUTION = 10
    PLAYER = 11
    LOOKING = 12 # temporary revealed cards (e.g. Drakloak / Pokegear)

PLAYER_AREA_KEY = {
    AreaType.HAND: "hand",
    AreaType.DISCARD: "discard",
    AreaType.ACTIVE: "active",
    AreaType.BENCH: "bench",
    AreaType.PRIZE: "prize",
}

@dataclass(frozen=True, slots=True)
class ParserConfig:
    max_bench: int = 8
    max_hand: int = 24
    max_discard: int = 60
    max_unique_deck: int = 32 # max unique card IDs in a 60-card deck (for deck tracker)
    max_opp_events: int = 24 # rolling buffer of last K opponent log events
    max_opp_known_hand: int = 8 # rolling tracker of publicly revealed cards in opp hand
    max_energy_types: int = 12
    max_action_len: int = 4 # top-k multi-select (up to 3 observed)
    add_pass_option: bool = True # append synthetic PASS_NONE option when minCount == 0
    skip_non_done: bool = True # skip replays that did not finish with DONE/DONE (TIMEOUT/ERROR)
    hp_scale: float = 400.0
    turn_scale: float = 30.0 # normalization divisor for turn count

    @property
    # Total board Pokemon slots for both players: (1 active + max_bench) * 2
    def n_pkm_slots(self) -> int:
        return 2 * (1 + self.max_bench)

    @property
    # Per-Pokemon feature vector size: 11 base stats/flags + energy counts per type
    def pkm_feat_dim(self) -> int:
        return 11 + self.max_energy_types

NUM_GLOBAL_SCALARS = 27
NUM_GLOBAL_CATS = 5    # [select_type, select_context, stadium_id, effect_id, context_card_id]
NUM_OPT_CATS = 11      # [opt_type, is_self, src_area, src_slot, src_card_id, dst_area, dst_slot, dst_card_id, attack_id, energy_type, count_or_num]
NUM_EVENT_FIELDS = 7   # [log_type + 1, card_id, target_card_id, from_area, to_area, attack_id, value]


# Output containers
# Look in fill_step() if u want to understand attributes
@dataclass(slots=True)
class EncodedStep:
    """Single decision step (used for online PPO / Kaggle inference)"""
    global_scalars: np.ndarray      # float16[27]
    global_cats: np.ndarray         # int16[5]
    pkm_card_ids: np.ndarray        # int16[N_SLOTS]
    pkm_tool_ids: np.ndarray        # int16[N_SLOTS]
    pkm_feats: np.ndarray           # float16[N_SLOTS, F_PKM]
    hand_card_ids: np.ndarray       # int16[max_hand]
    hand_len: int
    self_discard_ids: np.ndarray    # int16[max_discard]
    self_discard_len: int
    opp_discard_ids: np.ndarray     # int16[max_discard]
    opp_discard_len: int
    deck_card_ids: np.ndarray       # int16[max_unique_deck]
    deck_card_counts: np.ndarray    # float16[max_unique_deck]
    opp_events: np.ndarray          # int16[max_opp_events, 7]
    opp_event_len: int
    opp_known_hand_ids: np.ndarray  # int16[max_opp_known_hand]
    opp_known_hand_meta: np.ndarray # float16[max_opp_known_hand, 2]
    opp_known_hand_len: int
    option_feats: np.ndarray        # int16[num_options, 11] <- table of all legal actions in step
    min_count: int
    max_count: int
    has_synthetic_pass: bool

@dataclass(slots=True)
class ParsedTrajectory:
    """Contiguous single-round trajectory for one player"""
    episode_id: str
    player_id: int
    round_num: int
    round_reward: float
    match_reward: float
    deck_card_ids: np.ndarray       # int16[60]

    global_scalars: np.ndarray      # float16[T, 27]
    global_cats: np.ndarray         # int16[T, 5]
    pkm_card_ids: np.ndarray        # int16[T, N_SLOTS]
    pkm_tool_ids: np.ndarray        # int16[T, N_SLOTS]
    pkm_feats: np.ndarray           # float16[T, N_SLOTS, F_PKM]
    hand_card_ids: np.ndarray       # int16[T, max_hand]
    hand_lens: np.ndarray           # int8[T]
    self_discard_ids: np.ndarray    # int16[T, max_discard]
    self_discard_lens: np.ndarray   # int8[T]
    opp_discard_ids: np.ndarray     # int16[T, max_discard]
    opp_discard_lens: np.ndarray    # int8[T]
    deck_card_ids_seq: np.ndarray   # int16[T, max_unique_deck]
    deck_card_counts: np.ndarray    # float16[T, max_unique_deck]
    opp_events: np.ndarray          # int16[T, max_opp_events, 7]
    opp_event_lens: np.ndarray      # int8[T]
    opp_known_hand_ids: np.ndarray  # int16[T, max_opp_known_hand]
    opp_known_hand_meta: np.ndarray # float16[T, max_opp_known_hand, 2]
    opp_known_hand_lens: np.ndarray # int8[T]

    # Training-only privileged opponent state (extracted from replay steps[t][1-p])
    priv_opp_hand_ids: np.ndarray   # int16[T, max_hand]
    priv_opp_hand_lens: np.ndarray  # int8[T]
    priv_opp_deck_ids: np.ndarray   # int16[T, max_unique_deck]
    priv_opp_deck_counts: np.ndarray # float16[T, max_unique_deck]

    # Ragged legal options packed flat (CSR); collate.py pads to static max_options for JAX
    option_feats: np.ndarray        # int16[total_options, 11]
    option_offsets: np.ndarray      # int32[T + 1]
    min_counts: np.ndarray          # int8[T]
    max_counts: np.ndarray          # int8[T]

    # Top-k multi-select targets (padded with -1) + RL signals
    action_indices: np.ndarray      # int16[T, max_action_len]
    action_lens: np.ndarray         # int8[T]
    rewards: np.ndarray             # float16[T]
    dones: np.ndarray               # bool[T]
# ---------------------
def load_replay_file(path: str | Path, drop_visualize: bool = True) -> dict[str, Any]:
    path_to_replay = Path(path)
    with path_to_replay.open("rb") as f:
        replay = json.load(f)

    if drop_visualize:
        # steps.shape = [t, p]
        # t -- step num in replay; p -- binary player index
        # steps[t][p] -- dict with 6 keys :
        # STATUS : ACTIVE | INACTIVE | DONE
        # action : list[int] | dict[str, list[Any]]
        # reward : int
        # visualize : null, info : empty dict <- we don't need this
        # observation : dict, observation.keys = ["current", "select", "logs", "search_begin_input", "remainingOverageTime", "step"]
        steps = replay["steps"]
        steps[0][0]["visualize"] = None
    return replay

def fill_log_event(log: dict[str, Any], row: np.ndarray):
    row[0] = log["type"] + 1  # 0 reserved for padding
    row[1] = log.get("cardId") or log.get("cardIdActive") or 0 # depends on what does opponent: Attach energy -> cardId; Switch pokemon -> cardIdActive; Draw card -> 0
    row[2] = log.get("cardIdTarget") or log.get("cardIdBench") or log.get   ("cardIdAfter") or 0 # Attach -> cardIdTarget, Switch -> cardIdBench; MoveAttached energy -> cardIdAfter
    # Values from AreaType for row[3] and row[4]
    row[3] = log.get("fromArea", 0) # MoveCard
    row[4] = log.get("toArea", 0) # MoveCard
    row[5] = log.get("attackId", 0) # Attack pokemon
    if "value" in log:
        row[6] = log["value"] # HpChange
    elif "head" in log:
        row[6] = int(log["head"]) # Coin -> [0, 1]
    elif "isRecover" in log:
        row[6] = int(log["isRecover"]) # Poison, etc. [0, 1]
    else:
        row[6] = 0


def _card_id(card: dict[str, Any] | None) -> int:
    return card["id"] if card else 0


def fill_pokemon(
    pokemon: dict[str, Any] | None,
    is_self: float,
    is_active: float,
    slot: int,
    out_ids: np.ndarray,
    out_tools: np.ndarray,
    out_feats: np.ndarray,
    inv_hp: float
):
    if pokemon is None:
        return
    out_ids[slot] = pokemon["id"]
    tools = pokemon["tools"]
    if tools:
        out_tools[slot] = tools[0]["id"]
    
    hp = float(pokemon["hp"])
    max_hp = float(pokemon["maxHp"])
    energies = pokemon["energies"]

    f = out_feats[slot]
    f[0] = 1.0 # is pokemon present in the table
    f[1] = is_self
    f[2] = is_active
    f[3] = hp * inv_hp
    f[4] = max_hp * inv_hp
    f[5] = (max_hp - hp) * inv_hp
    f[6] = hp / max_hp
    f[7] = pokemon["appearThisTurn"]
    f[8] = len(pokemon["preEvolution"]) * 0.5
    f[9] = len(tools)
    f[10] = len(energies) * 0.125

    for energy_type in energies:
        if 0 <= energy_type < len(f) - 11:
            f[11 + energy_type] += 0.25


def resolve_area(
    area: int,
    index: int,
    owner_idx: int,
    players: list[dict[str, Any]],
    current: dict[str, Any],
    select: dict[str, Any]
):
    if area == AreaType.DECK:
        arr = select["deck"]
    elif area == AreaType.LOOKING:
        arr = current["looking"]
    elif area == AreaType.STADIUM:
        arr = current["stadium"]
    elif area in PLAYER_AREA_KEY:
        arr = players[owner_idx][PLAYER_AREA_KEY[area]]
    else:
        return None

    return arr[index] if arr and 0 <= index < len(arr) else None

# steps[t][p]["observation"]["select"]["option"] -- list[dict] of legal choices (agent picks 0-based indices):
#   every option has "type" (OptionType int); extra keys depend on type:
#     0 (Number)             : {type, number}
#     1 (Yes), 2 (No), 12 (Retreat), 14 (End) : {type}
#     3 (Card)               : {type, area, index, playerIndex}
#     5 (EnergyCard)         : {type, area, index, energyIndex, playerIndex}
#     6 (Energy)             : {type, area, index, energyIndex, count, playerIndex}
#     7 (Play)               : {type, index}  (own hand)
#     8 (Attach), 9 (Evolve) : {type, area, index, inPlayArea, inPlayIndex}
#     10 (Ability)           : {type, area, index}  (own Active=4 or Bench=5)
#     13 (Attack)            : {type, attackId}  (own Active)
#     15 (Skill)             : {type, cardId, serial}
#   encoded by fill_option into int16[11]:
#     [opt_type, is_self, src_area, src_slot, src_card_id, dst_area, dst_slot, dst_card_id, attack_id, energy_type, count_or_num] 

def fill_option(
    option: dict[str, Any],
    your_index: int,
    players: list[dict[str, Any]],
    current: dict[str, Any],
    select: dict[str, Any],
    row: np.ndarray
):
    option_type = option["type"]
    owner_idx = option.get("playerIndex", your_index)
    row[0] = option_type
    row[1] = owner_idx == your_index
    row[3] = -1
    row[6] = -1

    if option_type in (OptionType.CARD, OptionType.ABILITY):
        area, idx = option["area"], option["index"]
        row[2] = area
        row[3] = idx
        row[4] = _card_id(resolve_area(area, idx, owner_idx, players, current, select))

    elif option_type == OptionType.PLAY:
        idx = option["index"]
        row[2] = AreaType.HAND
        row[3] = idx
        row[4] = _card_id(resolve_area(AreaType.HAND, idx, your_index, players, current, select))
    
    elif option_type in (OptionType.ATTACH, OptionType.EVOLVE):
        source_area, source_idx = option["area"], option["index"]
        destination_area, destination_idx = option["inPlayArea"], option["inPlayIndex"]
        row[2] = source_area
        row[3] = source_idx
        row[4] = _card_id(resolve_area(source_area, source_idx, your_index, players, current, select))
        row[5] = destination_area
        row[6] = destination_idx
        row[7] = _card_id(resolve_area(destination_area, destination_idx, your_index, players, current, select))

    elif option_type in (OptionType.ATTACK, OptionType.RETREAT):
        row[2] = AreaType.ACTIVE
        row[3] = 0
        row[4] = _card_id(resolve_area(AreaType.ACTIVE, 0, your_index, players, current, select))
        if option_type == OptionType.ATTACK:
            row[8] = option["attackId"]

    elif option_type in (OptionType.ENERGY_CARD, OptionType.ENERGY):
        area, idx, e_idx = option["area"], option["index"], option["energyIndex"]
        pkm = resolve_area(area, idx, owner_idx, players, current, select)
        row[5] = area
        row[6] = idx
        row[7] = pkm["id"]
        if option_type == OptionType.ENERGY_CARD:
            row[4] = pkm["energyCards"][e_idx]["id"]
        row[9] = pkm["energies"][e_idx]
        row[10] = option.get("count", 1)

    elif option_type == OptionType.SKILL:
        row[4] = option["cardId"]

    elif option_type == OptionType.NUMBER:
        row[10] = option["number"]
    
class RoundTracker:
    """Tracks inference-legal deck counts, opponent events, and publicly known opponent hand cards."""
    
    __slots__ = (
        "cfg",
        "unique_deck_ids",
        "_id_to_slot", # card_id -> slot index (0..max_unique_deck-1) for O(1) deck lookup
        "_init_counts", # int16[max_unique_deck] starting copy counts from the 60-card deck
        "_opp_buf", # int16[max_opp_events, 7] rolling buffer of last K opponent log events
        "_opp_len", # number of filled rows currently in _opp_buff (0..max_opp_events)
        "_known_hand", # OrderedDict[serial, (card_id, seen_turn)] of publicly revealed opp hand cards
        "_current_round"
    )

    def __init__(self, deck_card_ids: list[int] | np.ndarray, cfg: ParserConfig = ParserConfig()):
        self.cfg = cfg
        counts = Counter(int(c) for c in deck_card_ids)
        self.unique_deck_ids = np.zeros(cfg.max_unique_deck, dtype=np.int16)
        self._init_counts = np.zeros(cfg.max_unique_deck, dtype=np.int16)
        self._id_to_slot: dict[int, int] = {}
        unique_sorted = sorted(counts)[: cfg.max_unique_deck]
        for i, card_id in enumerate(unique_sorted):
            self.unique_deck_ids[i] = card_id
            self._init_counts[i] = counts[card_id]
            self._id_to_slot[card_id] = i

        self._opp_buf = np.zeros((cfg.max_opp_events, NUM_EVENT_FIELDS), dtype=np.int16)
        self._opp_len = 0
        self._known_hand: OrderedDict[int, tuple[int, int]] = OrderedDict()
        self._current_round: int = 1

    def reset_round(self):
        self._opp_buf.fill(0)
        self._opp_len = 0
        self._known_hand.clear()

    def update_opp_events(self, obs: dict[str, Any], out_buf: np.ndarray) -> int:
        current = obs["current"]
        rnd = current["round"]
        if rnd != self._current_round:
            self.reset_round()
        self._current_round = rnd
        
        K = self.cfg.max_opp_events
        opp_idx = 1 - current["yourIndex"]
        opp_logs = [log for log in obs["logs"] if log["playerIndex"] == opp_idx][-K:]

        # saving lask K opponent steps into buffer
        if opp_logs:
            m = len(opp_logs)
            n = self._opp_len
            if n + m <= K:
                start = n
                self._opp_len = n + m
            else:
                keep = K - m
                if keep > 0:
                    self._opp_buf[:keep] = self._opp_buf[n - keep : n]
                start = keep
                self._opp_len = K
            for j, log in enumerate(opp_logs):
                fill_log_event(log, self._opp_buf[start + j])

        if self._opp_len > 0:
            out_buf[: self._opp_len] = self._opp_buf[: self._opp_len]
        return self._opp_len

    def update_opp_known_hand(
        self,
        obs: dict[str, Any],
        out_ids: np.ndarray,
        out_meta: np.ndarray,
    ) -> int:
        """Track inference-legal publicly revealed cards currently in opponent's hand."""
        current = obs["current"]
        your_idx = current["yourIndex"]
        opp_idx = 1 - your_idx
        turn = int(current["turn"])
        opp = current["players"][opp_idx]
        opp_hand_count = int(opp["handCount"])

        for log in obs["logs"]:
            if log.get("playerIndex") != opp_idx:
                continue
            lt = log["type"]
            if lt == 6:
                from_area = log.get("fromArea")
                to_area = log.get("toArea")
                serial = log.get("serial")
                card_id = log.get("cardId")
                if to_area == AreaType.HAND and serial is not None and card_id:
                    self._known_hand[int(serial)] = (int(card_id), turn)
                    self._known_hand.move_to_end(int(serial))
                elif from_area == AreaType.HAND and to_area != AreaType.HAND and serial is not None:
                    self._known_hand.pop(int(serial), None)
            elif lt == 7:
                # Hidden hand -> deck (Iono / Judge / Unfair Stamp) invalidates known hand
                if log.get("fromArea") == AreaType.HAND and log.get("toArea") == AreaType.DECK:
                    self._known_hand.clear()
            elif lt in (4, 10, 11, 12, 13):
                # Publicly played Pokemon/Trainer, attached energy, evolved, or tool-equipped from hand
                serial = log.get("serial")
                if serial is not None:
                    self._known_hand.pop(int(serial), None)

        if opp_hand_count <= 0:
            self._known_hand.clear()
        else:
            while len(self._known_hand) > opp_hand_count:
                self._known_hand.popitem(last=False)

        cap = self.cfg.max_opp_known_hand
        items = list(self._known_hand.values())[-cap:]
        n_known = len(items)
        for i, (card_id, seen_turn) in enumerate(items):
            out_ids[i] = card_id
            out_meta[i, 0] = min(max(turn - seen_turn, 0) * 0.1, 3.0)
            out_meta[i, 1] = 1.0
        return n_known

    def fill_unseen_deck(self, obs: dict[str, Any], out_ids: np.ndarray, out_counts: np.ndarray):
        out_ids[:] = self.unique_deck_ids
        current = obs.get("current")
        if current is None:
            out_counts[:] = self._init_counts * np.float16(0.25)
            return
        select = obs.get("select") or {}
        your_idx = current["yourIndex"]
        me = current["players"][your_idx]
        remaining = self._init_counts.copy()
        id_to_slot = self._id_to_slot
        seen_serials: set[int] = set() # serial is unique id of card in the deck [1, ..., 60]

        def _mark(card: dict[str, Any] | None) -> None:
            if card is None or card.get("playerIndex", your_idx) != your_idx:
                return
            serial = card["serial"]
            if serial in seen_serials:
                return
            seen_serials.add(serial)
            slot = id_to_slot.get(card["id"])
            if slot is not None:
                remaining[slot] -= 1

        for card in me["hand"] or ():
            _mark(card)
        for card in me["discard"]:
            _mark(card)
        for zone in (me["active"], me["bench"]):
            for pkm in zone:
                if pkm is None:
                    continue
                _mark(pkm)
                for card in pkm["energyCards"]:
                    _mark(card)
                for card in pkm["preEvolution"]:
                    _mark(card)
                for card in pkm["tools"]:
                    _mark(card)
        for card in current["stadium"]:
            _mark(card)
        for card in current["looking"] or ():
            _mark(card)
        _mark(select.get("effect"))
        _mark(select.get("contextCard"))

        out_counts[:] = remaining * np.float16(0.25)

    def featurize(self, obs: dict[str, Any]) -> EncodedStep:
        """Online single-step featurization (for PPO rollouts)"""
        cfg = self.cfg
        select = obs["select"]
        min_c, max_c = select["minCount"], select["maxCount"]
        has_pass = cfg.add_pass_option and (min_c == 0)
        n_opts = len(select["option"]) + int(has_pass)

        g_scalars = np.empty(NUM_GLOBAL_SCALARS, dtype=np.float16)
        g_cats = np.empty(NUM_GLOBAL_CATS, dtype=np.int16)
        pkm_ids = np.zeros(cfg.n_pkm_slots, dtype=np.int16)
        pkm_tools = np.zeros(cfg.n_pkm_slots, dtype=np.int16)
        pkm_feats = np.zeros((cfg.n_pkm_slots, cfg.pkm_feat_dim), dtype=np.float16)
        hand_ids = np.zeros(cfg.max_hand, dtype=np.int16)
        s_disc = np.zeros(cfg.max_discard, dtype=np.int16)
        o_disc = np.zeros(cfg.max_discard, dtype=np.int16)
        d_ids = np.zeros(cfg.max_unique_deck, dtype=np.int16)
        d_cnts = np.zeros(cfg.max_unique_deck, dtype=np.float16)
        opp_ev = np.zeros((cfg.max_opp_events, NUM_EVENT_FIELDS), dtype=np.int16)
        kh_ids = np.zeros(cfg.max_opp_known_hand, dtype=np.int16)
        kh_meta = np.zeros((cfg.max_opp_known_hand, 2), dtype=np.float16)
        opt_feats = np.zeros((n_opts, NUM_OPT_CATS), dtype=np.int16)
        
        h_len, sd_len, od_len, ev_len, kh_len = fill_step(
            obs=obs,
            tracker=self,
            cfg=cfg,
            out_g_scalars=g_scalars,
            out_g_cats=g_cats,
            out_pkm_ids=pkm_ids,
            out_pkm_tools=pkm_tools,
            out_pkm_feats=pkm_feats,
            out_hand_ids=hand_ids,
            out_self_disc=s_disc,
            out_opp_disc=o_disc,
            out_deck_ids=d_ids,
            out_deck_cnts=d_cnts,
            out_opp_ev=opp_ev,
            out_opts=opt_feats,
            has_pass=has_pass,
            out_known_hand_ids=kh_ids,
            out_known_hand_meta=kh_meta,
        )

        return EncodedStep(
            global_scalars=g_scalars,
            global_cats=g_cats,
            pkm_card_ids=pkm_ids,
            pkm_tool_ids=pkm_tools,
            pkm_feats=pkm_feats,
            hand_card_ids=hand_ids,
            hand_len=h_len,
            self_discard_ids=s_disc,
            self_discard_len=sd_len,
            opp_discard_ids=o_disc,
            opp_discard_len=od_len,
            deck_card_ids=d_ids,
            deck_card_counts=d_cnts,
            opp_events=opp_ev,
            opp_event_len=ev_len,
            opp_known_hand_ids=kh_ids,
            opp_known_hand_meta=kh_meta,
            opp_known_hand_len=kh_len,
            option_feats=opt_feats,
            min_count=min_c,
            max_count=max_c,
            has_synthetic_pass=has_pass,
        )

def fill_step(
    obs: dict[str, Any],
    tracker: RoundTracker,
    cfg: ParserConfig,
    out_g_scalars: np.ndarray,
    out_g_cats: np.ndarray,
    out_pkm_ids: np.ndarray,
    out_pkm_tools: np.ndarray,
    out_pkm_feats: np.ndarray,
    out_hand_ids: np.ndarray,
    out_self_disc: np.ndarray,
    out_opp_disc: np.ndarray,
    out_deck_ids: np.ndarray,
    out_deck_cnts: np.ndarray,
    out_opp_ev: np.ndarray,
    out_opts: np.ndarray,
    has_pass: bool,
    out_known_hand_ids: np.ndarray | None = None,
    out_known_hand_meta: np.ndarray | None = None,
) -> tuple[int, int, int, int, int]:
    current = obs["current"]
    select = obs["select"]
    players = current["players"]
    your_idx = current["yourIndex"]
    me = players[your_idx]
    opp = players[1 - your_idx]

    inv_hp = 1.0 / cfg.hp_scale
    inv_turn = 1.0 / cfg.turn_scale
    inv_bench = 1.0 / cfg.max_bench

    me_hand = me["hand"]
    me_disc = me["discard"]
    opp_disc = opp["discard"]
    
    # Global scalars & categoricals
    out_g_scalars[0] = current["turn"] * inv_turn
    out_g_scalars[1] = current["round"] / 3.0
    out_g_scalars[2] = current["turnActionCount"] * 0.05
    out_g_scalars[3] = current["firstPlayer"] == your_idx
    out_g_scalars[4] = current["energyAttached"]
    out_g_scalars[5] = current["retreated"]
    out_g_scalars[6] = current["supporterPlayed"]
    out_g_scalars[7] = current["stadiumPlayed"]
    out_g_scalars[8] = me["handCount"] * 0.05
    out_g_scalars[9] = me["deckCount"] / 60.0
    out_g_scalars[10] = len(me["prize"]) / 6.0
    out_g_scalars[11] = len(me_disc) / 60.0
    out_g_scalars[12] = me["benchMax"] * inv_bench
    out_g_scalars[13] = opp["handCount"] * 0.05
    out_g_scalars[14] = opp["deckCount"] / 60.0
    out_g_scalars[15] = len(opp["prize"]) / 6.0
    out_g_scalars[16] = len(opp_disc) / 60.0
    out_g_scalars[17] = opp["benchMax"] * inv_bench
    out_g_scalars[18] = me["asleep"]
    out_g_scalars[19] = me["burned"]
    out_g_scalars[20] = me["confused"]
    out_g_scalars[21] = me["paralyzed"]
    out_g_scalars[22] = me["poisoned"]
    out_g_scalars[23] = select["minCount"] * 0.25
    out_g_scalars[24] = select["maxCount"] * 0.25
    out_g_scalars[25] = select["remainDamageCounter"] * 0.1
    out_g_scalars[26] = select["remainEnergyCost"] * 0.2

    stadium = current["stadium"]
    out_g_cats[0] = select["type"]
    out_g_cats[1] = select["context"]
    out_g_cats[2] = stadium[0]["id"] if stadium else 0
    out_g_cats[3] = _card_id(select["effect"])
    out_g_cats[4] = _card_id(select["contextCard"])

    # Board pokemon slots
    max_bench = cfg.max_bench
    for pokemon_dict, is_self, base in ((me, 1.0, 0), (opp, 0.0, 1 + max_bench)):
        active_list = pokemon_dict["active"]
        if active_list:
            fill_pokemon(active_list[0], is_self, 1.0, base, out_pkm_ids, out_pkm_tools, out_pkm_feats, inv_hp)
        bench = pokemon_dict["bench"]
        for i in range(len(bench)):
            fill_pokemon(bench[i], is_self, 0.0, base + 1 + i, out_pkm_ids, out_pkm_tools, out_pkm_feats, inv_hp)
    
    # Hand & discards
    h_len = min(len(me_hand), cfg.max_hand)
    for i in range(h_len):
        out_hand_ids[i] = me_hand[i]["id"]

    sd_len = min(len(me_disc), cfg.max_discard)
    for i in range(sd_len):
        out_self_disc[i] = me_disc[i]["id"]

    od_len = min(len(opp_disc), cfg.max_discard)
    for i in range(od_len):
        out_opp_disc[i] = opp_disc[i]["id"]

    # Deck tracker, rolling opponent events & publicly known opponent hand
    tracker.fill_unseen_deck(obs, out_deck_ids, out_deck_cnts)
    ev_len = tracker.update_opp_events(obs, out_opp_ev)
    if out_known_hand_ids is not None and out_known_hand_meta is not None:
        kh_len = tracker.update_opp_known_hand(obs, out_known_hand_ids, out_known_hand_meta)
    else:
        kh_len = 0

    # Legal options
    raw_opts = select["option"]
    for i, opt in enumerate(raw_opts):
        fill_option(opt, your_idx, players, current, select, out_opts[i])

    if has_pass:
        p_row = out_opts[len(raw_opts)]
        p_row[0] = OptionType.PASS_NONE
        p_row[1] = 1
        p_row[3] = -1
        p_row[6] = -1

    return h_len, sd_len, od_len, ev_len, kh_len


def select_top_k_action(scores: np.ndarray, step: EncodedStep) -> list[int]:
    """Decode per-option scores into a legal cabt action list via top-k pick."""
    n_total = step.option_feats.shape[0]
    n_raw = n_total - int(step.has_synthetic_pass)
    s = np.asarray(scores[:n_total], dtype=np.float32)

    if step.has_synthetic_pass:
        pass_score = s[n_raw]
        raw_s = s[:n_raw]
        order = np.argsort(-raw_s)
        return sorted(int(i) for i in order[: step.max_count] if raw_s[i] > pass_score)

    k_min = min(step.min_count, n_raw)
    k_max = min(step.max_count, n_raw)
    order = np.argsort(-s[:n_raw])
    picked = [int(i) for i in order[:k_min]]
    for idx in order[k_min:k_max]:
        if s[idx] > 0.0:
            picked.append(int(idx))
    return sorted(picked)


def infer_round_rewards(
    round_wins: dict[int, tuple[int, int]],
    final_rewards: list[float]
) -> dict[int, tuple[float, float]]:
    n_rounds = len(round_wins)
    out: dict[int, tuple[float, float]] = {}
    for rnd in range(1, n_rounds):
        w0, w1 = round_wins[rnd]
        nw0, nw1 = round_wins[rnd + 1]
        if nw0 > w0:
            out[rnd] = (1.0, -1.0)
        elif nw1 > w1:
            out[rnd] = (-1.0, 1.0)
        else:
            out[rnd] = (0.0, 0.0)
    out[n_rounds] = (float(final_rewards[0]), float(final_rewards[1]))
    return out


# steps[t][player_id]["observation"]["logs"] -- incremental events since this player's last ACTIVE step:
#   list[dict], each event has type (int, 18 variants) and playerIndex (0/1)
#   optional event-specific keys:
#     cardId / cardIdActive -- primary card or active Pokemon involved (omitted for hidden opponent draws/moves)
#     cardIdTarget / cardIdBench / cardIdAfter -- target card (Attach, Evolve, Switch, MoveAttached)
#     fromArea, toArea (AreaType int) -- source/destination zones (MoveCard)
#     attackId (int) -- attack used (Attack)
#     value (int, HpChange), head (bool, Coin), isRecover (bool, status effects)
#   encoded by fill_log_event into int16[7]: [type+1, card_id, target_card_id, fromArea, toArea, attackId, value]


# steps[t][player_id]["observation"]["current"] -- partial-observability board snapshot:
#   round (1..3), turn (0..), turnActionCount, firstPlayer (-1/0/1), yourIndex (0/1)
#   energyAttached, retreated, supporterPlayed, stadiumPlayed : bool -- once-per-turn flags
#   stadium : list[Card] (0..1 card), looking : list[Card] | None (temporary revealed cards)
#   result (-1 during play), draw (0) -- match tracking fields (unused for round end)
#   players : [p0, p1], each player dict has:
#     active, bench : list[Pokemon | None] (can contain None during setup!), benchMax : int (5..8)
#     hand : list[Card] (self) | None (opponent), handCount, deckCount : int
#     discard : list[Card], prize : list[None] (len = remaining prizes), win : int (BO3 rounds won)
#     asleep, burned, confused, paralyzed, poisoned : bool -- active Pokemon status conditions
#   Card = {id, playerIndex, serial}; Pokemon = Card + {hp, maxHp, appearThisTurn, energies, energyCards, preEvolution, tools}


# steps[t][player_id]["observation"]["select"] -- current decision prompt:
#   type (SelectType int), context (SelectContext int) -- menu kind & reason for choosing
#   option : list[dict] -- legal choices; agent returns 0-based indices into this list
#   minCount, maxCount : int -- how many indices to pick (0 allows [] -> PASS_NONE; >1 is multi-select)
#   effect, contextCard : Card | None -- card triggering / tied to this prompt (e.g. Ultra Ball)
#   deck : list[Card] | None -- own deck cards (non-null only during deck-search prompts; AreaType.DECK)
#   remainDamageCounter, remainEnergyCost : int -- remaining counters/energy in multi-step prompts
def _unwrap_action(action: list[int] | dict[str, Any]) -> list[int]:
    return action["action"] if isinstance(action, dict) else action

def parse_replay(
    replay: dict[str, Any],
    cfg: ParserConfig = ParserConfig(),
) -> list[ParsedTrajectory]:
    # skipping broken replays
    if cfg.skip_non_done and (replay["statuses"] != ["DONE", "DONE"]):
        return []
    
    steps = replay["steps"]
    final_rewards = replay["rewards"]
    ep_id = str(replay["info"]["EpisodeId"])
    decks = [np.asarray(_unwrap_action(steps[1][player_id]["action"]), dtype=np.int16) for player_id in (0, 1)]

    # Pass 1: group (obs, opp_obs, action) by (player_id, round)
    buckets: dict[tuple[int, int], list[tuple[dict[str, Any], dict[str, Any] | None, list[int]]]] = {}
    round_wins: dict[int, tuple[int, int]] = {}
    add_pass = cfg.add_pass_option
    
    for t in range(1, len(steps) - 1):
        step = steps[t]
        player_id = 0 if step[0]["status"] == "ACTIVE" else 1

        obs = step[player_id]["observation"]
        opp_obs = step[1 - player_id].get("observation")
        current = obs["current"]
        action = _unwrap_action(steps[t + 1][player_id]["action"])

        round_id = current["round"]
        if round_id not in round_wins:
            players = current["players"]
            round_wins[round_id] = (players[0]["win"], players[1]["win"]) # current score

        buckets.setdefault((player_id, round_id), []).append((obs, opp_obs, action))

    round_rewards = infer_round_rewards(round_wins, final_rewards)
    trackers = (RoundTracker(decks[0], cfg), RoundTracker(decks[1], cfg))
    trajectories: list[ParsedTrajectory] = []
    
    n_slots = cfg.n_pkm_slots
    pkm_dim = cfg.pkm_feat_dim

    # Pass 2: pre-allocate exact compact arrays per trajectory and fill in place
    for (player_id, round_id), items in buckets.items():
        T = len(items)
        tracker = trackers[player_id]
        opp_tracker = trackers[1 - player_id]
        opp_player_id = 1 - player_id
        opt_offsets = np.zeros(T + 1, dtype=np.int32)
        total_opts = 0
        for i, (obs, _, _) in enumerate(items):
            sel = obs["select"]
            total_opts += len(sel["option"]) + int(add_pass and sel["minCount"] == 0)
            opt_offsets[i + 1] = total_opts

        g_scalars = np.empty((T, NUM_GLOBAL_SCALARS), dtype=np.float16)
        g_cats = np.empty((T, NUM_GLOBAL_CATS), dtype=np.int16)
        pkm_ids = np.zeros((T, n_slots), dtype=np.int16)
        pkm_tools = np.zeros((T, n_slots), dtype=np.int16)
        pkm_feats = np.zeros((T, n_slots, pkm_dim), dtype=np.float16)
        hand_ids = np.zeros((T, cfg.max_hand), dtype=np.int16)
        hand_lens = np.empty(T, dtype=np.int8)
        s_disc = np.zeros((T, cfg.max_discard), dtype=np.int16)
        s_disc_lens = np.empty(T, dtype=np.int8)
        o_disc = np.zeros((T, cfg.max_discard), dtype=np.int16)
        o_disc_lens = np.empty(T, dtype=np.int8)
        d_ids = np.zeros((T, cfg.max_unique_deck), dtype=np.int16)
        d_cnts = np.zeros((T, cfg.max_unique_deck), dtype=np.float16)
        opp_ev = np.zeros((T, cfg.max_opp_events, NUM_EVENT_FIELDS), dtype=np.int16)
        opp_ev_lens = np.empty(T, dtype=np.int8)
        kh_ids = np.zeros((T, cfg.max_opp_known_hand), dtype=np.int16)
        kh_meta = np.zeros((T, cfg.max_opp_known_hand, 2), dtype=np.float16)
        kh_lens = np.empty(T, dtype=np.int8)
        priv_opp_hand_ids = np.zeros((T, cfg.max_hand), dtype=np.int16)
        priv_opp_hand_lens = np.empty(T, dtype=np.int8)
        priv_opp_deck_ids = np.zeros((T, cfg.max_unique_deck), dtype=np.int16)
        priv_opp_deck_counts = np.zeros((T, cfg.max_unique_deck), dtype=np.float16)
        opt_feats = np.zeros((total_opts, NUM_OPT_CATS), dtype=np.int16)
        min_counts = np.empty(T, dtype=np.int8)
        max_counts = np.empty(T, dtype=np.int8)
        act_arr = np.full((T, cfg.max_action_len), -1, dtype=np.int16)
        act_lens = np.empty(T, dtype=np.int8)

        for i, (obs, opp_obs, act) in enumerate(items):
            sel = obs["select"]
            min_c, max_c = sel["minCount"], sel["maxCount"]
            has_pass = add_pass and (min_c == 0)
            lo, hi = int(opt_offsets[i]), int(opt_offsets[i + 1])

            h_len, sd_len, od_len, ev_len, kh_len = fill_step(
                obs=obs,
                tracker=tracker,
                cfg=cfg,
                out_g_scalars=g_scalars[i],
                out_g_cats=g_cats[i],
                out_pkm_ids=pkm_ids[i],
                out_pkm_tools=pkm_tools[i],
                out_pkm_feats=pkm_feats[i],
                out_hand_ids=hand_ids[i],
                out_self_disc=s_disc[i],
                out_opp_disc=o_disc[i],
                out_deck_ids=d_ids[i],
                out_deck_cnts=d_cnts[i],
                out_opp_ev=opp_ev[i],
                out_opts=opt_feats[lo:hi],
                has_pass=has_pass,
                out_known_hand_ids=kh_ids[i],
                out_known_hand_meta=kh_meta[i],
            )
            hand_lens[i] = h_len
            s_disc_lens[i] = sd_len
            o_disc_lens[i] = od_len
            opp_ev_lens[i] = ev_len
            kh_lens[i] = kh_len
            min_counts[i] = min_c
            max_counts[i] = max_c

            # Training-only privileged opponent state
            opp_cur = opp_obs.get("current") if opp_obs is not None else None
            if opp_cur is not None and opp_cur.get("round") == round_id:
                opp_hand = opp_cur["players"][opp_player_id].get("hand") or ()
                ph_len = min(len(opp_hand), cfg.max_hand)
                for j in range(ph_len):
                    priv_opp_hand_ids[i, j] = opp_hand[j]["id"]
                priv_opp_hand_lens[i] = ph_len
                opp_tracker.fill_unseen_deck(
                    opp_obs, priv_opp_deck_ids[i], priv_opp_deck_counts[i]
                )
            else:
                priv_opp_hand_lens[i] = 0
                priv_opp_deck_ids[i] = opp_tracker.unique_deck_ids
                priv_opp_deck_counts[i] = opp_tracker._init_counts * np.float16(0.25)

            if not act and has_pass:
                act_arr[i, 0] = (hi - lo) - 1  # PASS_NONE index
                act_lens[i] = 1
            else:
                k = min(len(act), cfg.max_action_len)
                act_arr[i, :k] = act[:k]
                act_lens[i] = k

        r_round = round_rewards[round_id][player_id]
        r_match = float(final_rewards[player_id])
        rewards = np.zeros(T, dtype=np.float16)
        dones = np.zeros(T, dtype=bool)
        rewards[-1] = r_round
        dones[-1] = True

        trajectories.append(
            ParsedTrajectory(
                episode_id=ep_id,
                player_id=player_id,
                round_num=round_id,
                round_reward=r_round,
                match_reward=r_match,
                deck_card_ids=decks[player_id],
                global_scalars=g_scalars,
                global_cats=g_cats,
                pkm_card_ids=pkm_ids,
                pkm_tool_ids=pkm_tools,
                pkm_feats=pkm_feats,
                hand_card_ids=hand_ids,
                hand_lens=hand_lens,
                self_discard_ids=s_disc,
                self_discard_lens=s_disc_lens,
                opp_discard_ids=o_disc,
                opp_discard_lens=o_disc_lens,
                deck_card_ids_seq=d_ids,
                deck_card_counts=d_cnts,
                opp_events=opp_ev,
                opp_event_lens=opp_ev_lens,
                opp_known_hand_ids=kh_ids,
                opp_known_hand_meta=kh_meta,
                opp_known_hand_lens=kh_lens,
                priv_opp_hand_ids=priv_opp_hand_ids,
                priv_opp_hand_lens=priv_opp_hand_lens,
                priv_opp_deck_ids=priv_opp_deck_ids,
                priv_opp_deck_counts=priv_opp_deck_counts,
                option_feats=opt_feats,
                option_offsets=opt_offsets,
                min_counts=min_counts,
                max_counts=max_counts,
                action_indices=act_arr,
                action_lens=act_lens,
                rewards=rewards,
                dones=dones,
            )
        )

    return trajectories
