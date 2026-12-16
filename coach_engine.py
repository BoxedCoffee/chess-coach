import atexit
import json
import random
import re
import threading
import chess
import chess.engine
import httpx
from openai import OpenAI

# --- CONFIG ---
STOCKFISH_PATH = r"C:\stockfish\stockfish-windows-x86-64-universal.exe"
LLM_BASE_URL = "http://127.0.0.1:8081/v1"
LLM_MODEL = "qwen4"

COACH_DEPTH = 18
COACH_TIME_CAP = 0.45  # seconds per analysis call
THINKING_BUDGET = 260  # concise fact-check only; prevents double-drafting

PIECE_VALUES = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0
}
PIECE_NAMES = {
    chess.PAWN: "Pawn", chess.KNIGHT: "Knight", chess.BISHOP: "Bishop",
    chess.ROOK: "Rook", chess.QUEEN: "Queen", chess.KING: "King"
}
HOME_MINORS = {
    chess.WHITE: {chess.B1, chess.G1, chess.C1, chess.F1},
    chess.BLACK: {chess.B8, chess.G8, chess.C8, chess.F8},
}
HOME_BACK_RANK = {
    chess.WHITE: set(chess.SquareSet(chess.BB_RANK_1)),
    chess.BLACK: set(chess.SquareSet(chess.BB_RANK_8)),
}
QUEEN_HOME = {
    chess.WHITE: chess.D1,
    chess.BLACK: chess.D8,
}
CENTER_SQUARES = {chess.D4, chess.E4, chess.D5, chess.E5}

client = OpenAI(
    base_url=LLM_BASE_URL,
    api_key="local-no-key",
    http_client=httpx.Client(trust_env=False, timeout=90.0),
)

_coach_engine = None
_bot_engine = None
_coach_lock = threading.Lock()
_bot_lock = threading.Lock()


def _get_coach_engine() -> chess.engine.SimpleEngine:
    global _coach_engine
    if _coach_engine is None:
        _coach_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
        _coach_engine.configure({"Threads": 4, "Hash": 256})
    return _coach_engine


def _get_bot_engine() -> chess.engine.SimpleEngine:
    global _bot_engine
    if _bot_engine is None:
        _bot_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
        _bot_engine.configure({"Threads": 1, "Hash": 64})
    return _bot_engine


def shutdown_engines():
    global _coach_engine, _bot_engine
    for eng in (_coach_engine, _bot_engine):
        if eng is not None:
            try:
                eng.quit()
            except Exception:
                pass
    _coach_engine = None
    _bot_engine = None


atexit.register(shutdown_engines)


def _color_name(color: chess.Color) -> str:
    return "White" if color == chess.WHITE else "Black"


def _material_balance(board: chess.Board, color: chess.Color) -> int:
    total = 0
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p:
            val = PIECE_VALUES[p.piece_type]
            total += val if p.color == color else -val
    return total


def _clean_llm_text(raw: str | None) -> str:
    text = (raw or "").strip()
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    fence_match = re.match(r"^```(?:json|markdown|text)?\s*([\s\S]*?)\s*```$", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    if text.startswith("{") and text.endswith("}"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                str_vals = [v.strip() for v in parsed.values() if isinstance(v, str) and v.strip()]
                if str_vals:
                    return "\n\n".join(str_vals)
        except Exception:
            pass
    return text


def _describe_squares(board: chess.Board, squares: chess.SquareSet) -> list[dict]:
    out = []
    for sq in squares:
        p = board.piece_at(sq)
        if p:
            out.append({
                "piece": PIECE_NAMES[p.piece_type],
                "square": chess.square_name(sq),
                "value": PIECE_VALUES[p.piece_type],
            })
    out.sort(key=lambda x: x["value"])
    return out


def _see_rec(sim: chess.Board, sq: chess.Square, depth: int = 0) -> int:
    if depth >= 10:
        return 0
    victim = sim.piece_at(sq)
    if not victim or victim.piece_type == chess.KING:
        return 0

    best_move = None
    best_val = 999
    for m in sim.legal_moves:
        if m.to_square != sq:
            continue
        if m.promotion and m.promotion != chess.QUEEN:
            continue
        p = sim.piece_at(m.from_square)
        if not p:
            continue
        val = 100 if p.piece_type == chess.KING else PIECE_VALUES[p.piece_type]
        if val < best_val:
            best_val = val
            best_move = m

    if best_move is None:
        return 0

    gain = PIECE_VALUES[victim.piece_type]
    if best_move.promotion:
        gain += PIECE_VALUES[chess.QUEEN] - PIECE_VALUES[chess.PAWN]

    sim.push(best_move)
    score = gain - _see_rec(sim, sq, depth + 1)
    sim.pop()
    return max(0, score) if depth > 0 else score


def static_exchange_eval(board: chess.Board, target_sq: chess.Square, attacker_color: chess.Color) -> int:
    """Net material gain for attacker_color initiating captures on target_sq (<= 0 means not profitable)."""
    victim = board.piece_at(target_sq)
    if not victim or victim.color == attacker_color or victim.piece_type == chess.KING:
        return 0

    sim = board.copy()
    if sim.turn != attacker_color:
        sim.turn = attacker_color
        sim.ep_square = None

    return _see_rec(sim, target_sq, depth=0)


def get_hanging_pieces(board: chess.Board, color: chess.Color) -> list[dict]:
    hanging = []
    opp = not color
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if not piece or piece.color != color or piece.piece_type == chess.KING:
            continue

        raw_att = board.attackers(opp, sq)
        if not raw_att:
            continue
        raw_def = board.attackers(color, sq)

        real_def_sqs = []
        pinned_fake_defenders = []
        for d_sq in raw_def:
            if board.is_pinned(color, d_sq) and sq not in board.pin(color, d_sq):
                dp = board.piece_at(d_sq)
                if dp:
                    pinned_fake_defenders.append(
                        f"{PIECE_NAMES[dp.piece_type]} on {chess.square_name(d_sq)} is pinned and cannot recapture"
                    )
            else:
                real_def_sqs.append(d_sq)

        real_att_sqs = []
        for a_sq in raw_att:
            ap = board.piece_at(a_sq)
            if not ap:
                continue
            if ap.piece_type == chess.KING and len(raw_def) > 0:
                continue
            if board.is_pinned(opp, a_sq) and sq not in board.pin(opp, a_sq):
                continue
            real_att_sqs.append(a_sq)

        if not real_att_sqs:
            continue

        see_gain = static_exchange_eval(board, sq, opp)
        if see_gain <= 0:
            continue

        attackers = _describe_squares(board, chess.SquareSet(real_att_sqs))
        defenders = _describe_squares(board, chess.SquareSet(real_def_sqs))
        min_att_val = attackers[0]["value"]
        piece_val = PIECE_VALUES[piece.piece_type]

        if len(defenders) == 0:
            reason = "completely undefended"
            if pinned_fake_defenders:
                reason += f" ({'; '.join(pinned_fake_defenders)})"
        elif min_att_val < piece_val:
            reason = f"attacked by lower-value {attackers[0]['piece']} on {attackers[0]['square']}"
        elif len(attackers) > len(defenders):
            reason = f"loses {see_gain} material point(s) in an exchange ({len(attackers)} attackers vs {len(defenders)} defenders)"
            if pinned_fake_defenders:
                reason += f"; {'; '.join(pinned_fake_defenders)}"
        else:
            reason = f"loses {see_gain} material point(s) in an exchange (battery / x-ray pressure)"

        hanging.append({
            "piece": PIECE_NAMES[piece.piece_type],
            "square": chess.square_name(sq),
            "see_loss": see_gain,
            "reason": reason,
            "attacked_by": [f"{a['piece']} on {a['square']}" for a in attackers],
            "attacker_squares": [a["square"] for a in attackers],
            "defended_by": [f"{d['piece']} on {d['square']}" for d in defenders],
            "pinned_fake_defenders": pinned_fake_defenders,
        })
    return hanging


def get_pins(board: chess.Board, color: chess.Color) -> list[dict]:
    pinned = []
    opp = not color
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if not piece or piece.color != color or not board.is_pinned(color, sq):
            continue
        pin_mask = board.pin(color, sq)
        pinner = None
        for att_sq in board.attackers(opp, sq):
            att_piece = board.piece_at(att_sq)
            if att_sq in pin_mask and att_piece and att_piece.piece_type in (
                chess.BISHOP, chess.ROOK, chess.QUEEN
            ):
                pinner = f"{PIECE_NAMES[att_piece.piece_type]} on {chess.square_name(att_sq)}"
                break
        pinned.append({
            "piece": PIECE_NAMES[piece.piece_type],
            "square": chess.square_name(sq),
            "pinned_by": pinner or "enemy sliding piece",
        })
    return pinned


def get_trapped_pieces(board: chess.Board, color: chess.Color) -> list[dict]:
    """Detects non-pawn pieces currently losing material on their square with zero safe escape moves."""
    trapped = []
    opp = not color

    sim_turn = board.copy()
    if sim_turn.turn != color:
        sim_turn.turn = color
        sim_turn.ep_square = None

    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if not piece or piece.color != color or piece.piece_type in (chess.PAWN, chess.KING):
            continue
        if sq in HOME_BACK_RANK[color]:
            continue
        if static_exchange_eval(board, sq, opp) <= 0:
            continue

        moves_from_sq = [m for m in sim_turn.legal_moves if m.from_square == sq]
        has_safe_escape = False
        for m in moves_from_sq:
            cap = sim_turn.piece_at(m.to_square)
            cap_val = PIECE_VALUES[cap.piece_type] if cap else 0
            sim_turn.push(m)
            reply_loss = static_exchange_eval(sim_turn, m.to_square, opp)
            sim_turn.pop()
            if cap_val - reply_loss >= 0:
                has_safe_escape = True
                break

        if not has_safe_escape:
            trapped.append({
                "piece": PIECE_NAMES[piece.piece_type],
                "square": chess.square_name(sq),
                "reason": "attacked and has zero safe retreat squares (trapped)",
            })
    return trapped


def get_overloaded_defenders(board: chess.Board, color: chess.Color) -> list[dict]:
    """Detects a friendly piece critically responsible for defending 2+ attacked friendly pieces at once."""
    opp = not color
    critical_targets: dict[chess.Square, list[chess.Square]] = {}

    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if not piece or piece.color != color or piece.piece_type == chess.KING:
            continue
        if not board.attackers(opp, sq):
            continue
        if static_exchange_eval(board, sq, opp) > 0:
            continue

        for d_sq in board.attackers(color, sq):
            dp = board.piece_at(d_sq)
            if not dp or dp.piece_type == chess.KING:
                continue
            if board.is_pinned(color, d_sq) and sq not in board.pin(color, d_sq):
                continue
            without_def = board.copy()
            without_def.remove_piece_at(d_sq)
            if static_exchange_eval(without_def, sq, opp) > 0:
                critical_targets.setdefault(d_sq, []).append(sq)

    overloaded = []
    for d_sq, targets in critical_targets.items():
        if len(targets) >= 2:
            dp = board.piece_at(d_sq)
            if not dp:
                continue
            t_labels = []
            sqs = [chess.square_name(d_sq)]
            for t_sq in targets[:3]:
                tp = board.piece_at(t_sq)
                if tp:
                    t_name = chess.square_name(t_sq)
                    t_labels.append(f"{PIECE_NAMES[tp.piece_type]} on {t_name}")
                    sqs.append(t_name)
            overloaded.append({
                "piece": PIECE_NAMES[dp.piece_type],
                "square": chess.square_name(d_sq),
                "defending": t_labels,
                "squares": sqs,
                "reason": f"overloaded defending both {' and '.join(t_labels[:2])}",
            })
    return overloaded


def detect_fork(board_before: chess.Board, move: chess.Move) -> str | None:
    temp = board_before.copy()
    if move not in temp.legal_moves:
        return None
    temp.push(move)
    to_sq = move.to_square
    mover = temp.piece_at(to_sq)
    if not mover:
        return None

    victim_color = not mover.color
    mover_val = PIECE_VALUES[mover.piece_type]
    targets = []

    for sq in temp.attacks(to_sq):
        target = temp.piece_at(sq)
        if not target or target.color != victim_color:
            continue
        t_val = PIECE_VALUES[target.piece_type]
        is_king = target.piece_type == chess.KING
        is_undefended = len(temp.attackers(victim_color, sq)) == 0
        if is_king or t_val > mover_val or (is_undefended and t_val >= 3):
            targets.append(f"{PIECE_NAMES[target.piece_type]} on {chess.square_name(sq)}")

    if len(targets) >= 2:
        return f"{PIECE_NAMES[mover.piece_type]} on {chess.square_name(to_sq)} forks {' and '.join(targets[:3])}"
    return None


def detect_skewer(board_before: chess.Board, move: chess.Move) -> str | None:
    """Detects a sliding piece attacking a King/high-value piece with a valuable enemy piece directly behind it."""
    temp = board_before.copy()
    if move not in temp.legal_moves:
        return None
    temp.push(move)
    to_sq = move.to_square
    mover = temp.piece_at(to_sq)
    if not mover or mover.piece_type not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
        return None

    victim_color = not mover.color
    mover_val = PIECE_VALUES[mover.piece_type]
    af, ar = chess.square_file(to_sq), chess.square_rank(to_sq)

    for front_sq in temp.attacks(to_sq):
        front = temp.piece_at(front_sq)
        if not front or front.color != victim_color:
            continue
        is_king = front.piece_type == chess.KING
        front_val = 100 if is_king else PIECE_VALUES[front.piece_type]
        if not is_king and front_val < 5:
            continue

        ff, fr = chess.square_file(front_sq), chess.square_rank(front_sq)
        df = 0 if ff == af else (1 if ff > af else -1)
        dr = 0 if fr == ar else (1 if fr > ar else -1)

        cf, cr = ff + df, fr + dr
        while 0 <= cf <= 7 and 0 <= cr <= 7:
            back_sq = chess.square(cf, cr)
            back = temp.piece_at(back_sq)
            if back:
                if back.color == victim_color and back.piece_type != chess.KING:
                    back_val = PIECE_VALUES[back.piece_type]
                    back_undef = len(temp.attackers(victim_color, back_sq)) == 0
                    if back_val >= 3 and front_val > back_val and (back_undef or back_val > mover_val):
                        return (
                            f"{PIECE_NAMES[mover.piece_type]} on {chess.square_name(to_sq)} skewers "
                            f"{_color_name(victim_color)} {PIECE_NAMES[front.piece_type]} on {chess.square_name(front_sq)} "
                            f"and {PIECE_NAMES[back.piece_type]} on {chess.square_name(back_sq)}"
                        )
                break
            cf += df
            cr += dr
    return None


def detect_removed_defenders(board_before: chess.Board, move: chess.Move, user_color: chess.Color) -> list[str]:
    """Detects friendly pieces that became hanging because the moved piece stopped defending them."""
    before_hanging = {h["square"] for h in get_hanging_pieces(board_before, user_color)}
    from_sq = move.from_square
    was_defending = {
        sq for sq in board_before.attacks(from_sq)
        if (p := board_before.piece_at(sq)) and p.color == user_color and sq != from_sq
    }
    after = board_before.copy()
    after.push(move)
    after_hanging = get_hanging_pieces(after, user_color)

    abandoned = []
    for h in after_hanging:
        sq_idx = chess.parse_square(h["square"])
        if sq_idx in was_defending and h["square"] not in before_hanging:
            abandoned.append(
                f"Moving away from {chess.square_name(from_sq)} left your {h['piece']} on {h['square']} {h['reason']} (attacked by {', '.join(h['attacked_by'])})"
            )
    return abandoned


def detect_prophylaxis(
    board_before: chess.Board,
    candidate_move: chess.Move,
    user_color: chess.Color,
    user_move: chess.Move | None = None,
    refutation_move: chess.Move | None = None,
    mate_after: int | None = None,
    best_mate: int | None = None,
) -> list[str]:
    """Detects threat-preventing purposes: luft/mate-stop, promotion-stop, and unpinning."""
    notes = []
    opp = not user_color
    b_best = board_before.copy()
    if candidate_move not in b_best.legal_moves:
        return notes
    b_best.push(candidate_move)

    # 1. Unpinning a friendly piece
    pins_before = {(p["piece"], p["square"]): p["pinned_by"] for p in get_pins(board_before, user_color)}
    pins_after = {(p["piece"], p["square"]) for p in get_pins(b_best, user_color)}
    moved_from_name = chess.square_name(candidate_move.from_square)
    for (p_name, p_sq), pinner in pins_before.items():
        if (p_name, p_sq) not in pins_after and p_sq != moved_from_name:
            notes.append(f"Unpins your {p_name} on {p_sq} (previously pinned by {pinner}).")

    # 2. Forced checkmate prevention / luft creation
    if mate_after is not None and mate_after < 0 and (best_mate is None or best_mate > 0):
        king_sq = b_best.king(user_color)
        moved_piece = board_before.piece_at(candidate_move.from_square)
        if (
            king_sq is not None
            and moved_piece
            and moved_piece.piece_type == chess.PAWN
            and chess.square_distance(king_sq, candidate_move.from_square) == 1
            and not b_best.attackers(opp, candidate_move.from_square)
        ):
            notes.append(
                f"Creates an escape square (luft) on {moved_from_name} for your King, stopping the forced checkmate threat."
            )
        elif refutation_move is not None:
            ref_from = refutation_move.from_square
            ref_to = refutation_move.to_square
            if candidate_move.to_square == ref_from:
                notes.append(f"Captures the piece on {chess.square_name(ref_from)} that threatened checkmate.")
            elif candidate_move.to_square == ref_to or ref_to in b_best.attacks(candidate_move.to_square):
                notes.append(f"Controls the critical {chess.square_name(ref_to)} square to stop the forced checkmate threat.")
            else:
                notes.append("Stops the opponent's forced checkmate threat.")

    # 3. Opponent pawn promotion prevention
    promo_rank = 1 if user_color == chess.WHITE else 6
    goal_rank = 0 if user_color == chess.WHITE else 7
    b_user = None
    if user_move is not None and user_move in board_before.legal_moves:
        b_user = board_before.copy()
        b_user.push(user_move)

    for p_sq in chess.SQUARES:
        p = board_before.piece_at(p_sq)
        if not p or p.color != opp or p.piece_type != chess.PAWN:
            continue
        if chess.square_rank(p_sq) != promo_rank:
            continue
        promo_sq = chess.square(chess.square_file(p_sq), goal_rank)
        p_name = chess.square_name(p_sq)
        promo_name = chess.square_name(promo_sq)

        if candidate_move.to_square == p_sq:
            notes.append(f"Captures the enemy Pawn on {p_name} before it can promote on {promo_name}.")
        elif candidate_move.to_square == promo_sq:
            notes.append(f"Directly blockades the promotion square {promo_name}, stopping the enemy Pawn on {p_name} from promoting.")
        elif promo_sq in b_best.attacks(candidate_move.to_square) and promo_sq not in board_before.attacks(candidate_move.from_square):
            notes.append(f"Controls the promotion square {promo_name} to stop the enemy Pawn on {p_name} from promoting.")
        elif b_user is not None:
            guards_best = list(b_best.attackers(user_color, promo_sq))
            guards_user = list(b_user.attackers(user_color, promo_sq))
            if guards_best and not guards_user:
                g_sq = guards_best[0]
                gp = b_best.piece_at(g_sq)
                if gp:
                    notes.append(
                        f"Keeps your {PIECE_NAMES[gp.piece_type]} on {chess.square_name(g_sq)} guarding the promotion square {promo_name} against the Pawn on {p_name}."
                    )

    return notes


def describe_move_purpose(board_before: chess.Board, move: chess.Move) -> list[str]:
    """Deterministically explains what a candidate move actually accomplishes on the board."""
    reasons = []
    mover_color = board_before.turn
    opp_color = not mover_color
    piece = board_before.piece_at(move.from_square)
    if not piece:
        return reasons

    from_name = chess.square_name(move.from_square)
    to_name = chess.square_name(move.to_square)
    piece_name = PIECE_NAMES[piece.piece_type]

    before_my_hanging = {h["square"]: h for h in get_hanging_pieces(board_before, mover_color)}
    before_opp_hanging = {h["square"]: h for h in get_hanging_pieces(board_before, opp_color)}

    if move.promotion:
        reasons.append(f"Promotes the Pawn on {to_name} to a {PIECE_NAMES[move.promotion]}.")

    if board_before.is_castling(move):
        side = "kingside" if board_before.is_kingside_castling(move) else "queenside"
        reasons.append(f"Castles {side}, tucking the King to safety and activating the Rook.")

    if board_before.is_capture(move):
        cap = board_before.piece_at(move.to_square)
        cap_name = PIECE_NAMES[cap.piece_type] if cap else "Pawn"
        if to_name in before_opp_hanging:
            reasons.append(f"Captures the undefended/vulnerable {cap_name} on {to_name}.")
        else:
            reasons.append(f"Captures opponent's {cap_name} on {to_name}.")

    if piece.piece_type in (chess.KNIGHT, chess.BISHOP) and move.from_square in HOME_MINORS[mover_color]:
        reasons.append(f"Develops the {piece_name} off its starting square {from_name} to {to_name}.")

    after = board_before.copy()
    after.push(move)

    if after.is_checkmate():
        reasons.append("Delivers checkmate immediately.")
    elif after.is_check():
        reasons.append("Gives check to the enemy King.")

    if from_name in before_my_hanging:
        after_my_hanging = {h["square"] for h in get_hanging_pieces(after, mover_color)}
        if to_name not in after_my_hanging:
            reasons.append(f"Moves the threatened {piece_name} from {from_name} to safety on {to_name}.")

    after_my_hanging_sqs = {h["square"] for h in get_hanging_pieces(after, mover_color)}
    for h_sq, h_info in before_my_hanging.items():
        if h_sq != from_name and h_sq not in after_my_hanging_sqs:
            reasons.append(f"Protects your threatened {h_info['piece']} on {h_sq}.")

    ctrl_center = [chess.square_name(sq) for sq in after.attacks(move.to_square) if sq in CENTER_SQUARES]
    if move.to_square in CENTER_SQUARES:
        reasons.append(f"Occupies the central square {to_name}.")
    elif ctrl_center and piece.piece_type in (chess.PAWN, chess.KNIGHT, chess.BISHOP):
        reasons.append(f"Controls central square(s) {', '.join(sorted(ctrl_center))}.")

    threats = []
    for sq in after.attacks(move.to_square):
        t = after.piece_at(sq)
        if t and t.color == opp_color and t.piece_type != chess.KING:
            t_val = PIECE_VALUES[t.piece_type]
            is_undef = len(after.attackers(opp_color, sq)) == 0
            if t_val > PIECE_VALUES[piece.piece_type] or (is_undef and t_val >= 3):
                threats.append(f"{PIECE_NAMES[t.piece_type]} on {chess.square_name(sq)}")
    if threats:
        reasons.append(f"Directly attacks {', '.join(threats[:2])}.")

    fork_note = detect_fork(board_before, move)
    if fork_note:
        reasons.append(fork_note + ".")

    skewer_note = detect_skewer(board_before, move)
    if skewer_note:
        reasons.append(skewer_note + ".")

    return reasons


def describe_move_origin(board_before: chess.Board, move: chess.Move, user_color: chess.Color) -> str:
    """States whether the moved piece started on its home square during the opening (moves 1-10)."""
    piece = board_before.piece_at(move.from_square)
    if not piece:
        return ""
    p_name = PIECE_NAMES[piece.piece_type]
    from_sq = chess.square_name(move.from_square)
    to_sq = chess.square_name(move.to_square)

    if board_before.fullmove_number <= 10:
        if piece.piece_type == chess.QUEEN:
            if move.from_square == QUEEN_HOME[user_color]:
                return f"Queen moved from its starting square {from_sq} to {to_sq}."
            return f"Queen moved from {from_sq} to {to_sq} (already off its starting square)."
        if piece.piece_type in (chess.KNIGHT, chess.BISHOP):
            if move.from_square in HOME_MINORS[user_color]:
                return f"{p_name} developed from its starting square {from_sq} to {to_sq}."
            return f"{p_name} moved from {from_sq} to {to_sq} (already developed)."

    return f"{p_name} moved from {from_sq} to {to_sq}."


def narrate_pv(
    board_start: chess.Board,
    pv_moves: list[chess.Move],
    perspective: chess.Color,
    max_plies: int = 4,
    baseline_mat: int | None = None,
    user_captured: tuple[str, int] | None = None,
    stop_after_win: bool = False,
    stop_threshold: int = -3,
) -> dict:
    """Walks a PV with explicit side labels, quiescence capture resolution, discovered attacks/defenses, check reply counts, and net material delta."""
    temp = board_start.copy()
    start_mat = _material_balance(temp, perspective)
    ref_baseline = start_mat if baseline_mat is None else baseline_mat
    steps = []
    san_list = []
    move_coords: list[tuple[str, str, str]] = []
    touched_squares = set()
    first_ply_discovered_arrows: list[tuple[str, str]] = []

    hard_max = min(len(pv_moves), max_plies + 4)
    prev_was_capture = False

    for idx, move in enumerate(pv_moves[:hard_max], start=1):
        if move not in temp.legal_moves:
            break

        is_cap = temp.is_capture(move)
        gives_check = temp.gives_check(move)
        in_check = temp.is_check()
        curr_net_delta = _material_balance(temp, perspective) - ref_baseline

        if idx > max_plies:
            if not ((prev_was_capture and is_cap) or in_check):
                break

        if stop_after_win and idx > 1 and curr_net_delta <= stop_threshold and not is_cap and not gives_check and not in_check:
            break

        if idx >= max_plies and idx == hard_max and is_cap and not prev_was_capture:
            break

        mover_color = temp.turn
        opp_c = not mover_color
        side = _color_name(mover_color)
        piece = temp.piece_at(move.from_square)
        p_name = PIECE_NAMES[piece.piece_type] if piece else "Piece"
        from_sq = chess.square_name(move.from_square)
        to_sq = chess.square_name(move.to_square)
        san = temp.san(move)
        cap_piece = temp.piece_at(move.to_square)
        is_castle = temp.is_castling(move)

        san_list.append(san)
        move_coords.append((san, from_sq, to_sq))
        touched_squares.add(from_sq)
        touched_squares.add(to_sq)

        pre_attacks = set()
        pre_defenses = {}
        for t_idx in chess.SQUARES:
            tp = temp.piece_at(t_idx)
            if not tp or tp.piece_type == chess.KING:
                continue
            if tp.color == opp_c:
                for a_idx in temp.attackers(mover_color, t_idx):
                    pre_attacks.add((a_idx, t_idx))
            elif tp.color == mover_color and PIECE_VALUES[tp.piece_type] >= 3 and temp.attackers(opp_c, t_idx):
                pre_defenses[t_idx] = set(temp.attackers(mover_color, t_idx))

        skewer_note = detect_skewer(temp, move)
        temp.push(move)
        prev_was_capture = is_cap

        details = []
        if is_castle:
            details.append("castles")
        elif is_cap:
            cap_name = PIECE_NAMES[cap_piece.piece_type] if cap_piece else "Pawn"
            details.append(f"{p_name} moves {from_sq} to {to_sq} (capturing {_color_name(opp_c)} {cap_name})")
        else:
            details.append(f"{p_name} moves {from_sq} to {to_sq}")
        if move.promotion:
            details.append(f"promotes to a {PIECE_NAMES[move.promotion]}")

        if in_check:
            details.append("answers the check")
        if temp.is_checkmate():
            details.append("DELIVERS CHECKMATE")
        elif temp.is_check():
            reply_cnt = temp.legal_moves.count()
            if reply_cnt == 1:
                details.append("gives check (only 1 legal reply)")
            else:
                details.append(f"gives check ({reply_cnt} legal replies)")

        if skewer_note:
            details.append(skewer_note)
            for sq_m in re.findall(r"\b([a-h][1-8])\b", skewer_note):
                touched_squares.add(sq_m)

        new_targets = []
        for sq in temp.attacks(move.to_square):
            t = temp.piece_at(sq)
            if t and t.color == opp_c and t.piece_type != chess.KING:
                if PIECE_VALUES[t.piece_type] > PIECE_VALUES[piece.piece_type] or (
                    len(temp.attackers(opp_c, sq)) == 0 and PIECE_VALUES[t.piece_type] >= 3
                ):
                    t_sq = chess.square_name(sq)
                    touched_squares.add(t_sq)
                    new_targets.append(f"{_color_name(opp_c)} {PIECE_NAMES[t.piece_type]} on {t_sq}")
        if new_targets:
            details.append(f"from {to_sq}, attacks {', '.join(new_targets[:2])}")

        discovered = []
        for t_idx in chess.SQUARES:
            tp = temp.piece_at(t_idx)
            if not tp or tp.color != opp_c or tp.piece_type == chess.KING:
                continue
            t_val = PIECE_VALUES[tp.piece_type]
            for a_idx in temp.attackers(mover_color, t_idx):
                if a_idx == move.to_square or (a_idx, t_idx) in pre_attacks:
                    continue
                ap = temp.piece_at(a_idx)
                if not ap:
                    continue
                a_val = PIECE_VALUES[ap.piece_type]
                is_undef = len(temp.attackers(opp_c, t_idx)) == 0
                outnumbered = len(temp.attackers(mover_color, t_idx)) > len(temp.attackers(opp_c, t_idx))
                if t_val > a_val or ((is_undef or outnumbered) and t_val >= 3):
                    a_sq = chess.square_name(a_idx)
                    t_sq = chess.square_name(t_idx)
                    touched_squares.add(a_sq)
                    touched_squares.add(t_sq)
                    if idx == 1:
                        first_ply_discovered_arrows.append((a_sq, t_sq))
                    discovered.append(
                        f"{side} {PIECE_NAMES[ap.piece_type]} on {a_sq} attacks {_color_name(opp_c)} {PIECE_NAMES[tp.piece_type]} on {t_sq}"
                    )
        if discovered:
            details.append(f"uncovers discovered attack: {', '.join(discovered[:2])}")

        saved_defs = []
        for f_idx, old_defs in pre_defenses.items():
            if f_idx == move.from_square:
                continue
            fp = temp.piece_at(f_idx)
            if not fp or fp.color != mover_color:
                continue
            new_defs = set(temp.attackers(mover_color, f_idx)) - old_defs
            for d_idx in new_defs:
                dp = temp.piece_at(d_idx)
                if dp:
                    f_sq = chess.square_name(f_idx)
                    d_sq = chess.square_name(d_idx)
                    touched_squares.add(f_sq)
                    touched_squares.add(d_sq)
                    verb = f"from {to_sq} defends" if d_idx == move.to_square else f"uncovers {PIECE_NAMES[dp.piece_type]} on {d_sq} to defend"
                    saved_defs.append(f"{verb} attacked {PIECE_NAMES[fp.piece_type]} on {f_sq}")
        if saved_defs:
            details.append("; ".join(saved_defs[:2]))

        steps.append(f"Step {idx} ({side} moves): {san} -- {'; '.join(details)}")

    end_mat = _material_balance(temp, perspective)
    reply_delta = end_mat - start_mat
    net_delta = end_mat - ref_baseline
    side_name = _color_name(perspective)

    if temp.is_checkmate():
        if temp.turn == perspective:
            mat_summary = f"CHECKMATE! {_color_name(not perspective)} delivers checkmate at the end of this line."
        else:
            mat_summary = f"CHECKMATE! {side_name} delivers checkmate at the end of this line."
    elif user_captured and reply_delta < 0 and net_delta < 0:
        cap_name, cap_val = user_captured
        mat_summary = (
            f"{side_name} captured a {cap_name} (+{cap_val}), then lost {abs(reply_delta)} material point(s) in the reply "
            f"-- a net loss of {abs(net_delta)} material point(s)."
        )
    elif net_delta < 0:
        mat_summary = f"{side_name} loses {abs(net_delta)} net material point(s) by the end of this line."
    elif net_delta > 0:
        mat_summary = f"{side_name} is ahead by {net_delta} net material point(s) at the end of this line."
    else:
        mat_summary = "Net material is equal at the end of this line."

    return {
        "san": san_list,
        "move_coords": move_coords,
        "narrated_steps": steps,
        "reply_material_delta": reply_delta,
        "material_delta_for_user": net_delta,
        "material_outcome": mat_summary,
        "touched_squares": sorted(touched_squares),
        "first_ply_discovered_arrows": first_ply_discovered_arrows,
    }


def get_opening_notes(board_before: chess.Board, move: chess.Move, user_color: chess.Color) -> list[str]:
    notes = []
    move_num = board_before.fullmove_number
    if move_num > 10:
        return notes

    piece = board_before.piece_at(move.from_square)
    undeveloped = []
    for sq in HOME_MINORS[user_color]:
        p = board_before.piece_at(sq)
        if p and p.color == user_color and p.piece_type in (chess.KNIGHT, chess.BISHOP):
            undeveloped.append(f"{PIECE_NAMES[p.piece_type]} on {chess.square_name(sq)}")

    if (
        piece
        and piece.piece_type == chess.QUEEN
        and move.from_square == QUEEN_HOME[user_color]
        and move_num <= 5
        and not board_before.is_capture(move)
        and len(undeveloped) >= 2
    ):
        notes.append(
            f"Brought Queen off its starting square {chess.square_name(move.from_square)} on move {move_num} "
            f"while {len(undeveloped)} minor pieces are still undeveloped."
        )

    can_castle_now = any(board_before.is_castling(m) for m in board_before.legal_moves)
    if move_num >= 8 and can_castle_now and not board_before.is_castling(move):
        notes.append("Castling was legal on this turn, but the King was left uncastled in the center past move 7.")

    return notes


def board_piece_map(board: chess.Board) -> str:
    sides = {chess.WHITE: [], chess.BLACK: []}
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p:
            sides[p.color].append(f"{PIECE_NAMES[p.piece_type]}@{chess.square_name(sq)}")
    return f"White: {', '.join(sides[chess.WHITE])} | Black: {', '.join(sides[chess.BLACK])}"


def eval_to_cp(score: chess.engine.PovScore, color: chess.Color) -> tuple[int | None, int | None]:
    rel = score.pov(color)
    if rel.is_mate():
        return None, rel.mate()
    return rel.score(), None


def _pick_human_best_move(
    board: chess.Board,
    multipv_infos: list[dict],
    user_color: chess.Color,
    user_move: chess.Move,
) -> dict:
    """Selects the cleanest, most instructive move within a tight centipawn tolerance of PV#1."""
    top = multipv_infos[0]
    top_pv = top.get("pv", [])
    if not top_pv or top_pv[0] == user_move or len(multipv_infos) == 1:
        return top

    cp0, mate0 = eval_to_cp(top["score"], user_color)
    if mate0 is not None or cp0 is None:
        return top

    tol = 70 if cp0 >= 350 else 25
    opp = not user_color
    promo_rank = 1 if user_color == chess.WHITE else 6
    goal_rank = 0 if user_color == chess.WHITE else 7
    promo_pawns = [
        sq for sq in chess.SQUARES
        if (p := board.piece_at(sq)) and p.color == opp and p.piece_type == chess.PAWN and chess.square_rank(sq) == promo_rank
    ]
    promo_goals = {chess.square(chess.square_file(sq), goal_rank) for sq in promo_pawns}
    my_hanging_sqs = {h["square"] for h in get_hanging_pieces(board, user_color)}

    best_entry = top
    best_score = -999.0

    for idx, entry in enumerate(multipv_infos):
        pv = entry.get("pv", [])
        if not pv:
            continue
        mv = pv[0]
        cp, mate = eval_to_cp(entry["score"], user_color)
        if mate is not None and mate < 0:
            continue
        if cp is None:
            continue
        if cp0 - cp > tol:
            continue
        if cp0 >= 350 and cp < 350:
            continue

        h_score = 0.6 if idx == 0 else 0.0
        p = board.piece_at(mv.from_square)
        if mv.to_square in promo_goals or mv.to_square in promo_pawns:
            h_score += 4.5
        if board.is_capture(mv) and static_exchange_eval(board, mv.to_square, user_color) > 0:
            h_score += 3.0
        if board.is_castling(mv):
            h_score += 3.0
        if chess.square_name(mv.from_square) in my_hanging_sqs:
            h_score += 2.0
        if p and p.piece_type in (chess.KNIGHT, chess.BISHOP) and mv.from_square in HOME_MINORS[user_color] and board.fullmove_number <= 10:
            h_score += 2.0
        if mv.to_square in CENTER_SQUARES:
            h_score += 1.0

        if h_score > best_score:
            best_score = h_score
            best_entry = entry

    return best_entry


def analyze_user_move(fen_before: str, user_move_uci: str, depth: int = COACH_DEPTH) -> dict:
    board = chess.Board(fen_before)
    user_color = board.turn
    opp_color = not user_color
    user_move = chess.Move.from_uci(user_move_uci)

    if user_move not in board.legal_moves:
        raise ValueError(f"Illegal move {user_move_uci}")

    user_san = board.san(user_move)
    board_piece_tokens = {
        f"{p.symbol().upper()}{chess.square_name(sq)}"
        for sq in chess.SQUARES
        if (p := board.piece_at(sq)) and p.piece_type != chess.PAWN
    }
    baseline_mat = _material_balance(board, user_color)
    user_captured = None
    if board.is_capture(user_move):
        cap_p = board.piece_at(user_move.to_square)
        if cap_p:
            user_captured = (PIECE_NAMES[cap_p.piece_type], PIECE_VALUES[cap_p.piece_type])
        else:
            user_captured = ("Pawn", 1)

    captured_sq = chess.square_name(user_move.to_square) if board.is_capture(user_move) else None
    opp_hanging_before = [h for h in get_hanging_pieces(board, opp_color) if h["square"] != captured_sq]
    opening_notes = get_opening_notes(board, user_move, user_color)
    removed_defenders = detect_removed_defenders(board, user_move, user_color)
    user_move_purpose = describe_move_purpose(board, user_move)
    move_origin = describe_move_origin(board, user_move, user_color)

    limit = chess.engine.Limit(depth=depth, time=COACH_TIME_CAP)

    with _coach_lock:
        engine = _get_coach_engine()
        info_before = engine.analyse(board, limit, multipv=3)
        cp_before, mate_before = eval_to_cp(info_before[0]["score"], user_color)

        picked_entry = _pick_human_best_move(board, info_before, user_color, user_move)
        pv_before = picked_entry.get("pv", [])
        best_move = pv_before[0] if pv_before else user_move
        best_san = board.san(best_move)
        best_uci = best_move.uci()
        _, best_mate = eval_to_cp(picked_entry["score"], user_color)

        board_before_snapshot = board.copy()
        board.push(user_move)
        user_hanging_after = get_hanging_pieces(board, user_color)
        hanging_sqs_after = {h["square"] for h in user_hanging_after}
        declined_recapture_note = None
        declined_recapture_moves = []
        declined_recapture_coords: list[tuple[str, str, str]] = []
        declined_recapture_squares = set()

        if board.is_checkmate():
            refutation_move = None
            refutation_uci = None
            ref_pv = {
                "san": [],
                "move_coords": [],
                "narrated_steps": [],
                "reply_material_delta": 0,
                "material_delta_for_user": 0,
                "material_outcome": "Checkmate delivered.",
                "touched_squares": [],
                "first_ply_discovered_arrows": [],
            }
            refutation_fork = None
            refutation_skewer = None
            cp_after, mate_after = None, 0
            eval_white_cp = None
            mate_white = 1 if user_color == chess.WHITE else -1
        elif board.is_stalemate():
            refutation_move = None
            refutation_uci = None
            ref_pv = {
                "san": [],
                "move_coords": [],
                "narrated_steps": [],
                "reply_material_delta": 0,
                "material_delta_for_user": 0,
                "material_outcome": "STALEMATE! Opponent has no legal moves and is not in check, ending the game in a draw.",
                "touched_squares": [],
                "first_ply_discovered_arrows": [],
            }
            refutation_fork = None
            refutation_skewer = None
            cp_after, mate_after = 0, None
            eval_white_cp, mate_white = 0, None
        elif board.is_game_over():
            refutation_move = None
            refutation_uci = None
            ref_pv = {
                "san": [],
                "move_coords": [],
                "narrated_steps": [],
                "reply_material_delta": 0,
                "material_delta_for_user": 0,
                "material_outcome": "Game drawn.",
                "touched_squares": [],
                "first_ply_discovered_arrows": [],
            }
            refutation_fork = None
            refutation_skewer = None
            cp_after, mate_after = 0, None
            eval_white_cp, mate_white = 0, None
        else:
            info_after = engine.analyse(board, limit, multipv=1)
            pv_after = info_after[0].get("pv", [])
            refutation_move = pv_after[0] if pv_after else None
            refutation_uci = refutation_move.uci() if refutation_move else None
            ref_captures_hanging = bool(
                refutation_move
                and board.is_capture(refutation_move)
                and chess.square_name(refutation_move.to_square) in hanging_sqs_after
            )
            ref_pv = narrate_pv(
                board,
                pv_after,
                user_color,
                max_plies=4,
                baseline_mat=baseline_mat,
                user_captured=user_captured,
                stop_after_win=True,
                stop_threshold=-1 if ref_captures_hanging else -3,
            )
            refutation_fork = detect_fork(board, refutation_move) if refutation_move else None
            refutation_skewer = detect_skewer(board, refutation_move) if refutation_move else None
            cp_after, mate_after = eval_to_cp(info_after[0]["score"], user_color)
            eval_white_cp, mate_white = eval_to_cp(info_after[0]["score"], chess.WHITE)

            if refutation_move and board.is_capture(refutation_move):
                target_sq = refutation_move.to_square
                step2_recaptures = len(pv_after) > 1 and pv_after[1].to_square == target_sq
                if not step2_recaptures:
                    b_after_ref = board.copy()
                    b_after_ref.push(refutation_move)
                    recap_moves = [m for m in b_after_ref.legal_moves if m.to_square == target_sq]
                    if recap_moves:
                        recap_moves.sort(
                            key=lambda m: PIECE_VALUES[b_after_ref.piece_at(m.from_square).piece_type]
                            if b_after_ref.piece_at(m.from_square) else 99
                        )
                        recap_mv = recap_moves[0]
                        recap_san = b_after_ref.san(recap_mv)
                        declined_recapture_moves.append(recap_san)
                        declined_recapture_coords.append(
                            (recap_san, chess.square_name(recap_mv.from_square), chess.square_name(recap_mv.to_square))
                        )
                        declined_recapture_squares.add(chess.square_name(recap_mv.from_square))
                        declined_recapture_squares.add(chess.square_name(recap_mv.to_square))
                        b_recap = b_after_ref.copy()
                        b_recap.push(recap_mv)
                        if not b_recap.is_game_over():
                            recap_info = engine.analyse(
                                b_recap, chess.engine.Limit(depth=14, time=0.18), multipv=1
                            )
                            recap_pv_moves = recap_info[0].get("pv", [])
                            recap_cp, recap_mate = eval_to_cp(recap_info[0]["score"], user_color)
                            recap_narr = narrate_pv(
                                b_recap,
                                recap_pv_moves,
                                user_color,
                                max_plies=2,
                                baseline_mat=baseline_mat,
                            )
                            declined_recapture_moves.extend(recap_narr["san"])
                            declined_recapture_coords.extend(recap_narr["move_coords"])
                            declined_recapture_squares.update(recap_narr["touched_squares"])
                            recap_worse = (
                                (recap_mate is not None and recap_mate < 0)
                                or recap_narr["material_delta_for_user"] < ref_pv["material_delta_for_user"]
                                or (cp_after is not None and recap_cp is not None and recap_cp <= cp_after - 50)
                            )
                            steps_txt = "; ".join(recap_narr["narrated_steps"])
                            if recap_worse and steps_txt:
                                declined_recapture_note = (
                                    f"If {_color_name(user_color)} tries to recapture with {recap_san}, "
                                    f"{_color_name(opp_color)} punishes it: {steps_txt}. "
                                    f"({recap_narr['material_outcome']})"
                                )
                            elif steps_txt:
                                step2_txt = ref_pv["san"][1] if len(ref_pv["san"]) > 1 else "a different reply"
                                declined_recapture_note = (
                                    f"Recapturing with {recap_san} is legal (meeting {steps_txt}), "
                                    f"so the square is defended; the engine simply prefers {step2_txt} instead."
                                )

    best_prophylaxis = detect_prophylaxis(
        board_before_snapshot,
        best_move,
        user_color,
        user_move=user_move,
        refutation_move=refutation_move,
        mate_after=mate_after,
        best_mate=best_mate,
    )
    best_move_purpose = best_prophylaxis + describe_move_purpose(board_before_snapshot, best_move)
    best_move_fork = detect_fork(board_before_snapshot, best_move)
    best_move_skewer = detect_skewer(board_before_snapshot, best_move)

    # Trim irrelevant ply-3/4 computer shuffles when best_move already has a clear 1-move purpose
    best_is_self_evident = bool(best_prophylaxis) or any(
        "checkmate" in s.lower() or "undefended/vulnerable" in s.lower()
        for s in best_move_purpose
    )
    best_pv = narrate_pv(
        board_before_snapshot,
        pv_before,
        user_color,
        max_plies=2 if best_is_self_evident else 4,
    )

    user_pins_after = get_pins(board, user_color)
    user_trapped_after = get_trapped_pieces(board, user_color)
    user_overloaded_after = get_overloaded_defenders(board, user_color)

    board_piece_tokens.update(
        f"{p.symbol().upper()}{chess.square_name(sq)}"
        for sq in chess.SQUARES
        if (p := board.piece_at(sq)) and p.piece_type != chess.PAWN
    )

    cp_loss = (cp_before - cp_after) if (cp_before is not None and cp_after is not None) else None

    if cp_loss is not None and cp_loss >= 150 and ref_pv["material_delta_for_user"] >= 0:
        ref_pv["material_outcome"] += (
            " However, the position worsens severely due to lost tempo, a chased piece, or lagging development."
        )

    if board.is_checkmate():
        verdict = "CHECKMATE"
    elif board.is_stalemate():
        if mate_before is not None and mate_before > 0:
            verdict = f"BLUNDER (Stalemate - threw away mate in {mate_before})"
        elif cp_before is not None and cp_before >= 200:
            verdict = "BLUNDER (Stalemate - threw away winning position)"
        else:
            verdict = "STALEMATE (Draw)"
    elif mate_after is not None and mate_after < 0:
        verdict = f"BLUNDER (Mate in {abs(mate_after)})"
    elif mate_before is not None and mate_before > 0 and (mate_after is None or mate_after < 0):
        verdict = f"MISSED CHECKMATE (Had mate in {mate_before})"
    elif user_move == best_move:
        verdict = "BEST MOVE"
    elif cp_loss is not None:
        if cp_loss >= 250:
            verdict = "BLUNDER"
        elif cp_loss >= 110:
            verdict = "MISTAKE"
        elif cp_loss >= 55:
            verdict = "INACCURACY"
        else:
            verdict = "GOOD MOVE"
    else:
        verdict = "GOOD MOVE"

    is_bad = any(tag in verdict for tag in ("BLUNDER", "MISTAKE", "MISSED CHECKMATE"))
    is_inaccuracy = "INACCURACY" in verdict

    arrows = []
    highlights = {}
    seen_arrows = set()

    if is_bad or is_inaccuracy:
        if best_uci != user_move_uci:
            arrows.append({
                "startSquare": best_uci[:2],
                "endSquare": best_uci[2:4],
                "color": "rgba(34, 197, 94, 0.90)",
            })
            seen_arrows.add((best_uci[:2], best_uci[2:4]))

        if refutation_uci:
            arrows.append({
                "startSquare": refutation_uci[:2],
                "endSquare": refutation_uci[2:4],
                "color": "rgba(239, 68, 68, 0.94)",
            })
            seen_arrows.add((refutation_uci[:2], refutation_uci[2:4]))

            for a_sq, t_sq in ref_pv.get("first_ply_discovered_arrows", []):
                if (a_sq, t_sq) not in seen_arrows:
                    arrows.append({
                        "startSquare": a_sq,
                        "endSquare": t_sq,
                        "color": "rgba(249, 115, 22, 0.88)",
                    })
                    seen_arrows.add((a_sq, t_sq))

        for h in user_hanging_after:
            highlights[h["square"]] = "rgba(239, 68, 68, 0.45)"
            for att_sq in h["attacker_squares"]:
                if (att_sq, h["square"]) not in seen_arrows:
                    arrows.append({
                        "startSquare": att_sq,
                        "endSquare": h["square"],
                        "color": "rgba(249, 115, 22, 0.85)",
                    })
                    seen_arrows.add((att_sq, h["square"]))
    else:
        highlights[user_move_uci[:2]] = "rgba(34, 197, 94, 0.22)"
        highlights[user_move_uci[2:4]] = "rgba(34, 197, 94, 0.42)"

    all_move_coords = (
        [(user_san, user_move_uci[:2], user_move_uci[2:4]), (best_san, best_uci[:2], best_uci[2:4])]
        + best_pv["move_coords"]
        + ref_pv["move_coords"]
        + declined_recapture_coords
    )

    return {
        "player_color": _color_name(user_color),
        "opponent_color": _color_name(opp_color),
        "move_played": user_san,
        "move_uci": user_move_uci,
        "move_origin": move_origin,
        "move_played_effects": user_move_purpose,
        "verdict": verdict,
        "should_intercept": is_bad,
        "centipawn_loss": cp_loss,
        "eval_after_cp": cp_after,
        "mate_after": mate_after,
        "mate_before": mate_before,
        "eval_white_cp": eval_white_cp,
        "mate_white": mate_white,
        "best_move": best_san,
        "best_move_uci": best_uci,
        "best_move_prophylaxis": best_prophylaxis,
        "best_move_why_it_works": best_move_purpose,
        "best_move_continuation": best_pv["san"],
        "best_move_timeline": best_pv["narrated_steps"],
        "best_move_creates_fork": best_move_fork,
        "best_move_creates_skewer": best_move_skewer,
        "opponent_refutation": ref_pv["san"],
        "opponent_refutation_timeline": ref_pv["narrated_steps"],
        "refutation_material_delta_for_user": ref_pv["material_delta_for_user"],
        "refutation_material_outcome": ref_pv["material_outcome"],
        "opponent_refutation_creates_fork": refutation_fork,
        "opponent_refutation_creates_skewer": refutation_skewer,
        "declined_recapture_note": declined_recapture_note,
        "declined_recapture_moves": declined_recapture_moves,
        "user_pieces_left_hanging": user_hanging_after,
        "user_trapped_pieces": user_trapped_after,
        "user_overloaded_defenders": user_overloaded_after,
        "removed_defenders": removed_defenders,
        "opponent_free_pieces_missed": opp_hanging_before,
        "user_pinned_pieces": user_pins_after,
        "opening_notes": opening_notes,
        "board_piece_tokens": sorted(board_piece_tokens),
        "move_coords": all_move_coords,
        "allowed_squares": sorted(
            set(best_pv["touched_squares"])
            | set(ref_pv["touched_squares"])
            | {user_move_uci[:2], user_move_uci[2:4], best_uci[:2], best_uci[2:4]}
            | {h["square"] for h in user_hanging_after}
            | {sq for h in user_hanging_after for sq in h["attacker_squares"]}
            | {h["square"] for h in opp_hanging_before}
            | {sq for h in opp_hanging_before for sq in h["attacker_squares"]}
            | {p["square"] for p in user_pins_after}
            | {t["square"] for t in user_trapped_after}
            | {sq for o in user_overloaded_after for sq in o["squares"]}
            | declined_recapture_squares
            | set(re.findall(
                r"\b([a-h][1-8])\b",
                " ".join(
                    [move_origin]
                    + user_move_purpose
                    + best_move_purpose
                    + removed_defenders
                    + opening_notes
                    + [p.get("pinned_by", "") for p in user_pins_after]
                    + [d for h in user_hanging_after for d in h.get("defended_by", [])]
                    + [d for h in opp_hanging_before for d in h.get("defended_by", [])]
                    + [d for h in user_hanging_after for d in h.get("pinned_fake_defenders", [])]
                    + ([refutation_skewer] if refutation_skewer else [])
                    + ([best_move_skewer] if best_move_skewer else [])
                ),
            ))
        ),
        "arrows": arrows,
        "highlights": highlights,
        "fen_after": board.fen(),
        "game_over": board.is_game_over(),
        "result": board.result() if board.is_game_over() else None,
    }


def _call_llm(messages: list[dict], use_thinking: bool, thinking_budget: int = THINKING_BUDGET) -> tuple[str, str]:
    extra: dict = {
        "chat_template_kwargs": {"enable_thinking": use_thinking},
        "thinking_budget_tokens": thinking_budget if use_thinking else 0,
    }
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.2 if not use_thinking else 0.3,
        max_tokens=750 if use_thinking else 320,
        extra_body=extra,
        messages=messages,
    )
    msg = response.choices[0].message
    reasoning = getattr(msg, "reasoning_content", None) or ""
    content = _clean_llm_text(msg.content)
    if not content and use_thinking:
        return _call_llm(messages, use_thinking=False, thinking_budget=0)
    return content, reasoning.strip()


def _verify_flank_claims(text: str, move_coords: list[tuple[str, str, str]]) -> list[str]:
    """Flags kingside (files e-h) vs queenside (files a-d) square and movement direction contradictions."""
    issues = []

    sq_flank_pat = re.compile(
        r"\b(kingside|queenside)\s+(?:square\s+|pawn\s+on\s+|knight\s+on\s+|bishop\s+on\s+|rook\s+on\s+|queen\s+on\s+)?([a-h][1-8])\b",
        re.IGNORECASE,
    )
    for m in sq_flank_pat.finditer(text):
        flank = m.group(1).lower()
        sq = m.group(2).lower()
        file_idx = ord(sq[0]) - ord("a")
        if flank == "queenside" and file_idx >= 4:
            issues.append(f"Spatial error: square {sq} is on the kingside (files e-h), not the queenside (files a-d).")
        elif flank == "kingside" and file_idx <= 3:
            issues.append(f"Spatial error: square {sq} is on the queenside (files a-d), not the kingside (files e-h).")

    seen_checks = set()
    for san, from_sq, to_sq in move_coords:
        clean_san = san.rstrip("+#!?")
        if not clean_san or clean_san.startswith("O-O") or (clean_san, from_sq, to_sq) in seen_checks:
            continue
        seen_checks.add((clean_san, from_sq, to_sq))
        f_from = ord(from_sq[0]) - ord("a")
        f_to = ord(to_sq[0]) - ord("a")
        pat = re.compile(
            r"\b" + re.escape(clean_san) + r"[+#]?[^.!?\n]{0,55}\b(?:toward|towards|to)\s+the\s+(queenside|kingside)\b",
            re.IGNORECASE,
        )
        for m in pat.finditer(text):
            flank = m.group(1).lower()
            if flank == "queenside" and f_to > f_from:
                issues.append(
                    f"Spatial error: {clean_san} moves from {from_sq} to {to_sq} (toward the h-file / kingside), NOT toward the queenside."
                )
            elif flank == "kingside" and f_to < f_from:
                issues.append(
                    f"Spatial error: {clean_san} moves from {from_sq} to {to_sq} (toward the a-file / queenside), NOT toward the kingside."
                )
    return issues


def _verify_explanation(text: str, report: dict) -> list[str]:
    """Deterministic post-generation hallucination detector against the Stockfish/python-chess ground truth."""
    issues = []

    allowed_moves = {report["move_played"], report["best_move"]}
    allowed_moves.update(report.get("best_move_continuation") or [])
    allowed_moves.update(report.get("opponent_refutation") or [])
    allowed_moves.update(report.get("declined_recapture_moves") or [])
    allowed_moves_norm = {m.rstrip("+#!?") for m in allowed_moves if m}

    allowed_squares = set(report.get("allowed_squares") or [])

    # 1. Check piece/capture/castling/promotion SAN tokens mentioned by the LLM
    san_pattern = re.compile(
        r"\b((?:[NBRQK][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8](?:=[NBRQ])?|[a-h][18]=[NBRQ]|O-O(?:-O)?)[+#]?)\b"
    )
    board_piece_tokens = set(report.get("board_piece_tokens") or [])
    for m in san_pattern.findall(text):
        norm = m.rstrip("+#!?")
        if norm not in allowed_moves_norm and m not in board_piece_tokens:
            issues.append(f"Invented move '{m}' (not in Stockfish lines: {sorted(allowed_moves_norm)})")

    # 2. Check explicit board coordinates mentioned by the LLM
    sq_pattern = re.compile(r"(?<![A-Za-z0-9])([a-h][1-8])(?![A-Za-z0-9])")
    for sq in sq_pattern.findall(text):
        if sq not in allowed_squares:
            issues.append(f"Unverified square '{sq}' (not involved in the analyzed move/lines)")

    lower = text.lower()

    # 3. Check for false checkmate claims
    has_mate = (
        report.get("verdict") == "CHECKMATE"
        or report.get("mate_after") is not None
        or report.get("mate_before") is not None
    )
    if "checkmate" in lower and not has_mate:
        issues.append("Mentioned checkmate when no forced checkmate exists in the report.")

    # 4. Check for false material-loss claims when refutation loses 0 material (ignoring negated phrases)
    if (
        report.get("refutation_material_delta_for_user", 0) >= 0
        and not report.get("user_pieces_left_hanging")
        and not report.get("opponent_free_pieces_missed")
    ):
        loss_pat = re.compile(r"\b(lose|loses|lost|dropping|hangs|hanging|free)\s+(a\s+)?(piece|pawn|queen|rook|bishop|knight)\b")
        neg_pat = re.compile(r"\b(no|not|never|without|neither|zero|avoid|avoiding|don't|doesn't|didn't|won't|isn't|aren't|wasn't)\b[^.!?,;:]*$")
        for match in loss_pat.finditer(lower):
            prefix = lower[max(0, match.start() - 32):match.start()]
            if not neg_pat.search(prefix):
                issues.append("Claimed a lost/hanging piece even though material stays equal in the refutation.")
                break

    # 4b. Block false 'immediately attacks' claims when no friendly piece is currently hanging
    if not report.get("user_pieces_left_hanging") and re.search(
        r"\b(immediately\s+attacks?|right\s+away\s+attacks?|already\s+attacked)\b", lower
    ):
        issues.append(
            "Claimed an opponent piece immediately attacks your piece, but user_pieces_left_hanging is empty -- attacks in later timeline steps happen LATER, not immediately."
        )

    # 5. Block ungrounded early-queen claims when opening_notes is empty
    opening_notes = report.get("opening_notes") or []
    if not opening_notes and re.search(
        r"\b(early queen|launching the queen|bringing the queen out|develop(?:ing)? the queen early)\b", lower
    ):
        issues.append("Claimed an early-queen opening mistake even though opening_notes is empty.")

    # 6. Block ungrounded castling claims when castling isn't in any verified field
    grounded_blob = " ".join(
        (report.get("opening_notes") or [])
        + (report.get("best_move_why_it_works") or [])
        + (report.get("move_played_effects") or [])
        + (report.get("best_move_continuation") or [])
        + (report.get("opponent_refutation") or [])
    ).lower()
    if re.search(r"\bcastl(?:e|ing|ed)\b", lower) and "castl" not in grounded_blob and "o-o" not in grounded_blob:
        issues.append("Mentioned castling even though castling does not appear in the verified facts or lines.")

    # 7. Kingside vs queenside spatial consistency
    issues.extend(_verify_flank_claims(text, report.get("move_coords") or []))

    return issues


def _verify_qa_answer(
    text: str,
    board: chess.Board,
    top_lines_moves: set[str],
    move_coords: list[tuple[str, str, str]],
    last_report: dict | None,
) -> list[str]:
    """Deterministic verifier for /api/ask responses."""
    issues = []

    allowed_moves = set(top_lines_moves)
    for m in board.legal_moves:
        allowed_moves.add(board.san(m).rstrip("+#"))
    if last_report:
        for k in ("move_played", "best_move"):
            if last_report.get(k):
                allowed_moves.add(str(last_report[k]).rstrip("+#!?"))
        for k in ("best_move_continuation", "opponent_refutation", "declined_recapture_moves"):
            for mv in (last_report.get(k) or []):
                allowed_moves.add(str(mv).rstrip("+#!?"))

    piece_tokens = {
        f"{p.symbol().upper()}{chess.square_name(sq)}"
        for sq in chess.SQUARES
        if (p := board.piece_at(sq)) and p.piece_type != chess.PAWN
    }
    if last_report:
        piece_tokens.update(last_report.get("board_piece_tokens") or [])

    san_pattern = re.compile(
        r"\b((?:[NBRQK][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8](?:=[NBRQ])?|[a-h][18]=[NBRQ]|O-O(?:-O)?)[+#]?)\b"
    )
    for m in san_pattern.findall(text):
        norm = m.rstrip("+#!?")
        if norm not in allowed_moves and m not in piece_tokens:
            issues.append(f"Invented/illegal move '{m}' (not legal on this board and not in verified lines)")

    prev_blob = json.dumps(last_report).lower() if last_report else ""
    loc_pat = re.compile(
        r"\b(white|black)(?:'s)?\s+(pawn|knight|bishop|rook|queen|king)\s+on\s+([a-h][1-8])\b",
        re.IGNORECASE,
    )
    name_to_type = {v.lower(): k for k, v in PIECE_NAMES.items()}
    for m in loc_pat.finditer(text):
        c_str, p_str, sq_str = m.group(1).lower(), m.group(2).lower(), m.group(3).lower()
        sq_idx = chess.parse_square(sq_str)
        actual = board.piece_at(sq_idx)
        exp_color = chess.WHITE if c_str == "white" else chess.BLACK
        exp_type = name_to_type[p_str]
        matches_now = actual is not None and actual.color == exp_color and actual.piece_type == exp_type
        in_prev = (p_str in prev_blob and sq_str in prev_blob)
        if not matches_now and not in_prev:
            actual_desc = f"{_color_name(actual.color)} {PIECE_NAMES[actual.piece_type]}" if actual else "empty"
            issues.append(f"Wrong piece location: claimed {c_str.title()} {p_str.title()} on {sq_str}, but {sq_str} is {actual_desc}.")

    issues.extend(_verify_flank_claims(text, move_coords))
    return issues


def explain_for_beginner(report: dict) -> dict:
    llm_facts = {
        "player_color": report["player_color"],
        "opponent_color": report["opponent_color"],
        "move_played": report["move_played"],
        "move_origin": report["move_origin"],
        "move_played_effects": report["move_played_effects"],
        "verdict": report["verdict"],
        "best_move": report["best_move"],
        "best_move_why_it_works": report["best_move_why_it_works"],
        "best_move_timeline": report["best_move_timeline"],
        "opponent_refutation_timeline": report["opponent_refutation_timeline"],
        "refutation_material_outcome": report["refutation_material_outcome"],
        "opponent_refutation_creates_fork": report["opponent_refutation_creates_fork"],
        "opponent_refutation_creates_skewer": report.get("opponent_refutation_creates_skewer"),
        "declined_recapture_note": report.get("declined_recapture_note"),
        "user_pieces_left_hanging": report["user_pieces_left_hanging"],
        "user_trapped_pieces": report.get("user_trapped_pieces") or [],
        "user_overloaded_defenders": report.get("user_overloaded_defenders") or [],
        "removed_defenders": report["removed_defenders"],
        "opponent_free_pieces_missed": report["opponent_free_pieces_missed"],
        "user_pinned_pieces": report["user_pinned_pieces"],
        "opening_notes": report["opening_notes"],
    }

    is_good = report["verdict"] in ("BEST MOVE", "GOOD MOVE", "CHECKMATE")

    if is_good:
        system_prompt = """You are a concise chess coach teaching a beginner board vision.
STRICT RULES:
- Plain English ONLY (1-2 tight sentences). NO JSON, NO code blocks, NO centipawn numbers.
- State ONLY facts from `move_played_effects`, `best_move_why_it_works`, and `opening_notes`.
- If `opening_notes` is non-empty, include a brief, direct reminder of that opening principle even though the move did not lose immediate material.
- If `opening_notes` is empty, NEVER mention early-queen leaks, castling, or opening principles not explicitly listed."""
    else:
        system_prompt = """You are a direct, hyper-accurate chess coach teaching a beginner who knows piece movement but is still building board vision.

STRICT ACCURACY RULES:
1. Plain English prose ONLY. NEVER output JSON, code blocks, or centipawn numbers.
2. Read the exact side labels in `opponent_refutation_timeline` and `best_move_timeline` (Step 1 is Opponent, Step 2 is Player, etc.). NEVER misattribute one side's move to the other side, and respect the exact check reply count (never say "only reply" unless the timeline says "only 1 legal reply").
3. Base EVERY claim strictly on the JSON facts -- especially `move_origin`, `best_move_why_it_works`, `refutation_material_outcome`, `declined_recapture_note`, `user_pieces_left_hanging`, `user_trapped_pieces`, `user_overloaded_defenders`, `removed_defenders`, and `opening_notes`.
4. NEVER invent opening-principle violations (like "early queen" or "launching the queen") when `opening_notes` is empty, NEVER mention castling unless explicitly present in the facts, and NEVER claim an opponent piece "immediately attacks" your piece unless it is listed in `user_pieces_left_hanging`.
5. Use the exact net material math from `refutation_material_outcome` -- do not conflate a piece's raw value with the net trade after a capture, and never dismiss a MISTAKE or BLUNDER as fine just because material stays equal or ahead.
6. Remember board geometry: files a-d are queenside, files e-h are kingside. Keep internal reasoning ultra-brief (max 50 words, terse bullet fact-checks only). NEVER draft full sentences inside thinking, NEVER quote raw JSON strings verbatim (like 'CHECKMATE! ...'), and only use 'check' when attacking a King.
7. Output max 4-5 tight sentences using exactly these 3 bold labels on separate lines:
**What happened:** State the verdict and exact concrete flaw (hanging piece with exact attacker, trapped piece, overloaded defender, removed defender, skewer/fork, discovered attack, missed capture, or opening leak if in `opening_notes`).
**Why it hurts:** Walk through `opponent_refutation_timeline` accurately, honoring who plays each move, any skewer/fork/discovered attack or uncovered defense, `declined_recapture_note` (if present), and `refutation_material_outcome`.
**Better look:** Explain `best_move` strictly from `best_move_why_it_works` (highlighting prophylaxis like luft or stopping promotion when listed), plus one short concrete board-vision habit for next time."""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Verified board facts:\n{json.dumps(llm_facts, indent=2)}"},
    ]

    explanation, reasoning = _call_llm(messages, use_thinking=not is_good)
    issues = _verify_explanation(explanation, report)
    retried = False
    retried_reasons = []

    if issues:
        retried = True
        retried_reasons = list(issues)
        fix_messages = messages + [
            {"role": "assistant", "content": explanation},
            {
                "role": "user",
                "content": (
                    "Your draft failed strict board verification for these exact reasons:\n- "
                    + "\n- ".join(issues)
                    + "\n\nRewrite the coaching response fixing ONLY these errors. Use strictly moves, squares, and facts present in the Verified board facts. Plain English only."
                ),
            },
        ]
        explanation, _ = _call_llm(fix_messages, use_thinking=False)
        issues = _verify_explanation(explanation, report)

    return {
        "explanation": explanation,
        "thinking_trace": reasoning,
        "verification": {
            "passed": len(issues) == 0,
            "retried": retried,
            "retried_reasons": retried_reasons,
            "issues": issues,
            "thinking_enabled": not is_good,
        },
    }


def get_bot_move(fen: str, elo: int = 700) -> dict:
    board = chess.Board(fen)
    if board.is_game_over():
        return {"game_over": True, "result": board.result(), "fen_after": fen}

    elo = max(500, min(2500, int(elo)))

    with _bot_lock:
        engine = _get_bot_engine()
        if elo >= 1320:
            engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
            res = engine.play(board, chess.engine.Limit(time=0.25))
            chosen = res.move
        else:
            engine.configure({"UCI_LimitStrength": False, "Skill Level": 0})
            info = engine.analyse(board, chess.engine.Limit(depth=2), multipv=6)
            candidates = [
                entry["pv"][0]
                for entry in info
                if entry.get("pv") and entry["pv"][0] in board.legal_moves
            ]
            legal_moves = list(board.legal_moves)
            blunder_rate = max(0.0, min(0.75, (1320 - elo) / 1100.0))
            roll = random.random()

            if elo <= 850 and roll < blunder_rate * 0.30:
                chosen = random.choice(legal_moves)
            elif len(candidates) > 1 and roll < blunder_rate:
                chosen = random.choice(candidates[1:])
            elif candidates:
                chosen = candidates[0]
            else:
                chosen = random.choice(legal_moves)

    move_san = board.san(chosen)
    move_uci = chosen.uci()
    board.push(chosen)

    player_color = board.turn
    player_hanging = get_hanging_pieces(board, player_color)
    bot_hanging = get_hanging_pieces(board, not player_color)

    if board.is_checkmate():
        eval_white_cp = None
        mate_white = -1 if player_color == chess.WHITE else 1
    elif board.is_game_over():
        eval_white_cp, mate_white = 0, None
    else:
        with _coach_lock:
            coach = _get_coach_engine()
            ev_info = coach.analyse(board, chess.engine.Limit(depth=12, time=0.15), multipv=1)
            eval_white_cp, mate_white = eval_to_cp(ev_info[0]["score"], chess.WHITE)

    return {
        "move_uci": move_uci,
        "move_from": move_uci[:2],
        "move_to": move_uci[2:4],
        "move_san": move_san,
        "fen_after": board.fen(),
        "eval_white_cp": eval_white_cp,
        "mate_white": mate_white,
        "bot_gave_check": board.is_check(),
        "player_threats_count": len(player_hanging),
        "bot_hanging_count": len(bot_hanging),
        "game_over": board.is_game_over(),
        "result": board.result() if board.is_game_over() else None,
    }


def get_position_vision(fen: str, include_hint: bool = False) -> dict:
    board = chess.Board(fen)
    my_color = board.turn
    opp_color = not my_color

    my_hanging = get_hanging_pieces(board, my_color)
    opp_hanging = get_hanging_pieces(board, opp_color)

    arrows = []
    highlights = {}

    for h in my_hanging:
        highlights[h["square"]] = "rgba(239, 68, 68, 0.45)"
        for att_sq in h["attacker_squares"]:
            arrows.append({
                "startSquare": att_sq,
                "endSquare": h["square"],
                "color": "rgba(239, 68, 68, 0.90)",
            })

    for h in opp_hanging:
        highlights[h["square"]] = "rgba(59, 130, 246, 0.45)"
        for att_sq in h["attacker_squares"]:
            arrows.append({
                "startSquare": att_sq,
                "endSquare": h["square"],
                "color": "rgba(59, 130, 246, 0.90)",
            })

    hint_san = None
    if include_hint and not board.is_game_over():
        with _coach_lock:
            engine = _get_coach_engine()
            info = engine.analyse(board, chess.engine.Limit(depth=16, time=0.35), multipv=3)
            picked = _pick_human_best_move(board, info, my_color, chess.Move.null())
            pv = picked.get("pv", [])
            if pv:
                hint_move = pv[0]
                hint_san = board.san(hint_move)
                uci = hint_move.uci()
                arrows.append({
                    "startSquare": uci[:2],
                    "endSquare": uci[2:4],
                    "color": "rgba(34, 197, 94, 0.92)",
                })

    return {
        "my_hanging": my_hanging,
        "opp_hanging": opp_hanging,
        "trapped": get_trapped_pieces(board, my_color),
        "overloaded": get_overloaded_defenders(board, my_color),
        "arrows": arrows,
        "highlights": highlights,
        "hint_san": hint_san,
    }


def answer_followup(fen: str, question: str, last_report: dict | None = None) -> dict:
    board = chess.Board(fen)
    turn_color = board.turn
    turn_name = _color_name(turn_color)

    top_lines = []
    top_lines_moves: set[str] = set()
    qa_move_coords: list[tuple[str, str, str]] = list((last_report or {}).get("move_coords") or [])

    with _coach_lock:
        engine = _get_coach_engine()
        if not board.is_game_over():
            info = engine.analyse(board, chess.engine.Limit(depth=16, time=0.35), multipv=2)
            for entry in info:
                pv = entry.get("pv", [])
                if not pv:
                    continue
                narr = narrate_pv(board, pv, turn_color, 4)
                top_lines_moves.update(m.rstrip("+#!?") for m in narr["san"])
                qa_move_coords.extend(narr["move_coords"])
                top_lines.append({
                    "first_move": board.san(pv[0]),
                    "why_it_works": describe_move_purpose(board, pv[0]),
                    "timeline": narr["narrated_steps"],
                })

    context = {
        "side_to_move": turn_name,
        "piece_positions": board_piece_map(board),
        "side_to_move_hanging_pieces": get_hanging_pieces(board, turn_color),
        "side_to_move_trapped_pieces": get_trapped_pieces(board, turn_color),
        "side_to_move_overloaded_defenders": get_overloaded_defenders(board, turn_color),
        "opponent_hanging_pieces": get_hanging_pieces(board, not turn_color),
        "pinned_pieces": get_pins(board, turn_color),
        "stockfish_top_lines_for_side_to_move": top_lines,
        "previous_move_report": last_report,
    }

    system_prompt = """You are a direct, hyper-accurate beginner chess coach answering a student's question about the current board.
STRICT RULES:
1. Plain English ONLY (3-4 clear sentences). NEVER output JSON or code blocks.
2. Rely ONLY on `piece_positions`, hanging/trapped/overloaded/pinned pieces, `stockfish_top_lines_for_side_to_move`, and `previous_move_report`.
3. Respect side-to-move labels in every timeline step and board geometry (files a-d are queenside, files e-h are kingside). NEVER invent piece locations or unverified tactical lines -- if the student asks "what if I play X?" and X isn't listed, tell them to try playing it on the board so Stockfish can check it."""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Verified context:\n{json.dumps(context, indent=2)}\n\nStudent question: {question}"},
    ]
    answer, reasoning = _call_llm(messages, use_thinking=True, thinking_budget=220)
    issues = _verify_qa_answer(answer, board, top_lines_moves, qa_move_coords, last_report)
    retried = False
    retried_reasons = []

    if issues:
        retried = True
        retried_reasons = list(issues)
        fix_messages = messages + [
            {"role": "assistant", "content": answer},
            {
                "role": "user",
                "content": (
                    "Your answer failed board verification for these exact reasons:\n- "
                    + "\n- ".join(issues)
                    + "\n\nRewrite fixing ONLY these errors using strictly the Verified context. Plain English only."
                ),
            },
        ]
        answer, _ = _call_llm(fix_messages, use_thinking=False)
        issues = _verify_qa_answer(answer, board, top_lines_moves, qa_move_coords, last_report)

    return {
        "answer": answer,
        "thinking_trace": reasoning,
        "verification": {
            "passed": len(issues) == 0,
            "retried": retried,
            "retried_reasons": retried_reasons,
            "issues": issues,
            "thinking_enabled": True,
        },
    }
