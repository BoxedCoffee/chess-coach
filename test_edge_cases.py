import argparse
import sys
import chess
import coach_engine

CASES = [
    {
        "name": "1. Pinned fake defender (Nc3 pinned by Bb4, e4 hangs to Nxe4)",
        "fen": "r1bqk2r/ppp2ppp/2np1n2/8/1b1P4/2N5/PPP1PPPP/R1BQKBNR w KQkq - 0 5",
        "move": "e2e4",
        "checks": lambda r: [
            "e4 missing from user_pieces_left_hanging (pinned Nc3 counted as real defender)"
            for _ in [0]
            if not any(h["square"] == "e4" for h in r["user_pieces_left_hanging"])
        ],
    },
    {
        "name": "2. Back-Rank Mate in 1 + Prophylaxis/Luft Detection (Rd7 -> Re1#)",
        "fen": "4r1k1/5ppp/1q6/8/8/8/Q4PPP/3R2K1 w - - 0 25",
        "move": "d1d7",
        "checks": lambda r: [
            msg for msg in [
                None if "Mate in 1" in r["verdict"] else f"Expected Mate in 1 verdict, got: {r['verdict']}",
                None if any("CHECKMATE" in s for s in r["opponent_refutation_timeline"]) else f"Missing CHECKMATE in timeline: {r['opponent_refutation_timeline']}",
                None if "checkmate" in r["refutation_material_outcome"].lower() else f"Outcome hides checkmate: {r['refutation_material_outcome']}",
                None if r.get("best_move_prophylaxis") else f"Missing prophylaxis/luft note for {r['best_move']}: {r['best_move_why_it_works']}",
            ] if msg
        ],
    },
    {
        "name": "3. Missing Mate in 1 (g3 instead of Rd8#)",
        "fen": "6k1/5ppp/8/r7/8/8/5PPP/3R2K1 w - - 0 30",
        "move": "g2g3",
        "checks": lambda r: [
            msg for msg in [
                None if "MISSED CHECKMATE" in r["verdict"] else f"Expected MISSED CHECKMATE, got: {r['verdict']}",
                None if r["best_move"].startswith("Rd8") else f"Expected best move Rd8#, got: {r['best_move']}",
            ] if msg
        ],
    },
    {
        "name": "4. Stalemate blunder (Qf7 stalemates instead of Qg7#)",
        "fen": "7k/3Q4/5K2/8/8/8/8/8 w - - 0 60",
        "move": "d7f7",
        "checks": lambda r: [
            msg for msg in [
                None if "stalemate" in r["refutation_material_outcome"].lower() else f"Outcome hides stalemate: '{r['refutation_material_outcome']}'",
                None if r["game_over"] else "Expected game_over=True on stalemate",
            ] if msg
        ],
    },
    {
        "name": "5. Black perspective + Removed Defender + Royal Fork (Qf6 -> Nxc7+)",
        "fen": "r1bqk1nr/pppp1ppp/2n5/1N2p3/4P3/8/PPPP1PPP/R1BQKBNR b KQkq - 3 4",
        "move": "d8f6",
        "checks": lambda r: [
            msg for msg in [
                None if r["player_color"] == "Black" else f"Wrong player_color: {r['player_color']}",
                None if r["removed_defenders"] else "removed_defenders is empty (missed abandoned c7)",
                None if r["opponent_refutation_creates_fork"] else "Missed Nxc7+ royal fork detection",
                None if any("legal replies" in s for s in r["opponent_refutation_timeline"]) else f"Missing check reply count: {r['opponent_refutation_timeline']}",
            ] if msg
        ],
    },
    {
        "name": "6. En Passant capture (exd6 e.p.)",
        "fen": "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        "move": "e5d6",
        "checks": lambda r: [
            msg for msg in [
                None if r["move_played"] == "exd6" else f"Expected SAN exd6, got {r['move_played']}",
                None if any("Pawn" in e for e in r["move_played_effects"]) else f"Missing Pawn capture effect: {r['move_played_effects']}",
            ] if msg
        ],
    },
    {
        "name": "7. Opponent Pawn Promotion + Human Best Move / Prophylaxis (Re2 -> a1=Q)",
        "fen": "6k1/6pp/8/8/8/8/p4KPP/4R3 w - - 0 40",
        "move": "e1e2",
        "checks": lambda r: [
            msg for msg in [
                None if any("promot" in s.lower() for s in r["opponent_refutation_timeline"]) else f"Timeline omits promotion wording: {r['opponent_refutation_timeline']}",
                None if r["refutation_material_delta_for_user"] <= -8 else f"Expected <= -8 net material, got {r['refutation_material_delta_for_user']}",
                None if any("promot" in s.lower() for s in r["best_move_why_it_works"]) else f"best_move ({r['best_move']}) missing promotion-stop note: {r['best_move_why_it_works']}",
            ] if msg
        ],
    },
    {
        "name": "8. Discovered Attack (4. Qf5 -> d5 uncovering Bc8)",
        "fen": "rnbqkbnr/3ppppp/2p5/pp4B1/3P4/3Q4/PPP1PPPP/RN2KBNR w KQkq - 0 4",
        "move": "d3f5",
        "checks": lambda r: [
            msg for msg in [
                None if r["opponent_refutation"] else "Empty refutation",
            ] if msg
        ],
    },
    {
        "name": "9. Poisoned Pawn Quiescence (6. Qxb7)",
        "fen": "rn1qkb1r/1ppbppp1/5n2/pQ1p2Bp/3P1P2/8/PPP1P1PP/RN2KBNR w KQkq - 2 6",
        "move": "b5b7",
        "checks": lambda r: [
            msg for msg in [
                None if not any(h["square"] == "b7" for h in r["opponent_free_pieces_missed"]) else "Still listing captured b7 in opponent_free_pieces_missed",
                None if r["refutation_material_delta_for_user"] <= 1 else f"Unresolved horizon capture inflated material delta: {r['refutation_material_delta_for_user']}",
            ] if msg
        ],
    },
    {
        "name": "10. SEE Exchange Guard (Bc4 defended by Pb3 vs Ra4+Rc8 is NOT hanging)",
        "fen": "2r3k1/5ppp/8/8/r1B5/1P6/5PPP/6K1 w - - 0 30",
        "move": "g2g3",
        "checks": lambda r: [
            "SEE failed: Bc4 falsely marked hanging despite winning exchange after Rxc4 bxc4"
            for _ in [0]
            if any(h["square"] == "c4" for h in r["user_pieces_left_hanging"])
        ],
    },
    {
        "name": "11. Overloaded Defender (Qd2 solely defending attacked Nb4 and Rf2)",
        "fen": "5rk1/6pp/8/b7/1N6/8/3Q1RPP/7K w - - 0 25",
        "move": "h2h3",
        "checks": lambda r: [
            f"Missed overloaded Queen on d2: {r.get('user_overloaded_defenders')}"
            for _ in [0]
            if not any(o["square"] == "d2" for o in (r.get("user_overloaded_defenders") or []))
        ],
    },
    {
        "name": "12. Skewer Detection (Ke2 walks into Rb2+ skewering Ke2 and Rh2)",
        "fen": "1r4k1/5ppp/8/8/8/3K4/7R/8 w - - 0 35",
        "move": "d3e2",
        "checks": lambda r: [
            msg for msg in [
                None if r.get("opponent_refutation_creates_skewer") else f"Missed Rb2+ skewer: {r['opponent_refutation_timeline']}",
                None if r["refutation_material_delta_for_user"] <= -5 else f"Expected <= -5 net material, got {r['refutation_material_delta_for_user']}",
            ] if msg
        ],
    },
    {
        "name": "13. Trapped Piece (Bb3 attacked by Pc4 with zero safe retreats)",
        "fen": "r5k1/5ppp/8/1p1p4/2pP4/1B6/P1P2PPP/6K1 w - - 0 25",
        "move": "h2h3",
        "checks": lambda r: [
            f"Missed trapped Bishop on b3: {r.get('user_trapped_pieces')}"
            for _ in [0]
            if not any(t["square"] == "b3" for t in (r.get("user_trapped_pieces") or []))
        ],
    },
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="Also call Qwen4 on :8081 and test /api/ask verifier")
    args = parser.parse_args()

    failures = 0

    # Unit check: flank spatial verifier catches Kf4 -> queenside contradiction
    flank_hits = coach_engine._verify_flank_claims(
        "Kf4 marches the king toward the queenside to help stop that a-pawn.",
        [("Kf4", "e3", "f4")],
    )
    if not flank_hits:
        print("[UNIT FAIL] _verify_flank_claims missed Kf4->queenside contradiction")
        failures += 1
    else:
        print(f"[UNIT PASS] _verify_flank_claims caught: {flank_hits[0]}")

    for c in CASES:
        print("=" * 72)
        print(c["name"])
        board = chess.Board(c["fen"])
        mv = chess.Move.from_uci(c["move"])
        assert mv in board.legal_moves, f"Test setup bug: illegal move {c['move']}"

        r = coach_engine.analyze_user_move(c["fen"], c["move"])
        errs = c["checks"](r)

        print(f"  Verdict: {r['verdict']} | Best: {r['best_move']} | Ref: {r['opponent_refutation']}")
        print(f"  Mat:     {r['refutation_material_outcome']}")
        if r.get("best_move_prophylaxis"):
            print(f"  Proph:   {r['best_move_prophylaxis']}")
        if r["opponent_refutation_timeline"]:
            print(f"  Step 1:  {r['opponent_refutation_timeline'][0]}")
        if r.get("user_trapped_pieces"):
            print(f"  Trapped: {r['user_trapped_pieces']}")
        if r.get("user_overloaded_defenders"):
            print(f"  Overld:  {r['user_overloaded_defenders']}")

        if errs:
            failures += 1
            for e in errs:
                print(f"  [ENGINE FAIL] {e}")
        else:
            print("  [ENGINE PASS]")

        if args.llm:
            out = coach_engine.explain_for_beginner(r)
            v = out["verification"]
            status = "PASS" if v["passed"] else "FAIL"
            if not v["passed"]:
                failures += 1
            print(f"  [LLM {status}] retried={v['retried']} trace={len(out['thinking_trace'])}c reasons={v.get('retried_reasons')} issues={v['issues']}")
            print("  ---")
            for line in out["explanation"].splitlines():
                print("  " + line)

    if args.llm:
        print("=" * 72)
        print("Q&A Verifier Check (/api/ask on Case 11 Overloaded Queen)")
        qa = coach_engine.answer_followup(
            "5rk1/6pp/8/b7/1N6/8/3Q1RPP/7K w - - 0 25",
            "Which of my pieces is overloaded right now and why?",
        )
        qv = qa["verification"]
        if not qv["passed"]:
            failures += 1
        print(f"  [QA {'PASS' if qv['passed'] else 'FAIL'}] retried={qv['retried']} reasons={qv.get('retried_reasons')} issues={qv['issues']}")
        print("  " + qa["answer"])

    print("=" * 72)
    print(f"Finished {len(CASES)} edge cases | Total failures: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
