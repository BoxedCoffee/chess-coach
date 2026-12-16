import React, { useEffect, useMemo, useState } from "react";
import { Chess, type Square } from "chess.js";
import { Chessboard } from "react-chessboard";

const API = "";

interface BoardArrow {
  startSquare: string;
  endSquare: string;
  color: string;
}

interface CoachReport {
  player_color: string;
  move_played: string;
  verdict: string;
  should_intercept: boolean;
  eval_white_cp: number | null;
  mate_white: number | null;
  best_move: string;
  opponent_refutation: string[];
  user_pieces_left_hanging: Array<{ piece: string; square: string; reason: string; attacked_by: string[] }>;
  opponent_free_pieces_missed: Array<{ piece: string; square: string; reason: string }>;
  user_pinned_pieces: Array<{ piece: string; square: string; pinned_by: string }>;
  opening_notes: string[];
  arrows: BoardArrow[];
  highlights: Record<string, string>;
  fen_after: string;
  game_over: boolean;
  result: string | null;
}

interface VerificationInfo {
  passed: boolean;
  retried: boolean;
  retried_reasons?: string[];
  issues: string[];
  thinking_enabled: boolean;
}

interface HistoryEntry {
  fen: string;
  san?: string;
  by?: "user" | "bot";
  verdict?: string;
  report?: CoachReport | null;
  explanation?: string;
  thinkingTrace?: string;
  verification?: VerificationInfo | null;
  arrows?: BoardArrow[];
  highlights?: Record<string, string>;
  lastBotMove?: { from: string; to: string } | null;
  evalWhiteCp?: number | null;
  mateWhite?: number | null;
}

type SoundKind = "move" | "capture" | "check" | "blunder";

let _audioCtx: AudioContext | null = null;

function getAudioCtx(): AudioContext | null {
  if (typeof window === "undefined") return null;
  if (!_audioCtx) {
    const Ctx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (Ctx) _audioCtx = new Ctx();
  }
  if (_audioCtx && _audioCtx.state === "suspended") {
    void _audioCtx.resume();
  }
  return _audioCtx;
}

function playSound(kind: SoundKind, enabled: boolean) {
  if (!enabled) return;
  const ctx = getAudioCtx();
  if (!ctx) return;

  const now = ctx.currentTime;

  if (kind === "move") {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(190, now);
    osc.frequency.exponentialRampToValueAtTime(85, now + 0.055);
    gain.gain.setValueAtTime(0.18, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.06);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.065);
    return;
  }

  if (kind === "capture") {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sawtooth";
    osc.frequency.setValueAtTime(280, now);
    osc.frequency.exponentialRampToValueAtTime(70, now + 0.085);
    gain.gain.setValueAtTime(0.22, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.09);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.095);
    return;
  }

  if (kind === "check") {
    [660, 880].forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const t = now + idx * 0.06;
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, t);
      gain.gain.setValueAtTime(0.16, t);
      gain.gain.exponentialRampToValueAtTime(0.001, t + 0.12);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.13);
    });
    return;
  }

  if (kind === "blunder") {
    [220, 148].forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const t = now + idx * 0.11;
      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq, t);
      osc.frequency.exponentialRampToValueAtTime(freq * 0.85, t + 0.12);
      gain.gain.setValueAtTime(0.22, t);
      gain.gain.exponentialRampToValueAtTime(0.001, t + 0.14);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.15);
    });
  }
}

const START_COUNTS: Record<string, number> = { p: 8, n: 2, b: 2, r: 2, q: 1 };
const PIECE_VAL: Record<string, number> = { p: 1, n: 3, b: 3, r: 5, q: 9 };
const SYMBOLS: Record<string, string> = { q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };

const QUICK_QUESTIONS = [
  "What is the opponent threatening right now?",
  "Are any of my pieces undefended?",
  "What should my plan be here?",
];

async function postJson<T = any>(path: string, payload: unknown, retries = 1): Promise<T> {
  let lastErr: unknown;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const res = await fetch(`${API}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if ([502, 503, 504].includes(res.status) && attempt < retries) {
        await new Promise((r) => setTimeout(r, 350));
        continue;
      }
      const text = await res.text();
      let data: Record<string, unknown> = {};
      if (text) {
        try {
          data = JSON.parse(text);
        } catch {
          throw new Error(`Invalid JSON (HTTP ${res.status})`);
        }
      }
      if (!res.ok) {
        throw new Error(String(data.detail || `HTTP ${res.status}`));
      }
      return data as T;
    } catch (err) {
      lastErr = err;
      if (attempt < retries) {
        await new Promise((r) => setTimeout(r, 350));
        continue;
      }
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
}

function computeMaterial(chess: Chess) {
  const counts: Record<"w" | "b", Record<string, number>> = {
    w: { p: 0, n: 0, b: 0, r: 0, q: 0 },
    b: { p: 0, n: 0, b: 0, r: 0, q: 0 },
  };
  for (const row of chess.board()) {
    for (const sq of row) {
      if (sq && sq.type !== "k") {
        counts[sq.color][sq.type] += 1;
      }
    }
  }
  const capturedByWhite: string[] = [];
  const capturedByBlack: string[] = [];
  let whiteScore = 0;
  let blackScore = 0;

  for (const t of ["q", "r", "b", "n", "p"]) {
    whiteScore += counts.w[t] * PIECE_VAL[t];
    blackScore += counts.b[t] * PIECE_VAL[t];
    const lostBlack = Math.max(0, START_COUNTS[t] - counts.b[t]);
    const lostWhite = Math.max(0, START_COUNTS[t] - counts.w[t]);
    for (let i = 0; i < lostBlack; i++) capturedByWhite.push(SYMBOLS[t]);
    for (let i = 0; i < lostWhite; i++) capturedByBlack.push(SYMBOLS[t]);
  }
  return {
    capturedByWhite,
    capturedByBlack,
    diffWhite: whiteScore - blackScore,
  };
}

function evalToWhitePct(cp: number | null, mate: number | null): number {
  if (mate !== null) return mate > 0 ? 100 : 0;
  if (cp === null) return 50;
  const pct = 50 + 50 * (2 / (1 + Math.exp(-0.0038 * cp)) - 1);
  return Math.max(4, Math.min(96, pct));
}

function formatEvalLabel(cp: number | null, mate: number | null): string {
  if (mate !== null) return `M${Math.abs(mate)}`;
  if (cp === null) return "0.0";
  const val = cp / 100;
  return `${val > 0 ? "+" : ""}${val.toFixed(1)}`;
}

function renderFormattedText(text: string) {
  return text
    .split("\n")
    .filter((line) => line.trim().length > 0)
    .map((line, i) => {
      const parts = line.split(/(\*\*[^*]+\*\*)/g);
      return (
        <p key={i}>
          {parts.map((part, j) =>
            part.startsWith("**") && part.endsWith("**") ? (
              <strong key={j}>{part.slice(2, -2)}</strong>
            ) : (
              <React.Fragment key={j}>{part}</React.Fragment>
            )
          )}
        </p>
      );
    });
}

function verdictDotColor(verdict?: string): string | null {
  if (!verdict) return null;
  if (verdict.includes("BLUNDER") || verdict.includes("MISSED")) return "#ef4444";
  if (verdict.includes("MISTAKE")) return "#f97316";
  if (verdict.includes("INACCURACY")) return "#eab308";
  return "#22c55e";
}

export default function App() {
  const startFen = useMemo(() => new Chess().fen(), []);
  const [fen, setFen] = useState<string>(startFen);
  const [history, setHistory] = useState<HistoryEntry[]>([
    { fen: startFen, evalWhiteCp: 20, mateWhite: null },
  ]);
  const [viewIndex, setViewIndex] = useState<number | null>(null);
  const [orientation, setOrientation] = useState<"white" | "black">("white");
  const [botElo, setBotElo] = useState<number>(700);
  const [interceptMode, setInterceptMode] = useState<boolean>(true);
  const [soundEnabled, setSoundEnabled] = useState<boolean>(true);

  const [selectedSquare, setSelectedSquare] = useState<string | null>(null);
  const [lastBotMove, setLastBotMove] = useState<{ from: string; to: string } | null>(null);
  const [arrows, setArrows] = useState<BoardArrow[]>([]);
  const [highlights, setHighlights] = useState<Record<string, string>>({});

  const [evalWhiteCp, setEvalWhiteCp] = useState<number | null>(20);
  const [mateWhite, setMateWhite] = useState<number | null>(null);
  const [scanAlert, setScanAlert] = useState<{ text: string; isCheck: boolean } | null>(null);

  const [busy, setBusy] = useState<boolean>(false);
  const [statusMsg, setStatusMsg] = useState<string>("Your move. Drag a piece or click a square.");
  const [report, setReport] = useState<CoachReport | null>(null);
  const [explanation, setExplanation] = useState<string>(
    "Play a move and I'll check for hanging pieces, missed freebies, forks, and threats.\n\n**Tip:** Click **Threat Vision** before moving to train your eye on what is currently attacked."
  );
  const [pendingRetryFen, setPendingRetryFen] = useState<string | null>(null);

  const [question, setQuestion] = useState<string>("");
  const [qaAnswer, setQaAnswer] = useState<string>("");
  const [thinkingTrace, setThinkingTrace] = useState<string>("");
  const [verification, setVerification] = useState<VerificationInfo | null>(null);

  const latestIndex = history.length - 1;
  const isReviewing = viewIndex !== null && viewIndex < latestIndex;
  const inspectedEntry = isReviewing && viewIndex !== null ? history[viewIndex] : null;

  const activeFen = inspectedEntry ? inspectedEntry.fen : fen;
  const activeArrows = inspectedEntry ? (inspectedEntry.arrows ?? []) : arrows;
  const activeHighlights = inspectedEntry ? (inspectedEntry.highlights ?? {}) : highlights;
  const activeLastBotMove = inspectedEntry ? (inspectedEntry.lastBotMove ?? null) : lastBotMove;
  const activeEvalWhiteCp = inspectedEntry ? (inspectedEntry.evalWhiteCp ?? null) : evalWhiteCp;
  const activeMateWhite = inspectedEntry ? (inspectedEntry.mateWhite ?? null) : mateWhite;
  const activeReport = inspectedEntry ? (inspectedEntry.report ?? null) : report;
  const activeExplanation = inspectedEntry
    ? (inspectedEntry.explanation ??
      (inspectedEntry.san
        ? `Bot played **${inspectedEntry.san}**. Click any of your moves to inspect its coaching report.`
        : "Starting position."))
    : explanation;
  const activeThinkingTrace = inspectedEntry ? (inspectedEntry.thinkingTrace ?? "") : thinkingTrace;
  const activeVerification = inspectedEntry ? (inspectedEntry.verification ?? null) : verification;

  const chess = useMemo(() => new Chess(activeFen), [activeFen]);
  const liveChess = useMemo(() => new Chess(fen), [fen]);
  const material = useMemo(() => computeMaterial(chess), [chess]);
  const userTurn =
    (orientation === "white" && liveChess.turn() === "w") ||
    (orientation === "black" && liveChess.turn() === "b");

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || history.length <= 1) return;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        setViewIndex((prev) => {
          const cur = prev === null ? history.length - 1 : prev;
          return Math.max(0, cur - 1);
        });
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setViewIndex((prev) => {
          if (prev === null) return null;
          const next = prev + 1;
          return next >= history.length - 1 ? null : next;
        });
      } else if (e.key === "Escape") {
        setViewIndex(null);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [history.length]);

  const legalTargets = useMemo(() => {
    if (!selectedSquare || isReviewing) return new Set<string>();
    const moves = chess.moves({ square: selectedSquare as Square, verbose: true });
    return new Set(moves.map((m) => m.to));
  }, [chess, selectedSquare, isReviewing]);

  const squareStyles = useMemo(() => {
    const styles: Record<string, React.CSSProperties> = {};
    if (activeLastBotMove) {
      styles[activeLastBotMove.from] = { backgroundColor: "rgba(250, 204, 21, 0.25)" };
      styles[activeLastBotMove.to] = { backgroundColor: "rgba(250, 204, 21, 0.44)" };
    }
    for (const [sq, bg] of Object.entries(activeHighlights)) {
      styles[sq] = { backgroundColor: bg };
    }
    if (selectedSquare && !isReviewing) {
      styles[selectedSquare] = {
        ...styles[selectedSquare],
        backgroundColor: "rgba(56, 189, 248, 0.45)",
      };
    }
    legalTargets.forEach((sq) => {
      const targetPiece = chess.get(sq as Square);
      styles[sq] = {
        ...styles[sq],
        background: targetPiece
          ? "radial-gradient(circle, transparent 58%, rgba(15, 23, 42, 0.48) 62%)"
          : "radial-gradient(circle, rgba(15, 23, 42, 0.36) 22%, transparent 26%)",
      };
    });
    return styles;
  }, [activeLastBotMove, activeHighlights, selectedSquare, isReviewing, legalTargets, chess]);

  async function requestBotReply(currentFen: string) {
    setStatusMsg(`Bot (${botElo} Elo) thinking...`);
    const data = await postJson<{
      move_from: string;
      move_to: string;
      move_san: string;
      fen_after: string;
      eval_white_cp: number | null;
      mate_white: number | null;
      bot_gave_check: boolean;
      player_threats_count: number;
      bot_hanging_count: number;
      game_over: boolean;
      result: string | null;
    }>("/api/bot-move", { fen: currentFen, elo: botElo });

    const botMoveObj = { from: data.move_from, to: data.move_to };
    setFen(data.fen_after);
    setViewIndex(null);
    setLastBotMove(botMoveObj);
    setHighlights({});
    setArrows([]);
    setEvalWhiteCp(data.eval_white_cp ?? null);
    setMateWhite(data.mate_white ?? null);

    if (data.bot_gave_check) {
      playSound("check", soundEnabled);
    } else if (data.move_san.includes("x")) {
      playSound("capture", soundEnabled);
    } else {
      playSound("move", soundEnabled);
    }

    setHistory((h) => [
      ...h,
      {
        fen: data.fen_after,
        san: data.move_san,
        by: "bot",
        lastBotMove: botMoveObj,
        arrows: [],
        highlights: {},
        evalWhiteCp: data.eval_white_cp ?? null,
        mateWhite: data.mate_white ?? null,
      },
    ]);

    if (data.game_over) {
      setScanAlert(null);
      setStatusMsg(`Game over: ${data.result}`);
    } else {
      if (data.bot_gave_check) {
        setScanAlert({ text: `Check! Bot played ${data.move_san} — protect your King.`, isCheck: true });
      } else if (data.player_threats_count > 0) {
        setScanAlert({
          text: `Heads up: ${data.player_threats_count} of your pieces ${data.player_threats_count > 1 ? "are" : "is"} now in danger. Spot ${data.player_threats_count > 1 ? "them" : "it"} or click Threat Vision.`,
          isCheck: false,
        });
      } else if (data.bot_hanging_count > 0) {
        setScanAlert({
          text: "Opportunity: The bot left a piece undefended — scan the board before moving.",
          isCheck: false,
        });
      } else {
        setScanAlert(null);
      }
      setStatusMsg(`Bot played ${data.move_san}. Your turn.`);
    }
  }

  async function handleRetryBotMove() {
    if (busy || userTurn || pendingRetryFen || liveChess.isGameOver()) return;
    setViewIndex(null);
    setBusy(true);
    try {
      await requestBotReply(fen);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setStatusMsg(`Bot move failed: ${msg}`);
    } finally {
      setBusy(false);
    }
  }

  async function executeUserMove(from: string, to: string): Promise<boolean> {
    if (busy || !userTurn || pendingRetryFen || isReviewing) return false;
    const fenBefore = fen;
    const testGame = new Chess(fenBefore);
    let moved;
    try {
      moved = testGame.move({ from, to, promotion: "q" });
    } catch {
      return false;
    }
    if (!moved) return false;

    const uci = `${moved.from}${moved.to}${moved.promotion || ""}`;
    const fenAfter = testGame.fen();

    if (testGame.isCheck()) {
      playSound("check", soundEnabled);
    } else if (moved.captured) {
      playSound("capture", soundEnabled);
    } else {
      playSound("move", soundEnabled);
    }

    setSelectedSquare(null);
    setViewIndex(null);
    setLastBotMove(null);
    setArrows([]);
    setHighlights({});
    setScanAlert(null);
    setQaAnswer("");
    setThinkingTrace("");
    setVerification(null);
    setFen(fenAfter);
    setHistory((h) => [...h, { fen: fenAfter, san: moved.san, by: "user" }]);
    setBusy(true);
    setStatusMsg("Stockfish 19 + Qwen4 analyzing your move...");

    try {
      const data = await postJson<{
        report: CoachReport;
        explanation: string;
        thinking_trace?: string;
        verification?: VerificationInfo;
      }>("/api/analyze-move", { fen_before: fenBefore, move_uci: uci });

      const rep = data.report;
      setReport(rep);
      setExplanation(data.explanation);
      setThinkingTrace(data.thinking_trace || "");
      setVerification(data.verification || null);
      setArrows(rep.arrows || []);
      setHighlights(rep.highlights || {});
      setEvalWhiteCp(rep.eval_white_cp ?? null);
      setMateWhite(rep.mate_white ?? null);

      if (rep.should_intercept) {
        playSound("blunder", soundEnabled);
      }

      setHistory((h) =>
        h.map((item, idx) =>
          idx === h.length - 1
            ? {
                ...item,
                verdict: rep.verdict,
                report: rep,
                explanation: data.explanation,
                thinkingTrace: data.thinking_trace || "",
                verification: data.verification || null,
                arrows: rep.arrows || [],
                highlights: rep.highlights || {},
                evalWhiteCp: rep.eval_white_cp ?? null,
                mateWhite: rep.mate_white ?? null,
              }
            : item
        )
      );

      if (rep.game_over) {
        setStatusMsg(`Game over: ${rep.result}`);
      } else if (interceptMode && rep.should_intercept) {
        setPendingRetryFen(fenBefore);
        setStatusMsg("Coach paused — inspect the arrows, then Retry or Play On.");
      } else {
        await requestBotReply(fenAfter);
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setStatusMsg(`Error: ${msg}`);
    } finally {
      setBusy(false);
    }
    return true;
  }

  function handlePieceDrop({
    sourceSquare,
    targetSquare,
  }: {
    piece: unknown;
    sourceSquare: string;
    targetSquare: string | null;
  }): boolean {
    if (isReviewing || !targetSquare || sourceSquare === targetSquare) return false;
    const testGame = new Chess(fen);
    try {
      const ok = testGame.move({ from: sourceSquare, to: targetSquare, promotion: "q" });
      if (!ok) return false;
    } catch {
      return false;
    }
    void executeUserMove(sourceSquare, targetSquare);
    return true;
  }

  function handleSquareClick({ square }: { piece: unknown; square: string }) {
    if (busy || !userTurn || pendingRetryFen || isReviewing) return;
    if (selectedSquare && legalTargets.has(square)) {
      void executeUserMove(selectedSquare, square);
      return;
    }
    const piece = chess.get(square as Square);
    if (piece && piece.color === chess.turn()) {
      setSelectedSquare(square === selectedSquare ? null : square);
    } else {
      setSelectedSquare(null);
    }
  }

  function handleRetryMove() {
    if (!pendingRetryFen) return;
    setFen(pendingRetryFen);
    setHistory((h) => h.slice(0, -1));
    setViewIndex(null);
    setPendingRetryFen(null);
    setStatusMsg("Try a safer move. Green arrow shows the engine suggestion.");
  }

  async function handlePlayOnAnyway() {
    setPendingRetryFen(null);
    setViewIndex(null);
    setArrows([]);
    setHighlights({});
    setBusy(true);
    try {
      await requestBotReply(fen);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setStatusMsg(`Bot move failed: ${msg}`);
    } finally {
      setBusy(false);
    }
  }

  async function handleVision(includeHint: boolean) {
    if (busy) return;
    setViewIndex(null);
    setBusy(true);
    try {
      const data = await postJson<{
        arrows: BoardArrow[];
        highlights: Record<string, string>;
        my_hanging: unknown[];
        opp_hanging: unknown[];
        hint_san?: string;
      }>("/api/vision", { fen, include_hint: includeHint });
      setArrows(data.arrows || []);
      setHighlights(data.highlights || {});
      const threatCount = (data.my_hanging || []).length;
      const freeCount = (data.opp_hanging || []).length;
      const hintTxt = data.hint_san ? ` | Hint: ${data.hint_san}` : "";
      setStatusMsg(
        `Board Vision: ${threatCount} of your pieces in danger, ${freeCount} free enemy targets${hintTxt}`
      );
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setStatusMsg(`Vision error: ${msg}`);
    } finally {
      setBusy(false);
    }
  }

  function handleTakeback() {
    if (busy || history.length < 2) return;
    const steps = pendingRetryFen || !userTurn ? 1 : history.length >= 3 ? 2 : 1;
    const nextHistory = history.slice(0, history.length - steps);
    setHistory(nextHistory);
    setViewIndex(null);
    setFen(nextHistory[nextHistory.length - 1].fen);
    setPendingRetryFen(null);
    setLastBotMove(null);
    setScanAlert(null);
    setArrows([]);
    setHighlights({});
    setSelectedSquare(null);
    setStatusMsg("Moved back.");
  }

  async function handleNewGame(playAs: "white" | "black" = orientation) {
    setOrientation(playAs);
    setFen(startFen);
    setHistory([{ fen: startFen, evalWhiteCp: 20, mateWhite: null }]);
    setViewIndex(null);
    setPendingRetryFen(null);
    setLastBotMove(null);
    setScanAlert(null);
    setArrows([]);
    setHighlights({});
    setReport(null);
    setQaAnswer("");
    setThinkingTrace("");
    setVerification(null);
    setSelectedSquare(null);
    setEvalWhiteCp(20);
    setMateWhite(null);
    setExplanation(
      "New game started. Focus on piece safety, center control, getting knights & bishops out, and castling early."
    );

    if (playAs === "black") {
      setBusy(true);
      try {
        await requestBotReply(startFen);
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        setStatusMsg(`Bot move failed: ${msg}`);
      } finally {
        setBusy(false);
      }
    } else {
      setStatusMsg("New game. Your turn as White.");
    }
  }

  async function submitQuestion(q: string) {
    if (!q.trim() || busy) return;
    setBusy(true);
    try {
      const data = await postJson<{ answer?: string; thinking_trace?: string }>("/api/ask", {
        fen: activeFen,
        question: q,
        last_report: activeReport,
      });
      setQaAnswer(data.answer || "No answer returned.");
      if (data.thinking_trace && !isReviewing) setThinkingTrace(data.thinking_trace);
      setQuestion("");
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setStatusMsg(`Ask error: ${msg}`);
    } finally {
      setBusy(false);
    }
  }

  function selectHistoryIndex(idx: number) {
    setSelectedSquare(null);
    setViewIndex(idx >= history.length - 1 ? null : idx);
  }

  function badgeClass(verdict?: string) {
    if (!verdict) return "badge badge-idle";
    if (verdict.includes("BLUNDER") || verdict.includes("MISTAKE") || verdict.includes("MISSED")) {
      return "badge badge-bad";
    }
    if (verdict.includes("INACCURACY")) return "badge badge-inacc";
    return "badge badge-good";
  }

  const whitePct = evalToWhitePct(activeEvalWhiteCp, activeMateWhite);
  const evalLabel = formatEvalLabel(activeEvalWhiteCp, activeMateWhite);
  const whiteWinning = activeMateWhite !== null ? activeMateWhite > 0 : (activeEvalWhiteCp ?? 0) >= 0;

  const topIsWhite = orientation === "black";
  const topCaptured = topIsWhite ? material.capturedByWhite : material.capturedByBlack;
  const botCaptured = topIsWhite ? material.capturedByBlack : material.capturedByWhite;
  const topDiff = topIsWhite ? material.diffWhite : -material.diffWhite;
  const botDiff = -topDiff;

  const moveRows = useMemo(() => {
    const rows: Array<{
      num: number;
      white?: HistoryEntry;
      whiteIdx?: number;
      black?: HistoryEntry;
      blackIdx?: number;
    }> = [];
    for (let i = 1; i < history.length; i += 2) {
      rows.push({
        num: Math.floor((i - 1) / 2) + 1,
        white: history[i],
        whiteIdx: i,
        black: history[i + 1],
        blackIdx: history[i + 1] ? i + 1 : undefined,
      });
    }
    return rows;
  }, [history]);

  const activeHistoryIdx = viewIndex === null ? latestIndex : viewIndex;
  const botStuck = !userTurn && !busy && !pendingRetryFen && !liveChess.isGameOver() && !isReviewing;

  return (
    <div className="app">
      <div className="board-col">
        <div className="player-strip">
          <div className="player-name">
            <span className={`turn-dot ${!userTurn && !liveChess.isGameOver() ? "active" : ""}`} />
            <span>Stockfish Bot ({botElo} Elo)</span>
          </div>
          <div className="material-strip">
            <span>{topCaptured.join("")}</span>
            {topDiff > 0 && <span className="mat-diff">+{topDiff}</span>}
          </div>
        </div>

        <div className="board-stage">
          <div className="eval-bar" title={`Evaluation (White perspective): ${evalLabel}`}>
            {orientation === "white" ? (
              <>
                <div className="eval-fill-black" style={{ height: `${100 - whitePct}%` }} />
                <div className="eval-fill-white" style={{ height: `${whitePct}%` }} />
              </>
            ) : (
              <>
                <div className="eval-fill-white" style={{ height: `${whitePct}%` }} />
                <div className="eval-fill-black" style={{ height: `${100 - whitePct}%` }} />
              </>
            )}
            <div
              className="eval-label"
              style={{
                ...(whiteWinning === (orientation === "white") ? { bottom: 2 } : { top: 2 }),
                color: whiteWinning ? "#0f172a" : "#e2e8f0",
              }}
            >
              {evalLabel}
            </div>
          </div>

          <div className="board-wrap">
            <Chessboard
              options={{
                id: "coach-board",
                position: activeFen,
                boardOrientation: orientation,
                lightSquareStyle: { backgroundColor: "#dce3eb" },
                darkSquareStyle: { backgroundColor: "#687d96" },
                arrows: activeArrows,
                squareStyles,
                allowDragging: !busy && userTurn && !pendingRetryFen && !liveChess.isGameOver() && !isReviewing,
                onPieceDrop: handlePieceDrop,
                onSquareClick: handleSquareClick,
              }}
            />
          </div>
        </div>

        <div className="player-strip">
          <div className="player-name">
            <span className={`turn-dot ${userTurn && !liveChess.isGameOver() ? "active" : ""}`} />
            <span>You ({orientation === "white" ? "White" : "Black"})</span>
          </div>
          <div className="material-strip">
            <span>{botCaptured.join("")}</span>
            {botDiff > 0 && <span className="mat-diff">+{botDiff}</span>}
          </div>
        </div>

        <div className="legend">
          <span><span className="dot" style={{ background: "#ef4444" }} />Threat / Refutation</span>
          <span><span className="dot" style={{ background: "#22c55e" }} />Better Move / Hint</span>
          <span><span className="dot" style={{ background: "#3b82f6" }} />Free Enemy Piece</span>
          <span><span className="dot" style={{ background: "#facc15" }} />Bot Last Move</span>
        </div>

        <div className="controls">
          <button className="primary" disabled={busy} onClick={() => handleVision(false)}>
            Threat Vision
          </button>
          <button disabled={busy} onClick={() => handleVision(true)}>
            Hint
          </button>
          <button disabled={busy || history.length < 2} onClick={handleTakeback}>
            Takeback
          </button>
          <button disabled={busy} onClick={() => handleNewGame("white")}>
            New (White)
          </button>
          <button disabled={busy} onClick={() => handleNewGame("black")}>
            New (Black)
          </button>
        </div>

        <div className="settings-bar">
          <label>
            Bot Elo: <strong>{botElo}</strong>
            <input
              type="range"
              min={500}
              max={2000}
              step={100}
              value={botElo}
              onChange={(e) => setBotElo(Number(e.target.value))}
            />
          </label>
          <label>
            <input
              type="checkbox"
              checked={interceptMode}
              onChange={(e) => setInterceptMode(e.target.checked)}
            />
            Pause on Mistakes / Blunders
          </label>
          <label>
            <input
              type="checkbox"
              checked={soundEnabled}
              onChange={(e) => setSoundEnabled(e.target.checked)}
            />
            Sound Effects
          </label>
        </div>
      </div>

      <div className="panel">
        <div className="panel-header">
          <h2 style={{ margin: 0, fontSize: 18 }}>Qwen4 + Stockfish 19 Coach</h2>
          <span className={badgeClass(activeReport?.verdict)}>
            {activeReport ? `${activeReport.move_played}: ${activeReport.verdict}` : "READY"}
          </span>
        </div>

        <div style={{ fontSize: 13, color: "#94a3b8" }}>{statusMsg}</div>

        {isReviewing && (
          <div className="review-banner">
            <span>
              Inspecting move {viewIndex === 0 ? "Start" : `${Math.ceil((viewIndex ?? 1) / 2)}. ${inspectedEntry?.san ?? ""}`} (use ← / →)
            </span>
            <div style={{ display: "flex", gap: 6 }}>
              <button
                style={{ padding: "4px 8px", fontSize: 12 }}
                disabled={(viewIndex ?? 0) <= 0}
                onClick={() => selectHistoryIndex(Math.max(0, (viewIndex ?? 1) - 1))}
              >
                ←
              </button>
              <button
                style={{ padding: "4px 8px", fontSize: 12 }}
                onClick={() => selectHistoryIndex((viewIndex ?? 0) + 1)}
              >
                →
              </button>
              <button
                className="primary"
                style={{ padding: "4px 10px", fontSize: 12 }}
                onClick={() => setViewIndex(null)}
              >
                Back to Live
              </button>
            </div>
          </div>
        )}

        {botStuck && (
          <div className="scan-banner check">
            <span>Bot reply did not finish — click to retry its move.</span>
            <button
              className="primary"
              style={{ padding: "5px 10px", fontSize: 12 }}
              onClick={handleRetryBotMove}
            >
              Retry Bot Move
            </button>
          </div>
        )}

        {!isReviewing && scanAlert && (
          <div className={`scan-banner ${scanAlert.isCheck ? "check" : ""}`}>
            <span>{scanAlert.text}</span>
            <button
              style={{ padding: "4px 9px", fontSize: 12 }}
              disabled={busy}
              onClick={() => handleVision(false)}
            >
              Show
            </button>
          </div>
        )}

        {!isReviewing && pendingRetryFen && (
          <div className="intercept-box">
            <span style={{ fontSize: 13, fontWeight: 600 }}>
              Want to take that back and find the safer move?
            </span>
            <div style={{ display: "flex", gap: 8 }}>
              <button className="success" onClick={handleRetryMove}>
                Try Again
              </button>
              <button className="danger" onClick={handlePlayOnAnyway}>
                Play On Anyway
              </button>
            </div>
          </div>
        )}

        <div className="coach-text">{renderFormattedText(activeExplanation)}</div>

        <div className="quick-chips">
          {QUICK_QUESTIONS.map((q) => (
            <button
              key={q}
              className="chip"
              disabled={busy}
              onClick={() => submitQuestion(q)}
            >
              {q}
            </button>
          ))}
        </div>

        <form
          className="ask-row"
          onSubmit={(e) => {
            e.preventDefault();
            void submitQuestion(question);
          }}
        >
          <input
            type="text"
            placeholder={isReviewing ? "Ask about this inspected position..." : "Ask a question about this board..."}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            disabled={busy}
          />
          <button className="primary" type="submit" disabled={busy || !question.trim()}>
            Ask
          </button>
        </form>

        {qaAnswer && (
          <div className="coach-text" style={{ borderColor: "#3b82f6", minHeight: "auto" }}>
            <p><strong>Coach Q&amp;A</strong></p>
            {renderFormattedText(qaAnswer)}
          </div>
        )}

        <div className="move-list">
          <div className="move-list-title">Move History (click any move to inspect)</div>
          {moveRows.length === 0 ? (
            <div style={{ color: "#64748b", fontSize: 12 }}>No moves yet.</div>
          ) : (
            <div className="move-grid">
              {moveRows.map((row) => (
                <React.Fragment key={row.num}>
                  <span className="move-num">{row.num}.</span>
                  <span
                    className={`move-cell ${row.white ? "clickable" : ""} ${row.whiteIdx === activeHistoryIdx ? "selected" : ""}`}
                    onClick={() => row.whiteIdx !== undefined && selectHistoryIndex(row.whiteIdx)}
                  >
                    {row.white?.san}
                    {row.white?.verdict && (
                      <span
                        className="vdot"
                        style={{ background: verdictDotColor(row.white.verdict) ?? undefined }}
                        title={row.white.verdict}
                      />
                    )}
                  </span>
                  <span
                    className={`move-cell ${row.black ? "clickable" : ""} ${row.blackIdx === activeHistoryIdx ? "selected" : ""}`}
                    onClick={() => row.blackIdx !== undefined && selectHistoryIndex(row.blackIdx)}
                  >
                    {row.black?.san}
                    {row.black?.verdict && (
                      <span
                        className="vdot"
                        style={{ background: verdictDotColor(row.black.verdict) ?? undefined }}
                        title={row.black.verdict}
                      />
                    )}
                  </span>
                </React.Fragment>
              ))}
            </div>
          )}
        </div>

        {activeVerification && (
          <div style={{ fontSize: 12, color: activeVerification.passed ? "#86efac" : "#fca5a5" }}>
            {activeVerification.passed
              ? `Fact-Check: Verified${activeVerification.retried ? " (auto-corrected 1 draft)" : ""}${activeVerification.thinking_enabled ? " • Thinking ON" : " • Fast Mode"}`
              : `Fact-Check Warnings: ${activeVerification.issues.join(" | ")}`}
            {activeVerification.retried && activeVerification.retried_reasons && activeVerification.retried_reasons.length > 0 && (
              <div style={{ color: "#94a3b8", marginTop: 2 }}>
                Retry trigger: {activeVerification.retried_reasons.join(" | ")}
              </div>
            )}
          </div>
        )}

        {activeThinkingTrace && (
          <details>
            <summary>Inspect Qwen4 Thinking Trace ({activeThinkingTrace.length} chars)</summary>
            <pre style={{ whiteSpace: "pre-wrap" }}>{activeThinkingTrace}</pre>
          </details>
        )}

        {activeReport && (
          <details>
            <summary>Inspect Ground-Truth Board Vision JSON</summary>
            <pre>{JSON.stringify(activeReport, null, 2)}</pre>
          </details>
        )}
      </div>
    </div>
  );
}
