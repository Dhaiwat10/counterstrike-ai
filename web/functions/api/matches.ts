interface Env {
  LEADERBOARD_DB: D1Database;
}

export const onRequestPost: PagesFunction<Env> = async (context) => {
  let body: Record<string, unknown>;
  try {
    body = await context.request.json();
  } catch {
    return Response.json({ error: "Invalid JSON" }, { status: 400 });
  }

  const model_version = String(body.model_version || "unknown").slice(0, 64);
  const delay_ms = Math.max(0, Math.min(1000, Number(body.delay_ms ?? 160) | 0));
  // the name is shown to every visitor: letters, digits, space and _ . - only, 16 at most
  const player_name =
    String(body.player_name || "")
      .replace(/[^A-Za-z0-9 _.\-]/g, "")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 16) || "Anonymous";
  const human_side = body.human_side === "CT" ? "CT" : "T";
  const human_wins = Math.max(0, Math.min(50, Number(body.human_wins ?? 0) | 0));
  const ai_wins = Math.max(0, Math.min(50, Number(body.ai_wins ?? 0) | 0));
  const human_avg_shot_ms = body.human_avg_shot_ms != null ? Math.round(Number(body.human_avg_shot_ms)) : null;
  const ai_avg_shot_ms = body.ai_avg_shot_ms != null ? Math.round(Number(body.ai_avg_shot_ms)) : null;

  if (human_wins + ai_wins === 0) {
    return Response.json({ error: "Empty match" }, { status: 400 });
  }

  await context.env.LEADERBOARD_DB.prepare(
    `INSERT INTO matches (model_version, delay_ms, player_name, human_side, human_wins, ai_wins, human_avg_shot_ms, ai_avg_shot_ms)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
  )
    .bind(model_version, delay_ms, player_name, human_side, human_wins, ai_wins, human_avg_shot_ms, ai_avg_shot_ms)
    .run();

  return Response.json({ ok: true });
};
