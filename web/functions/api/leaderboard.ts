interface Env {
  LEADERBOARD_DB: D1Database;
}

/**
 * GET /api/leaderboard?model=VERSION
 * Totals and the best runs against one model (all models when the parameter is absent). A run ranks by its round
 * margin, then by rounds won, then by who got there first.
 */
export const onRequestGet: PagesFunction<Env> = async (context) => {
  const model = (new URL(context.request.url).searchParams.get("model") || "").slice(0, 64);
  // full matches only: results from the old first-to-5 format do not compare with 15-round ones
  const where = `WHERE human_wins + ai_wins >= 15${model ? " AND model_version = ?" : ""}`;
  const bind = (sql: string) => {
    const stmt = context.env.LEADERBOARD_DB.prepare(sql);
    return model ? stmt.bind(model) : stmt;
  };

  const totals = await bind(
    `SELECT COUNT(*) AS matches,
            COALESCE(SUM(human_wins > ai_wins), 0) AS human_match_wins,
            COALESCE(SUM(ai_wins > human_wins), 0) AS ai_match_wins,
            COALESCE(SUM(human_wins), 0) AS human_rounds,
            COALESCE(SUM(ai_wins), 0) AS ai_rounds
     FROM matches ${where}`
  ).first();

  const top = await bind(
    `SELECT player_name, human_wins, ai_wins, created_at
     FROM matches ${where}
     ORDER BY (human_wins - ai_wins) DESC, human_wins DESC, created_at ASC
     LIMIT 8`
  ).all();

  const recent = await bind(
    `SELECT player_name, human_wins, ai_wins, created_at, model_version
     FROM matches ${where}
     ORDER BY created_at DESC
     LIMIT 10`
  ).all();

  return Response.json(
    { model: model || null, totals: totals || null, top: top.results || [], recent: recent.results || [] },
    { headers: { "Cache-Control": "no-store" } }
  );
};
