interface Env {
  LEADERBOARD_DB: D1Database;
}

export const onRequestGet: PagesFunction<Env> = async (context) => {
  const byModel = await context.env.LEADERBOARD_DB.prepare(
    `SELECT model_version, delay_ms,
            COUNT(*) AS matches,
            SUM(human_wins) AS total_human_wins,
            SUM(ai_wins) AS total_ai_wins,
            ROUND(AVG(ai_avg_shot_ms)) AS avg_ai_shot_ms
     FROM matches
     GROUP BY model_version, delay_ms
     ORDER BY MAX(created_at) DESC
     LIMIT 10`
  ).all();

  const recent = await context.env.LEADERBOARD_DB.prepare(
    `SELECT id, created_at, model_version, delay_ms, player_name, human_side, human_wins, ai_wins, ai_avg_shot_ms
     FROM matches
     ORDER BY created_at DESC
     LIMIT 25`
  ).all();

  const topHumans = await context.env.LEADERBOARD_DB.prepare(
    `SELECT player_name, model_version, human_wins, ai_wins, human_side, created_at
     FROM matches
     WHERE human_wins > ai_wins
     ORDER BY (human_wins - ai_wins) DESC, human_wins DESC
     LIMIT 15`
  ).all();

  return Response.json({
    by_model: byModel.results || [],
    recent: recent.results || [],
    top_humans: topHumans.results || [],
  });
};
