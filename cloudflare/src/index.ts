import DASHBOARD_HTML from "./dashboard.html";
interface Env {
  STORAGE: R2Bucket;
  DB: D1Database;
  JOB_STATE: KVNamespace;
  AI_QUEUE: Queue;
  VECTORS: unknown;
  AI: unknown;
}

type Json = Record<string, unknown>;

type ClipInput = {
  id?: string;
  player_id: string;
  start_sec: number;
  end_sec: number;
  intensity_score: number;
  highlight_r2_key?: string | null;
};

let schemaInitPromise: Promise<void> | null = null;

const CORS_HEADERS: HeadersInit = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET,POST,PUT,DELETE,OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type,Authorization",
};

const ACTIVE_CLIENT_TTL_SECONDS = 120;

const SCHEMA_SQL = [
  `CREATE TABLE IF NOT EXISTS players (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    jersey_number INTEGER,
    team TEXT,
    ref_photo_r2_key TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
  );`,
  `CREATE TABLE IF NOT EXISTS matches (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    date TEXT,
    status TEXT DEFAULT "pending",
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
  );`,
  `CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    match_id TEXT,
    player_ids TEXT,
    video_local_path TEXT,
    status TEXT DEFAULT "queued",
    claimed_by TEXT,
    claimed_at DATETIME,
    completed_at DATETIME,
    error TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
  );`,
  `CREATE TABLE IF NOT EXISTS clips (
    id TEXT PRIMARY KEY,
    job_id TEXT,
    match_id TEXT,
    player_id TEXT,
    start_sec REAL,
    end_sec REAL,
    intensity_score REAL,
    highlight_r2_key TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
  );`,
];

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json",
      ...CORS_HEADERS,
    },
  });
}

function textResponse(payload: string, status = 200, contentType = "text/plain; charset=utf-8"): Response {
  return new Response(payload, {
    status,
    headers: {
      "Content-Type": contentType,
      ...CORS_HEADERS,
    },
  });
}

function withCors(resp: Response): Response {
  const headers = new Headers(resp.headers);
  for (const [k, v] of Object.entries(CORS_HEADERS)) {
    headers.set(k, String(v));
  }
  return new Response(resp.body, { status: resp.status, headers });
}

async function parseJson(request: Request): Promise<Json> {
  try {
    return (await request.json()) as Json;
  } catch {
    return {};
  }
}

function toPathParts(pathname: string): string[] {
  return pathname.split("/").filter(Boolean);
}

async function ensureSchema(env: Env): Promise<void> {
  if (!schemaInitPromise) {
    schemaInitPromise = (async () => {
      for (const sql of SCHEMA_SQL) {
        await env.DB.prepare(sql).run();
      }
    })();
  }
  await schemaInitPromise;
}

function nowIso(): string {
  return new Date().toISOString();
}

async function updateJobState(env: Env, jobId: string, state: Json): Promise<void> {
  await env.JOB_STATE.put(`job:${jobId}`, JSON.stringify({ ...state, updated_at: nowIso() }));
}

function parsePlayerIds(value: unknown): string[] {
  if (Array.isArray(value)) {
    return value.map(String).filter(Boolean);
  }
  if (typeof value === "string") {
    try {
      const parsed = JSON.parse(value);
      if (Array.isArray(parsed)) {
        return parsed.map(String).filter(Boolean);
      }
    } catch {
      return [];
    }
  }
  return [];
}

async function putObjectFromRequest(request: Request, key: string, env: Env): Promise<void> {
  const contentType = request.headers.get("content-type") || "application/octet-stream";
  if (contentType.includes("multipart/form-data")) {
    const form = await request.formData();
    const file = form.get("file") || form.get("photo") || form.get("video");
    if (!(file instanceof File)) {
      throw new Error("Expected multipart field: file/photo/video");
    }
    await env.STORAGE.put(key, await file.arrayBuffer(), {
      httpMetadata: { contentType: file.type || "application/octet-stream" },
    });
    return;
  }

  const body = await request.arrayBuffer();
  await env.STORAGE.put(key, body, { httpMetadata: { contentType } });
}

async function handlePlayers(request: Request, env: Env, parts: string[]): Promise<Response> {
  if (parts.length === 1 && request.method === "POST") {
    const body = await parseJson(request);
    const id = crypto.randomUUID();
    await env.DB.prepare(
      "INSERT INTO players (id, name, jersey_number, team) VALUES (?1, ?2, ?3, ?4)"
    )
      .bind(id, String(body.name || ""), body.jersey_number ?? null, body.team ?? null)
      .run();

    const record = await env.DB.prepare("SELECT * FROM players WHERE id = ?1").bind(id).first();
    return jsonResponse(record, 201);
  }

  if (parts.length === 1 && request.method === "GET") {
    const { results } = await env.DB.prepare("SELECT * FROM players ORDER BY created_at DESC").all();
    return jsonResponse(results || []);
  }

  if (parts.length === 2 && request.method === "GET") {
    const player = await env.DB.prepare("SELECT * FROM players WHERE id = ?1").bind(parts[1]).first();
    if (!player) return jsonResponse({ error: "Player not found" }, 404);
    return jsonResponse(player);
  }

  if (parts.length === 2 && request.method === "DELETE") {
    const playerId = parts[1];
    const player = await env.DB.prepare("SELECT * FROM players WHERE id = ?1").bind(playerId).first<any>();
    if (!player) return jsonResponse({ error: "Player not found" }, 404);

    // Delete reference photo from R2
    if (player.ref_photo_r2_key) {
      await env.STORAGE.delete(player.ref_photo_r2_key);
    }

    // Delete all gallery photos from R2
    const galleryPrefix = `players/${playerId}/gallery/`;
    const galleryListed = await env.STORAGE.list({ prefix: galleryPrefix });
    for (const obj of galleryListed.objects) {
      await env.STORAGE.delete(obj.key);
    }

    // Delete all clip videos from R2, then clip rows
    const { results: clips } = await env.DB.prepare(
      "SELECT id, highlight_r2_key FROM clips WHERE player_id = ?1"
    ).bind(playerId).all<{ id: string; highlight_r2_key: string | null }>();

    for (const clip of clips ?? []) {
      if (clip.highlight_r2_key) await env.STORAGE.delete(clip.highlight_r2_key);
    }
    await env.DB.prepare("DELETE FROM clips WHERE player_id = ?1").bind(playerId).run();

    // Remove player from any job player_ids lists
    const { results: jobs } = await env.DB.prepare(
      "SELECT id, player_ids FROM jobs WHERE player_ids LIKE ?1"
    ).bind(`%${playerId}%`).all<{ id: string; player_ids: string }>();

    for (const job of jobs ?? []) {
      try {
        const ids: string[] = JSON.parse(job.player_ids || "[]");
        await env.DB.prepare("UPDATE jobs SET player_ids = ?1 WHERE id = ?2")
          .bind(JSON.stringify(ids.filter((id) => id !== playerId)), job.id).run();
      } catch { /* ignore */ }
    }

    await env.DB.prepare("DELETE FROM players WHERE id = ?1").bind(playerId).run();
    return jsonResponse({ ok: true, deleted_clips: clips?.length ?? 0 });
  }

  if (parts.length === 3 && parts[2] === "photo" && request.method === "PUT") {
    const playerId = parts[1];
    const player = await env.DB.prepare("SELECT * FROM players WHERE id = ?1").bind(playerId).first();
    if (!player) return jsonResponse({ error: "Player not found" }, 404);

    const key = `players/${playerId}/reference.jpg`;
    await putObjectFromRequest(request, key, env);
    await env.DB.prepare("UPDATE players SET ref_photo_r2_key = ?1 WHERE id = ?2").bind(key, playerId).run();
    return jsonResponse({ id: playerId, ref_photo_r2_key: key });
  }

  if (parts.length === 3 && parts[2] === "photo" && request.method === "DELETE") {
    const playerId = parts[1];
    const player = await env.DB.prepare("SELECT ref_photo_r2_key FROM players WHERE id = ?1").bind(playerId).first<{
      ref_photo_r2_key: string | null;
    }>();
    if (!player) return jsonResponse({ error: "Player not found" }, 404);
    if (player.ref_photo_r2_key) {
      await env.STORAGE.delete(player.ref_photo_r2_key);
    }
    await env.DB.prepare("UPDATE players SET ref_photo_r2_key = NULL WHERE id = ?1").bind(playerId).run();
    return jsonResponse({ ok: true });
  }

  if (parts.length === 3 && parts[2] === "photo" && request.method === "GET") {
    const player = await env.DB.prepare("SELECT ref_photo_r2_key FROM players WHERE id = ?1").bind(parts[1]).first<{
      ref_photo_r2_key: string | null;
    }>();
    if (!player || !player.ref_photo_r2_key) return jsonResponse({ error: "Photo not found" }, 404);

    const obj = await env.STORAGE.get(player.ref_photo_r2_key);
    if (!obj) return jsonResponse({ error: "Photo not found in R2" }, 404);

    const headers = new Headers();
    obj.writeHttpMetadata(headers);
    headers.set("etag", obj.httpEtag);
    return withCors(new Response(obj.body, { headers }));
  }

  // Gallery: list
  if (parts.length === 3 && parts[2] === "gallery" && request.method === "GET") {
    const playerId = parts[1];
    const prefix = `players/${playerId}/gallery/`;
    const listed = await env.STORAGE.list({ prefix });
    const origin = new URL(request.url).origin;
    const photos = listed.objects.map((obj) => {
      const file = obj.key.slice(prefix.length);
      return { id: file.replace(/\.[^.]+$/, ""), file, key: obj.key, url: `${origin}/players/${playerId}/gallery/${encodeURIComponent(file)}` };
    });
    return jsonResponse(photos);
  }

  // Gallery: upload one photo
  if (parts.length === 3 && parts[2] === "gallery" && request.method === "POST") {
    const playerId = parts[1];
    const player = await env.DB.prepare("SELECT id FROM players WHERE id = ?1").bind(playerId).first();
    if (!player) return jsonResponse({ error: "Player not found" }, 404);
    const photoId = crypto.randomUUID();
    const key = `players/${playerId}/gallery/${photoId}.jpg`;
    await putObjectFromRequest(request, key, env);
    const origin = new URL(request.url).origin;
    return jsonResponse({ id: photoId, file: `${photoId}.jpg`, key, url: `${origin}/players/${playerId}/gallery/${photoId}.jpg` }, 201);
  }

  // Gallery: serve one photo
  if (parts.length === 4 && parts[2] === "gallery" && request.method === "GET") {
    const key = `players/${parts[1]}/gallery/${parts[3]}`;
    const obj = await env.STORAGE.get(key);
    if (!obj) return jsonResponse({ error: "Photo not found" }, 404);
    const headers = new Headers();
    obj.writeHttpMetadata(headers);
    headers.set("etag", obj.httpEtag);
    return withCors(new Response(obj.body, { headers }));
  }

  // Gallery: delete one photo
  if (parts.length === 4 && parts[2] === "gallery" && request.method === "DELETE") {
    await env.STORAGE.delete(`players/${parts[1]}/gallery/${parts[3]}`);
    return jsonResponse({ ok: true });
  }

  if (parts.length === 3 && parts[2] === "embedding" && request.method === "PUT") {
    const playerId = parts[1];
    const body = await parseJson(request);
    const embedding = Array.isArray(body.embedding) ? body.embedding.map((v) => Number(v)) : [];
    if (!embedding.length) return jsonResponse({ error: "embedding is required" }, 400);

    const vectors = env.VECTORS as any;
    if (!vectors || typeof vectors.upsert !== "function") {
      return jsonResponse({ error: "Vectorize binding not configured" }, 500);
    }

    await vectors.upsert([
      {
        id: `player:${playerId}`,
        values: embedding,
        metadata: { player_id: playerId, ...(typeof body.metadata === "object" ? body.metadata : {}) },
      },
    ]);

    return jsonResponse({ ok: true });
  }

  if (parts.length === 3 && parts[2] === "embedding" && request.method === "GET") {
    const vectors = env.VECTORS as any;
    if (!vectors) return jsonResponse({ embedding: null });

    let result: any = null;
    if (typeof vectors.getByIds === "function") {
      const res = await vectors.getByIds([`player:${parts[1]}`]);
      if (Array.isArray(res) && res[0]) result = res[0];
      if (res?.vectors?.[0]) result = res.vectors[0];
    }

    return jsonResponse({
      player_id: parts[1],
      embedding: result?.values ?? null,
      metadata: result?.metadata ?? null,
    });
  }

  return jsonResponse({ error: "Not found" }, 404);
}

async function handleMatches(request: Request, env: Env, parts: string[]): Promise<Response> {
  if (parts.length === 1 && request.method === "POST") {
    const body = await parseJson(request);
    const id = crypto.randomUUID();
    await env.DB.prepare("INSERT INTO matches (id, title, date, status) VALUES (?1, ?2, ?3, 'pending')")
      .bind(id, String(body.title || ""), body.date ?? null)
      .run();

    const match = await env.DB.prepare("SELECT * FROM matches WHERE id = ?1").bind(id).first();
    return jsonResponse(match, 201);
  }

  if (parts.length === 1 && request.method === "GET") {
    const sql = `
      SELECT m.*, COALESCE(latest.status, m.status) AS status
      FROM matches m
      LEFT JOIN (
        SELECT match_id, status
        FROM jobs j1
        WHERE created_at = (
          SELECT MAX(created_at) FROM jobs j2 WHERE j2.match_id = j1.match_id
        )
      ) latest ON latest.match_id = m.id
      ORDER BY m.created_at DESC
    `;
    const { results } = await env.DB.prepare(sql).all();
    return jsonResponse(results || []);
  }

  if (parts.length === 2 && request.method === "GET") {
    const match = await env.DB.prepare("SELECT * FROM matches WHERE id = ?1").bind(parts[1]).first();
    if (!match) return jsonResponse({ error: "Match not found" }, 404);

    const { results: jobs } = await env.DB.prepare("SELECT * FROM jobs WHERE match_id = ?1 ORDER BY created_at DESC")
      .bind(parts[1])
      .all();
    return jsonResponse({ ...match, jobs: jobs || [] });
  }

  return jsonResponse({ error: "Not found" }, 404);
}

async function claimSpecificJob(env: Env, jobId: string, macClientId: string): Promise<Response> {
  const existing = await env.DB.prepare("SELECT * FROM jobs WHERE id = ?1").bind(jobId).first<any>();
  if (!existing) return jsonResponse({ error: "Job not found" }, 404);

  if (existing.status !== "queued") {
    return jsonResponse({ error: `Job is ${existing.status}, cannot claim` }, 409);
  }

  await env.DB.prepare(
    "UPDATE jobs SET status = 'claimed', claimed_by = ?1, claimed_at = CURRENT_TIMESTAMP WHERE id = ?2 AND status = 'queued'"
  )
    .bind(macClientId, jobId)
    .run();

  const updated = await env.DB.prepare("SELECT * FROM jobs WHERE id = ?1").bind(jobId).first<any>();
  if (updated.status !== "claimed") {
    return jsonResponse({ error: "Job claim race, retry" }, 409);
  }

  await updateJobState(env, jobId, { status: "claimed", claimed_by: macClientId });
  return jsonResponse({ ...updated, player_ids: parsePlayerIds(updated.player_ids) });
}

async function claimNextQueuedJob(env: Env, macClientId: string): Promise<Response> {
  const next = await env.DB.prepare("SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at ASC LIMIT 1").first<{
    id: string;
  }>();
  if (!next) return jsonResponse({ job: null });

  const claimed = await claimSpecificJob(env, next.id, macClientId);
  if (claimed.status === 200) {
    const payload = (await claimed.json()) as Json;
    return jsonResponse({ job: payload });
  }

  return jsonResponse({ job: null });
}

async function handleJobs(request: Request, env: Env, parts: string[]): Promise<Response> {
  if (parts.length === 1 && request.method === "POST") {
    const body = await parseJson(request);
    const id = crypto.randomUUID();
    const playerIds = parsePlayerIds(body.player_ids);

    await env.DB.prepare(
      "INSERT INTO jobs (id, match_id, player_ids, video_local_path, status) VALUES (?1, ?2, ?3, ?4, 'queued')"
    )
      .bind(id, body.match_id ?? null, JSON.stringify(playerIds), body.video_local_path ?? null)
      .run();

    if (body.match_id) {
      await env.DB.prepare("UPDATE matches SET status = 'queued' WHERE id = ?1").bind(body.match_id).run();
    }

    await env.AI_QUEUE.send({
      job_id: id,
      match_id: body.match_id ?? null,
      player_ids: playerIds,
      video_local_path: body.video_local_path ?? null,
      queued_at: nowIso(),
    });

    await updateJobState(env, id, { status: "queued", match_id: body.match_id ?? null, player_ids: playerIds });

    const job = await env.DB.prepare("SELECT * FROM jobs WHERE id = ?1").bind(id).first<any>();
    return jsonResponse({ ...job, player_ids: parsePlayerIds(job.player_ids) }, 201);
  }

  if (parts.length === 1 && request.method === "GET") {
    const url = new URL(request.url);
    const status = url.searchParams.get("status");
    const sql = status
      ? "SELECT * FROM jobs WHERE status = ?1 ORDER BY created_at DESC"
      : "SELECT * FROM jobs ORDER BY created_at DESC";
    const stmt = env.DB.prepare(sql);
    const res = status ? await stmt.bind(status).all() : await stmt.all();
    const rows = (res.results || []).map((row: any) => ({ ...row, player_ids: parsePlayerIds(row.player_ids) }));
    return jsonResponse(rows);
  }

  if (parts.length === 2 && request.method === "GET") {
    const job = await env.DB.prepare("SELECT * FROM jobs WHERE id = ?1").bind(parts[1]).first<any>();
    if (!job) return jsonResponse({ error: "Job not found" }, 404);

    const { results: clips } = await env.DB.prepare("SELECT * FROM clips WHERE job_id = ?1 ORDER BY created_at DESC")
      .bind(parts[1])
      .all();

    return jsonResponse({ ...job, player_ids: parsePlayerIds(job.player_ids), clips: clips || [] });
  }

  if (parts.length === 2 && parts[1] === "claim-next" && request.method === "POST") {
    const body = await parseJson(request);
    const macClientId = String(body.mac_client_id || "");
    if (!macClientId) return jsonResponse({ error: "mac_client_id is required" }, 400);
    return claimNextQueuedJob(env, macClientId);
  }

  if (parts.length === 3 && parts[2] === "claim" && request.method === "POST") {
    const body = await parseJson(request);
    const macClientId = String(body.mac_client_id || "");
    if (!macClientId) return jsonResponse({ error: "mac_client_id is required" }, 400);
    return claimSpecificJob(env, parts[1], macClientId);
  }

  if (parts.length === 3 && parts[2] === "complete" && request.method === "POST") {
    const jobId = parts[1];
    const body = await parseJson(request);
    const clips = Array.isArray(body.clips) ? (body.clips as ClipInput[]) : [];

    const job = await env.DB.prepare("SELECT * FROM jobs WHERE id = ?1").bind(jobId).first<any>();
    if (!job) return jsonResponse({ error: "Job not found" }, 404);

    for (const clip of clips) {
      const clipId = clip.id || crypto.randomUUID();
      const existing = await env.DB.prepare("SELECT id FROM clips WHERE id = ?1").bind(clipId).first();
      if (existing) {
        await env.DB.prepare(
          "UPDATE clips SET job_id = ?1, match_id = ?2, player_id = ?3, start_sec = ?4, end_sec = ?5, intensity_score = ?6, highlight_r2_key = COALESCE(highlight_r2_key, ?7) WHERE id = ?8"
        )
          .bind(
            jobId,
            job.match_id ?? null,
            clip.player_id,
            clip.start_sec,
            clip.end_sec,
            clip.intensity_score ?? null,
            clip.highlight_r2_key ?? null,
            clipId
          )
          .run();
      } else {
        await env.DB.prepare(
          "INSERT INTO clips (id, job_id, match_id, player_id, start_sec, end_sec, intensity_score, highlight_r2_key) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)"
        )
          .bind(
            clipId,
            jobId,
            job.match_id ?? null,
            clip.player_id,
            clip.start_sec,
            clip.end_sec,
            clip.intensity_score ?? null,
            clip.highlight_r2_key ?? null
          )
          .run();
      }
    }

    await env.DB.prepare("UPDATE jobs SET status = 'completed', completed_at = CURRENT_TIMESTAMP, error = NULL WHERE id = ?1")
      .bind(jobId)
      .run();

    if (job.match_id) {
      await env.DB.prepare("UPDATE matches SET status = 'completed' WHERE id = ?1").bind(job.match_id).run();
    }

    await updateJobState(env, jobId, { status: "completed", clip_count: clips.length });
    const updated = await env.DB.prepare("SELECT * FROM jobs WHERE id = ?1").bind(jobId).first<any>();
    return jsonResponse({ ...updated, player_ids: parsePlayerIds(updated.player_ids) });
  }

  if (parts.length === 3 && parts[2] === "fail" && request.method === "POST") {
    const jobId = parts[1];
    const body = await parseJson(request);
    const error = String(body.error || "Unknown failure");

    const job = await env.DB.prepare("SELECT * FROM jobs WHERE id = ?1").bind(jobId).first<any>();
    if (!job) return jsonResponse({ error: "Job not found" }, 404);

    await env.DB.prepare("UPDATE jobs SET status = 'failed', error = ?1, completed_at = CURRENT_TIMESTAMP WHERE id = ?2")
      .bind(error, jobId)
      .run();

    if (job.match_id) {
      await env.DB.prepare("UPDATE matches SET status = 'failed' WHERE id = ?1").bind(job.match_id).run();
    }

    await updateJobState(env, jobId, { status: "failed", error });
    return jsonResponse({ ok: true });
  }

  return jsonResponse({ error: "Not found" }, 404);
}

async function handleClips(request: Request, env: Env, parts: string[]): Promise<Response> {
  if (parts.length === 1 && request.method === "GET") {
    const url = new URL(request.url);
    const playerId = url.searchParams.get("player_id");
    const matchId = url.searchParams.get("match_id");

    let sql = "SELECT * FROM clips";
    const clauses: string[] = [];
    const binds: unknown[] = [];

    if (playerId) {
      clauses.push(`player_id = ?${binds.length + 1}`);
      binds.push(playerId);
    }
    if (matchId) {
      clauses.push(`match_id = ?${binds.length + 1}`);
      binds.push(matchId);
    }

    if (clauses.length) sql += ` WHERE ${clauses.join(" AND ")}`;
    sql += " ORDER BY created_at DESC";

    const stmt = env.DB.prepare(sql);
    const res = binds.length ? await stmt.bind(...binds).all() : await stmt.all();
    return jsonResponse(res.results || []);
  }

  if (parts.length === 2 && request.method === "GET") {
    const clip = await env.DB.prepare("SELECT * FROM clips WHERE id = ?1").bind(parts[1]).first();
    if (!clip) return jsonResponse({ error: "Clip not found" }, 404);
    return jsonResponse(clip);
  }

  if (parts.length === 3 && parts[2] === "video" && request.method === "PUT") {
    const clipId = parts[1];
    const clip = await env.DB.prepare("SELECT * FROM clips WHERE id = ?1").bind(clipId).first();

    const key = `clips/${clipId}/highlight.mp4`;
    await putObjectFromRequest(request, key, env);
    if (!clip) {
      await env.DB.prepare("INSERT INTO clips (id, highlight_r2_key) VALUES (?1, ?2)").bind(clipId, key).run();
    } else {
      await env.DB.prepare("UPDATE clips SET highlight_r2_key = ?1 WHERE id = ?2").bind(key, clipId).run();
    }

    const videoUrl = new URL(request.url);
    videoUrl.pathname = `/clips/${clipId}/video`;
    videoUrl.search = "";

    return jsonResponse({ clip_id: clipId, r2_key: key, video_url: videoUrl.toString() });
  }

  if (parts.length === 3 && parts[2] === "video" && request.method === "GET") {
    const row = await env.DB.prepare("SELECT highlight_r2_key FROM clips WHERE id = ?1").bind(parts[1]).first<{
      highlight_r2_key: string | null;
    }>();
    if (!row?.highlight_r2_key) return jsonResponse({ error: "Clip video not found" }, 404);

    const obj = await env.STORAGE.get(row.highlight_r2_key);
    if (!obj) return jsonResponse({ error: "Clip video not found in R2" }, 404);

    const headers = new Headers();
    obj.writeHttpMetadata(headers);
    headers.set("etag", obj.httpEtag);
    return withCors(new Response(obj.body, { headers }));
  }

  return jsonResponse({ error: "Not found" }, 404);
}

async function handleHighlights(request: Request, env: Env, parts: string[]): Promise<Response> {
  if (parts.length === 2 && request.method === "GET") {
    const { results } = await env.DB.prepare("SELECT * FROM clips WHERE player_id = ?1 ORDER BY created_at DESC")
      .bind(parts[1])
      .all();
    return jsonResponse(results || []);
  }

  return jsonResponse({ error: "Not found" }, 404);
}

async function handleClients(request: Request, env: Env, parts: string[]): Promise<Response> {
  if (parts.length === 2 && parts[1] === "heartbeat" && request.method === "POST") {
    const body = await parseJson(request);
    const macClientId = String(body.mac_client_id || "");
    const hostname = String(body.hostname || "");
    if (!macClientId || !hostname) {
      return jsonResponse({ error: "mac_client_id and hostname are required" }, 400);
    }

    const now = Date.now();
    const payload = JSON.stringify({ mac_client_id: macClientId, hostname, heartbeat_ms: now });
    await env.JOB_STATE.put(`client:${macClientId}`, payload, { expirationTtl: ACTIVE_CLIENT_TTL_SECONDS * 3 });
    return jsonResponse({ ok: true, heartbeat_ms: now });
  }

  if (parts.length === 1 && request.method === "GET") {
    const listed = await env.JOB_STATE.list({ prefix: "client:" });
    const now = Date.now();
    const active: Json[] = [];

    await Promise.all(
      listed.keys.map(async (key) => {
        const raw = await env.JOB_STATE.get(key.name);
        if (!raw) return;
        try {
          const parsed = JSON.parse(raw) as { mac_client_id: string; hostname: string; heartbeat_ms: number };
          if (now - parsed.heartbeat_ms <= ACTIVE_CLIENT_TTL_SECONDS * 1000) {
            active.push(parsed as unknown as Json);
          }
        } catch {
          return;
        }
      })
    );

    active.sort((a, b) => Number((b as any).heartbeat_ms) - Number((a as any).heartbeat_ms));
    return jsonResponse(active);
  }

  return jsonResponse({ error: "Not found" }, 404);
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    try {
      await ensureSchema(env);

      const url = new URL(request.url);
      const parts = toPathParts(url.pathname);

      if (parts.length === 0 && request.method === "GET") {
        return textResponse(DASHBOARD_HTML, 200, "text/html; charset=utf-8");
      }

      if (parts[0] === "db" && parts[1] === "init" && request.method === "POST") {
        schemaInitPromise = null;
        await ensureSchema(env);
        return jsonResponse({ ok: true });
      }

      if (parts[0] === "players") return handlePlayers(request, env, parts);
      if (parts[0] === "matches") return handleMatches(request, env, parts);
      if (parts[0] === "jobs") return handleJobs(request, env, parts);
      if (parts[0] === "clips") return handleClips(request, env, parts);
      if (parts[0] === "highlights") return handleHighlights(request, env, parts);
      if (parts[0] === "clients") return handleClients(request, env, parts);

      return jsonResponse({ error: "Not found" }, 404);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return jsonResponse({ error: msg }, 500);
    }
  },
};
