const ALLOWED_ORIGIN = "https://adityamclaughlinroy97-cpu.github.io";
const EMBED_MODEL = "@cf/google/embeddinggemma-2";
const GEN_MODEL = "@cf/google/gemma-4-26b-a4b-it";

const EMBED_DIMS = 768;
const TOP_K = 12;          // raw Vectorize matches pulled before grouping
const MIN_SCORE = 0.42;    // starting cosine cutoff; tune using debugTopMatches
const MAX_ARTICLES = 3;    // top unique articles passed to Gemma 4
const CHUNKS_PER_ART = 2;  // cap per article so one day doesn't crowd out the rest
const VALID_TYPES = ["article_chunk", "verse", "lesson", "glossary"];

const FALLBACK_MESSAGES = [
  "I unrolled a reflection from the archive that sits close to what's on your mind.",
  "Here is a quiet passage from the series that connects naturally to your question.",
  "This day's reflection echoes a lot of what you just brought up—worth sitting with for a minute.",
  "I pulled the closest chapter from the archive to meet you where you are today."
];

function pickFallbackMessage() {
  return FALLBACK_MESSAGES[Math.floor(Math.random() * FALLBACK_MESSAGES.length)];
}

function resolveCorsOrigin(origin) {
  if (!origin) return ALLOWED_ORIGIN;
  if (origin === ALLOWED_ORIGIN) return origin;
  // Allow localhost previews during frontend testing
  if (/^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i.test(origin)) return origin;
  return ALLOWED_ORIGIN;
}

function makeHeaders(origin) {
  return {
    "Access-Control-Allow-Origin": resolveCorsOrigin(origin),
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Vary": "Origin",
    "Content-Type": "application/json"
  };
}

function jsonResponse(payload, status, headers) {
  return new Response(JSON.stringify(payload), { status, headers });
}

function extractVector(embedRes) {
  const first = embedRes?.data?.[0];
  if (Array.isArray(first?.embedding)) return first.embedding;
  if (Array.isArray(first)) return first;
  return null;
}

function parseModelJson(raw) {
  if (!raw) return {};
  const text = typeof raw === "string" ? raw : JSON.stringify(raw);
  const cleaned = text.replace(/```(?:json)?/gi, "").replace(/```/g, "").trim();

  try {
    return JSON.parse(cleaned);
  } catch {
    const start = cleaned.indexOf("{");
    const end = cleaned.lastIndexOf("}");
    if (start !== -1 && end > start) {
      try {
        return JSON.parse(cleaned.slice(start, end + 1));
      } catch {
        return {};
      }
    }
    return {};
  }
}

function groupRetrieval(matches) {
  const strong = matches.filter(
    (m) => typeof m.score === "number" && m.score >= MIN_SCORE
  );
  const pool = strong.length > 0 ? strong : matches.slice(0, 3);
  const lowConfidence = strong.length === 0;

  const articlesMap = new Map();
  const glossaryHits = [];
  const seenTerms = new Set();

  for (const match of pool) {
    const meta = match.metadata || {};
    if (!meta.articleId) continue;

    if (meta.type === "glossary" && glossaryHits.length < 2) {
      const termKey = String(meta.term || meta.text || "").toLowerCase().trim();
      if (termKey && !seenTerms.has(termKey)) {
        seenTerms.add(termKey);
        glossaryHits.push({
          term: meta.term || "",
          text: meta.text || "",
          articleId: meta.articleId,
          score: Number(match.score.toFixed(4))
        });
      }
    }

    if (!articlesMap.has(meta.articleId)) {
      articlesMap.set(meta.articleId, {
        articleId: meta.articleId,
        day: meta.day,
        title: meta.title || `Daily Reflection — Day ${meta.day}`,
        verseRef: meta.verseRef || "",
        url: meta.url || "",
        takeaway: meta.takeaway || "",
        snippet: meta.snippet || "",
        bestScore: match.score,
        passages: []
      });
    }

    const entry = articlesMap.get(meta.articleId);
    entry.bestScore = Math.max(entry.bestScore, match.score);

    const text = String(meta.text || "").trim();
    const alreadyAdded = entry.passages.some((p) => p.text === text);
    if (text && !alreadyAdded && entry.passages.length < CHUNKS_PER_ART) {
      entry.passages.push({
        type: meta.type || "article_chunk",
        text,
        score: Number(match.score.toFixed(4))
      });
    }
  }

  const rankedArticles = Array.from(articlesMap.values())
    .sort((a, b) => b.bestScore - a.bestScore)
    .slice(0, MAX_ARTICLES);

  return { rankedArticles, glossaryHits, lowConfidence };
}

function buildContextBlock(rankedArticles, glossaryHits) {
  const blocks = rankedArticles.map((art, i) => {
    const passages = art.passages
      .map((p) => `  [${p.type} | score ${p.score}] ${p.text}`)
      .join("\n");
    const lines = [
      `ARTICLE ${i + 1}`,
      `- articleId: ${art.articleId}`,
      `- day: ${art.day}`,
      `- title: ${art.title}`,
      `- verseRef: ${art.verseRef || "none"}`
    ];
    if (art.takeaway) lines.push(`- takeaway: ${art.takeaway}`);
    lines.push("- passages:\n" + passages);
    return lines.join("\n");
  });

  const glossaryBlock = glossaryHits.length
    ? "\n\nGLOSSARY HITS:\n" + glossaryHits.map((g) => `- ${g.text}`).join("\n")
    : "";

  return blocks.join("\n\n") + glossaryBlock;
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get("Origin") || "";
    const headers = makeHeaders(origin);
    const { pathname } = new URL(request.url);

    // CORS preflight
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers });
    }

    // Health check — verifies active models and bindings
    if (request.method === "GET" && (pathname === "/" || pathname === "/health")) {
      return jsonResponse(
        {
          ok: Boolean(env.AI && env.GITA_KB),
          service: "gita-decoded-api",
          embedModel: EMBED_MODEL,
          genModel: GEN_MODEL,
          bindings: {
            AI: Boolean(env.AI),
            GITA_KB: Boolean(env.GITA_KB)
          }
        },
        200,
        headers
      );
    }

    if (request.method !== "POST") {
      return jsonResponse(
        { error: 'Use POST with JSON body: { "question": "..." }' },
        405,
        headers
      );
    }

    if (!env.AI) {
      return jsonResponse({ error: "Missing Workers AI binding (AI)." }, 500, headers);
    }
    if (!env.GITA_KB) {
      return jsonResponse({ error: "Missing Vectorize binding (GITA_KB)." }, 500, headers);
    }

    const body = await request.json().catch(() => ({}));
    const question = String(body.question || body.prompt || "").trim().slice(0, 400);
    const filterType = typeof body.type === "string" ? body.type.trim() : null;

    if (!question) {
      return jsonResponse({ error: "Please write a question first." }, 400, headers);
    }

    try {
      // 1. Embed the user's question with EmbeddingGemma 2's query prefix
      const embedRes = await env.AI.run(EMBED_MODEL, {
        input: [`task: search result | query: ${question}`],
        dimensions: EMBED_DIMS,
        encoding_format: "float"
      });
      const queryVec = extractVector(embedRes);

      if (!queryVec || queryVec.length !== EMBED_DIMS) {
        throw new Error(
          `Unexpected embedding response (expected ${EMBED_DIMS}-dim vector).`
        );
      }

      // 2. Query Vectorize
      const queryOpts = { topK: TOP_K, returnMetadata: "all" };
      if (filterType && VALID_TYPES.includes(filterType)) {
        queryOpts.filter = { type: filterType };
      }
      const searchRes = await env.GITA_KB.query(queryVec, queryOpts);
      const matches = searchRes?.matches || [];

      if (!matches.length) {
        return jsonResponse(
          { error: "Knowledge base is empty or still indexing." },
          503,
          headers
        );
      }

      // 3. Score cutoff, deduplication, and article grouping
      const { rankedArticles, glossaryHits, lowConfidence } = groupRetrieval(matches);
      if (!rankedArticles.length) {
        return jsonResponse(
          { error: "No matching article metadata found in Vectorize." },
          404,
          headers
        );
      }

      const kbContext = buildContextBlock(rankedArticles, glossaryHits);

      // 4. Grounded Gemma 4 generation (falls back cleanly if LLM errors or hits daily Neurons limit)
      let parsed = {};
      let fallback = false;

      try {
        const genRes = await env.AI.run(GEN_MODEL, {
          temperature: 0.55,
          max_tokens: 260,
          chat_template_kwargs: { enable_thinking: false },
          messages: [
            {
              role: "system",
              content: [
                "You are a warm, calm, conversational guide for Gita Decoded.",
                "Answer strictly using the RETRIEVED KNOWLEDGE BASE below. Do not invent articles, links, or verse numbers outside it.",
                "Pick the single best articleId from the retrieved articles for the user's question.",
                "Vary your opening phrasing naturally so replies feel fresh and personal rather than templated.",
                lowConfidence
                  ? "The match confidence is modest; acknowledge gently that this is the closest bridge in the archive rather than an exact answer."
                  : "Speak specifically to why the chosen reflection connects to what the user asked.",
                'Return ONLY raw JSON (no markdown fences): {"articleId":"...","friendlyMessage":"1-2 warm, human, non-preachy sentences introducing the article.","groundedTakeaway":"1 concise sentence paraphrasing the relevant idea from the passage."}'
              ].join(" ")
            },
            {
              role: "user",
              content: `USER QUESTION:\n${question}\n\nRETRIEVED KNOWLEDGE BASE:\n${kbContext}`
            }
          ]
        });

        const rawContent = genRes?.choices?.[0]?.message?.content ?? genRes?.response ?? "";
        parsed = parseModelJson(rawContent);
      } catch (llmErr) {
        fallback = true;
        parsed = {};
      }

      // Hard grounding check: only accept an articleId returned by Vectorize
      const chosen =
        rankedArticles.find((a) => a.articleId === parsed.articleId) || rankedArticles[0];

      const friendlyMessage =
        typeof parsed.friendlyMessage === "string" && parsed.friendlyMessage.trim()
          ? parsed.friendlyMessage.trim()
          : pickFallbackMessage();

      const groundedTakeaway =
        typeof parsed.groundedTakeaway === "string" && parsed.groundedTakeaway.trim()
          ? parsed.groundedTakeaway.trim()
          : chosen.takeaway || chosen.snippet || "";

      return jsonResponse(
        {
          article: {
            id: chosen.articleId,
            day: chosen.day,
            title: chosen.title,
            verseRef: chosen.verseRef,
            url: chosen.url,
            takeaway: chosen.takeaway,
            snippet: chosen.snippet,
            excerpt: chosen.passages[0]?.text || ""
          },
          friendlyMessage,
          groundedTakeaway,
          glossaryHints: glossaryHits,
          confidence: lowConfidence ? "low" : "high",
          fallback,
          // Remove debugTopMatches once you finish tuning MIN_SCORE
          debugTopMatches: rankedArticles.map((a) => ({
            id: a.articleId,
            score: Number(a.bestScore.toFixed(4))
          }))
        },
        200,
        headers
      );
    } catch (err) {
      return jsonResponse(
        {
          error: "Knowledge base lookup failed.",
          detail: String(err?.message || err)
        },
        500,
        headers
      );
    }
  }
};
