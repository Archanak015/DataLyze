/**
 * Lightweight in-memory sliding-window rate limiter for LLM endpoints.
 */
function createRateLimiter({
    windowMs = Number(process.env.LLM_RATE_LIMIT_WINDOW_MS || 60000),
    max,
    maxRequests = max ?? Number(process.env.LLM_RATE_LIMIT_MAX || 120)
} = {}) {
    const hits = new Map();

    return (req, res, next) => {
        const key = req.ip || req.socket?.remoteAddress || "local";
        const now = Date.now();
        const cutoff = now - windowMs;
        const recent = (hits.get(key) || []).filter((ts) => ts > cutoff);

        if (recent.length >= maxRequests) {
            const retryAfterSec = Math.max(1, Math.ceil((recent[0] + windowMs - now) / 1000));
            res.setHeader("Retry-After", String(retryAfterSec));
            return res.status(429).json({
                success: false,
                error: "Rate limit exceeded for LLM requests. Please retry shortly."
            });
        }

        recent.push(now);
        hits.set(key, recent);
        next();
    };
}

module.exports = { createRateLimiter };
