/**
 * Parses JSON text produced by Python agents, converting non-standard
 * NaN / Infinity / -Infinity literals into valid JSON null values.
 */
function safeJsonParse(rawString) {
    if (!rawString || typeof rawString !== "string") {
        throw new Error("Empty or non-string response to parse");
    }
    const sanitized = rawString
        .replace(/:\s*NaN\b/g, ": null")
        .replace(/\[\s*NaN\b/g, "[null")
        .replace(/,\s*NaN\b/g, ", null")
        .replace(/:\s*Infinity\b/g, ": null")
        .replace(/\[\s*Infinity\b/g, "[null")
        .replace(/,\s*Infinity\b/g, ", null")
        .replace(/:\s*-Infinity\b/g, ": null")
        .replace(/\[\s*-Infinity\b/g, "[null")
        .replace(/,\s*-Infinity\b/g, ", null");

    return JSON.parse(sanitized);
}

module.exports = { safeJsonParse };
