const crypto = require("crypto");

let ephemeralDevSecret = null;

function getJwtSecret() {
    if (process.env.JWT_SECRET && process.env.JWT_SECRET.trim()) {
        return process.env.JWT_SECRET.trim();
    }
    if (process.env.NODE_ENV === "production") {
        throw new Error("JWT_SECRET environment variable must be set in production.");
    }
    if (!ephemeralDevSecret) {
        ephemeralDevSecret = crypto.randomBytes(32).toString("hex");
        console.warn("[Security] JWT_SECRET not set in .env; using ephemeral development secret.");
    }
    return ephemeralDevSecret;
}

module.exports = {
    getJwtSecret
};
