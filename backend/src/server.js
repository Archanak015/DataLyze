// ============================================================
// DataLyze - Backend Server
// ============================================================

const express = require("express");
const cors = require("cors");
const path = require("path");
const fs = require("fs");
const os = require("os");
const multer = require("multer");
const mongoose = require("mongoose");
const jwt = require("jsonwebtoken");
require("dotenv").config();

// ============================================================
// SERVICES / ROUTES
// ============================================================

const { runPythonAgent } = require("./services/pythonAgentService");
const authRoutes = require("./routes/authRoutes");
const mlRoutes = require("./routes/mlRoutes");
const dlRoutes = require("./routes/dlRoutes");
const llmRoutes = require("./routes/llmRoutes");
const nl2sqlRoutes = require("./routes/nl2sqlRoutes");
const ragRoutes = require("./routes/ragRoutes");
const multiAgentRoutes = require("./routes/multiAgentRoutes");
const researchRoutes = require("./routes/researchRoutes");
const sqlService = require("./services/sqlService");
const promptService = require("./services/promptService");
const gitService = require("./services/gitService");
const datasetIngestionService = require("./services/datasetIngestionService");
const { getJwtSecret } = require("./config/env");

function extractOptionalUserId(req) {
    try {
        const authHeader = req.headers.authorization;
        if (authHeader && authHeader.startsWith("Bearer ")) {
            const token = authHeader.split(" ")[1];
            const decoded = jwt.verify(token, getJwtSecret());
            return decoded?.userId || decoded?.id || decoded?.email || null;
        }
    } catch (e) {}
    return req.body?.userId || req.query?.userId || null;
}

function extractProjectId(req) {
    return req.body?.projectId || req.headers["x-project-id"] || req.query?.projectId || "datalyze-default";
}

// ============================================================
// APP CONFIGURATION
// ============================================================

const app = express();

const PORT = process.env.PORT || 5000;

const FRONTEND_URL =
    process.env.FRONTEND_URL || "http://localhost:5173";

const MONGODB_URI =
    process.env.MONGODB_URI ||
    "mongodb://127.0.0.1:27017/datalyze";

// Development-only seed endpoint
const ENABLE_DEV_SEED =
    process.env.ENABLE_DEV_SEED === "true";

// ============================================================
// MIDDLEWARE
// ============================================================

app.use(
    cors({
        origin: (origin, callback) => {
            // Allow requests with no origin (like mobile apps, curl, Postman)
            if (!origin) return callback(null, true);

            // Allow any localhost or 127.0.0.1 port in development, plus configured FRONTEND_URL
            const isLocalhost = /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(origin);
            if ((process.env.NODE_ENV !== "production" && isLocalhost) || origin === FRONTEND_URL) {
                return callback(null, true);
            }
            return callback(new Error("Not allowed by CORS"));
        },
        credentials: true,
        methods: ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allowedHeaders: ["Content-Type", "Authorization", "X-Requested-With"]
    })
);

app.use(express.json({ limit: "10mb" }));
app.use(express.urlencoded({ extended: true }));

// ============================================================
// UPLOAD DIRECTORY
// ============================================================

const uploadDir = path.join(
    __dirname,
    "..",
    "uploads"
);

if (!fs.existsSync(uploadDir)) {
    fs.mkdirSync(uploadDir, {
        recursive: true
    });
}

app.use(
    "/uploads",
    express.static(uploadDir)
);

// ============================================================
// MONGODB CONNECTION
// ============================================================

async function connectMongoDB() {
    try {
        mongoose.set("bufferCommands", false);
        await mongoose.connect(
            MONGODB_URI,
            { serverSelectionTimeoutMS: 2500 }
        );

        console.log(
            "================================="
        );
        console.log(
            "MongoDB Connected Successfully"
        );
        console.log(
            "Database:",
            mongoose.connection.name
        );
        console.log(
            "================================="
        );
    } catch (error) {
        console.error(
            "MongoDB connection failed:"
        );

        console.error(
            error.message
        );
    }
}

mongoose.connection.on(
    "connected",
    () => {
        console.log(
            "MongoDB connection established."
        );
    }
);

mongoose.connection.on(
    "error",
    (error) => {
        console.error(
            "MongoDB error:",
            error.message
        );
    }
);

mongoose.connection.on(
    "disconnected",
    () => {
        console.log(
            "MongoDB disconnected."
        );
    }
);

// ============================================================
// MULTER CONFIGURATION
// ============================================================

const storage =
    multer.diskStorage({
        destination:
            function (
                req,
                file,
                cb
            ) {
                cb(
                    null,
                    uploadDir
                );
            },

        filename:
            function (
                req,
                file,
                cb
            ) {
                const originalName =
                    path.basename(
                        file.originalname
                    );

                const safeName =
                    originalName.replace(
                        /[^a-zA-Z0-9._-]/g,
                        "_"
                    );

                const timestamp =
                    Date.now();

                cb(
                    null,
                    `${timestamp}-${safeName}`
                );
            }
    });

const fileFilter =
    (
        req,
        file,
        cb
    ) => {
        const allowedExtensions = [
            ".csv",
            ".xlsx",
            ".xls",
            ".json",
            ".xml"
        ];

        const extension =
            path
                .extname(
                    file.originalname
                )
                .toLowerCase();

        if (
            allowedExtensions.includes(
                extension
            )
        ) {
            cb(
                null,
                true
            );
        } else {
            cb(
                new Error(
                    "Unsupported file type. Allowed: CSV, XLSX, XLS, JSON, XML"
                )
            );
        }
    };

const MAX_UPLOAD_FILES = 11;

const upload =
    multer({
        storage,
        fileFilter,
        limits: {
            fileSize:
                50 *
                1024 *
                1024,
            files: MAX_UPLOAD_FILES
        }
    });

// ============================================================
// HEALTH CHECK
// ============================================================

app.get(
    "/api/health",
    (req, res) => {
        res.json({
            success: true,

            message:
                "DataLyze backend is running",

            server:
                "Node.js + Express",

            mongodb:
                mongoose.connection
                    .readyState === 1
                    ? "connected"
                    : "disconnected",

            database:
                mongoose.connection
                    .name ||
                "unknown"
        });
    }
);

// ============================================================
// AUTH ROUTES
// ============================================================

app.use(
    "/api/auth",
    authRoutes
);

app.use(
    "/api/ml",
    mlRoutes
);

app.use(
    "/api/dl",
    dlRoutes
);

app.use(
    "/api/llm",
    llmRoutes
);

app.use(
    "/api/nl2sql",
    nl2sqlRoutes
);

app.use(
    "/api/rag",
    ragRoutes
);

app.use(
    "/api/agents",
    multiAgentRoutes
);

app.use(
    "/api/research",
    researchRoutes
);

// ============================================================
// MONGODB STATUS
// ============================================================

app.get(
    "/api/mongodb-status",
    async (
        req,
        res
    ) => {
        try {
            const state =
                mongoose.connection
                    .readyState;

            const states = {
                0: "disconnected",
                1: "connected",
                2: "connecting",
                3: "disconnecting"
            };

            res.json({
                success:
                    state === 1,

                mongodb:
                    states[state] ||
                    "unknown",

                database:
                    mongoose.connection
                        .name ||
                    "unknown"
            });
        } catch (error) {
            res.status(500).json({
                success: false,
                error:
                    error.message
            });
        }
    }
);

// ============================================================
// CONNECT CUSTOM MONGODB URI
// ============================================================

app.post(
    "/api/mongodb-connect",
    async (req, res) => {
        try {
            const { uri } = req.body;
            if (!uri) {
                return res.status(400).json({ success: false, error: "MongoDB URI is required" });
            }
            if (mongoose.connection.readyState !== 0) {
                await mongoose.disconnect();
            }
            await mongoose.connect(uri);
            res.json({
                success: true,
                message: "Connected to MongoDB successfully",
                database: mongoose.connection.name
            });
        } catch (error) {
            console.error("MongoDB dynamic connect error:", error.message);
            res.status(500).json({ success: false, error: error.message });
        }
    }
);

// ============================================================
// GET MONGODB COLLECTIONS
// ============================================================

app.get(
    "/api/mongodb-collections",
    async (
        req,
        res
    ) => {
        try {
            if (
                mongoose.connection
                    .readyState !==
                1
            ) {
                return res
                    .status(503)
                    .json({
                        success:
                            false,

                        error:
                            "MongoDB is not connected"
                    });
            }

            const db =
                mongoose.connection
                    .db;

            const collections =
                await db
                    .listCollections()
                    .toArray();

            const collectionNames =
                collections.map(
                    (
                        collection
                    ) =>
                        collection.name
                );

            res.json({
                success: true,

                database:
                    mongoose.connection
                        .name,

                collections:
                    collectionNames
            });
        } catch (error) {
            console.error(
                "Error fetching MongoDB collections:",
                error
            );

            res.status(500).json({
                success: false,
                error:
                    error.message
            });
        }
    }
);

// ============================================================
// GET MONGODB COLLECTION DATA
// ============================================================

app.get(
    "/api/mongodb-data/:collection",
    async (
        req,
        res
    ) => {
        try {
            if (
                mongoose.connection
                    .readyState !==
                1
            ) {
                return res
                    .status(503)
                    .json({
                        success:
                            false,

                        error:
                            "MongoDB is not connected"
                    });
            }

            const collectionName =
                req.params.collection;

            if (
                !/^[a-zA-Z0-9_-]+$/.test(
                    collectionName
                )
            ) {
                return res
                    .status(400)
                    .json({
                        success:
                            false,

                        error:
                            "Invalid collection name"
                    });
            }

            const db =
                mongoose.connection
                    .db;

            const collections =
                await db
                    .listCollections({
                        name:
                            collectionName
                    })
                    .toArray();

            if (
                collections.length ===
                0
            ) {
                return res
                    .status(404)
                    .json({
                        success:
                            false,

                        error:
                            `Collection '${collectionName}' not found`
                    });
            }

            const documents =
                await db
                    .collection(
                        collectionName
                    )
                    .find(
                        {},
                        {
                            projection: {
                                password: 0,
                                __v: 0
                            }
                        }
                    )
                    .limit(1000)
                    .toArray();

            const normalizedDocuments =
                documents.map(
                    (
                        document
                    ) => {
                        const normalized =
                            {};

                        for (
                            const [
                                key,
                                value
                            ] of Object.entries(
                                document
                            )
                        ) {
                            if (
                                value instanceof
                                mongoose.Types.ObjectId
                            ) {
                                normalized[
                                    key
                                ] =
                                    value.toString();
                            } else if (
                                value instanceof
                                Date
                            ) {
                                normalized[
                                    key
                                ] =
                                    value.toISOString();
                            } else {
                                normalized[
                                    key
                                ] =
                                    value;
                            }
                        }

                        return normalized;
                    }
                );

            res.json({
                success: true,

                database:
                    mongoose.connection
                        .name,

                collection:
                    collectionName,

                count:
                    normalizedDocuments.length,

                data:
                    normalizedDocuments
            });
        } catch (error) {
            console.error(
                "Error fetching MongoDB data:",
                error
            );

            res.status(500).json({
                success: false,
                error:
                    error.message
            });
        }
    }
);

// ============================================================
// DIRECT MONGODB → AI AGENT ANALYSIS
// ============================================================
//
// This is the important endpoint.
//
// MongoDB collection
//        ↓
// Node.js backend
//        ↓
// Temporary JSON dataset
//        ↓
// Python Analysis Agent
//        ↓
// Dynamic analysis + visualization + insights
//
// The user does NOT have to download or upload anything.
//
// ============================================================

app.post(
    "/api/analyze-mongodb/:collection",
    async (
        req,
        res
    ) => {
        let temporaryFilePath =
            null;

        try {
            if (
                mongoose.connection
                    .readyState !==
                1
            ) {
                return res
                    .status(503)
                    .json({
                        success:
                            false,

                        error:
                            "MongoDB is not connected"
                    });
            }

            const collectionName =
                req.params.collection;

            if (
                !/^[a-zA-Z0-9_-]+$/.test(
                    collectionName
                )
            ) {
                return res
                    .status(400)
                    .json({
                        success:
                            false,

                        error:
                            "Invalid collection name"
                    });
            }

            // ------------------------------------------------
            // Prevent authentication collection from being
            // analyzed accidentally.
            // ------------------------------------------------

            const protectedCollections =
                [
                    "users"
                ];

            if (
                protectedCollections.includes(
                    collectionName.toLowerCase()
                )
            ) {
                return res
                    .status(403)
                    .json({
                        success:
                            false,

                        error:
                            "This collection is reserved for authentication and cannot be analyzed."
                    });
            }

            const db =
                mongoose.connection
                    .db;

            // ------------------------------------------------
            // Check collection
            // ------------------------------------------------

            const collections =
                await db
                    .listCollections({
                        name:
                            collectionName
                    })
                    .toArray();

            if (
                collections.length ===
                0
            ) {
                return res
                    .status(404)
                    .json({
                        success:
                            false,

                        error:
                            `Collection '${collectionName}' not found`
                    });
            }

            console.log(
                "================================="
            );

            console.log(
                "MongoDB Direct Analysis"
            );

            console.log(
                "Collection:",
                collectionName
            );

            console.log(
                "================================="
            );

            // ------------------------------------------------
            // Fetch MongoDB documents
            // ------------------------------------------------

            const documents =
                await db
                    .collection(
                        collectionName
                    )
                    .find(
                        {},
                        {
                            projection: {
                                password: 0,
                                __v: 0
                            }
                        }
                    )
                    .limit(5000)
                    .toArray();

            if (
                documents.length ===
                0
            ) {
                return res
                    .status(400)
                    .json({
                        success:
                            false,

                        error:
                            `Collection '${collectionName}' contains no data`
                    });
            }

            console.log(
                "Records:",
                documents.length
            );

            // ------------------------------------------------
            // Convert MongoDB BSON objects to JSON
            // ------------------------------------------------

            const jsonData =
                JSON.parse(
                    JSON.stringify(
                        documents,
                        (
                            key,
                            value
                        ) => {
                            if (
                                value &&
                                value._bsontype ===
                                    "ObjectId"
                            ) {
                                return value.toString();
                            }

                            if (
                                value instanceof
                                Date
                            ) {
                                return value.toISOString();
                            }

                            return value;
                        }
                    )
                );

            // ------------------------------------------------
            // Create temporary JSON dataset
            // ------------------------------------------------

            const timestamp =
                Date.now();

            temporaryFilePath =
                path.join(
                    os.tmpdir(),
                    `mongodb-${collectionName}-${timestamp}.json`
                );

            fs.writeFileSync(
                temporaryFilePath,
                JSON.stringify(
                    jsonData,
                    null,
                    2
                ),
                "utf8"
            );

            console.log(
                "Temporary dataset:",
                temporaryFilePath
            );

            // ------------------------------------------------
            // SEND DIRECTLY TO PYTHON AGENT
            // ------------------------------------------------

            console.log(
                "Starting DataLyze Analysis Agent..."
            );

            const analysis =
                await runPythonAgent(
                    temporaryFilePath
                );

            console.log(
                "DataLyze Analysis Agent completed."
            );

            const persisted = await datasetIngestionService.persistAnalyzedDataset({
                analysisData: analysis,
                datasetName: `mongodb:${collectionName}`,
                sourceType: "mongodb",
                fileType: "JSON",
                fileSize: documents.length * 128,
                userId: extractOptionalUserId(req),
                projectId: extractProjectId(req),
                sourceFilePath: temporaryFilePath,
                cleanupSourceFile: true
            });

            // ------------------------------------------------
            // RETURN ANALYSIS TO FRONTEND
            // ------------------------------------------------

            res.json({
                success: true,

                datasetId: persisted.datasetId,
                collectionName: persisted.collectionName,
                persisted: persisted.persisted,
                indexes: persisted.indexesCreated,

                source: {
                    type:
                        "mongodb",

                    database:
                        mongoose
                            .connection
                            .name,

                    collection:
                        collectionName,

                    records:
                        documents.length,

                    datasetId: persisted.datasetId,
                    mongoCollection: persisted.collectionName
                },

                data: {
                    ...(persisted.analysisResults || analysis?.data || analysis),
                    metadata: persisted.metadata,
                    previewRows: persisted.previewRows,
                    datasetId: persisted.datasetId,
                    collectionName: persisted.collectionName,
                    persisted: persisted.persisted,
                    indexes: persisted.indexesCreated
                }
            });
        } catch (error) {
            console.error(
                "MongoDB direct analysis error:",
                error
            );

            res.status(500).json({
                success: false,
                error:
                    error.message
            });
        }
    }
);

// ============================================================
// DEVELOPMENT: CREATE SAMPLE SALES DATA
// ============================================================

app.post(
    "/api/mongodb-test-data",
    async (
        req,
        res
    ) => {
        try {
            if (
                !ENABLE_DEV_SEED
            ) {
                return res
                    .status(403)
                    .json({
                        success:
                            false,

                        error:
                            "Development seed endpoint is disabled. Set ENABLE_DEV_SEED=true in backend .env."
                    });
            }

            if (
                mongoose.connection
                    .readyState !==
                1
            ) {
                return res
                    .status(503)
                    .json({
                        success:
                            false,

                        error:
                            "MongoDB is not connected"
                    });
            }

            const db =
                mongoose.connection
                    .db;

            const salesCollection =
                db.collection(
                    "sales"
                );

            await salesCollection.deleteMany(
                {}
            );

            const sampleSales = [
                {
                    product:
                        "Laptop",
                    category:
                        "Electronics",
                    region:
                        "North",
                    sales:
                        85000,
                    quantity:
                        5,
                    date:
                        "2026-01-05"
                },

                {
                    product:
                        "Mobile",
                    category:
                        "Electronics",
                    region:
                        "South",
                    sales:
                        62000,
                    quantity:
                        8,
                    date:
                        "2026-01-10"
                },

                {
                    product:
                        "Headphones",
                    category:
                        "Accessories",
                    region:
                        "East",
                    sales:
                        18000,
                    quantity:
                        12,
                    date:
                        "2026-01-15"
                },

                {
                    product:
                        "Keyboard",
                    category:
                        "Accessories",
                    region:
                        "West",
                    sales:
                        12000,
                    quantity:
                        15,
                    date:
                        "2026-01-20"
                },

                {
                    product:
                        "Monitor",
                    category:
                        "Electronics",
                    region:
                        "North",
                    sales:
                        45000,
                    quantity:
                        6,
                    date:
                        "2026-02-02"
                },

                {
                    product:
                        "Laptop",
                    category:
                        "Electronics",
                    region:
                        "South",
                    sales:
                        92000,
                    quantity:
                        6,
                    date:
                        "2026-02-08"
                },

                {
                    product:
                        "Mouse",
                    category:
                        "Accessories",
                    region:
                        "East",
                    sales:
                        9000,
                    quantity:
                        20,
                    date:
                        "2026-02-14"
                },

                {
                    product:
                        "Mobile",
                    category:
                        "Electronics",
                    region:
                        "West",
                    sales:
                        71000,
                    quantity:
                        9,
                    date:
                        "2026-02-20"
                },

                {
                    product:
                        "Monitor",
                    category:
                        "Electronics",
                    region:
                        "South",
                    sales:
                        52000,
                    quantity:
                        7,
                    date:
                        "2026-03-03"
                },

                {
                    product:
                        "Keyboard",
                    category:
                        "Accessories",
                    region:
                        "North",
                    sales:
                        15000,
                    quantity:
                        18,
                    date:
                        "2026-03-09"
                },

                {
                    product:
                        "Laptop",
                    category:
                        "Electronics",
                    region:
                        "East",
                    sales:
                        88000,
                    quantity:
                        5,
                    date:
                        "2026-03-15"
                },

                {
                    product:
                        "Headphones",
                    category:
                        "Accessories",
                    region:
                        "West",
                    sales:
                        21000,
                    quantity:
                        14,
                    date:
                        "2026-03-22"
                },

                {
                    product:
                        "Mobile",
                    category:
                        "Electronics",
                    region:
                        "North",
                    sales:
                        68000,
                    quantity:
                        8,
                    date:
                        "2026-04-01"
                },

                {
                    product:
                        "Monitor",
                    category:
                        "Electronics",
                    region:
                        "East",
                    sales:
                        49000,
                    quantity:
                        6,
                    date:
                        "2026-04-07"
                },

                {
                    product:
                        "Mouse",
                    category:
                        "Accessories",
                    region:
                        "South",
                    sales:
                        11000,
                    quantity:
                        24,
                    date:
                        "2026-04-15"
                }
            ];

            const result =
                await salesCollection.insertMany(
                    sampleSales
                );

            res.json({
                success: true,

                message:
                    "Sample sales data created successfully",

                database:
                    mongoose.connection
                        .name,

                collection:
                    "sales",

                insertedCount:
                    result.insertedCount
            });
        } catch (error) {
            console.error(
                "Error creating sample MongoDB data:",
                error
            );

            res.status(500).json({
                success: false,
                error:
                    error.message
            });
        }
    }
);

// ============================================================
// SQL CONNECTOR ENDPOINTS
// ============================================================

app.post("/api/sql/test", async (req, res) => {
    try {
        const { type, config } = req.body;
        const result = await sqlService.testConnection(type, config);
        res.json(result);
    } catch (error) {
        res.status(500).json({ success: false, error: error.message });
    }
});

app.post("/api/sql/tables", async (req, res) => {
    try {
        const { type, config } = req.body;
        const tables = await sqlService.getTables(type, config);
        res.json({ success: true, tables });
    } catch (error) {
        res.status(500).json({ success: false, error: error.message });
    }
});

app.post("/api/sql/query", async (req, res) => {
    try {
        const { type, config, query, limit } = req.body;
        if (!query) {
            return res.status(400).json({ success: false, error: "SQL query is required" });
        }
        const result = await sqlService.executeQuery(type, config, query, limit || 500);
        res.json({ success: true, ...result });
    } catch (error) {
        res.status(500).json({ success: false, error: error.message });
    }
});

app.post("/api/sql/analyze", async (req, res) => {
    let temporaryFilePath = null;
    try {
        const { type, config, query, tableName } = req.body;
        if (!type) {
            return res.status(400).json({ success: false, error: "SQL engine type is required" });
        }
        if (!query) {
            if (!tableName || !/^[a-zA-Z0-9_.]+$/.test(String(tableName))) {
                return res.status(400).json({ success: false, error: "Valid tableName or SQL query is required" });
            }
        }
        const finalQuery = query || `SELECT * FROM ${tableName} LIMIT 2000`;
        const result = await sqlService.executeQuery(type, config, finalQuery, 2000);

        if (!result.rows || result.rows.length === 0) {
            return res.status(400).json({ success: false, error: "Query returned 0 rows to analyze" });
        }

        const timestamp = Date.now();
        const safeName = (tableName || "sql-query").replace(/[^a-zA-Z0-9_-]/g, "_");
        temporaryFilePath = path.join(os.tmpdir(), `sql-${safeName}-${timestamp}.json`);

        fs.writeFileSync(temporaryFilePath, JSON.stringify(result.rows, null, 2), "utf8");

        const analysis = await runPythonAgent(temporaryFilePath);

        const persisted = await datasetIngestionService.persistAnalyzedDataset({
            analysisData: analysis,
            datasetName: tableName || `sql-${type}`,
            sourceType: "sql",
            fileType: type.toUpperCase(),
            fileSize: result.rows.length * 128,
            userId: extractOptionalUserId(req),
            projectId: extractProjectId(req),
            sourceFilePath: temporaryFilePath,
            cleanupSourceFile: true
        });

        res.json({
            success: true,
            datasetId: persisted.datasetId,
            collectionName: persisted.collectionName,
            persisted: persisted.persisted,
            indexes: persisted.indexesCreated,
            source: {
                type: "sql",
                engine: type,
                tableName: tableName || null,
                query: finalQuery,
                records: result.rows.length,
                datasetId: persisted.datasetId,
                mongoCollection: persisted.collectionName
            },
            data: {
                ...(persisted.analysisResults || analysis?.data || analysis),
                metadata: persisted.metadata,
                previewRows: persisted.previewRows,
                datasetId: persisted.datasetId,
                collectionName: persisted.collectionName,
                persisted: persisted.persisted,
                indexes: persisted.indexesCreated
            }
        });
    } catch (error) {
        console.error("SQL analysis error:", error);
        res.status(500).json({ success: false, error: error.message || "SQL analysis failed" });
    }
});

// ============================================================
// AI PROMPT GENERATION & CHAT ENDPOINTS
// ============================================================

app.post("/api/prompt/generate", async (req, res) => {
    try {
        const { prompt, rowCount } = req.body;
        if (!prompt || !prompt.trim()) {
            return res.status(400).json({ success: false, error: "Prompt is required" });
        }

        console.log("\n========================================================");
        console.log("[SERVER /api/prompt/generate] User prompt:", prompt);
        console.log("[SERVER /api/prompt/generate] Requested row count:", rowCount);
        console.log("[SERVER /api/prompt/generate] AI request payload:", JSON.stringify({ prompt: prompt.trim(), rowCount }));

        const result = await promptService.generateAndAnalyze(prompt, rowCount);

        // Derive a clean, human-readable dataset title from prompt
        let cleanName = prompt.trim().replace(/[^\w\s-]/g, "").slice(0, 32).trim();
        cleanName = cleanName.charAt(0).toUpperCase() + cleanName.slice(1);
        if (!cleanName || cleanName.length < 3) cleanName = "AI-Generated-Dataset";
        const datasetName = `${cleanName}.csv`;

        let csvContent = "";
        let columns = [];
        let previewRows = [];
        let totalRows = 0;

        if (result.filePath && fs.existsSync(result.filePath)) {
            csvContent = fs.readFileSync(result.filePath, "utf8");
            const lines = csvContent.split(/\r?\n/).filter((line) => line.trim().length > 0);
            if (lines.length > 0) {
                const parseCsvLine = (line) => {
                    const res = [];
                    let cur = "";
                    let inQuotes = false;
                    for (let i = 0; i < line.length; i++) {
                        const c = line[i];
                        if (c === '"') {
                            if (inQuotes && line[i + 1] === '"') {
                                cur += '"';
                                i++;
                            } else {
                                inQuotes = !inQuotes;
                            }
                        } else if (c === "," && !inQuotes) {
                            res.push(cur.trim());
                            cur = "";
                        } else {
                            cur += c;
                        }
                    }
                    res.push(cur.trim());
                    return res;
                };

                columns = parseCsvLine(lines[0]);
                totalRows = lines.length - 1;
                // Preview should show the first 4-5 rows, while totalRows and csvContent contain the full dataset
                const limit = Math.min(lines.length, 6);
                for (let i = 1; i < limit; i++) {
                    const vals = parseCsvLine(lines[i]);
                    const rowObj = {};
                    columns.forEach((col, idx) => {
                        rowObj[col] = vals[idx] !== undefined ? vals[idx] : "";
                    });
                    previewRows.push(rowObj);
                }
            }
        }

        console.log("[SERVER /api/prompt/generate] Parsed columns:", columns);
        console.log("[SERVER /api/prompt/generate] Final dataset returned to frontend:", {
            datasetName,
            filePath: result.filePath,
            totalRows: totalRows || (result.data?.profile?.totalRows || 0),
            totalColumns: columns.length || (result.data?.profile?.totalColumns || 0),
            previewRowsCount: previewRows.length
        });
        console.log("========================================================\n");

        const persisted = await datasetIngestionService.persistAnalyzedDataset({
            analysisData: result.data,
            datasetName,
            sourceType: "prompt",
            fileType: "CSV",
            fileSize: csvContent ? Buffer.byteLength(csvContent, "utf8") : 0,
            userId: extractOptionalUserId(req),
            projectId: extractProjectId(req),
            sourceFilePath: result.filePath,
            cleanupSourceFile: true
        });

        res.json({
            success: true,
            source: "prompt",
            prompt,
            datasetName,
            fileName: datasetName,
            datasetId: persisted.datasetId,
            collectionName: persisted.collectionName,
            persisted: persisted.persisted,
            indexes: persisted.indexesCreated,
            downloadUrl: persisted.datasetId ? `/api/datasets/${persisted.datasetId}/download` : `/uploads/${path.basename(result.filePath)}`,
            totalRows: totalRows || (result.data?.profile?.totalRows || 0),
            totalColumns: columns.length || (result.data?.profile?.totalColumns || 0),
            columns,
            previewRows: persisted.previewRows?.length ? persisted.previewRows : previewRows,
            csvContent,
            data: {
                ...(persisted.analysisResults || result.data),
                metadata: persisted.metadata,
                previewRows: persisted.previewRows?.length ? persisted.previewRows : previewRows,
                datasetId: persisted.datasetId,
                collectionName: persisted.collectionName,
                persisted: persisted.persisted,
                indexes: persisted.indexesCreated
            }
        });
    } catch (error) {
        console.error("[SERVER /api/prompt/generate] Error:", error);

        const errorStr = String(error.message || error || "");
        const isQuotaExhausted =
            errorStr.includes("429") ||
            errorStr.includes("RESOURCE_EXHAUSTED") ||
            errorStr.includes("quota") ||
            errorStr.includes("ResourceExhausted") ||
            errorStr.toLowerCase().includes("rate limit") ||
            errorStr.toLowerCase().includes("too many requests");

        if (isQuotaExhausted) {
            return res.status(429).json({
                success: false,
                code: "RESOURCE_EXHAUSTED",
                statusCode: 429,
                message: "AI dataset generation is temporarily unavailable because the configured Gemini API has reached its usage limit. Please try again later or use another API key.",
                rawError: errorStr
            });
        }

        res.status(500).json({ success: false, error: error.message, message: error.message });
    }
});

app.post("/api/prompt/chat", async (req, res) => {
    try {
        const { question, datasetId, collectionName, filePath, summary, history } = req.body;
        if (!question || !question.trim()) {
            return res.status(400).json({ success: false, error: "Question is required" });
        }

        const effectiveDatasetId = datasetId || summary?.datasetId || summary?.data?.datasetId || null;
        const effectiveCollection = collectionName || summary?.collectionName || summary?.data?.collectionName || null;

        const mergedSummary = {
            ...(summary || {}),
            ...(effectiveDatasetId ? { datasetId: effectiveDatasetId } : {}),
            ...(effectiveCollection ? { collectionName: effectiveCollection } : {})
        };

        // Query MongoDB instead of temporary uploaded file whenever datasetId/collectionName exists
        const effectiveFilePath = (effectiveDatasetId || effectiveCollection) ? "" : (filePath || "");

        const answer = await promptService.chatWithData(question, effectiveFilePath, mergedSummary, history);
        res.json({
            success: true,
            answer,
            queriedSource: (effectiveDatasetId || effectiveCollection) ? "mongodb" : "fallback",
            datasetId: effectiveDatasetId,
            collectionName: effectiveCollection
        });
    } catch (error) {
        console.error("Prompt chat error:", error);
        res.status(500).json({ success: false, error: error.message });
    }
});

// ============================================================
// GIT / GITHUB REPOSITORY CONNECTOR
// ============================================================

app.post("/api/git/scan", async (req, res) => {
    try {
        const { repoUrl, branch, token } = req.body;
        if (!repoUrl || !repoUrl.trim()) {
            return res.status(400).json({ success: false, error: "Repository URL or owner/repo is required" });
        }

        const parsed = gitService.parseGitHubRepo(repoUrl);
        if (!parsed) {
            return res.status(400).json({
                success: false,
                error: "Invalid GitHub format. Please use 'owner/repo' or 'https://github.com/owner/repo'"
            });
        }

        if (parsed.type === "raw" || parsed.type === "blob") {
            return res.json({
                success: true,
                owner: parsed.owner,
                repo: parsed.repo,
                branch: parsed.branch,
                isDirectFile: true,
                dataFiles: [{
                    path: parsed.filePath,
                    name: path.basename(parsed.filePath),
                    downloadUrl: parsed.rawUrl
                }]
            });
        }

        const result = await gitService.scanRepositoryFiles(parsed.owner, parsed.repo, branch, token);
        res.json({ success: true, ...result });
    } catch (error) {
        console.error("Git scan error:", error.message);
        res.status(500).json({ success: false, error: error.response?.data?.message || error.message });
    }
});

app.post("/api/git/analyze-file", async (req, res) => {
    try {
        const { downloadUrl, fileName, token } = req.body;
        if (!downloadUrl) {
            return res.status(400).json({ success: false, error: "downloadUrl is required" });
        }

        const result = await gitService.downloadAndAnalyze(downloadUrl, fileName, token);
        const persisted = await datasetIngestionService.persistAnalyzedDataset({
            analysisData: result.data,
            datasetName: result.file?.originalName || fileName || "git-dataset.csv",
            sourceType: "github",
            fileType: path.extname(fileName || "data.csv").replace(".", "").toUpperCase() || "CSV",
            fileSize: result.file?.size || 0,
            userId: extractOptionalUserId(req),
            projectId: extractProjectId(req),
            sourceFilePath: result.file?.path,
            cleanupSourceFile: true
        });
        res.json({
            ...result,
            datasetId: persisted.datasetId,
            collectionName: persisted.collectionName,
            persisted: persisted.persisted,
            indexes: persisted.indexesCreated,
            data: {
                ...(persisted.analysisResults || result.data),
                metadata: persisted.metadata,
                previewRows: persisted.previewRows,
                datasetId: persisted.datasetId,
                collectionName: persisted.collectionName,
                persisted: persisted.persisted,
                indexes: persisted.indexesCreated
            }
        });
    } catch (error) {
        console.error("Git file analysis error:", error.message);
        res.status(500).json({ success: false, error: error.message });
    }
});

app.post("/api/git/analyze-activity", async (req, res) => {
    try {
        const { repoUrl, token } = req.body;
        if (!repoUrl) {
            return res.status(400).json({ success: false, error: "repoUrl is required" });
        }

        const parsed = gitService.parseGitHubRepo(repoUrl);
        if (!parsed || !parsed.owner || !parsed.repo) {
            return res.status(400).json({ success: false, error: "Valid owner/repo required" });
        }

        const result = await gitService.ingestCommitActivity(parsed.owner, parsed.repo, token);
        const persisted = await datasetIngestionService.persistAnalyzedDataset({
            analysisData: result.data,
            datasetName: result.file?.originalName || `${parsed.repo}-commits.csv`,
            sourceType: "github",
            fileType: "CSV",
            fileSize: result.file?.size || 0,
            userId: extractOptionalUserId(req),
            projectId: extractProjectId(req),
            sourceFilePath: result.file?.path,
            cleanupSourceFile: true
        });
        res.json({
            ...result,
            datasetId: persisted.datasetId,
            collectionName: persisted.collectionName,
            persisted: persisted.persisted,
            indexes: persisted.indexesCreated,
            data: {
                ...(persisted.analysisResults || result.data),
                metadata: persisted.metadata,
                previewRows: persisted.previewRows,
                datasetId: persisted.datasetId,
                collectionName: persisted.collectionName,
                persisted: persisted.persisted,
                indexes: persisted.indexesCreated
            }
        });
    } catch (error) {
        console.error("Git activity analysis error:", error.message);
        res.status(500).json({ success: false, error: error.response?.data?.message || error.message });
    }
});

app.post("/api/git/analyze-raw", async (req, res) => {
    try {
        const { rawUrl, token } = req.body;
        if (!rawUrl) {
            return res.status(400).json({ success: false, error: "rawUrl is required" });
        }

        const parsedUrl = new URL(rawUrl);
        const allowedRawHosts = new Set([
            "raw.githubusercontent.com",
            "gist.githubusercontent.com",
            "gitlab.com",
            "bitbucket.org"
        ]);
        if (parsedUrl.protocol !== "https:" || !allowedRawHosts.has(parsedUrl.hostname.toLowerCase())) {
            return res.status(400).json({
                success: false,
                error: "Only HTTPS URLs from supported Git hosts (raw.githubusercontent.com, gist.githubusercontent.com, gitlab.com, bitbucket.org) are allowed."
            });
        }
        const fileName = path.basename(parsedUrl.pathname) || "git-raw-data.csv";
        const result = await gitService.downloadAndAnalyze(rawUrl, fileName, token);
        const persisted = await datasetIngestionService.persistAnalyzedDataset({
            analysisData: result.data,
            datasetName: result.file?.originalName || fileName,
            sourceType: "github",
            fileType: path.extname(fileName).replace(".", "").toUpperCase() || "CSV",
            fileSize: result.file?.size || 0,
            userId: extractOptionalUserId(req),
            projectId: extractProjectId(req),
            sourceFilePath: result.file?.path,
            cleanupSourceFile: true
        });
        res.json({
            ...result,
            datasetId: persisted.datasetId,
            collectionName: persisted.collectionName,
            persisted: persisted.persisted,
            indexes: persisted.indexesCreated,
            data: {
                ...(persisted.analysisResults || result.data),
                metadata: persisted.metadata,
                previewRows: persisted.previewRows,
                datasetId: persisted.datasetId,
                collectionName: persisted.collectionName,
                persisted: persisted.persisted,
                indexes: persisted.indexesCreated
            }
        });
    } catch (error) {
        console.error("Git raw analysis error:", error.message);
        res.status(500).json({ success: false, error: error.message });
    }
});

// ============================================================
// ANALYZE UPLOADED / EXISTING FILE
// ============================================================

app.post(
    "/api/analyze",
    async (
        req,
        res
    ) => {
        try {
            const {
                filePath
            } = req.body;

            if (!filePath) {
                return res
                    .status(400)
                    .json({
                        success:
                            false,

                        error:
                            "filePath is required"
                    });
            }

            const resolvedUploadDir = path.resolve(uploadDir);
            const absolutePath = path.resolve(
                path.isAbsolute(filePath)
                    ? filePath
                    : path.join(__dirname, "..", filePath)
            );

            if (
                !absolutePath.startsWith(resolvedUploadDir + path.sep) &&
                absolutePath !== resolvedUploadDir
            ) {
                return res
                    .status(403)
                    .json({
                        success: false,
                        error: "Access denied: filePath must be inside the uploads directory."
                    });
            }

            if (
                !fs.existsSync(
                    absolutePath
                )
            ) {
                return res
                    .status(404)
                    .json({
                        success:
                            false,

                        error:
                            "Dataset file not found"
                    });
            }

            console.log(
                "Starting Python analysis agent..."
            );

            const result =
                await runPythonAgent(
                    absolutePath
                );

            res.json({
                success: true,
                data: result
            });
        } catch (error) {
            console.error(
                "Analysis error:",
                error
            );

            res.status(500).json({
                success: false,
                error:
                    error.message
            });
        }
    }
);

// ============================================================
// FILE UPLOAD + ANALYSIS
// ============================================================

app.post(
    "/api/upload",
    upload.any(),
    async (
        req,
        res
    ) => {
        try {
            const uploadedFiles = req.files && req.files.length > 0
                ? req.files
                : (req.file ? [req.file] : []);

            if (!uploadedFiles || uploadedFiles.length === 0) {
                return res
                    .status(400)
                    .json({
                        success: false,
                        error: `No file uploaded. Please select at least one dataset (up to ${MAX_UPLOAD_FILES} files).`
                    });
            }

            if (uploadedFiles.length > MAX_UPLOAD_FILES) {
                for (const f of uploadedFiles) {
                    try {
                        if (fs.existsSync(f.path)) fs.unlinkSync(f.path);
                    } catch (e) {}
                }
                return res.status(400).json({
                    success: false,
                    error: `Maximum ${MAX_UPLOAD_FILES} files allowed.`
                });
            }

            console.log(
                `[Batch Upload] Received ${uploadedFiles.length} file(s) for analysis.`
            );

            const analyzedDatasets = [];

            for (let i = 0; i < uploadedFiles.length; i++) {
                const currentFile = uploadedFiles[i];
                console.log(
                    `[Batch Upload] Analyzing dataset ${i + 1}/${uploadedFiles.length}: ${currentFile.originalname}`
                );

                try {
                    const analysis = await runPythonAgent(currentFile.path);
                    const ext = path.extname(currentFile.originalname || "").replace(".", "").toUpperCase() || "CSV";
                    const persisted = await datasetIngestionService.persistAnalyzedDataset({
                        analysisData: analysis,
                        datasetName: currentFile.originalname,
                        sourceType: "upload",
                        fileType: ext,
                        fileSize: currentFile.size,
                        userId: extractOptionalUserId(req),
                        projectId: extractProjectId(req),
                        sourceFilePath: currentFile.path,
                        cleanupSourceFile: true
                    });

                    analyzedDatasets.push({
                        id: persisted.datasetId || `dataset-${Date.now()}-${i}`,
                        datasetId: persisted.datasetId,
                        collectionName: persisted.collectionName,
                        persisted: persisted.persisted,
                        indexes: persisted.indexesCreated,
                        projectId: persisted.projectId,
                        userId: persisted.userId,
                        uploadTimestamp: persisted.uploadTimestamp,
                        fileName: currentFile.originalname,
                        originalName: currentFile.originalname,
                        filename: currentFile.filename,
                        size: currentFile.size,
                        mimetype: currentFile.mimetype,
                        success: true,
                        previewRows: persisted.previewRows,
                        metadata: persisted.metadata,
                        data: {
                            ...(persisted.analysisResults || analysis?.data || analysis),
                            metadata: persisted.metadata,
                            previewRows: persisted.previewRows,
                            datasetId: persisted.datasetId,
                            collectionName: persisted.collectionName,
                            persisted: persisted.persisted,
                            indexes: persisted.indexesCreated
                        }
                    });
                } catch (analysisErr) {
                    console.error(
                        `[Batch Upload] Analysis failed for ${currentFile.originalname}:`,
                        analysisErr.message
                    );
                    analyzedDatasets.push({
                        id: `dataset-${Date.now()}-${i}`,
                        fileName: currentFile.originalname,
                        originalName: currentFile.originalname,
                        filename: currentFile.filename,
                        path: currentFile.path,
                        size: currentFile.size,
                        mimetype: currentFile.mimetype,
                        success: false,
                        error: analysisErr.message
                    });
                }
            }

            const successful = analyzedDatasets.filter(d => d.success);

            if (successful.length === 0) {
                return res.status(500).json({
                    success: false,
                    error: "Failed to analyze any of the uploaded datasets.",
                    datasets: analyzedDatasets
                });
            }

            res.json({
                success: true,
                message: `${successful.length} of ${analyzedDatasets.length} dataset(s) uploaded, analyzed, and persisted in MongoDB`,
                count: successful.length,
                total: analyzedDatasets.length,
                datasets: analyzedDatasets,
                datasetId: successful[0].datasetId,
                collectionName: successful[0].collectionName,
                persisted: successful[0].persisted,
                indexes: successful[0].indexes,
                // Backward-compatible primary dataset
                file: {
                    originalName: successful[0].originalName,
                    filename: successful[0].filename,
                    size: successful[0].size,
                    mimetype: successful[0].mimetype
                },
                data: {
                    ...(successful[0].data || {})
                }
            });
        } catch (error) {
            console.error("Upload/analysis batch error:", error);

            if (req.files && Array.isArray(req.files)) {
                for (const f of req.files) {
                    try {
                        if (fs.existsSync(f.path)) fs.unlinkSync(f.path);
                    } catch (e) {}
                }
            }

            res.status(500).json({
                success: false,
                error: error.message || "Failed to process upload batch."
            });
        }
    }
);

// ============================================================
// PERSISTED DATASETS (MONGODB LIFECYCLE & RETRIEVAL)
// ============================================================

app.get("/api/datasets", async (req, res) => {
    try {
        const userId = extractOptionalUserId(req);
        const projectId = req.query.projectId || null;
        const datasets = await datasetIngestionService.listPersistedDatasets({
            userId,
            projectId,
            limit: Number(req.query.limit || 50)
        });
        res.json({ success: true, count: datasets.length, datasets });
    } catch (error) {
        console.error("List persisted datasets error:", error);
        res.status(500).json({ success: false, error: error.message });
    }
});

app.get("/api/datasets/:datasetId", async (req, res) => {
    try {
        const doc = await datasetIngestionService.getPersistedDataset(req.params.datasetId);
        if (!doc) {
            return res.status(404).json({ success: false, error: "Dataset not found in MongoDB." });
        }
        res.json({ success: true, dataset: doc });
    } catch (error) {
        res.status(500).json({ success: false, error: error.message });
    }
});

app.get("/api/datasets/:datasetId/records", async (req, res) => {
    try {
        const limit = Math.min(50000, Number(req.query.limit || 1000));
        const skip = Math.max(0, Number(req.query.skip || 0));
        const useOriginal = req.query.original === "true";
        const records = await datasetIngestionService.getDatasetRecords(req.params.datasetId, {
            limit,
            skip,
            useOriginal
        });
        res.json({ success: true, count: records.length, records });
    } catch (error) {
        res.status(500).json({ success: false, error: error.message });
    }
});

app.get("/api/datasets/:datasetId/download", async (req, res) => {
    try {
        const exported = await datasetIngestionService.exportDatasetAsCsv(req.params.datasetId);
        if (!exported) {
            return res.status(404).json({ success: false, error: "Dataset not found." });
        }
        const safeDownloadName = String(exported.filename || "dataset_cleaned.csv")
            .replace(/[\r\n"\\\/]/g, "_")
            .slice(0, 120);
        res.setHeader("Content-Type", "text/csv; charset=utf-8");
        res.setHeader("Content-Disposition", `attachment; filename="${safeDownloadName}"`);
        res.send(exported.csv);
    } catch (error) {
        res.status(500).json({ success: false, error: error.message });
    }
});

app.delete("/api/datasets/:datasetId", async (req, res) => {
    try {
        const deleted = await datasetIngestionService.deletePersistedDataset(req.params.datasetId);
        if (!deleted) {
            return res.status(404).json({ success: false, error: "Dataset not found." });
        }
        res.json({ success: true, message: "Persisted dataset and MongoDB collection removed." });
    } catch (error) {
        res.status(500).json({ success: false, error: error.message });
    }
});

// ============================================================
// 404 HANDLER
// ============================================================

app.use(
    (
        req,
        res
    ) => {
        res.status(404).json({
            success: false,

            error:
                `Cannot ${req.method} ${req.originalUrl}`
        });
    }
);

// ============================================================
// GLOBAL ERROR HANDLER
// ============================================================

app.use(
    (
        error,
        req,
        res,
        next
    ) => {
        console.error(
            "Global server error:",
            error
        );

        if (
            error instanceof
            multer.MulterError
        ) {
            if (req.files && Array.isArray(req.files)) {
                for (const f of req.files) {
                    try {
                        if (fs.existsSync(f.path)) fs.unlinkSync(f.path);
                    } catch (e) {}
                }
            }

            const message =
                error.code === "LIMIT_FILE_COUNT"
                    ? `Maximum ${MAX_UPLOAD_FILES} files allowed.`
                    : `Upload error: ${error.message}`;

            return res
                .status(400)
                .json({
                    success:
                        false,

                    error: message
                });
        }

        res.status(500).json({
            success: false,

            error:
                error.message ||
                "Internal server error"
        });
    }
);

// ============================================================
// START SERVER
// ============================================================

async function startServer() {
    await connectMongoDB();

    const server = app.listen(
        PORT,
        () => {
            console.log("");
            console.log(
                "================================="
            );
            console.log(
                "       DATALYZE BACKEND"
            );
            console.log(
                "================================="
            );
            console.log(
                `Server: http://localhost:${PORT}`
            );
            console.log(
                `Health: http://localhost:${PORT}/api/health`
            );
            console.log(
                `MongoDB: ${
                    mongoose.connection
                        .name ||
                    "unknown"
                }`
            );
            console.log(
                `Dev Seed: ${
                    ENABLE_DEV_SEED
                        ? "ENABLED"
                        : "DISABLED"
                }`
            );
            console.log(
                "================================="
            );
            console.log("");
        }
    );
    return server;
}

if (require.main === module) {
    startServer();
}

module.exports = { app, startServer, connectMongoDB };