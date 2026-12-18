const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const mongoose = require("mongoose");

const REGISTRY_COLLECTION = "ingested_datasets";
let registryIndexesEnsured = false;

function getDb() {
    if (mongoose.connection.readyState !== 1 || !mongoose.connection.db) {
        return null;
    }
    return mongoose.connection.db;
}

async function ensureRegistryIndexes(db) {
    if (registryIndexesEnsured || !db) return;
    try {
        const reg = db.collection(REGISTRY_COLLECTION);
        await Promise.all([
            reg.createIndex({ datasetId: 1 }, { unique: true }),
            reg.createIndex({ userId: 1, uploadTimestamp: -1 }),
            reg.createIndex({ projectId: 1, uploadTimestamp: -1 }),
            reg.createIndex({ collectionName: 1 })
        ]);
        registryIndexesEnsured = true;
    } catch (err) {
        console.warn("[DatasetIngestion] Registry index warning:", err.message);
    }
}

function buildCollectionName(datasetName) {
    const base = path
        .basename(datasetName || "dataset", path.extname(datasetName || ""))
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "_")
        .replace(/^_+|_+$/g, "")
        .slice(0, 28) || "dataset";
    const shortHash = crypto.randomBytes(3).toString("hex");
    return `ds_${base}_${Date.now()}_${shortHash}`;
}

/**
 * Persists an analyzed dataset (original + cleaned rows, metadata, analysis results,
 * automatic indexes) into a dedicated MongoDB collection and registers it in ingested_datasets.
 */
async function persistAnalyzedDataset({
    analysisData,
    datasetName,
    sourceType = "upload",
    fileType = "CSV",
    fileSize = 0,
    userId = null,
    projectId = "datalyze-default",
    sourceFilePath = null,
    cleanupSourceFile = false
}) {
    const db = getDb();
    const rawData = analysisData?.data || analysisData || {};
    const bundlePath = rawData.ingestion_bundle_path;

    let originalRecords = [];
    let cleanedRecords = [];
    let metadata = rawData.metadata || null;

    // 1. Read prepared cleaning bundle if produced by Python AI agents
    if (bundlePath && fs.existsSync(bundlePath)) {
        try {
            const rawJson = fs.readFileSync(bundlePath, "utf8");
            const bundle = JSON.parse(rawJson);
            originalRecords = Array.isArray(bundle.original_records) ? bundle.original_records : [];
            cleanedRecords = Array.isArray(bundle.cleaned_records) ? bundle.cleaned_records : [];
            if (bundle.metadata) {
                metadata = bundle.metadata;
            }
        } catch (err) {
            console.warn("[DatasetIngestion] Failed reading bundle:", err.message);
        } finally {
            try {
                fs.unlinkSync(bundlePath);
            } catch (e) {}
        }
    }

    // Fallback to previewRows / visualization_data if bundle wasn't present
    if (cleanedRecords.length === 0) {
        const fallbackRows =
            rawData.previewRows ||
            rawData.results?.visualization_data?.data ||
            [];
        if (Array.isArray(fallbackRows) && fallbackRows.length > 0) {
            originalRecords = fallbackRows;
            cleanedRecords = fallbackRows;
        }
    }

    // Clean internal bundle path from analysisResults returned to client / stored
    const cleanAnalysisResults = {
        profile: rawData.profile || {},
        analysis_plan: rawData.analysis_plan || {},
        results: rawData.results || {},
        insights: rawData.insights || {}
    };

    if (!db) {
        console.warn("[DatasetIngestion] MongoDB not connected; skipping persistence.");
        return {
            persisted: false,
            datasetId: null,
            collectionName: null,
            indexesCreated: [],
            metadata,
            previewRows: cleanedRecords.slice(0, 50),
            analysisResults: cleanAnalysisResults
        };
    }

    await ensureRegistryIndexes(db);

    const datasetId = `ds_${Date.now()}_${crypto.randomBytes(4).toString("hex")}`;
    const collectionName = buildCollectionName(datasetName);
    const uploadTimestamp = new Date();
    const dataColl = db.collection(collectionName);

    // 2. Insert original + cleaned documents into dedicated per-dataset MongoDB collection
    const maxLen = Math.max(originalRecords.length, cleanedRecords.length);
    const docs = [];
    for (let i = 0; i < maxLen; i++) {
        docs.push({
            datasetId,
            rowIndex: i,
            original: i < originalRecords.length ? originalRecords[i] : null,
            cleaned: i < cleanedRecords.length ? cleanedRecords[i] : null,
            uploadTimestamp
        });
    }

    const BATCH_SIZE = 1000;
    for (let i = 0; i < docs.length; i += BATCH_SIZE) {
        const chunk = docs.slice(i, i + BATCH_SIZE);
        await dataColl.insertMany(chunk, { ordered: false });
    }

    // 3. Automatically create indexes on rowIndex, datasetId, and frequently queried cleaned fields
    const indexesCreated = [];
    try {
        await dataColl.createIndex({ rowIndex: 1 });
        indexesCreated.push("rowIndex");

        const recommendedFields = Array.isArray(metadata?.recommended_indexes)
            ? metadata.recommended_indexes
            : [];

        for (const field of recommendedFields) {
            if (!field || typeof field !== "string") continue;
            const safeField = field.replace(/\./g, "_").replace(/^\$/, "_");
            try {
                await dataColl.createIndex({ [`cleaned.${safeField}`]: 1 });
                indexesCreated.push(`cleaned.${safeField}`);
            } catch (idxErr) {
                console.warn(`[DatasetIngestion] Index skip (${safeField}):`, idxErr.message);
            }
        }
    } catch (idxErr) {
        console.warn("[DatasetIngestion] Index generation warning:", idxErr.message);
    }

    // 4. Persist dataset registry & metadata document
    const profile = cleanAnalysisResults.profile || {};
    const rowCount = metadata?.total_rows_original ?? profile.rows ?? docs.length;
    const cleanedRowCount = metadata?.total_rows_cleaned ?? docs.length;
    const columnCount = metadata?.total_columns ?? profile.columns ?? 0;

    const registryDoc = {
        datasetId,
        datasetName: datasetName || "Untitled Dataset",
        collectionName,
        projectId: projectId || "datalyze-default",
        userId: userId || "anonymous",
        sourceType,
        fileType: (fileType || "CSV").toUpperCase(),
        fileSize: Number(fileSize || 0),
        uploadTimestamp,
        rowCount,
        cleanedRowCount,
        columnCount,
        metadata: metadata || {
            numeric_columns: profile.numeric_columns || [],
            text_columns: profile.categorical_columns || [],
            date_columns: [],
            boolean_columns: [],
            column_names: profile.column_names || []
        },
        analysisResults: cleanAnalysisResults,
        previewRows: cleanedRecords.slice(0, 50),
        indexes: indexesCreated
    };

    await db.collection(REGISTRY_COLLECTION).insertOne(registryDoc);

    // 5. Remove temporary uploaded file once safely stored in MongoDB
    if (cleanupSourceFile && sourceFilePath && fs.existsSync(sourceFilePath)) {
        try {
            fs.unlinkSync(sourceFilePath);
            console.log(`[DatasetIngestion] Removed temporary upload file: ${path.basename(sourceFilePath)}`);
        } catch (unlinkErr) {
            console.warn("[DatasetIngestion] Could not delete temp file:", unlinkErr.message);
        }
    }

    console.log(
        `[DatasetIngestion] Persisted '${datasetName}' -> collection '${collectionName}' ` +
        `(${docs.length} rows, ${indexesCreated.length} indexes created)`
    );

    return {
        persisted: true,
        datasetId,
        collectionName,
        projectId: registryDoc.projectId,
        userId: registryDoc.userId,
        uploadTimestamp: uploadTimestamp.toISOString(),
        indexesCreated,
        metadata: registryDoc.metadata,
        previewRows: registryDoc.previewRows,
        analysisResults: cleanAnalysisResults
    };
}

/**
 * Lists persisted datasets from MongoDB registry.
 */
async function listPersistedDatasets({ userId = null, projectId = null, limit = 50 } = {}) {
    const db = getDb();
    if (!db) return [];

    const query = {};
    if (projectId) query.projectId = projectId;
    if (userId) {
        query.$or = [{ userId }, { userId: "anonymous" }, { userId: "demo" }];
    }

    const docs = await db
        .collection(REGISTRY_COLLECTION)
        .find(query, {
            projection: {
                _id: 0,
                datasetId: 1,
                datasetName: 1,
                collectionName: 1,
                projectId: 1,
                userId: 1,
                sourceType: 1,
                fileType: 1,
                fileSize: 1,
                uploadTimestamp: 1,
                rowCount: 1,
                cleanedRowCount: 1,
                columnCount: 1,
                metadata: 1,
                analysisResults: 1,
                previewRows: 1,
                indexes: 1
            }
        })
        .sort({ uploadTimestamp: -1 })
        .limit(limit)
        .toArray();

    return docs;
}

/**
 * Retrieves a single dataset's registry entry by datasetId.
 */
async function getPersistedDataset(datasetId) {
    const db = getDb();
    if (!db || !datasetId) return null;
    return db.collection(REGISTRY_COLLECTION).findOne(
        { datasetId },
        { projection: { _id: 0 } }
    );
}

/**
 * Queries cleaned (or original) records from a dataset's MongoDB collection.
 */
async function getDatasetRecords(datasetId, { limit = 1000, skip = 0, useOriginal = false } = {}) {
    const db = getDb();
    if (!db || !datasetId) return [];

    const meta = await getPersistedDataset(datasetId);
    if (!meta || !meta.collectionName) return [];

    const fieldKey = useOriginal ? "original" : "cleaned";
    const docs = await db
        .collection(meta.collectionName)
        .find({ [fieldKey]: { $ne: null } }, { projection: { _id: 0, [fieldKey]: 1 } })
        .sort({ rowIndex: 1 })
        .skip(skip)
        .limit(limit)
        .toArray();

    return docs.map((d) => d[fieldKey]).filter(Boolean);
}

/**
 * Builds a CSV string directly from MongoDB cleaned records for download.
 */
async function exportDatasetAsCsv(datasetId) {
    const meta = await getPersistedDataset(datasetId);
    if (!meta) return null;

    const rows = await getDatasetRecords(datasetId, { limit: 50000 });
    const cols = meta.metadata?.column_names || (rows.length > 0 ? Object.keys(rows[0]) : []);
    if (!cols.length) return { filename: meta.datasetName, csv: "" };

    const escapeCsv = (val) => `"${String(val ?? "").replace(/"/g, '""')}"`;
    const lines = [cols.map(escapeCsv).join(",")];
    for (const r of rows) {
        lines.push(cols.map((c) => escapeCsv(r[c])).join(","));
    }
    return {
        filename: meta.datasetName.replace(/\.[^/.]+$/, "") + "_cleaned.csv",
        csv: lines.join("\n")
    };
}

/**
 * Deletes a persisted dataset's dedicated collection and registry document.
 */
async function deletePersistedDataset(datasetId) {
    const db = getDb();
    if (!db || !datasetId) return false;

    const meta = await getPersistedDataset(datasetId);
    if (!meta) return false;

    if (meta.collectionName) {
        try {
            await db.collection(meta.collectionName).drop();
        } catch (err) {
            if (!String(err.message || "").includes("ns not found")) {
                console.warn("[DatasetIngestion] Collection drop warning:", err.message);
            }
        }
    }

    await db.collection(REGISTRY_COLLECTION).deleteOne({ datasetId });
    return true;
}

module.exports = {
    persistAnalyzedDataset,
    listPersistedDatasets,
    getPersistedDataset,
    getDatasetRecords,
    exportDatasetAsCsv,
    deletePersistedDataset
};
