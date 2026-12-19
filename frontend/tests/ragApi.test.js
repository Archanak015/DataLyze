import test from "node:test";
import assert from "node:assert/strict";
import {
  analyzeRagIntelligence,
  buildFolderTree,
  chatWithRagDocuments,
  compareRagDocuments,
  createRagCollection,
  deleteRagCollection,
  deleteRagDocument,
  findSimilarRagDocuments,
  getRagDocument,
  getRagDocumentPreviewUrl,
  getRagEmbeddingsCatalog,
  getRagJobStatus,
  getRagObservability,
  listRagCollections,
  listRagDocuments,
  listRagSearchHistory,
  listRagVectorDbs,
  reindexRagVectorDb,
  searchRagDocuments,
  toggleRagFavorite,
  updateRagDocument,
  updateRagEmbeddingsConfig,
  uploadRagDocuments,
} from "../src/components/rag/ragApi.js";

test("ragApi exposes all Phase 6 Document Intelligence methods and builds preview URLs", () => {
  const fns = [
    uploadRagDocuments,
    getRagJobStatus,
    listRagDocuments,
    getRagDocument,
    deleteRagDocument,
    updateRagDocument,
    toggleRagFavorite,
    findSimilarRagDocuments,
    analyzeRagIntelligence,
    searchRagDocuments,
    chatWithRagDocuments,
    compareRagDocuments,
    listRagCollections,
    createRagCollection,
    deleteRagCollection,
    getRagEmbeddingsCatalog,
    updateRagEmbeddingsConfig,
    listRagVectorDbs,
    reindexRagVectorDb,
    listRagSearchHistory,
    getRagObservability,
  ];
  for (const fn of fns) {
    assert.equal(typeof fn, "function");
  }

  assert.equal(
    getRagDocumentPreviewUrl("doc/123"),
    "http://localhost:5000/api/rag/documents/doc%2F123/preview"
  );
});

test("buildFolderTree organizes relative paths into nested folder hierarchy", () => {
  const tree = buildFolderTree([
    { doc_id: "1", doc_name: "q2.pdf", relative_path: "finance/2026/q2.pdf" },
    { doc_id: "2", doc_name: "paper.docx", relative_path: "research/paper.docx" },
    { doc_id: "3", doc_name: "readme.md", relative_path: "readme.md" },
  ]);

  assert.equal(tree.files.length, 1);
  assert.equal(tree.folders.finance.folders["2026"].files[0].doc_name, "q2.pdf");
  assert.equal(tree.folders.research.files[0].doc_name, "paper.docx");
});
