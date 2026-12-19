import test from "node:test";
import assert from "node:assert/strict";
import {
  analyzeLlmTrends,
  deleteLlmConversation,
  explainLlmChart,
  generateLlmRecommendations,
  generateLlmReport,
  getLlmConversation,
  getLlmObservability,
  getLlmProviders,
  listLlmConversations,
  listLlmPrompts,
  parseSseBuffer,
  sendLlmChat,
  streamLlmChat,
  summarizeLlmDataset,
  updateLlmConfig,
} from "../src/components/llm/llmApi.js";

test("llmApi exposes all Phase 4 client methods and parses incremental SSE frames", () => {
  const fns = [
    getLlmProviders,
    updateLlmConfig,
    listLlmPrompts,
    getLlmObservability,
    listLlmConversations,
    getLlmConversation,
    deleteLlmConversation,
    summarizeLlmDataset,
    explainLlmChart,
    generateLlmReport,
    analyzeLlmTrends,
    generateLlmRecommendations,
    sendLlmChat,
    streamLlmChat,
  ];
  for (const fn of fns) {
    assert.equal(typeof fn, "function");
  }

  const chunk1 = 'data: {"type":"meta","provider":"ollama"}\n\ndata: {"type":"delta","text":"Hello "}';
  const parsed1 = parseSseBuffer(chunk1);
  assert.equal(parsed1.events.length, 1);
  assert.equal(parsed1.events[0].type, "meta");
  assert.equal(parsed1.remainder, 'data: {"type":"delta","text":"Hello "}');

  const parsed2 = parseSseBuffer(`${parsed1.remainder}\n\ndata: {"type":"done","answer":"Hello world"}\n\n`);
  assert.equal(parsed2.events.length, 2);
  assert.equal(parsed2.events[0].text, "Hello ");
  assert.equal(parsed2.events[1].type, "done");
  assert.equal(parsed2.remainder, "");
});

test("streamLlmChat invokes onMeta, onDelta, and onDone callbacks over ReadableStream", async () => {
  const encoder = new TextEncoder();
  const frames = [
    encoder.encode('data: {"type":"meta","provider":"grounded_analyst","model":"llama3"}\n\n'),
    encoder.encode('data: {"type":"delta","text":"Revenue rose "}\n\n'),
    encoder.encode('data: {"type":"delta","text":"by 18%."}\n\n'),
    encoder.encode('data: {"type":"done","answer":"Revenue rose by 18%."}\n\n'),
  ];

  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => ({
    ok: true,
    status: 200,
    body: new ReadableStream({
      start(controller) {
        for (const frame of frames) controller.enqueue(frame);
        controller.close();
      },
    }),
  });

  try {
    let metaSeen = null;
    let deltaText = "";
    let doneSeen = null;
    await streamLlmChat(
      { question: "Why did revenue change?" },
      {
        onMeta: (m) => { metaSeen = m; },
        onDelta: (d) => { deltaText += d; },
        onDone: (done) => { doneSeen = done; },
      }
    );
    assert.equal(metaSeen.provider, "grounded_analyst");
    assert.equal(deltaText, "Revenue rose by 18%.");
    assert.equal(doneSeen.answer, "Revenue rose by 18%.");
  } finally {
    globalThis.fetch = originalFetch;
  }
});
