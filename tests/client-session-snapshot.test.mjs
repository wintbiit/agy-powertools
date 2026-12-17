import test from 'node:test';
import assert from 'node:assert/strict';
import { clientSnapshotFingerprint, isRemoteConversationId, parseClientSessionSnapshot } from '../lib/client-session-snapshot.mjs';

test('isRemoteConversationId validates rc~<envId>~<remoteCascadeId> and rejects unsafe or local IDs', () => {
  assert.equal(isRemoteConversationId('rc~wintbit-starlit-aurora~abc-123_def'), true);
  assert.equal(isRemoteConversationId('rc~env1~cascade1'), true);
  assert.equal(isRemoteConversationId('conv-local-123'), false);
  assert.equal(isRemoteConversationId('rc~onlyone'), false);
  assert.equal(isRemoteConversationId('rc~~empty'), false);
  assert.equal(isRemoteConversationId('rc~env~../escape'), false);
  assert.equal(isRemoteConversationId('rc~env~a/b'), false);
  assert.equal(isRemoteConversationId('rc~env~a b'), false);
});

test('parseClientSessionSnapshot normalizes a sliced 3128-step rc~ session with full context breakdown, model usage, TTFT, TPS, and turn timing', () => {
  const convId = 'rc~wintbit-starlit-aurora~cascade-3128';
  const baseMs = Date.parse('2026-12-17T06:00:00.000Z');
  const snapshot = {
    conversationId: convId,
    status: 1,
    totalStepCount: 3128,
    sliceStartIndex: 3069,
    contextWindowUsage: {
      estimatedTokensUsed: 136212,
      maxContextTokens: 512000,
      estimatedAfterCompaction: 18500,
      tokenGroups: [
        { label: 'System Prompt', numTokens: 12000 },
        { label: 'Tools', numTokens: 18000 },
        { label: 'Rules', numTokens: 2500 },
        { label: 'Skills', numTokens: 1500 },
        { label: 'Subagents', numTokens: 900 },
        { label: 'Plugins', numTokens: 600 },
        { label: 'Mcp Tools', numTokens: 4500 },
        { label: 'Chat Messages', numTokens: 96212 }
      ]
    },
    turns: [
      { startStepIndex: 0, revision: 1, startTimeMs: baseMs - 600000 },
      { startStepIndex: 3060, revision: 2, startTimeMs: baseMs - 20000 },
      { startStepIndex: 3120, revision: 3, startTimeMs: baseMs }
    ],
    generatorMetadatas: [
      {
        stepIndices: [3122, 3125],
        executionId: 'exec-3125',
        plannerModelName: 'gemini-4-neon-xhigh',
        planModel: 1535
      }
    ],
    steps: [
      {
        stepIndex: 3075,
        case: 'plannerResponse',
        status: 3,
        hasResponse: true,
        metadata: {
          generatorModel: 1535,
          createdMs: baseMs - 19000,
          viewableMs: baseMs - 17500,
          finishedMs: baseMs - 15500,
          completedMs: baseMs - 15500,
          modelUsage: {
            model: 1535,
            apiProvider: 24,
            inputTokens: 10000,
            cacheReadTokens: 110000,
            outputTokens: 200,
            thinkingOutputTokens: 80,
            responseOutputTokens: 120,
            cacheWriteTokens: 0
          }
        }
      },
      {
        stepIndex: 3120,
        case: 'userInput',
        status: 3,
        promptTitle: 'Check remote session telemetry',
        metadata: { createdMs: baseMs }
      },
      {
        stepIndex: 3122,
        case: 'plannerResponse',
        status: 3,
        toolCallCount: 1,
        metadata: {
          generatorModel: 1535,
          createdMs: baseMs + 100,
          viewableMs: baseMs + 1100,
          finishedMs: baseMs + 3100,
          completedMs: baseMs + 3100,
          modelUsage: {
            model: 1535,
            apiProvider: 24,
            inputTokens: 6000,
            cacheReadTokens: 124000,
            outputTokens: 300,
            thinkingOutputTokens: 100,
            responseOutputTokens: 200,
            cacheWriteTokens: 500
          }
        }
      },
      {
        stepIndex: 3123,
        case: 'runCommand',
        status: 3,
        metadata: {
          toolName: 'run_command',
          toolCallId: 'call-1',
          startedMs: baseMs + 3200,
          completedMs: baseMs + 4200
        }
      },
      {
        stepIndex: 3125,
        case: 'plannerResponse',
        status: 3,
        hasResponse: true,
        metadata: {
          generatorModel: 1535,
          createdMs: baseMs + 4300,
          viewableMs: baseMs + 5300,
          finishedMs: baseMs + 7300,
          completedMs: baseMs + 7300,
          modelUsage: {
            model: 1535,
            apiProvider: 24,
            inputTokens: 4212,
            cacheReadTokens: 132000,
            outputTokens: 400,
            thinkingOutputTokens: 120,
            responseOutputTokens: 280,
            cacheWriteTokens: 0
          }
        }
      }
    ]
  };

  const parsed = parseClientSessionSnapshot(convId, snapshot, { now: baseMs + 8000 });
  assert.equal(parsed.conversationId, convId);
  assert.equal(parsed.modelName, 'Gemini 4 Neon (XHigh)');
  assert.equal(parsed.contextWindow.usedTokens, 136212);
  assert.equal(parsed.contextWindow.maxTokens, 512000);
  assert.equal(parsed.contextWindow.usedPercent, 26.6);
  const mcpCat = parsed.contextWindow.categories.find(c => c.label === 'MCP Tools');
  assert.ok(mcpCat && mcpCat.tokens === 4500, 'Mcp Tools should normalize to MCP Tools');
  assert.ok(parsed.contextWindow.categories.some(c => c.key === 'free' && c.tokens === 512000 - 136212));

  assert.equal(parsed.telemetry.turnCount, 3);
  assert.equal(parsed.telemetry.stepCount, 3128);
  assert.equal(parsed.telemetry.requestCount, 3);
  assert.equal(parsed.telemetry.inputTokens, 20212);
  assert.equal(parsed.telemetry.cacheReadTokens, 366000);
  assert.equal(parsed.telemetry.outputTokens, 900);
  assert.equal(parsed.telemetry.thinkingTokens, 300);
  assert.equal(parsed.telemetry.totalTokens, 387112);
  assert.equal(parsed.telemetry.cacheHitPercent, 94.8);
  assert.equal(parsed.telemetry.lastTtftMs, 1000);
  assert.equal(parsed.telemetry.avgTtftMs, 1167);
  assert.equal(parsed.telemetry.tps, 150);
  assert.equal(parsed.telemetry.latestTps, 200);
  assert.equal(parsed.telemetry.peakTps, 200);
  assert.equal(parsed.telemetry.toolCount, 1);

  assert.equal(parsed.turns.length, 2, 'off-slice turn #1 excluded while loaded turns #2 and #3 remain');
  assert.equal(parsed.turns[0].turnNumber, 2);
  assert.equal(parsed.turns[0].tps, 100);
  assert.equal(parsed.turns[1].turnNumber, 3);
  assert.equal(parsed.turns[1].shortModel, 'Neon');
  assert.equal(parsed.turns[1].durationMs, 7300);
  assert.equal(parsed.turns[1].tps, 175);
  assert.equal(parsed.turns[1].status, 'complete');
  assert.ok(clientSnapshotFingerprint(snapshot).length === 64);
});

test('parseClientSessionSnapshot handles unknown model enums via plannerConfig, context-only snapshots, and empty inputs', () => {
  const ctxOnly = parseClientSessionSnapshot('rc~env~2', {
    conversationId: 'rc~env~2',
    status: 1,
    contextWindowUsage: {
      estimatedTokensUsed: 32000,
      maxContextTokens: 256000,
      tokenGroups: [{ label: 'Chat Messages', numTokens: 32000 }]
    },
    generatorMetadatas: [{ stepIndices: [0], plannerModelName: 'gemini-5-future-xhigh', planModel: 9999 }],
    turns: [{ startStepIndex: 0, startTimeMs: 1_700_000_000_000 }],
    steps: []
  });
  assert.equal(ctxOnly.modelName, 'gemini-5-future-xhigh');
  assert.equal(ctxOnly.contextWindow.usedTokens, 32000);
  assert.equal(ctxOnly.contextWindow.usedPercent, 12.5);
  assert.equal(ctxOnly.telemetry.requestCount, 0);
  assert.equal(ctxOnly.turns.length, 1);

  const empty = parseClientSessionSnapshot('rc~env~empty', null);
  assert.equal(empty.conversationId, 'rc~env~empty');
  assert.equal(empty.turns.length, 0);
  assert.equal(clientSnapshotFingerprint(null), '');
});
