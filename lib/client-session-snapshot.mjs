import { createHash } from 'node:crypto';
import { contextGenerations, contextSnapshot, modelContexts, priorContextCapacity, shortModelName } from './context.mjs';
import { KNOWN_MODEL_ENUMS } from './database.mjs';
import { requestEvents } from './analytics.mjs';
import { classifyModelRouting, isBufferedTailFlush, modelIdentity, summarizeRequestSpeed, summarizeResponseModels, summarizeTtftValues } from './dashboard.mjs';
import { readProgress, resolveTurnExecution } from './progress.mjs';

const REMOTE_CONVERSATION_ID_RE = /^rc~[a-zA-Z0-9_-]{1,128}~[a-zA-Z0-9_-]{1,128}$/;

export function isRemoteConversationId(id) {
  return typeof id === 'string' && REMOTE_CONVERSATION_ID_RE.test(id);
}

export function clientSnapshotFingerprint(snapshot) {
  if (!snapshot || typeof snapshot !== 'object') return '';
  try {
    return createHash('sha256').update(JSON.stringify(snapshot)).digest('hex');
  } catch {
    return '';
  }
}

const number = value => {
  const n = Number(value);
  return Number.isFinite(n) && n > 0 ? n : 0;
};

const nonNegInt = value => {
  if (value == null || value === '') return null;
  const n = Number(value);
  return Number.isFinite(n) && n >= 0 ? Math.trunc(n) : null;
};

const finiteMs = value => {
  if (value == null || value === '') return null;
  const n = Number(value);
  return Number.isFinite(n) && n > 0 ? n : null;
};

const iso = ms => (Number.isFinite(ms) ? new Date(ms).toISOString() : null);
const elapsed = (start, end) => (Number.isFinite(start) && Number.isFinite(end) && end >= start ? end - start : null);
const positiveElapsed = (start, end) => (Number.isFinite(start) && Number.isFinite(end) && end > start ? end - start : null);

const CATEGORY_LABEL_ALIASES = new Map([
  ['chat messages', 'Chat Messages'],
  ['messages', 'Chat Messages'],
  ['system prompt', 'System Prompt'],
  ['tools', 'Tools'],
  ['system tools', 'Tools'],
  ['mcp tools', 'MCP Tools'],
  ['skills', 'Skills'],
  ['subagents', 'Subagents'],
  ['plugins', 'Plugins'],
  ['rules', 'Rules'],
  ['memories', 'Memories'],
  ['memory files', 'Memory files'],
  ['unspecified', 'Unspecified']
]);

function normalizeCategoryLabel(raw = '') {
  const clean = String(raw || '').trim();
  if (!clean) return '';
  const norm = clean.toLowerCase().replace(/[\s_-]+/g, ' ');
  return CATEGORY_LABEL_ALIASES.get(norm) || clean;
}

function normalizeLiveContext(usage) {
  if (!usage || typeof usage !== 'object') return null;
  const usedTokens = nonNegInt(usage.estimatedTokensUsed) ?? 0;
  const maxTokens = nonNegInt(usage.maxContextTokens) ?? 0;
  const rawGroups = Array.isArray(usage.tokenGroups) ? usage.tokenGroups : [];
  const categories = rawGroups
    .map((group, index) => {
      if (!group || typeof group !== 'object') return null;
      const label = normalizeCategoryLabel(group.label || group.name || group.title || group.groupName || group.category || '');
      const tokens = nonNegInt(group.numTokens ?? group.tokens ?? group.estimatedTokens ?? group.tokenCount) ?? 0;
      if (!label || !(tokens > 0)) return null;
      const children = (Array.isArray(group.children) ? group.children : [])
        .map(child => ({
          label: String(child?.label || child?.name || '').trim(),
          tokens: nonNegInt(child?.numTokens ?? child?.tokens) ?? 0
        }))
        .filter(child => child.label && child.tokens > 0);
      return { key: `group-${index}`, label, tokens, children, tone: 'active' };
    })
    .filter(Boolean);
  if (!(maxTokens > 0) && !(usedTokens > 0) && !categories.length) return null;
  return { usedTokens, maxTokens, categories };
}

function isPlaceholderModelString(raw = '') {
  const clean = String(raw || '').trim();
  return !clean || /^MODEL_PLACEHOLDER_/i.test(clean);
}

function resolveModelName({ chatModelName = '', modelEnum = null, plannerModelName = '', stringModel = '', fallbackModel = '' } = {}) {
  const cleanChat = isPlaceholderModelString(chatModelName) ? '' : String(chatModelName).trim();
  if (cleanChat) return cleanChat;
  if (Number.isInteger(modelEnum) && KNOWN_MODEL_ENUMS.has(modelEnum)) {
    return KNOWN_MODEL_ENUMS.get(modelEnum);
  }
  const cleanPlanner = isPlaceholderModelString(plannerModelName) ? '' : String(plannerModelName).trim();
  if (cleanPlanner) return cleanPlanner;
  const cleanString = isPlaceholderModelString(stringModel) ? '' : String(stringModel).trim();
  if (cleanString) return cleanString;
  return isPlaceholderModelString(fallbackModel) ? '' : String(fallbackModel).trim();
}

function countSessionErrors(requests, generations, errors, generationOwners, ownerOf) {
  const failedRequests = requests.filter(r => r.error);
  if (!failedRequests.length || !errors.length) return failedRequests.length + errors.length;
  const failedSteps = new Set(failedRequests.map(r => r.stepIndex).filter(Number.isInteger));
  const unindexedFailures = [];
  const executionTurns = new Map();
  for (const g of generations) {
    const turn = generationOwners.get(g);
    if (g.executionId && turn != null) {
      if (!executionTurns.has(g.executionId)) executionTurns.set(g.executionId, new Set());
      executionTurns.get(g.executionId).add(ownerOf(turn));
    }
    if (!g.error) continue;
    const indices = (g.stepIndices || []).filter(Number.isInteger);
    if (indices.length) {
      for (const idx of indices) failedSteps.add(idx);
    } else {
      unindexedFailures.push(g);
    }
  }
  const remaining = errors.filter(e => !failedSteps.has(e.stepIndex));
  if (!unindexedFailures.length) return failedRequests.length + remaining.length;
  const normalize = text => text.trim().toLowerCase().replace(/^error:\s*/, '').replace(/\s+/g, ' ');
  const byMessage = new Map();
  for (const error of remaining) {
    const message = normalize(error.message);
    if (!message) continue;
    if (!byMessage.has(message)) byMessage.set(message, []);
    byMessage.get(message).push({ turn: ownerOf(error.stepIndex), matched: false });
  }
  let duplicates = 0;
  const pending = [];
  for (const g of unindexedFailures) {
    const matches = byMessage.get(normalize(g.error));
    if (!matches?.length) continue;
    const owners = executionTurns.get(g.executionId);
    if (owners?.size === 1) {
      const match = matches.find(candidate => !candidate.matched && owners.has(candidate.turn));
      if (match) {
        match.matched = true;
        duplicates++;
      }
    } else if (matches.every(candidate => candidate.turn === matches[0].turn)) {
      pending.push(matches);
    }
  }
  for (const matches of pending) {
    const match = matches.find(candidate => !candidate.matched);
    if (match) {
      match.matched = true;
      duplicates++;
    }
  }
  return failedRequests.length + remaining.length - duplicates;
}

const NON_TOOL_CASES = new Set(['userInput', 'plannerResponse', 'checkpoint', 'errorMessage', 'systemMessage', 'ephemeralMessage']);
const META_TOOL_RE = /(?:^|[:.])(?:update_focus|update_steps)$/;

export function parseClientSessionSnapshot(conversationId, snapshot, { execution = null, now = Date.now() } = {}) {
  const cleanId = typeof conversationId === 'string' ? conversationId : '';
  const snap = snapshot && typeof snapshot === 'object' ? snapshot : {};
  const liveContext = normalizeLiveContext(snap.contextWindowUsage);

  const rawSteps = Array.isArray(snap.steps) ? snap.steps : [];
  const sliceStart = nonNegInt(snap.sliceStartIndex) ?? 0;
  const steps = rawSteps
    .map((s, idx) => {
      if (!s || typeof s !== 'object') return null;
      const stepIndex = nonNegInt(s.stepIndex) ?? (sliceStart + idx);
      const meta = s.metadata && typeof s.metadata === 'object' ? s.metadata : {};
      return {
        stepIndex,
        case: typeof s.case === 'string' ? s.case : '',
        status: nonNegInt(s.status),
        hasResponse: Boolean(s.hasResponse),
        toolCallCount: nonNegInt(s.toolCallCount) ?? 0,
        promptTitle: typeof s.promptTitle === 'string' ? s.promptTitle : '',
        errorMessage: typeof s.errorMessage === 'string' ? s.errorMessage : '',
        isCompaction: Boolean(s.isCompaction),
        meta: {
          generatorModelEnum: nonNegInt(meta.generatorModel),
          generatorModelName: typeof meta.generatorModelName === 'string' ? meta.generatorModelName.trim() : (typeof meta.generatorModel === 'string' ? meta.generatorModel.trim() : ''),
          createdMs: finiteMs(meta.createdMs),
          viewableMs: finiteMs(meta.viewableMs),
          finishedMs: finiteMs(meta.finishedMs),
          startedMs: finiteMs(meta.startedMs),
          completedMs: finiteMs(meta.completedMs),
          toolName: typeof meta.toolName === 'string' ? meta.toolName.trim() : '',
          toolCallId: typeof meta.toolCallId === 'string' ? meta.toolCallId.trim() : '',
          modelUsage: meta.modelUsage && typeof meta.modelUsage === 'object' ? meta.modelUsage : null
        }
      };
    })
    .filter(Boolean)
    .sort((a, b) => a.stepIndex - b.stepIndex);

  const times = new Map();
  for (const s of steps) {
    const m = s.meta;
    times.set(s.stepIndex, {
      createdMs: m.createdMs,
      viewableMs: m.viewableMs,
      finishedMs: m.finishedMs,
      completedMs: m.completedMs,
      startedMs: m.startedMs,
      ...(m.toolCallId ? { toolCallId: m.toolCallId } : {})
    });
  }

  const rawGenMetas = Array.isArray(snap.generatorMetadatas) ? snap.generatorMetadatas : [];
  const plannerByStep = new Map();
  let latestPlannerModelName = '';
  let latestPlanModelEnum = null;
  let latestExecutionModelEnum = null;
  const generations = [];
  const coveredSteps = new Set();
  const coveredRequestIds = new Set();

  for (let i = 0; i < rawGenMetas.length; i++) {
    const gm = rawGenMetas[i];
    if (!gm || typeof gm !== 'object') continue;
    const stepIndices = (Array.isArray(gm.stepIndices) ? gm.stepIndices : [])
      .map(nonNegInt)
      .filter(idx => idx !== null);
    const plannerModelName = typeof gm.plannerModelName === 'string' ? gm.plannerModelName.trim() : '';
    const planModel = nonNegInt(gm.planModel);
    const executionModel = nonNegInt(gm.executionModel);
    if (plannerModelName) latestPlannerModelName = plannerModelName;
    if (planModel) latestPlanModelEnum = planModel;
    if (executionModel) latestExecutionModelEnum = executionModel;
    const info = {
      executionId: typeof gm.executionId === 'string' ? gm.executionId.trim() : '',
      error: typeof gm.error === 'string' ? gm.error.trim() : '',
      plannerModelName,
      planModel,
      executionModel,
      stepIndices
    };
    for (const si of stepIndices) {
      plannerByStep.set(si, info);
    }

    const cm = gm.chatModel && typeof gm.chatModel === 'object' ? gm.chatModel : null;
    const usage = cm?.usage && typeof cm.usage === 'object' ? cm.usage : null;
    const cmInput = number(usage?.inputTokens);
    const cmOutput = number(usage?.outputTokens);
    const cmCache = number(usage?.cacheReadTokens);
    const hasChatUsage = Boolean(usage && (cmInput > 0 || cmOutput > 0 || cmCache > 0));
    if (hasChatUsage) {
      const modelEnum = nonNegInt(cm?.model) || planModel || null;
      const execEnum = executionModel || null;
      const responseModel = typeof cm?.responseModel === 'string' ? cm.responseModel.trim() : '';
      const chatModelName = typeof cm?.modelName === 'string' ? cm.modelName.trim() : '';
      const modelName = resolveModelName({
        chatModelName: chatModelName || responseModel,
        modelEnum,
        plannerModelName
      });
      const requestId = typeof cm?.requestId === 'string' ? cm.requestId.trim() : '';
      const hasInputFields = usage.inputTokens != null || usage.cacheReadTokens != null;
      generations.push({
        index: generations.length,
        executionId: info.executionId,
        error: info.error,
        stepIndices,
        modelName,
        responseModel,
        responseModelFull: typeof cm?.responseModelFull === 'string' ? cm.responseModelFull.trim() : '',
        apiProvider: nonNegInt(usage.apiProvider) || null,
        serviceTier: typeof usage.serviceTier === 'string' ? usage.serviceTier.trim() : '',
        modelEnum,
        executionModelEnum: execEnum,
        role: execEnum ? (modelEnum === execEnum ? 'execution' : 'planner') : '',
        providerInputTokens: hasInputFields ? (cmInput + cmCache) : null,
        inputTokens: cmInput,
        cacheReadTokens: cmCache,
        outputTokens: cmOutput,
        thinkingTokens: number(usage.thinkingOutputTokens ?? usage.thinkingTokens),
        responseTokens: number(usage.responseOutputTokens ?? usage.responseTokens),
        requestId,
        retries: nonNegInt(cm?.retries) ?? 0,
        retryErrors: Array.isArray(cm?.retryErrors) ? cm.retryErrors.filter(e => typeof e === 'string' && e.trim()) : [],
        ttftMs: finiteMs(cm?.ttftMs),
        streamingMs: finiteMs(cm?.streamingMs),
        context: null
      });
      for (const si of stepIndices) coveredSteps.add(si);
      if (requestId) coveredRequestIds.add(requestId);
    }
  }

  const checkpointSteps = [];
  const checkpointRequests = [];
  let latestCheckpoint = null;
  let fallbackModel = resolveModelName({
    modelEnum: latestPlanModelEnum,
    plannerModelName: latestPlannerModelName
  });

  const toolIntervals = [];
  const errors = [];
  let latestInput = 0;
  let latestCache = 0;
  let latestOutput = 0;

  for (const s of steps) {
    const m = s.meta;
    const timing = times.get(s.stepIndex);
    const plannerInfo = plannerByStep.get(s.stepIndex);

    if (s.case === 'checkpoint' && s.isCompaction) {
      checkpointSteps.push(s.stepIndex);
      if (s.status == null || s.status === 3) {
        const estAfter = nonNegInt(snap.contextWindowUsage?.estimatedAfterCompaction) ?? 0;
        latestCheckpoint = { stepIndex: s.stepIndex, summaryTokens: estAfter };
      }
    }

    if (s.case === 'errorMessage') {
      errors.push({
        id: `step-${s.stepIndex}`,
        timestampMs: timing?.createdMs ?? timing?.startedMs ?? null,
        message: s.errorMessage || '',
        stepIndex: s.stepIndex
      });
    }

    if (s.case && !NON_TOOL_CASES.has(s.case)) {
      const start = timing?.startedMs ?? timing?.createdMs;
      const end = timing?.completedMs ?? timing?.finishedMs;
      if (Number.isFinite(start) && Number.isFinite(end) && end >= start) {
        toolIntervals.push([start, end]);
      }
    }

    const u = m.modelUsage;
    if (!u) continue;
    const inputTokens = number(u.inputTokens);
    const outputTokens = number(u.outputTokens);
    const cacheReadTokens = number(u.cacheReadTokens);
    const thinkingTokens = number(u.thinkingOutputTokens ?? u.thinkingTokens);
    const responseTokens = number(u.responseOutputTokens ?? u.responseTokens);
    const hasUsageTokens = inputTokens > 0 || outputTokens > 0 || cacheReadTokens > 0;
    const requestId = typeof u.requestId === 'string' ? u.requestId.trim() : '';

    if (hasUsageTokens && !coveredSteps.has(s.stepIndex) && (!requestId || !coveredRequestIds.has(requestId))) {
      const usageModelEnum = nonNegInt(u.model);
      const usageModelStr = typeof u.model === 'string' ? u.model.trim() : '';
      const modelEnum = m.generatorModelEnum || usageModelEnum || plannerInfo?.planModel || latestPlanModelEnum || null;
      const execEnum = plannerInfo?.executionModel || latestExecutionModelEnum || null;
      const responseModel = typeof u.responseModel === 'string' ? u.responseModel.trim() : '';
      const modelName = resolveModelName({
        chatModelName: responseModel,
        modelEnum,
        plannerModelName: plannerInfo?.plannerModelName || latestPlannerModelName,
        stringModel: m.generatorModelName || usageModelStr,
        fallbackModel
      });
      if (modelName) fallbackModel = modelName;
      if (requestId) coveredRequestIds.add(requestId);
      coveredSteps.add(s.stepIndex);

      if (s.case === 'checkpoint') {
        const startAnchorMs = timing?.createdMs ?? timing?.startedMs;
        const endMs = timing?.completedMs ?? timing?.finishedMs;
        checkpointRequests.push({
          stepIndex: s.stepIndex,
          modelEnum,
          modelName,
          requestId,
          timestampMs: Number.isFinite(startAnchorMs) ? startAnchorMs : (Number.isFinite(endMs) ? endMs : null),
          durationMs: elapsed(startAnchorMs, endMs),
          inputTokens,
          cacheReadTokens,
          outputTokens,
          thinkingTokens,
          responseTokens,
          isCompaction: s.isCompaction
        });
      } else {
        const hasInputFields = u.inputTokens != null || u.cacheReadTokens != null;
        generations.push({
          index: generations.length,
          executionId: plannerInfo?.executionId || '',
          error: plannerInfo?.error || '',
          stepIndices: [s.stepIndex],
          modelName,
          responseModel,
          responseModelFull: typeof u.responseModelFull === 'string' ? u.responseModelFull.trim() : '',
          apiProvider: nonNegInt(u.apiProvider) || null,
          serviceTier: typeof u.serviceTier === 'string' ? u.serviceTier.trim() : '',
          modelEnum,
          executionModelEnum: execEnum,
          role: execEnum ? (modelEnum === execEnum ? 'execution' : 'planner') : '',
          providerInputTokens: hasInputFields ? (inputTokens + cacheReadTokens) : null,
          inputTokens,
          cacheReadTokens,
          outputTokens,
          thinkingTokens,
          responseTokens,
          requestId,
          retries: 0,
          retryErrors: [],
          ttftMs: null,
          streamingMs: null,
          context: null
        });
        latestInput = inputTokens;
        latestCache = cacheReadTokens;
        latestOutput = outputTokens;
      }
    }
  }

  let rawTurns = (Array.isArray(snap.turns) ? snap.turns : [])
    .map((t, idx) => {
      const startStepIndex = nonNegInt(t?.startStepIndex);
      if (startStepIndex === null) return null;
      return {
        turnNumber: idx + 1,
        startStepIndex,
        startTimeMs: finiteMs(t?.startTimeMs)
      };
    })
    .filter(Boolean)
    .sort((a, b) => a.startStepIndex - b.startStepIndex);

  if (!rawTurns.length && steps.length) {
    const userSteps = steps.filter(s => s.case === 'userInput');
    if (userSteps.length) {
      rawTurns = userSteps.map((s, idx) => ({
        turnNumber: idx + 1,
        startStepIndex: s.stepIndex,
        startTimeMs: s.meta.createdMs ?? s.meta.startedMs
      }));
    } else {
      rawTurns = [{
        turnNumber: 1,
        startStepIndex: steps[0].stepIndex,
        startTimeMs: steps[0].meta.createdMs ?? steps[0].meta.startedMs
      }];
    }
  }

  const maxStepInSlice = steps.length ? steps[steps.length - 1].stepIndex : null;
  const minStepInSlice = steps.length ? steps[0].stepIndex : null;
  const loadedTurns = [];

  for (let i = 0; i < rawTurns.length; i++) {
    const rt = rawTurns[i];
    const nextStart = i + 1 < rawTurns.length ? rawTurns[i + 1].startStepIndex : Infinity;
    const turnSteps = steps.filter(s => s.stepIndex >= rt.startStepIndex && s.stepIndex < nextStart);
    const isLastRawTurn = i === rawTurns.length - 1;
    const overlapsSlice = minStepInSlice !== null && (nextStart > minStepInSlice) && (rt.startStepIndex <= maxStepInSlice);
    if (!turnSteps.length && !overlapsSlice && !isLastRawTurn) continue;

    const firstStep = turnSteps[0] || null;
    const lastStep = turnSteps.at(-1) || null;
    const startedAtMs = rt.startTimeMs ?? firstStep?.meta.createdMs ?? firstStep?.meta.startedMs ?? null;
    let completedAtMs = null;
    let toolCallCount = 0;
    let nonMetaToolSteps = 0;
    let hasFinalResponse = false;
    let promptTitle = '';
    let turnStepModel = '';

    for (const s of turnSteps) {
      if (s.case === 'userInput' && s.promptTitle && !promptTitle) {
        promptTitle = s.promptTitle;
      }
      if (s.case === 'plannerResponse') {
        toolCallCount += s.toolCallCount;
        if (!s.toolCallCount && s.hasResponse) hasFinalResponse = true;
        if (s.meta.generatorModelEnum && KNOWN_MODEL_ENUMS.has(s.meta.generatorModelEnum)) {
          turnStepModel = KNOWN_MODEL_ENUMS.get(s.meta.generatorModelEnum);
        } else if (s.meta.generatorModelName) {
          turnStepModel = s.meta.generatorModelName;
        }
      } else if (s.case && !NON_TOOL_CASES.has(s.case)) {
        if (!META_TOOL_RE.test(s.meta.toolName || '')) nonMetaToolSteps++;
      }
      const stepEnd = s.meta.completedMs ?? s.meta.finishedMs;
      if (['plannerResponse', 'generic', 'errorMessage'].includes(s.case) || (s.case && !NON_TOOL_CASES.has(s.case))) {
        if (Number.isFinite(stepEnd) && (completedAtMs === null || stepEnd > completedAtMs)) {
          completedAtMs = stepEnd;
        }
      }
    }
    if (!toolCallCount && nonMetaToolSteps > 0) toolCallCount = nonMetaToolSteps;

    let status = 'complete';
    if (!isLastRawTurn) {
      status = lastStep?.case === 'errorMessage' ? 'error' : 'complete';
    } else if (snap.status === 2 || snap.status === 4) {
      status = 'running';
      completedAtMs = null;
    } else if (snap.status === 3) {
      status = 'canceling';
      completedAtMs = null;
    } else if (lastStep?.case === 'errorMessage') {
      status = 'error';
    } else if (completedAtMs !== null || hasFinalResponse || lastStep?.status === 3) {
      status = 'complete';
    } else if (snap.status === 1 || snap.status === 0) {
      status = 'stopped';
    }

    const stepIndexEnd = lastStep ? Math.max(rt.startStepIndex, lastStep.stepIndex) : rt.startStepIndex;
    loadedTurns.push({
      turnNumber: rt.turnNumber,
      stepIndexStart: rt.startStepIndex,
      stepIndexEnd,
      prompt: promptTitle,
      promptTitle: promptTitle.split('\n')[0].slice(0, 90),
      startedAtMs,
      startedAtIso: iso(startedAtMs),
      completedAtMs,
      completedAtIso: iso(completedAtMs),
      durationMs: null,
      workedDurationMs: null,
      inputTokens: 0,
      cacheReadTokens: 0,
      outputTokens: 0,
      contextTokens: 0,
      stepCount: turnSteps.length,
      toolCallCount,
      toolCalls: [],
      toolGroups: [],
      assistantPreview: '',
      status,
      _stepModel: turnStepModel
    });
  }

  const generationsByTurn = new Map();
  const generationOwners = new Map();
  function ownerOf(index) {
    if (!Number.isInteger(index)) return -1;
    let lo = 0;
    let hi = loadedTurns.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (loadedTurns[mid].stepIndexEnd < index) lo = mid + 1;
      else hi = mid;
    }
    return loadedTurns[lo]?.stepIndexStart <= index ? lo : -1;
  }
  for (const generation of generations) {
    let owner = -1;
    for (const index of generation.stepIndices || []) {
      const candidate = ownerOf(index);
      if (candidate >= 0 && (owner < 0 || candidate < owner)) owner = candidate;
    }
    if (owner < 0) continue;
    const turn = loadedTurns[owner];
    generationOwners.set(generation, turn.stepIndexStart);
    if (!generationsByTurn.has(turn)) generationsByTurn.set(turn, []);
    generationsByTurn.get(turn).push(generation);
  }

  const checkpointsByTurn = new Map();
  for (const cp of checkpointRequests) {
    const owner = ownerOf(cp.stepIndex);
    const t = loadedTurns[owner];
    if (!t || generationsByTurn.has(t) || t.toolCallCount > 0) continue;
    if (!checkpointsByTurn.has(t)) checkpointsByTurn.set(t, []);
    checkpointsByTurn.get(t).push(cp);
  }

  const generationSpeeds = new Map();
  const requests = requestEvents({ generations, times, checkpointRequests, workspace: null }, cleanId, generationOwners, generationSpeeds);

  let precedingModel = fallbackModel;
  for (const t of loadedTurns) {
    const turnGens = generationsByTurn.get(t) || [];
    const checkpoints = checkpointsByTurn.get(t) || [];
    const compact = checkpoints.length > 0;
    const usage = compact ? checkpoints : turnGens;
    const rawModels = usage.map(g => g.modelName || (compact ? precedingModel : '')).filter(Boolean);
    const models = [];
    const shortModels = [];
    const seenShorts = new Set();
    for (const m of rawModels) {
      if (!models.includes(m)) models.push(m);
      const sm = shortModelName(m);
      if (sm && !seenShorts.has(sm)) {
        seenShorts.add(sm);
        shortModels.push(sm);
      }
    }
    t.modelName = rawModels.at(-1) || t._stepModel || precedingModel || '';
    t.models = models.length ? models : (t.modelName ? [t.modelName] : []);
    t.shortModel = shortModels.length ? shortModels.join(' → ') : (t.modelName ? shortModelName(t.modelName) : '');
    const turnRouting = compact ? { latest: '', models: [], variantSwitched: false } : summarizeResponseModels(turnGens);
    const lastTurnGenWithResp = compact ? null : [...turnGens].reverse().find(g => g.responseModel);
    const turnClass = turnRouting.latest
      ? classifyModelRouting({ model: lastTurnGenWithResp?.modelName || t.modelName, responseModel: turnRouting.latest, modelEnum: lastTurnGenWithResp?.modelEnum })
      : { kind: 'unknown', badge: '' };
    t.latestResponseModel = turnRouting.latest;
    t.responseModels = turnRouting.models;
    t.variantSwitched = turnRouting.variantSwitched;
    t.routingKind = turnClass.kind;
    t.routingBadge = turnClass.badge;
    if (t._stepModel) precedingModel = t._stepModel;
    else if (t.modelName) precedingModel = t.modelName;

    let genInput = 0, genCache = 0, genOutput = 0, genThinking = 0;
    for (const g of usage) {
      genInput += number(g.inputTokens);
      genCache += number(g.cacheReadTokens);
      genOutput += number(g.outputTokens);
      genThinking += number(g.thinkingTokens);
    }
    t.inputTokens = genInput;
    t.newInputTokens = genInput;
    t.cacheReadTokens = genCache;
    t.totalInputTokens = genInput + genCache;
    t.outputTokens = genOutput;
    t.thinkingTokens = genThinking;
    t.cacheHitPercent = t.totalInputTokens > 0 ? Number((genCache / t.totalInputTokens * 100).toFixed(1)) : null;
    t.requestCount = turnGens.length;
    if (turnGens.length) {
      const lastGen = turnGens[turnGens.length - 1];
      const ctxTok = number(lastGen.inputTokens) + number(lastGen.cacheReadTokens);
      if (ctxTok > 0) t.contextTokens = ctxTok;
    }

    let sumOut = 0, sumDur = 0;
    for (const g of turnGens) {
      if (!(g.outputTokens > 0)) continue;
      const dur = generationSpeeds.get(g)?.tpsDurationMs;
      if (dur != null && dur > 0) {
        sumOut += g.outputTokens;
        sumDur += dur;
      }
    }
    t.tps = sumDur > 0 ? Number((sumOut * 1000 / sumDur).toFixed(1)) : null;

    if (compact) {
      t.isCompactionTurn = true;
      t.compactionCount = checkpoints.length;
      const durations = checkpoints.map(cp => cp.durationMs).filter(Number.isFinite);
      t.compactionDurationMs = durations.length ? durations.reduce((sum, ms) => sum + ms, 0) : null;
      for (const cp of checkpoints) {
        const timing = times.get(cp.stepIndex);
        const end = timing?.completedMs ?? timing?.finishedMs;
        if (Number.isFinite(end) && end > (t.completedAtMs ?? -Infinity)) t.completedAtMs = end;
      }
      if (t.status === 'running' && t.completedAtMs != null) t.status = 'complete';
    }
    delete t._stepModel;
  }

  for (const t of loadedTurns) {
    t.completedAtIso = iso(t.completedAtMs);
    t.workedDurationMs = elapsed(t.startedAtMs, t.completedAtMs);
    t.durationMs = t.compactionDurationMs ?? t.workedDurationMs;
  }

  let toolTimeMs = 0, interval = null;
  for (const next of toolIntervals.sort((a, b) => a[0] - b[0])) {
    if (!interval || next[0] > interval[1]) {
      if (interval) toolTimeMs += interval[1] - interval[0];
      interval = [...next];
    } else {
      interval[1] = Math.max(interval[1], next[1]);
    }
  }
  if (interval) toolTimeMs += interval[1] - interval[0];

  const latestGen = generations.at(-1) || null;
  const modelName = latestGen?.modelName || loadedTurns.at(-1)?.modelName || fallbackModel || '未知模型';

  if (liveContext) {
    if (latestGen && !latestGen.context) {
      latestGen.context = liveContext;
    }
  }

  let modelTimeMs = 0;
  let generationTimeMs = 0;
  let timedOutputTokens = 0;
  const ttfts = [];
  const bufferedTtfts = [];
  for (const g of generations) {
    const speed = generationSpeeds.get(g);
    const durationMs = speed?.stepDurationMs ?? ((g.ttftMs != null || g.streamingMs != null) ? (number(g.ttftMs) + number(g.streamingMs)) : 0);
    if (durationMs > 0) modelTimeMs += durationMs;
    const decodeMs = speed?.stepDurationMs ? speed.tpsDurationMs : g.streamingMs;
    if (!(g.outputTokens > 0 && decodeMs > 0)) continue;
    const ttft = speed?.ttftMs ?? g.ttftMs;
    if (!(ttft > 0)) continue;
    const pool = isBufferedTailFlush(g.outputTokens, speed?.streamingMs ?? g.streamingMs, durationMs) ? bufferedTtfts : ttfts;
    pool.push(ttft);
  }
  for (const cp of checkpointRequests) {
    modelTimeMs += number(cp.durationMs);
  }

  const contextGen = latestGen || (liveContext ? { modelName, modelEnum: latestPlanModelEnum || null, context: liveContext } : null);
  const contextGenerationsInput = generations.length ? generations : (contextGen ? [contextGen] : []);
  const context = contextSnapshot(contextGen, latestInput + latestCache, latestCheckpoint, priorContextCapacity(contextGen, contextGenerationsInput));
  const multiModel = modelContexts(contextGenerationsInput, checkpointSteps, context);

  let totalInput = 0, totalCache = 0, totalOutput = 0;
  for (const r of requests) {
    totalInput += number(r.inputTokens);
    totalCache += number(r.cacheReadTokens);
    totalOutput += number(r.outputTokens);
  }
  const totalInputAndCache = totalInput + totalCache;

  const isAuxRequest = r => r?.kind === 'compaction' || r?.role === 'compaction' || r?.kind === 'checkpoint' || r?.role === 'checkpoint';
  const decodeRequests = requests.filter(r => !isAuxRequest(r));
  const speeds = decodeRequests.filter(r => r.outputTokens > 0 && Number.isFinite(r.tps) && r.tps > 0).map(r => r.tps);
  const requestsByModel = new Map();
  for (const r of decodeRequests) {
    const id = modelIdentity(r.model).id || '__unknown__';
    if (!requestsByModel.has(id)) requestsByModel.set(id, []);
    requestsByModel.get(id).push(r);
  }
  let peakTps = null;
  let sampledOutput = 0, sampledDuration = 0;
  for (const group of requestsByModel.values()) {
    const { output, duration, peakTps: groupPeak } = summarizeRequestSpeed(group);
    sampledOutput += output;
    sampledDuration += duration;
    if (groupPeak != null && (peakTps == null || groupPeak > peakTps)) peakTps = groupPeak;
  }
  if (sampledDuration > 0) {
    timedOutputTokens = sampledOutput;
    generationTimeMs = sampledDuration;
  }

  const sessionRouting = summarizeResponseModels(decodeRequests);
  const lastDecodedWithResp = [...decodeRequests].reverse().find(r => r.responseModel);
  const sessionRoutingClass = sessionRouting.latest
    ? classifyModelRouting({ model: lastDecodedWithResp?.model || modelName, responseModel: sessionRouting.latest, modelEnum: lastDecodedWithResp?.modelEnum })
    : { kind: 'unknown', badge: '' };

  const syntheticSteps = steps.map(s => ({
    step_index: s.stepIndex,
    type: s.case === 'userInput'
      ? 'USER_INPUT'
      : s.case === 'plannerResponse'
        ? 'PLANNER_RESPONSE'
        : s.case === 'errorMessage'
          ? 'ERROR_MESSAGE'
          : 'GENERIC',
    content: s.errorMessage || '',
    tool_calls: []
  }));
  const syntheticDb = { generations, times };
  const emptyProgressSnapshot = {
    mdTasks: [],
    mdUpdatedAtMs: null,
    hasTaskMd: false,
    nativeSteps: { tasks: [], updatedAtMs: null, stepIndex: null }
  };

  const originalLastTurn = loadedTurns.at(-1);
  const latestTurnSteps = originalLastTurn ? syntheticSteps.filter(s => s.step_index >= originalLastTurn.stepIndexStart) : [];
  const resolvedLastTurn = resolveTurnExecution(originalLastTurn, execution, cleanId, latestTurnSteps);
  let resolvedTurns = loadedTurns;
  if (resolvedLastTurn !== originalLastTurn && loadedTurns.length) {
    resolvedLastTurn.completedAtIso = iso(resolvedLastTurn.completedAtMs);
    resolvedLastTurn.workedDurationMs = elapsed(resolvedLastTurn.startedAtMs, resolvedLastTurn.completedAtMs);
    resolvedLastTurn.durationMs = resolvedLastTurn.compactionDurationMs ?? resolvedLastTurn.workedDurationMs;
    resolvedTurns = [...loadedTurns.slice(0, -1), resolvedLastTurn];
  }

  const reportedStepCount = Math.max(
    nonNegInt(snap.totalStepCount) ?? 0,
    steps.length ? steps[steps.length - 1].stepIndex + 1 : 0,
    steps.length
  );

  return {
    conversationId: cleanId,
    sessions: [],
    modelName,
    latestResponseModel: sessionRouting.latest,
    responseModels: sessionRouting.models,
    responseModelCounts: sessionRouting.counts,
    variantSwitched: sessionRouting.variantSwitched,
    routingKind: sessionRoutingClass.kind,
    routingBadge: sessionRoutingClass.badge,
    workspace: null,
    workspaceDetails: null,
    hookEventsCount: 0,
    contextWindow: {
      ...context,
      ...multiModel,
      inputTokens: latestGen?.inputTokens ?? latestInput,
      cacheReadTokens: latestGen?.cacheReadTokens ?? latestCache,
      outputTokens: latestGen?.outputTokens ?? latestOutput
    },
    telemetry: {
      turnCount: Math.max(rawTurns.length, resolvedTurns.length),
      stepCount: reportedStepCount,
      modelTimeMs: modelTimeMs || null,
      toolTimeMs: toolIntervals.length ? toolTimeMs : null,
      ...summarizeTtftValues(ttfts, bufferedTtfts),
      tps: generationTimeMs > 0 ? Number((timedOutputTokens * 1000 / generationTimeMs).toFixed(1)) : null,
      peakTps: peakTps == null ? null : Number(peakTps.toFixed(1)),
      latestTps: speeds.at(-1) ?? null,
      requestCount: requests.length,
      errorCount: countSessionErrors(requests, generations, errors, generationOwners, ownerOf),
      thinkingTokens: requests.reduce((n, r) => n + r.thinkingTokens, 0),
      toolCount: resolvedTurns.reduce((n, t) => n + (t.toolCallCount || t.toolCalls.length), 0),
      timedOutputTokens,
      generationTimeMs: generationTimeMs || null,
      totalTokens: totalInputAndCache + totalOutput,
      inputTokens: totalInput,
      cacheReadTokens: totalCache,
      outputTokens: totalOutput,
      cacheHitPercent: totalInputAndCache > 0 ? Number((totalCache / totalInputAndCache * 100).toFixed(1)) : null
    },
    turns: resolvedTurns,
    requests,
    errors,
    progress: readProgress(null, cleanId, resolvedTurns, latestTurnSteps, now, syntheticDb, execution, emptyProgressSnapshot)
  };
}
