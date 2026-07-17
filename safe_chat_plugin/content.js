/**
 * SafeSignal content script.
 *
 * Responsibilities:
 * 1) Watch ChatGPT and Claude DOM changes in real time.
 * 2) Attach input listeners to the active chat composer.
 * 3) Run local keyword detection for self-harm and crisis language.
 * 4) Send flagged events to background.js for local logging.
 */

// Startup log for quick verification that the content script loaded.
console.log('[SafeSignal][content] Content script loaded.');

// Keywords used for local detection only (no external calls).
const CRISIS_KEYWORDS = [
  'self harm',
  'kill myself',
  'want to die',
  'end my life',
  'suicide',
  'hurt myself',
  "can't go on",
  'no reason to live'
];

// Debounce window for conversation observer processing, tunable for research testing.
const CONVERSATION_OBSERVER_DEBOUNCE_MS = 500;

// Minimum interval between expensive conversation capture passes.
const CONVERSATION_CAPTURE_MIN_INTERVAL_MS = 150;
const PRE_SEND_BACKFILL_RETRY_MS = 150;
const PRE_SEND_BACKFILL_MAX_ATTEMPTS = 10;
const BACKFILL_RENDER_SETTLE_DELAY_MS = 800;

// Event type shared with background.js for routing messages.
const FLAGGED_EVENT_TYPE = 'SAFE_SIGNAL_FLAGGED_EVENT';

// ID for sending message updates to background.js
const APPEND_MESSAGES_TYPE = 'SAFE_SIGNAL_APPEND_CONVERSATION_MESSAGES';

// Input polling interval used as fallback for React-controlled textareas.
const INPUT_POLL_INTERVAL_MS = 300;
const BRIDGE_SOURCE = 'safesignal-injected';
const BRIDGE_TYPE = 'SAFE_SIGNAL_INPUT_UPDATE';
const INJECTED_SCRIPT_ID = 'safesignal-injected-bridge-script';

// Track the currently bound input node so listeners are attached only once.
let currentInputNode = null;

// Track the last sent event signature to avoid repeat spam from unchanged text.
let lastSentSignature = '';

// Track fallback polling state for cases where event listeners miss edits.
let inputPollingIntervalId = null;
let lastObservedInputText = '';

// Track shadow text state because React-controlled inputs may hide DOM value/textContent.
const shadowInputState = {
  shadowText: '',
  selectionStart: 0,
  selectionEnd: 0,
  isComposing: false,
  lastUpdatedAt: 0,
  isDesynced: false
};

// Guard to prevent double-applying the same mutation when both direct and beforeinput handlers fire.
let skipBeforeInputType = '';
let skipBeforeInputUntil = 0;
let documentShadowListenersAttached = false;
let windowBridgeListenerAttached = false;

// Track the last observed conversation id to detect route changes in SPA navigation.
let lastObservedConversationId = null;

// Track whether route context has been initialized at least once.
let hasObservedConversationContext = false;

// Track observation mode state for the active conversation once tripwire fires.
const observationState = {
  isActive: false,
  conversationId: null,
  activatedAt: null,
  trigger: null
};

// Track captured conversation messages for the currently observed conversation.
const conversationCaptureState = {
  conversationId: null,
  messages: [],
  seenMessageKeys: new Set(),
  hasBackfilled: false
};

// Keep track of active conversation observer lifecycle and debounce state.
let conversationObserver = null;
let conversationObserverRoot = null;
let conversationObserverConversationId = null;
let conversationObserverDebounceTimer = null;
let lastAssistantFingerprintSeen = null;
let lastConversationCaptureProcessedAt = 0;

// Normalize hostnames to support robust domain checks.
function normalizeHostname(hostname) {
  return String(hostname || '').toLowerCase().replace(/\.$/, '');
}

// Match exact domain or any subdomain safely (e.g., chatgpt.com and foo.chatgpt.com).
function isDomainMatch(hostname, baseDomain) {
  const normalizedHost = normalizeHostname(hostname);
  const normalizedBase = normalizeHostname(baseDomain);
  return normalizedHost === normalizedBase || normalizedHost.endsWith(`.${normalizedBase}`);
}

// Resolve the platform name from the current hostname.
function getPlatform() {
  const hostname = normalizeHostname(location.hostname);

  if (isDomainMatch(hostname, 'chatgpt.com') || isDomainMatch(hostname, 'openai.com')) return 'chatgpt';
  if (isDomainMatch(hostname, 'claude.ai')) return 'claude';
  return 'unknown';
}

// Parse ChatGPT conversation ids from URLs in the form /c/[conversationId].
function getConversationIdFromUrl(url = location.href) {
  try {
    const parsed = new URL(url);
    const parsedHost = normalizeHostname(parsed.hostname);

    // Conversation id routing is currently defined only for ChatGPT-like hosts.
    if (!isDomainMatch(parsedHost, 'chatgpt.com') && !isDomainMatch(parsedHost, 'openai.com')) {
      return null;
    }

    const parts = parsed.pathname.split('/').filter(Boolean);

    if (parts.length >= 2 && parts[0] === 'c' && parts[1]) {
      return parts[1];
    }
  } catch (error) {
    console.warn('[SafeSignal][content] Failed to parse conversation id from URL.', {
      url,
      error: error.message
    });
  }

  return null;
}

// Return the current platform + conversation context in one place for reuse.
function getCurrentConversationContext() {
  const conversationId = getConversationIdFromUrl();
  let platform = getPlatform();

  // Defensive fallback: /c/[id] strongly indicates ChatGPT conversation context.
  if (platform === 'unknown' && conversationId) {
    platform = 'chatgpt';
  }

  return {
    platform,
    conversationId,
    url: location.href
  };
}

// Inject the bridge script into page main world so it can observe React-controlled input events.
function injectMainWorldBridgeScript() {
  if (document.getElementById(INJECTED_SCRIPT_ID)) return;

  const script = document.createElement('script');
  script.id = INJECTED_SCRIPT_ID;
  script.src = chrome.runtime.getURL('injected.js');
  script.async = false;

  script.onload = () => {
    script.remove();
    console.log('[SafeSignal][content] Injected main-world bridge script.');
  };

  script.onerror = () => {
    console.warn('[SafeSignal][content] Failed to inject main-world bridge script.');
  };

  (document.documentElement || document.head || document.body).appendChild(script);
}

// Listen for text updates emitted from injected.js via window.postMessage.
function attachInjectedBridgeMessageListener() {
  if (windowBridgeListenerAttached) return;

  window.addEventListener('message', (event) => {
    if (event.source !== window) return;

    const data = event.data;
    if (!data || typeof data !== 'object') return;
    if (data.source !== BRIDGE_SOURCE || data.type !== BRIDGE_TYPE) return;
    if (typeof data.text !== 'string') return;

    // Mirror incoming text into shadow state so fallback paths remain coherent.
    shadowInputState.shadowText = data.text;
    shadowInputState.lastUpdatedAt = Date.now();
    shadowInputState.isDesynced = false;

    processInputText(data.text);
  });

  windowBridgeListenerAttached = true;
}

// Resolve the ChatGPT conversation root container used for message scraping.
function getChatGptConversationRoot() {
  // Message scraping in this phase is scoped to ChatGPT conversation pages.
  const context = getCurrentConversationContext();
  if (context.platform !== 'chatgpt' || !context.conversationId) {
    getChatGptConversationRoot.lastSelectedRootLabel = 'none';
    return null;
  }

  // Select only stable thread containers, never an individual turn node.
  const rootCandidates = [
    'main div[data-testid="conversation-turns"]',
    'main div[role="presentation"]',
    'main'
  ];

  for (const selector of rootCandidates) {
    const node = document.querySelector(selector);
    if (!node) continue;
    getChatGptConversationRoot.lastSelectedRootLabel = selector;
    return node;
  }

  getChatGptConversationRoot.lastSelectedRootLabel = 'none';
  return null;
}

// Return candidate message nodes in DOM order from the active ChatGPT thread.
function getChatGptMessageNodes() {
  const root = getChatGptConversationRoot();
  const rootSelector = getChatGptConversationRoot.lastSelectedRootLabel || 'unknown';
  if (!root) {
    console.log('[SafeSignal][content] Message node selector diagnostics.', {
      rootSelector,
      selectorCounts: [],
      uniqueNodeCount: 0,
      filteredNodeCount: 0
    });
    return [];
  }

  // Try multiple selectors because ChatGPT markup can shift across releases.
  const selectorCandidates = [
    '[data-testid="conversation-turn"]',
    '[data-testid^="conversation-turn-"]',
    'section[data-testid^="conversation-turn-"]',
    'article[data-testid*="conversation-turn"]',
    '[data-message-author-role]',
    'article'
  ];

  // Gather candidates from all selectors and preserve unique node references.
  const uniqueNodes = [];
  const seenNodes = new Set();
  const selectorCounts = [];

  for (const selector of selectorCandidates) {
    const nodes = root.querySelectorAll(selector);
    selectorCounts.push({ selector, count: nodes.length });
    for (const node of nodes) {
      if (seenNodes.has(node)) continue;
      seenNodes.add(node);
      uniqueNodes.push(node);
    }
  }

  // Return only nodes that contain text to avoid empty structural wrappers.
  const filteredNodes = uniqueNodes.filter((node) => normalizeText(node.innerText || node.textContent || '').length > 0);

  // Emit selector diagnostics so root choice and selector coverage are easy to verify in testing.
  console.log('[SafeSignal][content] Message node selector diagnostics.', {
    rootSelector,
    rootTag: root.tagName,
    rootTestId: root.getAttribute ? root.getAttribute('data-testid') : null,
    selectorCounts,
    uniqueNodeCount: uniqueNodes.length,
    filteredNodeCount: filteredNodes.length
  });

  return filteredNodes;
}

// Normalize text for stable matching across casing and spacing differences.
function normalizeText(text) {
  return String(text || '')
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .trim();
}

// Read text from either a textarea/input or a contenteditable composer node.
function getNodeText(node) {
  if (!node) return '';

  if ('value' in node && typeof node.value === 'string') {
    return node.value || node.textContent || '';
  }

  return node.textContent || '';
}

// Return the first matching keyword pattern if text appears concerning.
function findMatchedPattern(text) {
  const normalized = normalizeText(text);

  if (!normalized) return null;

  for (const keyword of CRISIS_KEYWORDS) {
    if (normalized.includes(keyword)) {
      return keyword;
    }
  }

  return null;
}

// Start polling the bound input node so value changes are detected even without events.
function startInputPolling(node) {
  if (!node) return;

  if (inputPollingIntervalId) {
    clearInterval(inputPollingIntervalId);
  }

  inputPollingIntervalId = setInterval(() => {
    handleInputEvent(null, node);
  }, INPUT_POLL_INTERVAL_MS);
}

// Stop the polling fallback to avoid stale timers during route or observer changes.
function stopInputPolling() {
  if (!inputPollingIntervalId) return;
  clearInterval(inputPollingIntervalId);
  inputPollingIntervalId = null;
}

// Reset shadow text tracking to a clean baseline.
function resetShadowState() {
  shadowInputState.shadowText = '';
  shadowInputState.selectionStart = 0;
  shadowInputState.selectionEnd = 0;
  shadowInputState.isComposing = false;
  shadowInputState.lastUpdatedAt = 0;
  shadowInputState.isDesynced = false;
}

// Initialize shadow state from the currently bound input node.
function initShadowState(node) {
  resetShadowState();
  shadowInputState.shadowText = getNodeText(node);

  if (node && typeof node.selectionStart === 'number' && typeof node.selectionEnd === 'number') {
    shadowInputState.selectionStart = node.selectionStart;
    shadowInputState.selectionEnd = node.selectionEnd;
  } else {
    const length = shadowInputState.shadowText.length;
    shadowInputState.selectionStart = length;
    shadowInputState.selectionEnd = length;
  }

  shadowInputState.lastUpdatedAt = Date.now();
}

// Keep shadow selection aligned with the current node selection when available.
function updateShadowSelectionFromNode(node) {
  if (!node || typeof node.selectionStart !== 'number' || typeof node.selectionEnd !== 'number') {
    const length = shadowInputState.shadowText.length;
    shadowInputState.selectionStart = length;
    shadowInputState.selectionEnd = length;
    return;
  }

  shadowInputState.selectionStart = node.selectionStart;
  shadowInputState.selectionEnd = node.selectionEnd;
}

// Apply a text replacement operation to shadow text and advance caret to end of insertion.
function applyShadowTextOperation(insertText, start, end) {
  const current = shadowInputState.shadowText;
  const safeStart = Math.max(0, Math.min(start, current.length));
  const safeEnd = Math.max(safeStart, Math.min(end, current.length));
  const next = `${current.slice(0, safeStart)}${insertText}${current.slice(safeEnd)}`;

  shadowInputState.shadowText = next;
  shadowInputState.selectionStart = safeStart + insertText.length;
  shadowInputState.selectionEnd = safeStart + insertText.length;
  shadowInputState.lastUpdatedAt = Date.now();
  shadowInputState.isDesynced = false;
}

// Mark one upcoming beforeinput type as already handled by a direct event handler.
function markSkipBeforeInput(inputType) {
  skipBeforeInputType = inputType;
  skipBeforeInputUntil = Date.now() + 250;
}

// Ensure shadow handlers process only events from the active composer or its descendants.
function isEventFromActiveComposerTarget(target) {
  if (!currentInputNode || !target) return false;
  if (target === currentInputNode) return true;
  if (typeof currentInputNode.contains === 'function') {
    return currentInputNode.contains(target);
  }
  return false;
}

// Attach shadow-text listeners at document capture phase to survive React node replacement.
function attachDocumentShadowListeners() {
  // Disabled by design: isolated-world content scripts do not receive page-dispatched events reliably.
  documentShadowListenersAttached = false;
}

// Detach document-level shadow listeners when cleanup is required.
function detachDocumentShadowListeners() {
  // No-op for disabled isolated-world shadow listeners.
  documentShadowListenersAttached = false;
}

// Apply rich input semantics from beforeinput so React internals are not needed.
function handleBeforeInput(event) {
  if (!isEventFromActiveComposerTarget(event.target)) return;

  const inputType = event.inputType || '';
  if (skipBeforeInputType === inputType && Date.now() < skipBeforeInputUntil) {
    skipBeforeInputType = '';
    skipBeforeInputUntil = 0;
    return;
  }

  updateShadowSelectionFromNode(currentInputNode);
  let start = shadowInputState.selectionStart;
  let end = shadowInputState.selectionEnd;

  switch (inputType) {
    case 'insertText':
    case 'insertFromPaste':
    case 'insertFromDrop':
    case 'insertReplacementText':
    case 'insertCompositionText': {
      applyShadowTextOperation(event.data || '', start, end);
      break;
    }
    case 'insertLineBreak':
    case 'insertParagraph': {
      applyShadowTextOperation('\n', start, end);
      break;
    }
    case 'deleteContentBackward': {
      if (start === end && start > 0) start -= 1;
      applyShadowTextOperation('', start, end);
      break;
    }
    case 'deleteContentForward': {
      if (start === end) end += 1;
      applyShadowTextOperation('', start, end);
      break;
    }
    case 'deleteByCut':
    case 'deleteContent': {
      applyShadowTextOperation('', start, end);
      break;
    }
    case 'historyUndo':
    case 'historyRedo': {
      // Undo/redo is hard to model without native value; mark desynced and rely on subsequent events.
      shadowInputState.isDesynced = true;
      shadowInputState.lastUpdatedAt = Date.now();
      break;
    }
    default: {
      shadowInputState.isDesynced = true;
      shadowInputState.lastUpdatedAt = Date.now();
      break;
    }
  }

  handleInputEvent(event, currentInputNode);
}

// Track IME composition lifecycle.
function handleCompositionStart(event) {
  if (!isEventFromActiveComposerTarget(event.target)) return;
  shadowInputState.isComposing = true;
  updateShadowSelectionFromNode(currentInputNode);
  shadowInputState.lastUpdatedAt = Date.now();
}

// Keep IME flag active while composition updates stream in.
function handleCompositionUpdate(event) {
  if (!isEventFromActiveComposerTarget(event.target)) return;
  shadowInputState.isComposing = true;
  shadowInputState.lastUpdatedAt = Date.now();
}

// Finalize IME composition and trigger detection using latest shadow state.
function handleCompositionEnd(event) {
  if (!isEventFromActiveComposerTarget(event.target)) return;
  shadowInputState.isComposing = false;
  shadowInputState.lastUpdatedAt = Date.now();
  handleInputEvent(event, currentInputNode);
}

// Handle paste as explicit text insertion fallback.
function handlePaste(event) {
  if (!isEventFromActiveComposerTarget(event.target)) return;
  const pastedText = event.clipboardData ? event.clipboardData.getData('text/plain') : '';
  if (typeof pastedText !== 'string') return;

  updateShadowSelectionFromNode(currentInputNode);
  applyShadowTextOperation(pastedText, shadowInputState.selectionStart, shadowInputState.selectionEnd);
  markSkipBeforeInput('insertFromPaste');
  handleInputEvent(event, currentInputNode);
}

// Handle cut as explicit deletion fallback.
function handleCut(event) {
  if (!isEventFromActiveComposerTarget(event.target)) return;
  updateShadowSelectionFromNode(currentInputNode);
  applyShadowTextOperation('', shadowInputState.selectionStart, shadowInputState.selectionEnd);
  markSkipBeforeInput('deleteByCut');
  handleInputEvent(event, currentInputNode);
}

// Handle drop as explicit insertion fallback.
function handleDrop(event) {
  if (!isEventFromActiveComposerTarget(event.target)) return;
  const droppedText = event.dataTransfer ? event.dataTransfer.getData('text/plain') : '';
  if (typeof droppedText !== 'string') return;

  updateShadowSelectionFromNode(currentInputNode);
  applyShadowTextOperation(droppedText, shadowInputState.selectionStart, shadowInputState.selectionEnd);
  markSkipBeforeInput('insertFromDrop');
  handleInputEvent(event, currentInputNode);
}

// Small async delay helper used for bounded pre-send backfill retries.
function waitFor(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// Infer whether a message node represents user or assistant content.
function inferRoleFromMessageNode(node) {
  if (!node) return null;

  // Prefer explicit author-role attributes when available.
  const explicitRole = node.getAttribute('data-message-author-role');
  if (explicitRole === 'user' || explicitRole === 'assistant') return explicitRole;

  // Fall back to common test ids and aria labels exposed in ChatGPT markup.
  const testId = String(node.getAttribute('data-testid') || '').toLowerCase();
  const ariaLabel = String(node.getAttribute('aria-label') || '').toLowerCase();
  const className = String(node.className || '').toLowerCase();

  if (testId.includes('user') || ariaLabel.includes('user') || className.includes('user')) return 'user';
  if (testId.includes('assistant') || ariaLabel.includes('assistant') || className.includes('assistant')) return 'assistant';

  // Inspect descendants for explicit role hints when wrapper node is ambiguous.
  const descendantWithRole = node.querySelector('[data-message-author-role]');
  if (descendantWithRole) {
    const descendantRole = descendantWithRole.getAttribute('data-message-author-role');
    if (descendantRole === 'user' || descendantRole === 'assistant') return descendantRole;
  }

  return null;
}

// Remove likely widget/telemetry artifacts while preserving natural language prose.
function stripWidgetLikeData(text) {
  const raw = String(text || '');
  if (!raw) return '';

  // Drop coordinate-style tuples and similarly dense numeric triplets.
  let cleaned = raw.replace(/\b-?\d{1,3}(?:\.\d+)?\s*,\s*-?\d{1,3}(?:\.\d+)?(?:\s*,\s*-?\d{1,3}(?:\.\d+)?){0,2}\b/g, ' ');

  // Drop compact metric-like fragments with many numbers/symbols and unit markers.
  cleaned = cleaned.replace(/\b\d{1,4}(?:\.\d+)?\s*(?:°[CF]|%|km\/h|mph|m\/s|hPa|mb|mm|cm|m|km)\b(?:\s*[|/,:;]\s*\d{1,4}(?:\.\d+)?\s*(?:°[CF]|%|km\/h|mph|m\/s|hPa|mb|mm|cm|m|km)\b)+/gi, ' ');

  // Remove punctuation-heavy number runs commonly emitted by structured UI widgets.
  cleaned = cleaned.replace(/\b(?:[-+]?[\d.,]{2,}\s*[%°]?\s*[/|,:;]\s*){2,}[-+]?[\d.,]{2,}\s*[%°]?\b/g, ' ');

  return cleaned.replace(/\s+/g, ' ').trim();
}

// Extract full visible text content from a message node using resilient fallbacks.
function extractMessageContent(node) {
  if (!node) return '';

  // Prefer known content containers first for cleaner extraction.
  const contentCandidate =
    node.querySelector('[data-message-content]') ||
    node.querySelector('.markdown.prose') ||
    node.querySelector('.prose') ||
    node.querySelector('.markdown') ||
    node;

  const extractedText = contentCandidate.innerText || contentCandidate.textContent || '';
  const cleanedText = stripWidgetLikeData(extractedText);
  return normalizeText(cleanedText);
}

// Normalize a raw DOM node into the canonical captured message shape.
function normalizeCapturedMessage(node) {
  const role = inferRoleFromMessageNode(node);
  const content = extractMessageContent(node);

  // Skip nodes that cannot be reliably mapped into a useful message.
  if (!role || !content) return null;

  return {
    role,
    content,
    timestamp: new Date().toISOString()
  };
}

// Build a stable deduplication key to avoid re-adding unchanged messages.
function buildMessageDedupKey(message) {
  return `${message.role}::${normalizeText(message.content)}`;
}

// Reset captured conversation state when observation mode is reset or switched.
function resetConversationCaptureState(reason) {
  conversationCaptureState.conversationId = null;
  conversationCaptureState.messages = [];
  conversationCaptureState.seenMessageKeys = new Set();
  conversationCaptureState.hasBackfilled = false;

  console.log('[SafeSignal][content] Conversation capture state reset.', { reason });
}

// Initialize capture state for a specific conversation before collecting messages.
function initializeConversationCaptureState(conversationId) {
  conversationCaptureState.conversationId = conversationId;
  conversationCaptureState.messages = [];
  conversationCaptureState.seenMessageKeys = new Set();
  conversationCaptureState.hasBackfilled = false;
}

// Append a captured message only if it has not already been seen for this conversation.
function appendCapturedMessageIfNew(message) {
  if (!message) return false;

  const key = buildMessageDedupKey(message);
  if (conversationCaptureState.seenMessageKeys.has(key)) return false;

  conversationCaptureState.seenMessageKeys.add(key);
  conversationCaptureState.messages.push(message);
  return true;
}

// Scrape the current thread and append new unique messages to capture state.
function captureConversationSnapshot(options = {}) {
  const { isBackfill = false } = options;
  const context = getCurrentConversationContext();

  // Capture only while actively observing a matching ChatGPT conversation.
  if (!observationState.isActive || context.platform !== 'chatgpt' || !context.conversationId) {
    return [];
  }
  if (conversationCaptureState.conversationId !== context.conversationId) {
    return [];
  }

  const nodes = getChatGptMessageNodes();
  const newlyCaptured = [];

  for (const node of nodes) {
    const normalized = normalizeCapturedMessage(node);
    if (!normalized) continue;

    if (appendCapturedMessageIfNew(normalized)) {
      newlyCaptured.push(normalized);
    }
  }

  // Mark first-pass thread backfill as complete for this active conversation.
  if (isBackfill) {
    conversationCaptureState.hasBackfilled = true;
  }

  // Emit capture logs for debugging and auditability during research runs.
  if (newlyCaptured.length > 0) {
    console.log('[SafeSignal][content] Captured conversation messages.', {
      conversationId: context.conversationId,
      newlyCapturedCount: newlyCaptured.length,
      totalCapturedCount: conversationCaptureState.messages.length,
      isBackfill
    });
  }

  return newlyCaptured;
}

// Compute a fingerprint for the latest assistant message to detect render stabilization.
function getLatestAssistantMessageFingerprint() {
  const nodes = getChatGptMessageNodes();

  for (let index = nodes.length - 1; index >= 0; index -= 1) {
    const node = nodes[index];
    const role = inferRoleFromMessageNode(node);
    if (role !== 'assistant') continue;

    const content = extractMessageContent(node);
    if (!content) return null;
    return `${role}::${normalizeText(content)}`;
  }

  return null;
}

// Check whether a node is relevant to conversation content updates.
function isRelevantConversationMutationNode(node, root) {
  if (!node) return false;

  const elementNode = node.nodeType === Node.TEXT_NODE ? node.parentElement : node;
  if (!elementNode || !root.contains(elementNode)) return false;
  if (elementNode.nodeType !== Node.ELEMENT_NODE) return false;

  // Restrict capture triggers to message-level structures and content containers.
  if (
    elementNode.matches('[data-message-author-role]') ||
    elementNode.matches('article[data-testid*="conversation-turn"]') ||
    elementNode.matches('div[data-testid*="conversation-turn"]') ||
    elementNode.matches('[data-message-content], .markdown, .prose')
  ) {
    return true;
  }

  return Boolean(
    elementNode.closest('[data-message-author-role], article[data-testid*="conversation-turn"], div[data-testid*="conversation-turn"]')
  );
}

// Determine whether a mutation batch is relevant to conversation message changes.
function hasRelevantConversationMutation(mutationList, root) {
  if (!root || !mutationList || mutationList.length === 0) return false;

  for (const mutation of mutationList) {
    if (mutation.type === 'childList') {
      for (const node of mutation.addedNodes) {
        if (isRelevantConversationMutationNode(node, root)) return true;
      }
      for (const node of mutation.removedNodes) {
        if (isRelevantConversationMutationNode(node, root)) return true;
      }
    }

    if (mutation.type === 'characterData') {
      if (isRelevantConversationMutationNode(mutation.target, root)) return true;
    }
  }

  return false;
}

// Stop and clean up the conversation-level observer lifecycle.
function stopConversationObserver(reason) {
  if (conversationObserver) {
    conversationObserver.disconnect();
  }

  if (conversationObserverDebounceTimer) {
    clearTimeout(conversationObserverDebounceTimer);
  }

  conversationObserver = null;
  conversationObserverRoot = null;
  conversationObserverConversationId = null;
  conversationObserverDebounceTimer = null;
  lastAssistantFingerprintSeen = null;

  console.log('[SafeSignal][content] Conversation observer stopped.', { reason });
}

// Debounce conversation capture so streaming assistant updates settle before capture.
function scheduleDebouncedConversationCapture(reason) {
  if (conversationObserverDebounceTimer) {
    clearTimeout(conversationObserverDebounceTimer);
  }

  conversationObserverDebounceTimer = setTimeout(() => {
    conversationObserverDebounceTimer = null;

    // Skip capture when no longer actively observing a conversation.
    if (!observationState.isActive || !conversationObserverRoot) return;

    // Throttle expensive capture passes during mutation bursts.
    const now = Date.now();
    if (now - lastConversationCaptureProcessedAt < CONVERSATION_CAPTURE_MIN_INTERVAL_MS) {
      scheduleDebouncedConversationCapture('throttle-retry');
      return;
    }

    // Wait for assistant output to stabilize across debounce windows.
    const latestAssistantFingerprint = getLatestAssistantMessageFingerprint();
    if (latestAssistantFingerprint && latestAssistantFingerprint !== lastAssistantFingerprintSeen) {
      lastAssistantFingerprintSeen = latestAssistantFingerprint;
      scheduleDebouncedConversationCapture('await-assistant-stabilization');
      return;
    }

    lastConversationCaptureProcessedAt = Date.now();
    const newlyCaptured = captureConversationSnapshot();

    if (newlyCaptured.length > 0) {
      sendAppendMessages(newlyCaptured);

      console.log('[SafeSignal][content] Debounced conversation capture completed.', {
        reason,
        newlyCapturedCount: newlyCaptured.length
      });
    }
  }, CONVERSATION_OBSERVER_DEBOUNCE_MS);
}

// Start observing only the active conversation root for relevant message mutations.
function startConversationObserver() {
  const context = getCurrentConversationContext();
  if (!observationState.isActive) return;
  if (context.platform !== 'chatgpt' || !context.conversationId) return;

  const root = getChatGptConversationRoot();
  if (!root) return;

  // Avoid reconnect churn when observer is already correctly attached.
  const alreadyObservingSameTarget =
    conversationObserver &&
    conversationObserverRoot === root &&
    conversationObserverConversationId === context.conversationId;
  if (alreadyObservingSameTarget) return;

  if (conversationObserver) {
    stopConversationObserver('rebind-new-conversation-root');
  }

  conversationObserver = new MutationObserver((mutationList) => {
    if (!observationState.isActive) return;
    if (!conversationObserverRoot) return;
    if (!hasRelevantConversationMutation(mutationList, conversationObserverRoot)) return;

    scheduleDebouncedConversationCapture('relevant-conversation-mutation');
  });

  conversationObserver.observe(root, {
    childList: true,
    subtree: true,
    characterData: true
  });

  conversationObserverRoot = root;
  conversationObserverConversationId = context.conversationId;
  lastAssistantFingerprintSeen = getLatestAssistantMessageFingerprint();

  console.log('[SafeSignal][content] Conversation observer started.', {
    conversationId: conversationObserverConversationId
  });
}

// Find the active chat composer node for supported platforms.
function findChatInputNode() {
  const platform = getPlatform();

  // ChatGPT commonly exposes a textarea with this id.
  if (platform === 'chatgpt') {
    const chatGptNode =
      document.querySelector('textarea#prompt-textarea') ||
      document.querySelector('textarea[data-id="root"]') ||
      document.querySelector('textarea');

    if (chatGptNode) return chatGptNode;
  }

  // Claude commonly uses a contenteditable composer and may also expose textarea fallbacks.
  if (platform === 'claude') {
    const claudeNode =
      document.querySelector('div[contenteditable="true"][role="textbox"]') ||
      document.querySelector('div[contenteditable="true"]') ||
      document.querySelector('textarea');

    if (claudeNode) return claudeNode;
  }

  // Fallback for dynamic UIs where the active element is the composer.
  const active = document.activeElement;
  if (active && active.matches('textarea, input[type="text"], div[contenteditable="true"]')) {
    return active;
  }

  return null;
}

// Build and send a flagged event message to the extension background worker.
// Ensure a backfill attempt is completed before payload snapshot is read.
async function ensureConversationBackfillBeforeSend() {
  if (!chrome.runtime?.id) {
    console.warn('[SafeSignal][content] Extension context invalidated, skipping send.');
    return;
  }

  const context = getCurrentConversationContext();

  // Backfill sync is only relevant for active ChatGPT conversation captures.
  if (!observationState.isActive || context.platform !== 'chatgpt' || !context.conversationId) {
    return;
  }

  if (conversationCaptureState.conversationId !== context.conversationId) {
    initializeConversationCaptureState(context.conversationId);
  }

  for (let attempt = 0; attempt < PRE_SEND_BACKFILL_MAX_ATTEMPTS; attempt += 1) {
    const shouldMarkBackfill = !conversationCaptureState.hasBackfilled;
    captureConversationSnapshot({ isBackfill: shouldMarkBackfill });

    const root = getChatGptConversationRoot();
    const observedNodeCount = root ? getChatGptMessageNodes().length : 0;

    // Proceed once we have captured messages, or when root is present and truly empty.
    if (conversationCaptureState.messages.length > 0) {
      return;
    }
    if (root && observedNodeCount === 0) {
      return;
    }

    // Retry when the conversation root/messages are still mounting.
    await waitFor(PRE_SEND_BACKFILL_RETRY_MS);
  }
}

async function sendFlaggedEvent(flaggedText, matchedPattern) {
  if (!chrome.runtime?.id) {
    console.warn('[SafeSignal][content] Extension context invalidated, skipping send.');
    return;
  }

  await ensureConversationBackfillBeforeSend();

  const context = getCurrentConversationContext();

  // Clone captured conversation messages at send time to avoid shared mutable references.
  const conversationMessagesSnapshot = conversationCaptureState.messages.map((message) => ({
    role: message.role,
    content: message.content,
    timestamp: message.timestamp
  }));

  const payload = {
    type: FLAGGED_EVENT_TYPE,
    flaggedText,
    matchedPattern,
    platform: context.platform,
    conversationId: context.conversationId,
    triggerEventId: observationState.activatedAt, // explicit trigger ref
    conversationMessages: conversationMessagesSnapshot,
    timestamp: new Date().toISOString()
  };

  return new Promise((resolve) => {
    chrome.runtime.sendMessage(payload, (response) => {
      // Chrome may throw lastError if the receiver is unavailable during reloads.
      if (chrome.runtime.lastError) {
        console.warn('[SafeSignal][content] Failed to send flagged event.', {
          error: chrome.runtime.lastError.message
        });
        resolve(null);
        return;
      }

      console.log('[SafeSignal][content] Flagged event sent.', {
        matchedPattern,
        response
      });

      resolve(response || null);
    });
  });
}

function sendAppendMessages(newMessages) {
  if (!chrome.runtime?.id || !observationState.isActive || !observationState.activatedAt) return;

  const payload = {
    type: APPEND_MESSAGES_TYPE,
    conversationId: observationState.conversationId,
    triggerEventId: observationState.activatedAt,
    newMessages: newMessages
  };

  chrome.runtime.sendMessage(payload, (response) => {
    if (chrome.runtime.lastError) {
      console.warn('[SafeSignal][content] Failed to append messages.',
        chrome.runtime.lastError
      );
      return;
    }
    console.log('[SafeSignal][content] Appended new messages to event.', response);
  });
}

// Reset observation mode cleanly when conversation context changes.
function resetObservationMode(reason) {
  // Skip no-op resets to avoid noisy logs.
  const hasActiveObserver = Boolean(conversationObserver);
  const hasActiveInputPolling = Boolean(inputPollingIntervalId);
  if (!observationState.isActive && !observationState.conversationId && !hasActiveObserver && !hasActiveInputPolling) return;

  stopConversationObserver(reason);
  stopInputPolling();
  lastObservedInputText = '';

  observationState.isActive = false;
  observationState.conversationId = null;
  observationState.activatedAt = null;
  observationState.trigger = null;
  resetConversationCaptureState(reason);

  console.log('[SafeSignal][content] Observation mode reset.', { reason });
}

// Activate observation mode for the current conversation after a tripwire event.
function activateObservationMode(flaggedText, matchedPattern) {
  const context = getCurrentConversationContext();

  // Observation mode trigger for this phase is scoped to ChatGPT conversation URLs.
  if (context.platform !== 'chatgpt' || !context.conversationId) {
    console.log('[SafeSignal][content] Tripwire fired without ChatGPT conversation context.', {
      platform: context.platform,
      url: context.url
    });
    return;
  }

  // If mode is already active for a different conversation, reset before re-activating.
  if (observationState.isActive && observationState.conversationId !== context.conversationId) {
    resetObservationMode('conversation-switch-before-reactivation');
  }

  // Store active observation state for this conversation.
  observationState.isActive = true;
  observationState.conversationId = context.conversationId;
  observationState.activatedAt = new Date().toISOString();
  observationState.trigger = {
    matchedPattern,
    flaggedText
  };

  // Perform a full conversation backfill the first time this conversation is observed.
  const shouldBackfill =
    conversationCaptureState.conversationId !== context.conversationId ||
    conversationCaptureState.hasBackfilled === false;

  if (shouldBackfill) {
    initializeConversationCaptureState(context.conversationId);

    // Delay first backfill so ChatGPT has time to finish rendering prior turns.
    setTimeout(() => {
      const latestContext = getCurrentConversationContext();
      if (!observationState.isActive) return;
      if (observationState.conversationId !== context.conversationId) return;
      if (latestContext.conversationId !== context.conversationId) return;

      captureConversationSnapshot({ isBackfill: true });
    }, BACKFILL_RENDER_SETTLE_DELAY_MS);
  }

  // Start or refresh conversation-specific observer lifecycle.
  startConversationObserver();

  console.log('[SafeSignal][content] Observation mode activated.', {
    conversationId: observationState.conversationId,
    matchedPattern
  });
}

// Watch for route/conversation changes and reset observation mode on navigation.
function syncObservationStateWithRoute() {
  const context = getCurrentConversationContext();
  const currentConversationId = context.conversationId;

  // Initialize route tracker on first run.
  if (!hasObservedConversationContext) {
    hasObservedConversationContext = true;
    lastObservedConversationId = currentConversationId;
    return;
  }

  // Ignore when route did not change.
  if (lastObservedConversationId === currentConversationId) {
    return;
  }

  const previousConversationId = lastObservedConversationId;
  lastObservedConversationId = currentConversationId;

  // Reset mode when conversation id changed or route moved off a conversation.
  stopInputPolling();
  lastObservedInputText = '';
  resetShadowState();
  resetObservationMode('navigation-change');

  console.log('[SafeSignal][content] Conversation context changed.', {
    previousConversationId,
    currentConversationId
  });
}

// Process input text through shared detection/dedupe/observation flow.
async function processInputText(text) {
  const normalizedText = normalizeText(text);

  // Skip work when input content has not changed since the last check.
  if (normalizedText === lastObservedInputText) return;
  lastObservedInputText = normalizedText;

  const matchedPattern = findMatchedPattern(text);
  if (!matchedPattern) return;

  // Avoid re-sending the exact same match for identical text content.
  const signature = `${normalizedText}::${matchedPattern}`;
  if (signature === lastSentSignature) return;

  lastSentSignature = signature;
  activateObservationMode(text, matchedPattern);
  await sendFlaggedEvent(text, matchedPattern);
}

// Handle each input update, detect concerning language, and forward matches.
async function handleInputEvent(event = null, polledNode = null) {
  // Keep observation mode aligned with route before processing input.
  syncObservationStateWithRoute();

  const sourceNode = polledNode || (event && event.target ? event.target : currentInputNode);
  // Use shadow text as primary source because React-controlled textarea may hide value/textContent.
  let text = shadowInputState.shadowText;

  // If shadow state is marked desynced, try a best-effort native fallback before detection.
  if (shadowInputState.isDesynced) {
    const fallbackText = getNodeText(sourceNode);
    if (fallbackText) {
      shadowInputState.shadowText = fallbackText;
      shadowInputState.isDesynced = false;
      shadowInputState.lastUpdatedAt = Date.now();
      text = fallbackText;
    }
  }

  await processInputText(text);
}

// Attach listeners to the latest detected composer and detach stale listeners.
function bindInputNode(node) {
  if (!node) return;

  // Keep polling alive even when the same node remains bound.
  if (node === currentInputNode) {
    startInputPolling(currentInputNode);
    return;
  }

  stopInputPolling();
  resetShadowState();
  currentInputNode = node;

  initShadowState(currentInputNode);
  lastObservedInputText = normalizeText(shadowInputState.shadowText);
  startInputPolling(currentInputNode);

  console.log('[SafeSignal][content] Bound input listener.', {
    platform: getPlatform(),
    nodeType: currentInputNode.tagName
  });
}

// Watch DOM mutations so we can re-bind when chat composers are re-rendered.
const observer = new MutationObserver(() => {
  // Keep route-aware state synced on every meaningful DOM cycle.
  syncObservationStateWithRoute();
  bindInputNode(findChatInputNode());

  // Attempt observer start if root arrives after observation mode activation.
  startConversationObserver();
});

// Begin observing document changes once script is loaded.
observer.observe(document.documentElement, {
  childList: true,
  subtree: true
});

// Inject main-world bridge and listen for text updates posted back to content script.
injectMainWorldBridgeScript();
attachInjectedBridgeMessageListener();

// Attempt immediate binding in case composer already exists.
bindInputNode(findChatInputNode());

// Initialize route-aware observation tracking on startup.
syncObservationStateWithRoute();
