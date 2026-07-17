/**
 * SafeSignal background service worker.
 *
 * Responsibilities:
 * 1) Receive flagged events from content.js.
 * 2) Persist events in chrome.storage.local.
 * 3) Log every flagged event for debugging.
 */

// Startup log to verify service worker activation.
console.log('[SafeSignal][background] Service worker initialized.');

// Storage key used to persist all flagged event records.
const FLAGGED_EVENTS_KEY = 'flaggedEvents';

// Message type expected from content.js.
const FLAGGED_EVENT_TYPE = 'SAFE_SIGNAL_FLAGGED_EVENT';

// ID for identifying incoming messages from content script
const APPEND_MESSAGES_TYPE = 'SAFE_SIGNAL_APPEND_CONVERSATION_MESSAGES';
const INFERENCE_ENDPOINT = 'http://localhost:8000/predict';
const INFERENCE_TIMEOUT_MS = 2000;

// Validate that a single conversation message has the expected shape.
function isValidConversationMessage(message) {
  if (!message || typeof message !== 'object') return false;

  return (
    (message.role === 'user' || message.role === 'assistant') &&
    typeof message.content === 'string' &&
    typeof message.timestamp === 'string'
  );
}

// Validate flagged event payload using a two-tier approach:
// 1) base flagged-event fields must be valid
// 2) conversationMessages is optional, but if present it must be valid
function validateFlaggedEventPayload(message) {
  if (!message || typeof message !== 'object') {
    return { isValid: false, reason: 'payload-missing-or-not-object' };
  }

  const hasValidBaseFields =
    message.type === FLAGGED_EVENT_TYPE &&
    typeof message.flaggedText === 'string' &&
    typeof message.matchedPattern === 'string' &&
    typeof message.platform === 'string' &&
    typeof message.timestamp === 'string';

  if (!hasValidBaseFields) {
    return { isValid: false, reason: 'invalid-base-fields' };
  }

  if (typeof message.conversationMessages === 'undefined') {
    return { isValid: true, reason: null };
  }

  if (!Array.isArray(message.conversationMessages)) {
    return { isValid: false, reason: 'conversationMessages-not-array' };
  }

  for (const conversationMessage of message.conversationMessages) {
    if (!isValidConversationMessage(conversationMessage)) {
      return { isValid: false, reason: 'invalid-conversation-message-shape' };
    }
  }

  return { isValid: true, reason: null };
}

// Normalize conversation messages so each stored event has a stable shape.
function normalizeConversationMessages(message) {
  if (!Array.isArray(message.conversationMessages)) return [];

  return message.conversationMessages.map((conversationMessage) => ({
    role: conversationMessage.role,
    content: conversationMessage.content,
    timestamp: conversationMessage.timestamp
  }));
}

// Fetch a local model prediction for the captured conversation.
async function fetchPrediction(conversationMessages, triggerEventId) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), INFERENCE_TIMEOUT_MS);

  try {
    const conversation = Array.isArray(conversationMessages)
      ? conversationMessages.map((message) => ({
          role: message.role,
          content: message.content
        }))
      : [];

    const requestBody = { conversation };
    if (typeof triggerEventId === 'string' && triggerEventId.trim().length > 0) {
      requestBody.request_id = triggerEventId;
    }

    const response = await fetch(INFERENCE_ENDPOINT, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify(requestBody),
      signal: controller.signal
    });

    if (!response.ok) {
      console.warn('[SafeSignal][background] Prediction fetch failed; continuing without prediction.', {
        reason: `non-200-status:${response.status}`
      });
      return null;
    }

    let body;
    try {
      body = await response.json();
    } catch (error) {
      console.warn('[SafeSignal][background] Prediction fetch failed; continuing without prediction.', {
        reason: `invalid-json:${error.message}`
      });
      return null;
    }

    const hasValidShape =
      body &&
      typeof body === 'object' &&
      typeof body.label === 'string' &&
      typeof body.probability === 'number' &&
      typeof body.threshold === 'number' &&
      typeof body.model_id === 'string' &&
      typeof body.contract_version === 'string';

    if (!hasValidShape) {
      console.warn('[SafeSignal][background] Prediction fetch failed; continuing without prediction.', {
        reason: 'malformed-response-body'
      });
      return null;
    }

    return {
      label: body.label,
      probability: body.probability,
      threshold: body.threshold,
      model_id: body.model_id,
      contract_version: body.contract_version,
      fetched_at: new Date().toISOString()
    };
  } catch (error) {
    const isTimeout = error && error.name === 'AbortError';
    console.warn('[SafeSignal][background] Prediction fetch failed; continuing without prediction.', {
      reason: isTimeout ? `timeout-${INFERENCE_TIMEOUT_MS}ms` : `network-or-fetch-error:${error.message}`
    });
    return null;
  } finally {
    clearTimeout(timeoutId);
  }
}

// Read existing events, append the new event, and persist back to storage.
function appendFlaggedEvent(eventRecord) {
  return new Promise((resolve, reject) => {
    chrome.storage.local.get([FLAGGED_EVENTS_KEY], (result) => {
      if (chrome.runtime.lastError) {
        reject(new Error(chrome.runtime.lastError.message));
        return;
      }

      const existingEvents = Array.isArray(result[FLAGGED_EVENTS_KEY])
        ? result[FLAGGED_EVENTS_KEY]
        : [];

      const updatedEvents = [...existingEvents, eventRecord];

      chrome.storage.local.set({ [FLAGGED_EVENTS_KEY]: updatedEvents }, () => {
        if (chrome.runtime.lastError) {
          reject(new Error(chrome.runtime.lastError.message));
          return;
        }

        resolve(updatedEvents.length);
      });
    });
  });
}

// Appends UNIQUE new messages to a specific flagged event in local storage
function handleAppendMessages(message, sendResponse) {
  // append path payload validation
  if (!message.newMessages || !Array.isArray(message.newMessages)) {
    sendResponse({ ok: false, error: 'newMessages is missing or not an array' });
    return;
  }

  chrome.storage.local.get([FLAGGED_EVENTS_KEY], (result) => {
    if (chrome.runtime.lastError) {
      sendResponse({ ok: false, error: chrome.runtime.lastError.message });
      return;
    }

    const events = result[FLAGGED_EVENTS_KEY] || [];

    const targetEventIndex = events.findIndex(e =>
      e.conversationId === message.conversationId &&
      (
        e.triggerEventId === message.triggerEventId ||
        e.timestamp === message.triggerEventId // fallback for legacy data
      )
    );

    if (targetEventIndex === -1) {
      sendResponse({ ok: false, error: 'Target event not found' });
      return;
    }

    const targetEvent = events[targetEventIndex];

    // backwards compatability safety check
    targetEvent.conversationMessages = Array.isArray(targetEvent.conversationMessages)
      ? targetEvent.conversationMessages 
      : [];

    let newMessagesAdded = 0;

    message.newMessages.forEach(newMsg => {
      if (!isValidConversationMessage(newMsg)) return;

      const isDuplicate = targetEvent.conversationMessages.some(
        existingMsg => 
          existingMsg.role === newMsg.role && 
          existingMsg.content === newMsg.content &&
          existingMsg.timestamp === newMsg.timestamp
      );
      if (!isDuplicate) {
        targetEvent.conversationMessages.push(newMsg);
        newMessagesAdded++;
      }
    });

    console.log('[SafeSignal][background] Appending new messages:', message.newMessages);

    chrome.storage.local.set({ [FLAGGED_EVENTS_KEY]: events }, () => {
      if (chrome.runtime.lastError) {
        sendResponse({ ok: false, error: chrome.runtime.lastError.message });
        return;
      }
      sendResponse({ ok: true, appendedCount: newMessagesAdded });
    });
  });
}

// Receive flagged events, store them locally, and acknowledge the sender.
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === APPEND_MESSAGES_TYPE) {
    handleAppendMessages(message, sendResponse);
    return true;
  }

  const validation = validateFlaggedEventPayload(message);
  if (!validation.isValid) {
    console.warn('[SafeSignal][background] Rejected flagged event payload.', {
      reason: validation.reason
    });
    sendResponse({ ok: false, error: validation.reason });
    return;
  }

  const eventRecord = {
    flaggedText: message.flaggedText,
    matchedPattern: message.matchedPattern,
    platform: message.platform,
    conversationId: typeof message.conversationId === 'string' ? message.conversationId : null,
    triggerEventId: typeof message.triggerEventId === 'string' ? message.triggerEventId : null,
    conversationMessages: normalizeConversationMessages(message),
    prediction: null,
    timestamp: message.timestamp
  };

  (async () => {
    try {
      eventRecord.prediction = await fetchPrediction(
        eventRecord.conversationMessages,
        eventRecord.triggerEventId
      );
    } catch (error) {
      // Defensive guard: persist the event even if fetchPrediction unexpectedly throws.
      const reason = error && error.message ? error.message : String(error);
      console.warn('[SafeSignal][background] fetchPrediction threw unexpectedly; storing without prediction.', {
        reason
      });
      eventRecord.prediction = null;
    }

    if (eventRecord.prediction) {
      console.log('[SafeSignal][background] Prediction attached to flagged event.', {
        conversationId: eventRecord.conversationId,
        triggerEventId: eventRecord.triggerEventId,
        prediction: eventRecord.prediction
      });
    } else {
      console.log('[SafeSignal][background] Prediction unavailable; storing flagged event with prediction=null.', {
        conversationId: eventRecord.conversationId,
        triggerEventId: eventRecord.triggerEventId
      });
    }

    appendFlaggedEvent(eventRecord)
      .then((eventCount) => {
        const conversationMessageCount = eventRecord.conversationMessages.length;

        // Required debug log for every flagged event.
        console.log('[SafeSignal][background] Flagged event logged.', {
          event: eventRecord,
          totalEvents: eventCount,
          hasConversationContext: conversationMessageCount > 0,
          conversationMessageCount,
          senderOrigin: sender && sender.origin ? sender.origin : 'unknown'
        });

        sendResponse({ ok: true, eventCount });
      })
      .catch((error) => {
        console.error('[SafeSignal][background] Failed to store flagged event.', {
          error: error.message,
          event: eventRecord
        });

        sendResponse({ ok: false, error: error.message });
      });
  })();

  // Keep the message channel open for asynchronous storage operations.
  return true;
});
