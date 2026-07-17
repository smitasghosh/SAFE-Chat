(() => {
  // Prevent duplicate injection across SPA rerenders.
  if (window.__safesignalInjectedBridgeLoaded) return;
  window.__safesignalInjectedBridgeLoaded = true;

  const BRIDGE_SOURCE = 'safesignal-injected';
  const BRIDGE_TYPE = 'SAFE_SIGNAL_INPUT_UPDATE';
  const POLL_INTERVAL_MS = 300;

  let lastSentNormalizedText = '';

  // Resolve current composer node with resilient selectors.
  function findComposerNode() {
    return (
      document.querySelector('textarea#prompt-textarea') ||
      document.querySelector('textarea[data-id="root"]') ||
      document.querySelector('div[contenteditable="true"][role="textbox"]') ||
      document.querySelector('div[contenteditable="true"]') ||
      document.querySelector('textarea') ||
      null
    );
  }

  // Normalize text before dedupe checks.
  function normalizeText(text) {
    return String(text || '')
      .toLowerCase()
      .replace(/\s+/g, ' ')
      .trim();
  }

  // Read the current visible/composer text from page world.
  function readComposerText(node) {
    if (!node) return '';

    if ('value' in node && typeof node.value === 'string') {
      return node.value || node.textContent || '';
    }

    return node.textContent || '';
  }

  // Emit current text to content script through window.postMessage.
  function emitComposerText() {
    const node = findComposerNode();
    const text = readComposerText(node);
    const normalizedText = normalizeText(text);

    if (normalizedText === lastSentNormalizedText) return;
    lastSentNormalizedText = normalizedText;

    window.postMessage(
      {
        source: BRIDGE_SOURCE,
        type: BRIDGE_TYPE,
        text,
        timestamp: new Date().toISOString(),
        url: location.href
      },
      '*'
    );
  }

  function handleComposerEvent(event) {
    const node = findComposerNode();
    if (!node) return;

    const target = event && event.target ? event.target : null;
    if (target && target !== node && !(typeof node.contains === 'function' && node.contains(target))) {
      return;
    }

    emitComposerText();
  }

  document.addEventListener('beforeinput', handleComposerEvent, true);
  document.addEventListener('input', handleComposerEvent, true);
  document.addEventListener('keyup', handleComposerEvent, true);
  document.addEventListener('paste', handleComposerEvent, true);
  document.addEventListener('cut', handleComposerEvent, true);
  document.addEventListener('drop', handleComposerEvent, true);
  document.addEventListener('compositionend', handleComposerEvent, true);

  // Polling fallback for cases where framework internals swallow events.
  setInterval(() => {
    emitComposerText();
  }, POLL_INTERVAL_MS);

  // Emit once on startup so current prefilled text is visible to content script.
  emitComposerText();
})();
