# SAFE-Chat Browser Extension

This folder contains the source code for the SAFE-Chat Chrome extension. The extension acts as the real-time monitoring interface for the project, quietly observing chat interactions on supported LLM platforms and evaluating them for self-harm or crisis indicators.

It is designed to run entirely locally and prioritizes user privacy by routing data only to your local inference server rather than a cloud endpoint.

## Key Features

* **Local Keyword Tripwire:** The extension actively monitors user input on ChatGPT and Claude for specific crisis keywords (e.g., "end my life", "want to die").


* **Context Capture:** Once a tripwire is triggered, the extension begins observing the DOM to scrape the surrounding multi-turn conversation history.


* **Inference Server Integration:** The background worker packages the scraped conversation and sends a request to the local GCN inference server (`http://localhost:8000/predict`) to get a structural risk prediction.


* **Local Storage Logging:** All flagged events, conversation logs, and server predictions are persisted directly to Chrome's `chrome.storage.local`.



## File Overview

* **`manifest.json`**: The Manifest V3 configuration file detailing required permissions (`activeTab`, `storage`) and host access (`chatgpt.com`, `claude.ai`, and `localhost:8000`).


* **`content.js`**: The isolated-world script that watches the DOM, scrapes message nodes, handles the debounce/observation lifecycles, and manages the tripwire logic.


* **`injected.js`**: A main-world script injected into the page to bypass React's synthetic event pooling. It captures input text directly from the composer and passes it back to the content script via `window.postMessage`.


* **`background.js`**: The service worker responsible for receiving messages from the content script, hitting the local inference API, and writing records to local storage.



## Installation & Setup

To install the extension locally for testing:

1. Open Google Chrome and navigate to `chrome://extensions/`.
2. Toggle **Developer mode** on in the top right corner.
3. Click the **Load unpacked** button in the top left.
4. Select the `safe_chat_plugin` folder from your local cloned repository.

*Note: For the extension to generate risk predictions, you must have the local FastAPI inference server from the `gcn/` directory actively running on port 8000*.