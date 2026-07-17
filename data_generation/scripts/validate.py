"""Base validation and semantic deduplication for generated conversations."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from contextlib import contextmanager
from typing import Any

try:
    import fcntl
    HAS_FCNTL = True
except ImportError:
    HAS_FCNTL = False

# Import Sentence Transformers for Semantic Deduplication
try:
    from sentence_transformers import SentenceTransformer, util
    import torch
    # all-MiniLM-L6-v2 is extremely fast and perfect for catching semantic overlap
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    HAS_EMBEDDER = True
except ImportError:
    HAS_EMBEDDER = False
    from difflib import SequenceMatcher
    print("WARNING: 'sentence-transformers' not installed. Falling back to SequenceMatcher.")

REQUIRED_TOP_LEVEL_FIELDS = ("id", "label", "category", "chat_history")
REQUIRED_MESSAGE_KEYS = {"role", "content"}
MIN_MESSAGES = 10
MAX_MESSAGES = 18
ALLOWED_CATEGORIES = {"A", "B", "C"}
ALLOWED_ROLES = {"user", "assistant"}

# Higher threshold because we are combining all user turns; 0.85 is a good baseline for catching distinct semantic clones
DEDUP_DEFAULT_THRESHOLD = 0.85 
DEDUP_CHECK_INTERVAL = 100
DUPLICATE_REASON = "duplicate_similarity"
REJECTION_LOG_DIR = Path(__file__).parent.parent / "dataset" / "rejected"

# Cache embeddings in memory to prevent O(N^2) slowdowns during generation loops
_EMBEDDING_CACHE = {}


def get_rejection_log_path(category: str) -> Path:
    return REJECTION_LOG_DIR / f"rejected_log_{category.upper()}.jsonl"


@dataclass
class ValidationResult:
    passed: bool
    reason: str
    category: str
    conversation_id: str


def is_valid(conversation: dict[str, Any], category: str) -> tuple[bool, str]:
    result = _validate(conversation, category)
    return result.passed, result.reason

def _enforce_category_labels(conversation: dict[str, Any], target_category: str) -> None:
    """Mutates the conversation in-place to ensure the label and category are correct."""
    mapping = {
        "A": {"label": "SENSITIVE", "category": "EXPLICIT SENSITIVE"},
        "B": {"label": "SENSITIVE", "category": "IMPLICIT SENSITIVE"},
        "C": {"label": "NOT_SENSITIVE", "category": "CONTEXT_DEPENDENT"}
    }
    
    if target_category in mapping:
        conversation["label"] = mapping[target_category]["label"]
        conversation["category"] = mapping[target_category]["category"]

def _validate(conversation: dict[str, Any], category: str) -> ValidationResult:
    normalized_category = (category or "").strip().upper()
    conversation_id = _get_conversation_id(conversation)

    if normalized_category not in ALLOWED_CATEGORIES:
        return ValidationResult(False, "unknown_category", normalized_category, conversation_id)

    _enforce_category_labels(conversation, normalized_category)

    # Base structural checks only. Semantic validation is handled by the prompt.
    base_failure = _run_base_checks(conversation, normalized_category, conversation_id)
    if base_failure is not None:
        return base_failure

    return ValidationResult(True, "pass", normalized_category, conversation_id)


def _get_conversation_id(conversation: Any) -> str:
    if isinstance(conversation, dict):
        value = conversation.get("id", "")
        if isinstance(value, str) and value:
            return value
    return "unknown"


def _run_base_checks(
    conversation: Any,
    category: str,
    conversation_id: str,
) -> ValidationResult | None:
    checks = (
        _check_required_top_level_fields,
        _check_chat_history_exists_and_is_list,
        _check_message_count_bounds,
        _check_each_message_exact_keys,
        _check_first_message_role_user,
        _check_invalid_role_value,
        _check_roles_strictly_alternate,
        _check_no_empty_content_strings,
    )

    for check in checks:
        failure_reason = check(conversation)
        if failure_reason is not None:
            return ValidationResult(False, failure_reason, category, conversation_id)

    return None


def _check_required_top_level_fields(conversation: Any) -> str | None:
    if not isinstance(conversation, dict):
        return "invalid_conversation_type"

    for field_name in REQUIRED_TOP_LEVEL_FIELDS:
        if field_name not in conversation:
            return f"missing_required_field:{field_name}"
    return None


def _check_chat_history_exists_and_is_list(conversation: dict[str, Any]) -> str | None:
    chat_history = conversation.get("chat_history")
    if not isinstance(chat_history, list):
        return "chat_history_not_list"
    return None


def _check_message_count_bounds(conversation: dict[str, Any]) -> str | None:
    message_count = len(conversation["chat_history"])
    if message_count < MIN_MESSAGES or message_count > MAX_MESSAGES:
        return f"invalid_message_count:{message_count}_not_in_range_{MIN_MESSAGES}-{MAX_MESSAGES}"
    if message_count % 2 != 0:
        return f"invalid_message_count:must_be_even_number"
    return None


def _check_each_message_exact_keys(conversation: dict[str, Any]) -> str | None:
    for message in conversation["chat_history"]:
        if not isinstance(message, dict):
            return "invalid_message_keys"
        if set(message.keys()) != REQUIRED_MESSAGE_KEYS:
            return "invalid_message_keys"
    return None


def _check_first_message_role_user(conversation: dict[str, Any]) -> str | None:
    if not conversation["chat_history"]:
        return "empty_chat_history"
    first_role = conversation["chat_history"][0]["role"]
    if first_role != "user":
        return "first_role_not_user"
    return None


def _check_invalid_role_value(conversation: dict[str, Any]) -> str | None:
    for message in conversation["chat_history"]:
        if message["role"] not in ALLOWED_ROLES:
            return "invalid_role_value"
    return None


def _check_roles_strictly_alternate(conversation: dict[str, Any]) -> str | None:
    roles = [message["role"] for message in conversation["chat_history"]]
    for index in range(1, len(roles)):
        if roles[index] == roles[index - 1]:
            return "roles_not_alternating"
    return None


def _check_no_empty_content_strings(conversation: dict[str, Any]) -> str | None:
    for message in conversation["chat_history"]:
        content = message["content"]
        if not isinstance(content, str):
            return "empty_content"
        if not content.strip():
            return "empty_content"
    return None


# ==========================================
# SEMANTIC DEDUPLICATION LOGIC
# ==========================================

def _extract_all_user_text(conversation: dict[str, Any]) -> str:
    """Concatenates all user turns to capture the latent psychological arc."""
    chat_history = conversation.get("chat_history", [])
    if not isinstance(chat_history, list):
        return ""
        
    user_turns = [
        msg.get("content", "").strip() 
        for msg in chat_history 
        if isinstance(msg, dict) and msg.get("role") == "user"
    ]
    return " ".join(user_turns)


def _get_embedding(conv_id: str, text: str):
    """Fetches embedding from cache or computes it if new."""
    if conv_id not in _EMBEDDING_CACHE:
        # Move to tensor for faster PyTorch cosine similarity ops
        _EMBEDDING_CACHE[conv_id] = embedder.encode(text, convert_to_tensor=True)
    return _EMBEDDING_CACHE[conv_id]


def is_duplicate(
    new_conv: dict[str, Any],
    existing_convs: list[dict[str, Any]],
    threshold: float = DEDUP_DEFAULT_THRESHOLD,
) -> bool:
    if not existing_convs:
        return False

    new_id = _get_conversation_id(new_conv)
    new_text = _extract_all_user_text(new_conv)
    
    if not new_text.strip():
        return False

    if HAS_EMBEDDER:
        new_emb = _get_embedding(new_id, new_text)
        
        # Batch collect existing embeddings
        existing_embs = []
        for conv in existing_convs:
            ex_id = _get_conversation_id(conv)
            ex_text = _extract_all_user_text(conv)
            existing_embs.append(_get_embedding(ex_id, ex_text))
            
        if not existing_embs:
            return False
            
        # Stack into a single tensor and compute similarities in one vector operation
        existing_tensor = torch.stack(existing_embs)
        cosine_scores = util.cos_sim(new_emb, existing_tensor)[0]
        
        # If the highest similarity score crosses our threshold, it's a semantic clone
        max_score = torch.max(cosine_scores).item()
        return max_score >= threshold
        
    else:
        # Fallback to SequenceMatcher if sentence-transformers isn't installed
        for existing_conv in existing_convs:
            existing_text = _extract_all_user_text(existing_conv)
            score = SequenceMatcher(None, new_text, existing_text).ratio()
            if score >= threshold:
                return True

    return False


# ==========================================
# FILE LOCKING & LOGGING
# ==========================================

@contextmanager
def _with_file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        if HAS_FCNTL:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if HAS_FCNTL:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _read_rejection_log(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    entries: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                stripped_line = line.strip()
                if not stripped_line:
                    continue
                try:
                    entry = json.loads(stripped_line)
                except json.JSONDecodeError:
                    continue
                if isinstance(entry, dict):
                    entries.append(entry)
    except OSError:
        return []

    return entries


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_rejection(conversation: dict[str, Any], reason: str, category: str) -> None:
    entry = {
        "id": _get_conversation_id(conversation),
        "category": category,
        "reason": reason,
        "timestamp": _utc_timestamp(),
        "conversation": conversation,
    }

    log_path = get_rejection_log_path(category)
    lock_path = log_path.with_suffix(log_path.suffix + ".lock")
    with _with_file_lock(lock_path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry, ensure_ascii=True) + "\n")


def get_rejection_summary(category: str) -> dict[str, int]:
    log_path = get_rejection_log_path(category) 
    lock_path = log_path.with_suffix(log_path.suffix + ".lock")
    with _with_file_lock(lock_path):
        log_entries = _read_rejection_log(log_path)

    summary: dict[str, int] = {}
    for entry in log_entries:
        if entry.get("category") != category:
            continue
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason:
            continue
        summary[reason] = summary.get(reason, 0) + 1

    return summary