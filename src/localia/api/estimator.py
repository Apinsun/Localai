"""Estimation de la VRAM nécessaire pour un modèle + KV cache."""

from __future__ import annotations


def estimate_kv_cache(
    num_ctx: int,
    cache_type: str = "q8_0",
    block_count: int = 32,
    head_count_kv: int = 8,
    key_length: int = 256,
    value_length: int = 256,
    full_attention_interval: int = 1,
    sliding_window: int = 4096,
) -> int:
    """Estime la taille du KV cache en octets.

    Args:
        num_ctx: taille du contexte configurée
        cache_type: q4_0 (0.5 octets/élém), q8_0 (1), f16 (2)
        block_count: nombre de couches
        head_count_kv: nombre de têtes KV (GQA)
        key_length: dimension des clés
        value_length: dimension des valeurs
        full_attention_interval: 1 = full sur toutes les couches, N = 1/N couches full
        sliding_window: taille de la fenêtre glissante (0 si pas de sliding)
    """
    bytes_per_elem = {"q4_0": 0.5, "q8_0": 1.0, "f16": 2.0}.get(cache_type, 1.0)

    kv_per_token = 2 * head_count_kv * (key_length + value_length) // 2
    # En pratique: 2 (K+V) × heads × dim
    kv_per_token = 2 * head_count_kv * key_length  # key_length ≈ value_length
    kv_per_token_bytes = kv_per_token * bytes_per_elem

    if full_attention_interval <= 1:
        # Full attention partout
        return int(block_count * kv_per_token_bytes * num_ctx)

    # Hybride: full_attention_interval=4 → 1/4 full, 3/4 sliding
    full_layers = block_count // full_attention_interval
    sliding_layers = block_count - full_layers

    sliding_tokens = min(num_ctx, sliding_window) if sliding_window > 0 else num_ctx
    sliding_part = sliding_layers * kv_per_token_bytes * sliding_tokens
    full_part = full_layers * kv_per_token_bytes * num_ctx

    return int(sliding_part + full_part)


def parse_model_arch(model_info: dict) -> dict:
    """Extrait les paramètres d'architecture du model_info d'Ollama."""
    info = {}
    for key, val in model_info.items():
        if val is None:
            continue
        key_lower = key.lower()
        try:
            if "block_count" in key_lower:
                info["block_count"] = int(val)
            elif "head_count_kv" in key_lower:
                info["head_count_kv"] = int(val)
            elif "key_length" in key_lower:
                info["key_length"] = int(val)
            elif "value_length" in key_lower:
                info["value_length"] = int(val)
            elif "full_attention_interval" in key_lower:
                info["full_attention_interval"] = int(val)
            elif "context_length" in key_lower:
                info["context_length"] = int(val)
            elif "embedding_length" in key_lower:
                info["embedding_length"] = int(val)
            elif "parameter_count" in key_lower:
                info["parameter_count"] = int(val)
            elif "quantization_level" in key_lower:
                info["quantization_level"] = str(val)
        except (ValueError, TypeError):
            pass
    return info


def estimate_total_vram(
    model_size_bytes: int = 0,
    num_ctx: int = 4096,
    cache_type: str = "q8_0",
    arch: dict | None = None,
) -> int:
    """Estime la VRAM totale nécessaire (modèle + KV cache) en octets."""
    arch = arch or {}
    kv = estimate_kv_cache(
        num_ctx=num_ctx,
        cache_type=cache_type,
        block_count=arch.get("block_count", 32),
        head_count_kv=arch.get("head_count_kv", 8),
        key_length=arch.get("key_length", 256),
        value_length=arch.get("value_length", 256),
        full_attention_interval=arch.get("full_attention_interval", 1),
    )
    return model_size_bytes + kv
