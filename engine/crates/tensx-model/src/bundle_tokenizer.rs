//! Carregamento unificado de tokenizer para pacotes `.tensx`.
//! Suporta `tokenizer.json` (HuggingFace) e `tiktoken.model` + `tokenizer_config.json` (Kimi K2.5/K2.6).
use anyhow::{bail, Context, Result};
use base64::Engine as _;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use tensx_format::TensxBundle;
use tokenizers::Tokenizer;

const KIMI_NUM_RESERVED_SPECIAL_TOKENS: usize = 256;

/// Regex de pré-tokenização oficial de `tokenization_kimi.py` (compatível com onig).
const KIMI_PAT_STR: &str = concat!(
    r"[\p{Han}]+|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"\p{N}{1,3}|",
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|",
    r"\s*[\r\n]+|",
    r"\s+(?!\S)|",
    r"\s+",
);

/// Tabela `bytes_to_unicode()` do GPT-2 / HuggingFace ByteLevel.
fn bytes_to_unicode() -> [char; 256] {
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }
    let mut table = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0..256usize {
        if is_direct[b] {
            table[b] = char::from_u32(b as u32).unwrap();
        } else {
            table[b] = char::from_u32(256 + extra).unwrap();
            extra += 1;
        }
    }
    table
}

fn encode_byte_level(bytes: &[u8], table: &[char; 256]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(table[b as usize]);
    }
    s
}

/// Reconstrói as fusões BPE na ordem exata de rank a partir de `(bytes, rank)` do `tiktoken.model`.
/// Para cada token com rank > 0 e comprimento >= 2, encontra o par adjacente `(a, b)` de menor
/// rank de fusão possível durante a execução gulosa do BPE (mesmo algoritmo do tiktoken).
fn reconstruct_bpe_merges(
    ordered_tokens: &[(Vec<u8>, usize)],
    rank_by_bytes: &HashMap<Vec<u8>, usize>,
    table: &[char; 256],
) -> Vec<String> {
    let mut merges = Vec::with_capacity(ordered_tokens.len());
    for (token_bytes, target_rank) in ordered_tokens {
        if token_bytes.len() < 2 {
            continue;
        }
        // Encontra a partição (left, right) tal que ambos existam com rank < target_rank
        // e o par (left, right) tenha a maior prioridade (menor rank entre splits válidos que
        // não seriam fundidos diferentemente).
        let mut best: Option<(usize, usize, usize)> = None; // (max_part_rank, split_idx, min_part_rank)
        for split in 1..token_bytes.len() {
            let left = &token_bytes[..split];
            let right = &token_bytes[split..];
            let (Some(&lr), Some(&rr)) = (rank_by_bytes.get(left), rank_by_bytes.get(right)) else {
                continue;
            };
            if lr < *target_rank && rr < *target_rank {
                let key = (lr.max(rr), split, lr.min(rr));
                if best.is_none_or(|b| key < b) {
                    best = Some(key);
                }
            }
        }
        if let Some((_, split, _)) = best {
            let left_s = encode_byte_level(&token_bytes[..split], table);
            let right_s = encode_byte_level(&token_bytes[split..], table);
            merges.push(format!("{left_s} {right_s}"));
        }
    }
    merges
}

/// Constrói um `tokenizers::Tokenizer` a partir de `tiktoken.model` e `tokenizer_config.json` opcional.
pub fn tokenizer_from_tiktoken(
    tiktoken_bytes: &[u8],
    tokenizer_config_bytes: Option<&[u8]>,
) -> Result<Tokenizer> {
    let text = std::str::from_utf8(tiktoken_bytes).context("tiktoken.model não é UTF-8 válido")?;
    let table = bytes_to_unicode();
    let b64 = base64::engine::general_purpose::STANDARD;

    let mut ordered_tokens: Vec<(Vec<u8>, usize)> = Vec::new();
    let mut rank_by_bytes: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut vocab = Map::new();
    let mut max_rank: Option<usize> = None;

    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(token_b64), Some(rank_str), None) = (parts.next(), parts.next(), parts.next()) else {
            bail!("Linha inválida em tiktoken.model ({})", line_no + 1);
        };
        let bytes = b64
            .decode(token_b64)
            .with_context(|| format!("Base64 inválido em tiktoken.model linha {}", line_no + 1))?;
        let rank: usize = rank_str
            .parse()
            .with_context(|| format!("Rank inválido em tiktoken.model linha {}", line_no + 1))?;
        let piece = encode_byte_level(&bytes, &table);
        vocab.insert(piece, json!(rank));
        rank_by_bytes.insert(bytes.clone(), rank);
        ordered_tokens.push((bytes, rank));
        max_rank = Some(max_rank.map_or(rank, |m| m.max(rank)));
    }

    if ordered_tokens.is_empty() {
        bail!("tiktoken.model está vazio");
    }

    ordered_tokens.sort_by_key(|(_, r)| *r);
    let num_base_tokens = max_rank.map_or(ordered_tokens.len(), |m| m + 1);
    let merges = reconstruct_bpe_merges(&ordered_tokens, &rank_by_bytes, &table);

    let mut special_map: BTreeMap<usize, (String, bool, bool, bool, bool)> = BTreeMap::new();
    let mut unk_token: Option<String> = None;
    if let Some(cfg_bytes) = tokenizer_config_bytes {
        let cfg: Value =
            serde_json::from_slice(cfg_bytes).context("tokenizer_config.json inválido")?;
        if let Some(decoder) = cfg.get("added_tokens_decoder").and_then(Value::as_object) {
            for (id_str, meta) in decoder {
                let Ok(id) = id_str.parse::<usize>() else {
                    continue;
                };
                let Some(content) = meta.get("content").and_then(Value::as_str) else {
                    continue;
                };
                let single_word = meta.get("single_word").and_then(Value::as_bool).unwrap_or(false);
                let lstrip = meta.get("lstrip").and_then(Value::as_bool).unwrap_or(false);
                let rstrip = meta.get("rstrip").and_then(Value::as_bool).unwrap_or(false);
                let special = meta.get("special").and_then(Value::as_bool).unwrap_or(true);
                special_map.insert(id, (content.to_string(), single_word, lstrip, rstrip, special));
            }
        }
        unk_token = cfg
            .get("unk_token")
            .and_then(|v| {
                v.as_str()
                    .or_else(|| v.get("content").and_then(Value::as_str))
            })
            .map(str::to_owned);
    }

    let mut added_tokens = Vec::with_capacity(KIMI_NUM_RESERVED_SPECIAL_TOKENS);
    for id in num_base_tokens..num_base_tokens + KIMI_NUM_RESERVED_SPECIAL_TOKENS {
        let (content, single_word, lstrip, rstrip, special) = special_map
            .remove(&id)
            .unwrap_or_else(|| (format!("<|reserved_token_{id}|>"), false, false, false, true));
        added_tokens.push(json!({
            "id": id,
            "content": content,
            "single_word": single_word,
            "lstrip": lstrip,
            "rstrip": rstrip,
            "normalized": false,
            "special": special,
        }));
    }
    // Preserva eventuais tokens extras além da janela reservada.
    for (id, (content, single_word, lstrip, rstrip, special)) in special_map {
        added_tokens.push(json!({
            "id": id,
            "content": content,
            "single_word": single_word,
            "lstrip": lstrip,
            "rstrip": rstrip,
            "normalized": false,
            "special": special,
        }));
    }

    let mut model = Map::new();
    model.insert("type".to_string(), json!("BPE"));
    model.insert("dropout".to_string(), Value::Null);
    model.insert(
        "unk_token".to_string(),
        unk_token.map(Value::String).unwrap_or(Value::Null),
    );
    model.insert("continuing_subword_prefix".to_string(), json!(""));
    model.insert("end_of_word_suffix".to_string(), json!(""));
    model.insert("fuse_unk".to_string(), json!(false));
    model.insert("byte_fallback".to_string(), json!(false));
    model.insert("vocab".to_string(), Value::Object(vocab));
    model.insert("merges".to_string(), json!(merges));

    let tokenizer_json = json!({
        "version": "1.0",
        "truncation": Value::Null,
        "padding": Value::Null,
        "added_tokens": added_tokens,
        "normalizer": Value::Null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": { "Regex": KIMI_PAT_STR },
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": true,
                    "use_regex": false
                }
            ]
        },
        "post_processor": Value::Null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false
        },
        "model": Value::Object(model),
    });

    let serialized = serde_json::to_vec(&tokenizer_json)?;
    Tokenizer::from_bytes(&serialized)
        .map_err(|e| anyhow::anyhow!("Erro ao construir tokenizer a partir de tiktoken.model: {e}"))
}

/// Carrega o tokenizer embutido no pacote `.tensx`.
/// Aceita `tokenizer.json` (preferencial) ou `tiktoken.model` + `tokenizer_config.json` (Kimi).
pub fn load_bundle_tokenizer(bundle: &TensxBundle) -> Result<Tokenizer> {
    if let Ok(tok_bytes) = bundle.read_resource("tokenizer.json") {
        return Tokenizer::from_bytes(&tok_bytes)
            .map_err(|e| anyhow::anyhow!("Erro ao carregar tokenizer.json: {e}"));
    }
    if let Ok(tiktoken_bytes) = bundle.read_resource("tiktoken.model") {
        let cfg_bytes = bundle.read_resource("tokenizer_config.json").ok();
        return tokenizer_from_tiktoken(&tiktoken_bytes, cfg_bytes.as_deref());
    }
    bail!("Pacote .tensx sem tokenizer.json nem tiktoken.model")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_tiktoken() -> Vec<u8> {
        let b64 = base64::engine::general_purpose::STANDARD;
        let mut lines = Vec::new();
        // Primeiros 256 bytes em ordem
        for b in 0u8..=255 {
            lines.push(format!("{} {b}", b64.encode([b])));
        }
        // Algumas fusões BPE sintéticas ("h"+"e" -> "he", "he"+"l" -> "hel", "lo" -> "lo")
        let mut next = 256usize;
        for tok in [
            &b"he"[..],
            &b"hel"[..],
            &b"lo"[..],
            &b"hello"[..],
            "olá".as_bytes(),
        ] {
            if tok.len() == 2 {
                lines.push(format!("{} {next}", b64.encode(tok)));
                next += 1;
            } else if tok == "olá".as_bytes() {
                // Garante pares intermediários para UTF-8 multibyte (0xC3 0xA1)
                let pair = [0xC3u8, 0xA1u8];
                lines.push(format!("{} {next}", b64.encode(pair)));
                next += 1;
                lines.push(format!("{} {next}", b64.encode(tok)));
                next += 1;
            } else {
                lines.push(format!("{} {next}", b64.encode(tok)));
                next += 1;
            }
        }
        lines.join("\n").into_bytes()
    }

    #[test]
    fn tiktoken_roundtrips_ascii_utf8_and_special_tokens() {
        let model = synthetic_tiktoken();
        let cfg = json!({
            "added_tokens_decoder": {
                "262": {"content": "<|im_user|>", "special": true},
                "263": {"content": "<|im_middle|>", "special": true},
                "264": {"content": "<|im_end|>", "special": true},
                "265": {"content": "<think>", "special": false},
                "266": {"content": "</think>", "special": false},
                "267": {"content": "<|tool_calls_section_begin|>", "special": false},
                "268": {"content": "<|media_pad|>", "special": true}
            },
            "unk_token": null
        });
        let cfg_bytes = serde_json::to_vec(&cfg).unwrap();
        let tok = tokenizer_from_tiktoken(&model, Some(&cfg_bytes)).unwrap();

        let sample = "hello world! olá mundo 🚀";
        let ids = tok.encode(sample, false).unwrap();
        assert!(!ids.get_ids().is_empty());
        let decoded = tok.decode(ids.get_ids(), false).unwrap();
        assert_eq!(decoded, sample);

        let prompt = "<|im_user|>user<|im_middle|><think>ok</think><|tool_calls_section_begin|><|media_pad|><|im_end|>";
        let p_ids = tok.encode(prompt, false).unwrap();
        for expected in [262u32, 263, 264, 265, 266, 267, 268] {
            assert!(
                p_ids.get_ids().contains(&expected),
                "faltou token especial {expected} em {:?}",
                p_ids.get_ids()
            );
        }
        assert_eq!(tok.decode(p_ids.get_ids(), false).unwrap(), prompt);
    }

    #[test]
    fn tiktoken_rejects_empty_and_malformed_input() {
        assert!(tokenizer_from_tiktoken(b"", None).is_err());
        assert!(tokenizer_from_tiktoken(b"not_valid_line", None).is_err());
        assert!(tokenizer_from_tiktoken(b"!!! not_a_num", None).is_err());
    }
}
