#[cfg(test)]
pub(crate) mod tests {
    use anyhow::Result;
    use serde_json::json;
    use tokenizers::Tokenizer;
    use tensx_format::TensxBundle;

    pub(crate) fn write_dense_checkpoint(source: &std::path::Path) -> Result<serde_json::Value> {
        let config = json!({
            "model_type":"qwen3", "hidden_size":256, "intermediate_size":256,
            "num_hidden_layers":1, "num_attention_heads":2, "num_key_value_heads":2,
            "head_dim":128, "vocab_size":256, "rms_norm_eps":0.000001,
            "rope_theta":10000.0, "tie_word_embeddings":true
        });
        std::fs::write(source.join("config.json"), serde_json::to_vec(&config)?)?;
        let tokenizer = Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
        let tokenizer_json = tokenizer
            .to_string(false)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        std::fs::write(source.join("tokenizer.json"), tokenizer_json)?;
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut add = |name: &str, shape: &[usize]| {
            let start = data.len();
            let count: usize = shape.iter().product();
            for _ in 0..count {
                data.extend_from_slice(&[0x80, 0x3f]);
            }
            header.insert(
                name.to_owned(),
                json!({
                    "dtype":"BF16", "shape":shape, "data_offsets":[start, data.len()]
                }),
            );
        };
        add("model.embed_tokens.weight", &[256, 256]);
        add("model.norm.weight", &[256]);
        for (name, shape) in [
            ("input_layernorm.weight", vec![256]),
            ("post_attention_layernorm.weight", vec![256]),
            ("self_attn.q_norm.weight", vec![128]),
            ("self_attn.k_norm.weight", vec![128]),
            ("self_attn.q_proj.weight", vec![256, 256]),
            ("self_attn.k_proj.weight", vec![256, 256]),
            ("self_attn.v_proj.weight", vec![256, 256]),
            ("self_attn.o_proj.weight", vec![256, 256]),
            ("mlp.gate_proj.weight", vec![256, 256]),
            ("mlp.up_proj.weight", vec![256, 256]),
            ("mlp.down_proj.weight", vec![256, 256]),
        ] {
            add(&format!("model.layers.0.{name}"), &shape);
        }
        let mut hdr = serde_json::to_vec(&header)?;
        while hdr.len() % 8 != 0 {
            hdr.push(b' ');
        }
        let mut file = (hdr.len() as u64).to_le_bytes().to_vec();
        file.extend(hdr);
        file.extend(data);
        std::fs::write(source.join("model.safetensors"), file)?;
        Ok(config)
    }

    #[test]
    fn compiled_dense_checkpoint_is_validated_without_gpu() -> Result<()> {
        let mut random = [0u8; 16];
        getrandom::getrandom(&mut random).map_err(|e| anyhow::anyhow!("{e}"))?;
        let root = std::env::temp_dir().join(format!("tensx-hf-test-{}", hex::encode(random)));
        std::fs::create_dir(&root)?;
        let result = (|| -> Result<()> {
            let source = root.join("source");
            std::fs::create_dir(&source)?;
            let mut config = write_dense_checkpoint(&source)?;
            let output = root.join("model.tensx");
            crate::supported_compile::compile(&source, &output, None, None, None)?;
            tensx_format::compiler::verify_or_restore(&output, None)?;
            let bundle = TensxBundle::open(&output)?;
            tensx_model::validation::validate_package(&bundle)?;
            config["num_hidden_layers"] = json!(2);
            std::fs::write(source.join("config.json"), serde_json::to_vec(&config)?)?;
            let invalid = root.join("invalid.tensx");
            tensx_format::compiler::compile_model(&source, &invalid, None, None, None)?;
            let invalid_bundle = TensxBundle::open(&invalid)?;
            assert!(tensx_model::validation::validate_package(&invalid_bundle).is_err());
            let rejected = root.join("rejected.tensx");
            assert!(
                crate::supported_compile::compile(&source, &rejected, None, None, None).is_err()
            );
            assert!(!rejected.exists());
            assert!(crate::supported_compile::compile(&source, &output, None, None, None).is_err());
            Ok(())
        })();
        let _ = std::fs::remove_dir_all(root);
        result
    }
}
