//! Adaptadores de leitura dos pesos TensX para os executores de referência.
use crate::native_weights::{bf16_scales, Bf16Matrix, DeepseekFp4, DeepseekFp8, KimiInt4, MatVec};
use anyhow::{ensure, Context, Result};
use std::borrow::Cow;
use tensx_format::TensxBundle;

pub struct BundleWeights<'a> {
    pub bundle: &'a TensxBundle,
    pub verify: bool,
}

impl BundleWeights<'_> {
    fn bytes(&self, name: &str) -> Result<Cow<'_, [u8]>> {
        let seg = self
            .bundle
            .segment(name)
            .with_context(|| format!("Tensor ausente: {name}"))?;
        if seg.codec == "raw" && !self.verify {
            Ok(Cow::Borrowed(self.bundle.raw_tensor_view(name)?))
        } else {
            Ok(Cow::Owned(
                self.bundle.read_raw_bytes(name, self.verify)?.bytes,
            ))
        }
    }

    pub fn vector(&self, name: &str, size: usize) -> Result<Vec<f32>> {
        let seg = self
            .bundle
            .segment(name)
            .with_context(|| format!("Tensor ausente: {name}"))?;
        ensure!(
            seg.shape.as_deref() == Some(&[size]),
            "Dimensão inválida em {name}"
        );
        let bytes = self.bytes(name)?;
        match seg.dtype.as_deref() {
            Some("BF16") => bf16_scales(&bytes),
            Some("F32") => {
                ensure!(
                    bytes.len() == size.checked_mul(4).context("Dimensão inválida")?,
                    "F32 inválido"
                );
                let out: Vec<_> = bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                ensure!(
                    out.iter().all(|v| v.is_finite()),
                    "Vetor não finito em {name}"
                );
                Ok(out)
            }
            _ => anyhow::bail!("Tipo de vetor não suportado em {name}"),
        }
    }

    pub fn dense(
        &self,
        name: impl Into<String>,
        rows: usize,
        cols: usize,
    ) -> Result<BundleMatrix<'_, '_>> {
        let name = name.into();
        let seg = self
            .bundle
            .segment(&name)
            .with_context(|| format!("Tensor ausente: {name}"))?;
        ensure!(
            seg.shape.as_deref() == Some(&[rows, cols])
                && matches!(seg.dtype.as_deref(), Some("BF16" | "F32")),
            "Matriz densa inválida: {name}"
        );
        Ok(BundleMatrix {
            store: self,
            name,
            scale: None,
            kind: Kind::Dense,
            rows,
            cols,
        })
    }

    pub fn kimi_int4(
        &self,
        prefix: &str,
        rows: usize,
        cols: usize,
    ) -> Result<BundleMatrix<'_, '_>> {
        ensure!(cols > 0 && cols % 32 == 0, "Dimensão int4 inválida");
        let name = format!("{prefix}.weight_packed");
        let scale = format!("{prefix}.weight_scale");
        self.check(&name, &[rows, cols / 8], &["I32"])?;
        self.check(&scale, &[rows, cols / 32], &["BF16", "F32"])?;
        Ok(BundleMatrix {
            store: self,
            name,
            scale: Some(scale),
            kind: Kind::KimiInt4,
            rows,
            cols,
        })
    }

    pub fn deepseek(
        &self,
        prefix: &str,
        rows: usize,
        cols: usize,
        fp4: bool,
    ) -> Result<BundleMatrix<'_, '_>> {
        let name = format!("{prefix}.weight");
        let scale = format!("{prefix}.scale");
        if fp4 {
            ensure!(cols > 0 && cols % 32 == 0, "Dimensão FP4 inválida");
            self.check(&name, &[rows, cols / 2], &["I8", "U8", "F4"])?;
            self.check(&scale, &[rows, cols / 32], &["F8_E8M0", "F8_E8M0FNU"])?;
        } else {
            self.check(&name, &[rows, cols], &["F8_E4M3", "F8_E4M3FN"])?;
            self.check(
                &scale,
                &[rows.div_ceil(32), cols.div_ceil(32)],
                &["F8_E8M0", "F8_E8M0FNU"],
            )?;
        }
        Ok(BundleMatrix {
            store: self,
            name,
            scale: Some(scale),
            kind: if fp4 { Kind::Fp4 } else { Kind::Fp8 },
            rows,
            cols,
        })
    }

    fn check(&self, name: &str, shape: &[usize], dtypes: &[&str]) -> Result<()> {
        let seg = self
            .bundle
            .segment(name)
            .with_context(|| format!("Tensor ausente: {name}"))?;
        ensure!(
            seg.shape.as_deref() == Some(shape)
                && seg.dtype.as_deref().is_some_and(|d| dtypes.contains(&d)),
            "Tensor incompatível: {name}"
        );
        Ok(())
    }

    /// Lê uma linha de embedding BF16 sem materializar a tabela inteira.
    pub fn embedding(
        &self,
        name: &str,
        token: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>> {
        self.check(name, &[rows, cols], &["BF16"])?;
        ensure!(token < rows, "Token fora do vocabulário");
        let start = token.checked_mul(cols).context("Índice inválido")?;
        let seg = self.bundle.segment(name).unwrap();
        let words = if seg.codec == "exponent3" {
            let index = self.bundle.index_wxe1_frames(name)?;
            self.bundle.decode_wxe1_slice_bf16(&index, start, cols)?
        } else {
            let bytes = self.bytes(name)?;
            let a = start.checked_mul(2).context("Índice inválido")?;
            let b = a
                .checked_add(cols.checked_mul(2).context("Índice inválido")?)
                .context("Índice inválido")?;
            return bf16_scales(bytes.get(a..b).context("Embedding truncado")?);
        };
        Ok(words
            .into_iter()
            .map(|w| f32::from_bits((w as u32) << 16))
            .collect())
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Dense,
    KimiInt4,
    Fp4,
    Fp8,
}

pub struct BundleMatrix<'s, 'b> {
    store: &'s BundleWeights<'b>,
    name: String,
    scale: Option<String>,
    kind: Kind,
    rows: usize,
    cols: usize,
}

impl MatVec for BundleMatrix<'_, '_> {
    fn multiply(&self, input: &[f32]) -> Result<Vec<f32>> {
        let data = self.store.bytes(&self.name)?;
        match self.kind {
            Kind::Dense => {
                if self
                    .store
                    .bundle
                    .segment(&self.name)
                    .unwrap()
                    .dtype
                    .as_deref()
                    == Some("BF16")
                {
                    Bf16Matrix::new(&data, self.rows, self.cols)?.multiply(input)
                } else {
                    let count = self
                        .rows
                        .checked_mul(self.cols)
                        .context("Dimensão inválida")?;
                    ensure!(
                        data.len() == count.checked_mul(4).context("Dimensão inválida")?
                            && input.len() == self.cols,
                        "F32 inválido"
                    );
                    let mut out = vec![0.0; self.rows];
                    for (i, bytes) in data.chunks_exact(4).enumerate() {
                        out[i / self.cols] +=
                            f32::from_le_bytes(bytes.try_into().unwrap()) * input[i % self.cols];
                    }
                    ensure!(out.iter().all(|v| v.is_finite()), "Saída F32 inválida");
                    Ok(out)
                }
            }
            Kind::KimiInt4 => {
                let scales = self
                    .store
                    .vector_or_matrix(self.scale.as_deref().unwrap())?;
                KimiInt4::new(&data, &scales, self.rows, self.cols)?.multiply(input)
            }
            Kind::Fp4 | Kind::Fp8 => {
                let scales = self.store.bytes(self.scale.as_deref().unwrap())?;
                if matches!(self.kind, Kind::Fp4) {
                    DeepseekFp4::new(&data, &scales, self.rows, self.cols)?.multiply(input)
                } else {
                    DeepseekFp8::new(&data, &scales, self.rows, self.cols, 32, 32)?.multiply(input)
                }
            }
        }
    }
}

impl BundleWeights<'_> {
    fn vector_or_matrix(&self, name: &str) -> Result<Vec<f32>> {
        let seg = self
            .bundle
            .segment(name)
            .with_context(|| format!("Tensor ausente: {name}"))?;
        let bytes = self.bytes(name)?;
        match seg.dtype.as_deref() {
            Some("BF16") => bf16_scales(&bytes),
            Some("F32") => {
                ensure!(bytes.len() % 4 == 0, "F32 truncado");
                let values: Vec<_> = bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                ensure!(values.iter().all(|v| v.is_finite()), "Escala inválida");
                Ok(values)
            }
            _ => anyhow::bail!("Tipo de escala inválido"),
        }
    }
}
