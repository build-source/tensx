//! Leitura numérica de pesos de origem para testes dos executores.
//! As operações calculam diretamente sobre os bytes empacotados, sem expandir a matriz inteira.
use anyhow::{ensure, Result};

fn checked_product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| anyhow::anyhow!("Dimensão excede o limite"))
}

/// Matriz Kimi compressed-tensors, int4 simétrico com oito valores por int32.
/// As escalas correspondem a grupos contíguos de 32 colunas.
pub struct KimiInt4<'a> {
    packed: &'a [u8],
    scales: &'a [f32],
    rows: usize,
    cols: usize,
}

impl<'a> KimiInt4<'a> {
    pub fn new(packed: &'a [u8], scales: &'a [f32], rows: usize, cols: usize) -> Result<Self> {
        ensure!(
            rows > 0
                && cols > 0
                && cols % 32 == 0
                && packed.len() == checked_product(rows, cols / 2)?
                && scales.len() == checked_product(rows, cols / 32)?
                && scales.iter().all(|x| x.is_finite() && *x >= 0.0),
            "Matriz Kimi int4 inválida"
        );
        Ok(Self {
            packed,
            scales,
            rows,
            cols,
        })
    }

    pub fn matvec(&self, x: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            x.len() == self.cols && x.iter().all(|v| v.is_finite()),
            "Entrada int4 inválida"
        );
        let mut out = vec![0.0; self.rows];
        for (row, y) in out.iter_mut().enumerate() {
            for (col, &v) in x.iter().enumerate() {
                let byte = self.packed[row * (self.cols / 2) + col / 2];
                let nibble = (byte >> (4 * (col % 2))) & 15;
                let weight = (nibble as i32 - 8) as f32;
                *y += v * weight * self.scales[row * (self.cols / 32) + col / 32];
            }
        }
        Ok(out)
    }
}

/// Formato E2M1 com dois valores por byte, usado pelos especialistas DeepSeek.
pub struct DeepseekFp4<'a> {
    packed: &'a [u8],
    scales_ue8m0: &'a [u8],
    rows: usize,
    cols: usize,
}

fn ue8m0(byte: u8) -> Result<f32> {
    ensure!(byte != 255, "Escala UE8M0 NaN");
    Ok(2.0_f32.powi(byte as i32 - 127))
}

fn e2m1(nibble: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let value = MAG[(nibble & 7) as usize];
    if nibble & 8 != 0 {
        -value
    } else {
        value
    }
}

impl<'a> DeepseekFp4<'a> {
    pub fn new(packed: &'a [u8], scales_ue8m0: &'a [u8], rows: usize, cols: usize) -> Result<Self> {
        ensure!(
            rows > 0
                && cols > 0
                && cols % 32 == 0
                && packed.len() == checked_product(rows, cols / 2)?
                && scales_ue8m0.len() == checked_product(rows, cols / 32)?
                && !scales_ue8m0.contains(&255),
            "Matriz DeepSeek FP4 inválida"
        );
        Ok(Self {
            packed,
            scales_ue8m0,
            rows,
            cols,
        })
    }

    pub fn matvec(&self, x: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            x.len() == self.cols && x.iter().all(|v| v.is_finite()),
            "Entrada FP4 inválida"
        );
        let mut out = vec![0.0; self.rows];
        for (row, y) in out.iter_mut().enumerate() {
            for group in 0..self.cols / 32 {
                let scale = ue8m0(self.scales_ue8m0[row * (self.cols / 32) + group])?;
                for col in group * 32..(group + 1) * 32 {
                    let byte = self.packed[row * (self.cols / 2) + col / 2];
                    let value = e2m1((byte >> (4 * (col % 2))) & 15);
                    *y += x[col] * value * scale;
                }
            }
        }
        Ok(out)
    }
}

/// Converte uma escala BF16 little-endian para o acumulador f32.
pub fn bf16_scales(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(bytes.len() % 2 == 0, "Escalas BF16 truncadas");
    let values: Vec<_> = bytes
        .chunks_exact(2)
        .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
        .collect();
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "Escalas BF16 inválidas"
    );
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kimi_int4_uses_unsigned_nibbles_with_offset_eight() {
        let mut packed = [0x88; 16];
        packed[0] = 0xf0;
        let w = KimiInt4::new(&packed, &[0.5], 1, 32).unwrap();
        let mut x = [0.0; 32];
        x[0] = 1.0;
        x[1] = 2.0;
        assert_eq!(w.matvec(&x).unwrap(), vec![3.0]);
        assert!(KimiInt4::new(&packed, &[], 1, 32).is_err());
    }

    #[test]
    fn deepseek_fp4_sign_scale_and_nibble_order() {
        let mut packed = [0; 16];
        packed[0] = 0x92;
        let w = DeepseekFp4::new(&packed, &[128], 1, 32).unwrap();
        let mut x = [0.0; 32];
        x[0] = 2.0;
        x[1] = 4.0;
        assert_eq!(w.matvec(&x).unwrap(), vec![0.0]);
        assert!(DeepseekFp4::new(&packed, &[255], 1, 32).is_err());
        assert_eq!(bf16_scales(&[0x80, 0x3f]).unwrap(), vec![1.0]);
    }
}

/// Interface de produto matriz-vetor para os componentes de referência.
pub trait MatVec {
    fn multiply(&self, input: &[f32]) -> Result<Vec<f32>>;
}

impl MatVec for KimiInt4<'_> {
    fn multiply(&self, input: &[f32]) -> Result<Vec<f32>> {
        self.matvec(input)
    }
}

impl MatVec for DeepseekFp4<'_> {
    fn multiply(&self, input: &[f32]) -> Result<Vec<f32>> {
        self.matvec(input)
    }
}

/// Matriz BF16 original em ordem de linhas.
pub struct Bf16Matrix<'a> {
    bytes: &'a [u8],
    rows: usize,
    cols: usize,
}

impl<'a> Bf16Matrix<'a> {
    pub fn new(bytes: &'a [u8], rows: usize, cols: usize) -> Result<Self> {
        ensure!(
            rows > 0
                && cols > 0
                && bytes.len() == checked_product(checked_product(rows, cols)?, 2)?,
            "Matriz BF16 inválida"
        );
        Ok(Self { bytes, rows, cols })
    }
}

impl Bf16Matrix<'_> {
    pub fn row(&self, row: usize) -> Result<Vec<f32>> {
        ensure!(row < self.rows, "Token fora da matriz de embeddings");
        let mut out = Vec::with_capacity(self.cols);
        for col in 0..self.cols {
            let i = (row * self.cols + col) * 2;
            let bits = u16::from_le_bytes([self.bytes[i], self.bytes[i + 1]]);
            out.push(f32::from_bits((bits as u32) << 16));
        }
        ensure!(out.iter().all(|v| v.is_finite()), "Embedding BF16 inválido");
        Ok(out)
    }
}

impl MatVec for Bf16Matrix<'_> {
    fn multiply(&self, input: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            input.len() == self.cols && input.iter().all(|v| v.is_finite()),
            "Entrada BF16 inválida"
        );
        let mut out = vec![0.0; self.rows];
        for (row, y) in out.iter_mut().enumerate() {
            for (col, &x) in input.iter().enumerate() {
                let i = (row * self.cols + col) * 2;
                let bits = u16::from_le_bytes([self.bytes[i], self.bytes[i + 1]]);
                *y += x * f32::from_bits((bits as u32) << 16);
            }
        }
        ensure!(
            out.iter().all(|v| v.is_finite()),
            "Matriz BF16 contém valores inválidos"
        );
        Ok(out)
    }
}

/// FP8 E4M3FN com escalas UE8M0 por bloco de linhas e colunas.
pub struct DeepseekFp8<'a> {
    bytes: &'a [u8],
    scales: &'a [u8],
    rows: usize,
    cols: usize,
    block_rows: usize,
    block_cols: usize,
}

fn e4m3fn(byte: u8) -> Result<f32> {
    let exp = (byte >> 3) & 15;
    let mant = byte & 7;
    ensure!(!(exp == 15 && mant == 7), "Peso FP8 NaN");
    let magnitude = if exp == 0 {
        (mant as f32) * 2.0_f32.powi(-9)
    } else {
        (1.0 + mant as f32 / 8.0) * 2.0_f32.powi(exp as i32 - 7)
    };
    Ok(if byte & 128 != 0 {
        -magnitude
    } else {
        magnitude
    })
}

impl<'a> DeepseekFp8<'a> {
    pub fn new(
        bytes: &'a [u8],
        scales: &'a [u8],
        rows: usize,
        cols: usize,
        block_rows: usize,
        block_cols: usize,
    ) -> Result<Self> {
        ensure!(
            rows > 0 && cols > 0 && block_rows > 0 && block_cols > 0,
            "Dimensões FP8 inválidas"
        );
        ensure!(
            bytes.len() == checked_product(rows, cols)?
                && scales.len()
                    == checked_product(rows.div_ceil(block_rows), cols.div_ceil(block_cols))?
                && !scales.contains(&255),
            "Matriz FP8 inválida"
        );
        Ok(Self {
            bytes,
            scales,
            rows,
            cols,
            block_rows,
            block_cols,
        })
    }
}

impl MatVec for DeepseekFp8<'_> {
    fn multiply(&self, input: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            input.len() == self.cols && input.iter().all(|v| v.is_finite()),
            "Entrada FP8 inválida"
        );
        let mut out = vec![0.0; self.rows];
        let scale_cols = self.cols.div_ceil(self.block_cols);
        for (row, y) in out.iter_mut().enumerate() {
            for (col, &x) in input.iter().enumerate() {
                let scale = ue8m0(
                    self.scales[(row / self.block_rows) * scale_cols + col / self.block_cols],
                )?;
                *y += x * e4m3fn(self.bytes[row * self.cols + col])? * scale;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod matrix_tests {
    use super::*;
    #[test]
    fn fp8_values_and_block_scales() {
        let w = DeepseekFp8::new(&[0x38, 0xb8, 0x01, 0x7e], &[127, 128], 2, 2, 1, 2).unwrap();
        let y = w.multiply(&[1.0, 1.0]).unwrap();
        assert_eq!(y[0], 0.0);
        assert_eq!(y[1], (448.0 + 1.0 / 512.0) * 2.0);
        let nan = DeepseekFp8::new(&[0x7f], &[127], 1, 1, 1, 1).unwrap();
        assert!(nan.multiply(&[1.0]).is_err());
    }
    #[test]
    fn bf16_matrix() {
        let w = Bf16Matrix::new(&[0x80, 0x3f, 0x00, 0xc0], 1, 2).unwrap();
        assert_eq!(w.multiply(&[3.0, 2.0]).unwrap(), vec![-1.0]);
    }
}
