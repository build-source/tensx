// Teste de integração CUDA. Execute com cargo test -p tensx-cuda --test moe_group -- --ignored.
use std::ffi::c_void;
use tensx_cuda::{CudaEngine, MoeExpertViews, MoeSelection, Wxe1GpuTensor};
use tensx_format::Wxe1Parts;

#[test]
#[ignore = "requer GPU CUDA, NVRTC e cuBLAS"]
fn async_readback_to_pinned_offsets() -> anyhow::Result<()> {
    let eng = CudaEngine::new(0)?;
    let ids = [7i32, 31, 255];
    let weights = [0.25f32, 0.5, 0.25];
    let gate = [0x3f20u16];
    // Mantém os dados de teste tipados nas mesmas representações usadas pelo roteador.
    let ids_gpu = {
        let bytes: Vec<u16> = ids.iter().flat_map(|v| {
            let b = v.to_ne_bytes();
            [u16::from_ne_bytes([b[0], b[1]]), u16::from_ne_bytes([b[2], b[3]])]
        }).collect();
        eng.upload_u16(&bytes)?
    };
    let weights_gpu = eng.upload_f32(&weights)?;
    let gate_gpu = eng.upload_u16(&gate)?;
    let mut pinned = eng.alloc_pinned(32)?;
    pinned.as_mut_slice().fill(0xa5);
    unsafe {
        eng.download_dtoh_async(pinned.ptr, ids_gpu.ptr, 12)?;
        eng.download_dtoh_async(pinned.ptr.add(12), weights_gpu.ptr, 12)?;
        eng.download_dtoh_async(pinned.ptr.add(24), gate_gpu.ptr, 2)?;
    }
    eng.sync()?;
    let bytes = pinned.as_mut_slice();
    let actual_ids: Vec<i32> = bytes[..12].chunks_exact(4)
        .map(|b| i32::from_ne_bytes(b.try_into().unwrap())).collect();
    let actual_weights: Vec<f32> = bytes[12..24].chunks_exact(4)
        .map(|b| f32::from_ne_bytes(b.try_into().unwrap())).collect();
    assert_eq!(actual_ids, ids);
    assert_eq!(actual_weights, weights);
    assert_eq!(u16::from_ne_bytes(bytes[24..26].try_into().unwrap()), gate[0]);
    assert_eq!(&bytes[26..32], &[0xa5; 6]);
    Ok(())
}

fn weights(rows: usize, cols: usize, seed: usize) -> Wxe1Parts {
    let table = [120, 121, 122, 119, 118, 117, 116];
    let mut common = Vec::with_capacity(rows * cols);
    let mut codes = vec![0u8; rows * cols * 3 / 8];
    let mut escapes = Vec::new();
    let mut offsets = Vec::new();
    for i in 0..rows * cols {
        if i % 256 == 0 {
            offsets.push(escapes.len() as u32);
        }
        let x = i.wrapping_mul(1664525).wrapping_add(seed * 1013903);
        let ex = if x % 19 == 0 {
            110
        } else {
            table[(x >> 8) % 7]
        };
        let sign = ((x >> 11) & 1) as u8;
        common.push((sign << 7) | ((x >> 16) as u8 & 127));
        let code = table.iter().position(|&v| v == ex).unwrap_or(7);
        if code == 7 {
            escapes.push(ex);
        }
        for bit in 0..3 {
            if (code >> bit) & 1 != 0 {
                let pos = i * 3 + bit;
                codes[pos / 8] |= 1 << (pos % 8);
            }
        }
    }
    Wxe1Parts {
        shape: vec![rows, cols],
        common,
        codes,
        escapes,
        table,
        offsets,
        sha256: String::new(),
    }
}

#[test]
#[ignore = "requer GPU CUDA, NVRTC e cuBLAS"]
fn grouped_matches_sequential_and_graph() -> anyhow::Result<()> {
    let eng = CudaEngine::new(0)?;
    let (hidden, inter, count) = (512usize, 256usize, 8usize);
    let mut tensors: Vec<(Wxe1GpuTensor, Wxe1GpuTensor)> = Vec::new();
    for i in 0..count {
        tensors.push((
            eng.upload_wxe1(&weights(2 * inter, hidden, i + 1))?,
            eng.upload_wxe1(&weights(hidden, inter, i + 11))?,
        ));
    }
    let input = eng.upload_u16(&vec![0x3d80; hidden])?;
    let shared = eng.upload_u16(&vec![0x3e00; hidden])?;
    let gate_bits = 0x3f20u16;
    let gate = eng.upload_u16(&[gate_bits])?;
    let lut: Vec<f32> = (0..=u16::MAX)
        .map(|bits| {
            let x = f32::from_bits((bits as u32) << 16);
            1.0 / (1.0 + (-x).exp())
        })
        .collect();
    let gate_weight = lut[gate_bits as usize];
    let gate_lut = eng.upload_f32(&lut)?;
    let route_weights = [
        0.03125f32, 0.0625, 0.09375, 0.125, 0.15625, 0.1875, 0.15625, 0.1875,
    ];
    let weights_buf = eng.upload_f32(&route_weights)?;
    let selection = eng.alloc(count * std::mem::size_of::<MoeExpertViews>())?;
    let gu = eng.alloc(count * 2 * inter * 2)?;
    let mid = eng.alloc(count * inter * 2)?;
    let out = eng.alloc(count * hidden * 2)?;
    let result = eng.alloc(hidden * 2)?;
    let ref_gu = eng.alloc(2 * inter * 2)?;
    let ref_mid = eng.alloc(inter * 2)?;
    let ref_out = eng.alloc(hidden * 2)?;
    let ref_sum = eng.alloc(hidden * 2)?;

    let mut selected = MoeSelection::default();
    for (i, (g, d)) in tensors.iter().enumerate() {
        selected.entries[i] = MoeExpertViews::new(g.as_view(), d.as_view(), count - 1 - i);
    }
    // Verifica também a seleção inteiramente na GPU para uma permutação de especialistas.
    let table_bytes = unsafe {
        std::slice::from_raw_parts(
            selected.entries.as_ptr() as *const u8,
            count * std::mem::size_of::<MoeExpertViews>(),
        )
    };
    let table = eng.upload_bytes(table_bytes)?;
    let ids = eng.upload_u32(&[7, 6, 5, 4, 3, 2, 1, 0])?;
    eng.select_resident_moe(table.ptr, ids.ptr, &selection, count, count)?;
    let run = || -> anyhow::Result<()> {
        eng.moe_group_projection(
            selection.ptr,
            input.ptr,
            gu.ptr,
            2 * inter,
            hidden,
            count,
            false,
        )?;
        eng.moe_group_swiglu(gu.ptr, mid.ptr, inter, count)?;
        eng.moe_group_projection(selection.ptr, mid.ptr, out.ptr, hidden, inter, count, true)?;
        eng.moe_group_reduce(
            shared.ptr,
            gate.ptr,
            out.ptr,
            weights_buf.ptr,
            selection.ptr,
            result.ptr,
            gate_lut.ptr,
            hidden,
            count,
        )
    };
    run()?;
    eng.sync()?;
    let grouped = eng.download_u16(&result, hidden)?;

    for k in 0..count {
        let (g, d) = &tensors[k];
        g.as_view().matvec(&eng, input.ptr, ref_gu.ptr)?;
        let (mut gp, mut mp, mut n) = (ref_gu.ptr, ref_mid.ptr, inter as i32);
        let mut args = [
            &mut gp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        unsafe {
            eng.launch(
                eng.k_moe_gate_up_swiglu,
                ((inter + 255) / 256) as u32,
                256,
                &mut args,
            )?;
        }
        d.as_view().matvec(&eng, ref_mid.ptr, ref_out.ptr)?;
        if k == 0 {
            let (mut a, mut s, mut w, mut h, mut zero) =
                (ref_sum.ptr, shared.ptr, gate_weight, hidden as i32, 1i32);
            let mut args = [
                &mut a as *mut _ as *mut c_void,
                &mut s as *mut _ as *mut c_void,
                &mut w as *mut _ as *mut c_void,
                &mut h as *mut _ as *mut c_void,
                &mut zero as *mut _ as *mut c_void,
            ];
            unsafe {
                eng.launch(
                    eng.k_weighted_add,
                    ((hidden + 255) / 256) as u32,
                    256,
                    &mut args,
                )?;
            }
        }
        let (mut a, mut s, mut w, mut h, mut zero) = (
            ref_sum.ptr,
            ref_out.ptr,
            route_weights[count - 1 - k],
            hidden as i32,
            0i32,
        );
        let mut args = [
            &mut a as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut zero as *mut _ as *mut c_void,
        ];
        unsafe {
            eng.launch(
                eng.k_weighted_add,
                ((hidden + 255) / 256) as u32,
                256,
                &mut args,
            )?;
        }
    }
    eng.sync()?;
    assert_eq!(grouped, eng.download_u16(&ref_sum, hidden)?);

    eng.begin_graph_capture()?;
    let capture_ops = run();
    let graph = eng.end_graph_capture()?;
    capture_ops?;
    eng.launch_graph(&graph)?;
    eng.sync()?;
    assert_eq!(grouped, eng.download_u16(&result, hidden)?);
    // Atualização dos descritores após a captura também deve ser observada no replay.
    eng.set_moe_selection(&selection, &selected, count)?;
    eng.launch_graph(&graph)?;
    eng.sync()?;
    assert_eq!(grouped, eng.download_u16(&result, hidden)?);
    Ok(())
}

#[test]
#[ignore = "requer GPU CUDA, NVRTC e cuBLAS"]
fn async_upload_owns_its_host_staging() -> anyhow::Result<()> {
    let eng = CudaEngine::new(0)?;
    let mut outputs = Vec::new();
    for i in 0..130u16 {
        let dst = eng.alloc(4096 * 2)?;
        let mut source = vec![i; 4096];
        eng.upload_u16_async(&dst, &source)?;
        source.fill(!i);
        outputs.push(dst);
    }
    eng.sync()?;
    for (i, dst) in outputs.iter().enumerate() {
        assert!(eng.download_u16(dst, 4096)?.iter().all(|&v| v == i as u16));
    }
    Ok(())
}

#[test]
#[ignore = "requer GPU CUDA, NVRTC e cuBLAS"]
fn delta_rule_is_repeatable() -> anyhow::Result<()> {
    let eng = CudaEngine::new(0)?;
    let (nk, nv) = (1usize, 2usize);
    let qkv_data: Vec<u16> = (0..(nk * 256 + nv * 128))
        .map(|i| 0x3c00 + ((i * 37) % 512) as u16)
        .collect();
    let qkv = eng.upload_u16(&qkv_data)?;
    let a = eng.upload_u16(&[0x3d00; 2])?;
    let b = eng.upload_u16(&[0x3e00; 2])?;
    let alog = eng.upload_u16(&[0x3d80; 2])?;
    let bias = eng.upload_u16(&[0x3c80; 2])?;
    let initial: Vec<f32> = (0..nv * 128 * 128)
        .map(|i| ((i * 17 % 101) as f32 - 50.0) * 0.0001)
        .collect();
    let original = eng.upload_f32(&initial)?;
    let state = eng.alloc(initial.len() * 4)?;
    let out = eng.alloc(nv * 128 * 2)?;
    let mut reference = None;
    for _ in 0..40 {
        eng.copy_dtod_async(state.ptr, original.ptr, initial.len() * 4)?;
        let (mut q, mut ap, mut bp, mut al, mut dt, mut st, mut o) = (
            qkv.ptr, a.ptr, b.ptr, alog.ptr, bias.ptr, state.ptr, out.ptr,
        );
        let (mut kh, mut vh) = (nk as i32, nv as i32);
        let mut args = [
            &mut q as *mut _ as *mut c_void,
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut al as *mut _ as *mut c_void,
            &mut dt as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut kh as *mut _ as *mut c_void,
            &mut vh as *mut _ as *mut c_void,
        ];
        unsafe {
            eng.launch(eng.k_gated_delta_step, (nv * 4) as u32, 128, &mut args)?;
        }
        eng.sync()?;
        let result = (
            eng.download_u16(&out, nv * 128)?,
            eng.download_bytes_range(state.ptr, initial.len() * 4)?,
        );
        if let Some(ref expected) = reference {
            assert_eq!(&result, expected);
        } else {
            reference = Some(result);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requer GPU CUDA, NVRTC e cuBLAS"]
fn router_topk_matches_sorted_logits() -> anyhow::Result<()> {
    let eng = CudaEngine::new(0)?;
    let (tokens, experts, top) = (64usize, 256usize, 8usize);
    let mut logits = Vec::with_capacity(tokens * experts);
    let mut expected = Vec::with_capacity(tokens * top);
    for t in 0..tokens {
        // 73 é coprimo com 256. Cada linha contém 256 valores BF16 distintos.
        for e in 0..experts {
            logits.push(0x3e00u16 + ((e * 73 + t * 19) % experts) as u16);
        }
        for rank in 0..top {
            let target = experts - 1 - rank;
            let id = (0..experts)
                .find(|&e| (e * 73 + t * 19) % experts == target)
                .unwrap();
            expected.push(id as i32);
        }
    }
    let input = eng.upload_u16(&logits)?;
    let ids = eng.alloc(tokens * top * 4)?;
    let weights = eng.alloc(tokens * top * 4)?;
    let (mut x, mut i, mut w) = (input.ptr, ids.ptr, weights.ptr);
    let (mut n, mut k) = (experts as i32, top as i32);
    let mut args = [
        &mut x as *mut _ as *mut c_void,
        &mut i as *mut _ as *mut c_void,
        &mut w as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
    ];
    unsafe {
        eng.launch(eng.k_moe_router_topk, tokens as u32, 256, &mut args)?;
    }
    eng.sync()?;
    assert_eq!(expected, eng.download_i32(&ids, tokens * top)?);
    Ok(())
}
