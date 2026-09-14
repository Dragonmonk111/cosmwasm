//! Microbenchmarks for the BN254 primitives.
//!
//! Run with:
//!
//! ```bash
//! cargo bench -p cosmwasm-crypto-bn254
//! ```
//!
//! The numbers feed two things:
//!
//! 1. The gas-schedule ceiling in `src/gas.rs` (we want the 99th-percentile
//!    runtime to be comfortably under the gas budget divided by the VM's
//!    nanosecond-per-gas rate).
//! 2. The "2× reduction" claim in the Juno governance proposal — we
//!    compare wall-clock for a 3-pair pairing here against the equivalent
//!    pure-Wasm `Groth16::verify_proof` run under the VM, which is
//!    dominated by exactly this operation.

use ark_bn254::{Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{BigInteger, PrimeField};
use criterion::{criterion_group, criterion_main, Criterion};

use cosmwasm_crypto_bn254::{
    bn254_add, bn254_pairing_equality, bn254_scalar_mul, FQ_BYTES, FR_BYTES, G1_BYTES, G2_BYTES,
    PAIR_BYTES,
};

// ── local encoders (mirroring tests/vectors.rs) ─────────────────────────────

fn fq_to_be_32(fq: &ark_bn254::Fq) -> [u8; FQ_BYTES] {
    let be = fq.into_bigint().to_bytes_be();
    let mut out = [0u8; FQ_BYTES];
    let pad = FQ_BYTES.saturating_sub(be.len());
    out[pad..].copy_from_slice(&be);
    out
}

fn encode_g1(p: &G1Affine) -> [u8; G1_BYTES] {
    let mut out = [0u8; G1_BYTES];
    if p.is_zero() {
        return out;
    }
    out[..FQ_BYTES].copy_from_slice(&fq_to_be_32(&p.x));
    out[FQ_BYTES..].copy_from_slice(&fq_to_be_32(&p.y));
    out
}

fn encode_g2(p: &G2Affine) -> [u8; G2_BYTES] {
    let mut out = [0u8; G2_BYTES];
    if p.is_zero() {
        return out;
    }
    out[0..FQ_BYTES].copy_from_slice(&fq_to_be_32(&p.x.c1));
    out[FQ_BYTES..2 * FQ_BYTES].copy_from_slice(&fq_to_be_32(&p.x.c0));
    out[2 * FQ_BYTES..3 * FQ_BYTES].copy_from_slice(&fq_to_be_32(&p.y.c1));
    out[3 * FQ_BYTES..].copy_from_slice(&fq_to_be_32(&p.y.c0));
    out
}

// ── benchmarks ─────────────────────────────────────────────────────────────

fn bench_add(c: &mut Criterion) {
    let g = encode_g1(&G1Affine::generator());
    let mut input = [0u8; 2 * G1_BYTES];
    input[..G1_BYTES].copy_from_slice(&g);
    input[G1_BYTES..].copy_from_slice(&g);
    c.bench_function("bn254_add (G + G)", |b| {
        b.iter(|| bn254_add(&input).unwrap())
    });
}

fn bench_scalar_mul(c: &mut Criterion) {
    // Large scalar to exercise the full double-and-add ladder.
    let g = encode_g1(&G1Affine::generator());
    let k = Fr::from(u64::MAX).into_bigint().to_bytes_be();
    let mut input = [0u8; G1_BYTES + FR_BYTES];
    input[..G1_BYTES].copy_from_slice(&g);
    let pad = FR_BYTES - k.len();
    input[G1_BYTES + pad..].copy_from_slice(&k);
    c.bench_function("bn254_scalar_mul (k·G, k=u64::MAX)", |b| {
        b.iter(|| bn254_scalar_mul(&input).unwrap())
    });
}

/// Build a valid `n`-pair input whose product equals 1 in Gt, so the check
/// returns true (the hot path of a successful proof). We use
/// e(a_i·G1, b_i·G2) for the first n-1 pairs and close the product with a
/// final e(-(Σ a_i·b_i)·G1, G2).
fn pairing_input(n: usize) -> Vec<u8> {
    let g1 = G1Affine::generator();
    let g2 = G2Affine::generator();

    // Distinct non-trivial scalars per pair.
    let a: [u64; 4] = [7, 13, 19, 29];
    let b: [u64; 4] = [11, 17, 23, 31];

    let mut acc = Fr::from(0u64);
    let mut pairs: Vec<(G1Affine, G2Affine)> = Vec::with_capacity(n);
    for i in 0..n.saturating_sub(1) {
        let ai = Fr::from(a[i]);
        let bi = Fr::from(b[i]);
        acc += ai * bi;
        pairs.push((
            (g1.into_group() * ai).into_affine(),
            (g2.into_group() * bi).into_affine(),
        ));
    }
    // Closing pair brings the product to 1.
    pairs.push(((g1.into_group() * (-acc)).into_affine(), g2));

    let mut input = vec![0u8; n * PAIR_BYTES];
    for (i, (g1p, g2p)) in pairs.iter().enumerate() {
        let off = i * PAIR_BYTES;
        input[off..off + G1_BYTES].copy_from_slice(&encode_g1(g1p));
        input[off + G1_BYTES..off + PAIR_BYTES].copy_from_slice(&encode_g2(g2p));
    }
    input
}

fn bench_pairing(c: &mut Criterion) {
    // Sweep pair counts so we can linear-fit base + per-pair for the
    // `pairing_cost(n) = base + n·per_pair` gas model. Groth16 uses 3–4 pairs.
    let mut group = c.benchmark_group("bn254_pairing_equality");
    for n in [1usize, 2, 3, 4] {
        let input = pairing_input(n);
        group.bench_function(format!("{n} pairs"), |b_c| {
            b_c.iter(|| {
                let ok = bn254_pairing_equality(&input).unwrap();
                assert!(ok);
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_add, bench_scalar_mul, bench_pairing);
criterion_main!(benches);
