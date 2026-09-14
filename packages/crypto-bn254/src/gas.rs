//! Gas schedule constants for BN254 host functions.
//!
//! # Pricing model: time-based
//!
//! The constants are expressed in **CosmWasm VM gas** (wasmer points) and are
//! derived from *measured native runtime*, matching the convention used by the
//! existing `bls12_381_*` / `secp256k1_*` / `ed25519_*` host functions in
//! `cosmwasm-vm` (`environment.rs`): `cost = measured_µs × GAS_PER_US`, where
//! `GAS_PER_US = 1_000_000` (the VM targets 10¹² gas/second).
//!
//! JunoClaw converts VM gas to SDK gas via `SDK_TO_WASMER_GAS_FACTOR = 150_000`:
//!
//! ```text
//! sdk_gas = vm_gas / 150_000
//! ```
//!
//! We deliberately use a *time-based* schedule rather than anchoring to
//! Ethereum's EIP-1108 prices. Rationale:
//!
//! - It prices the *actual* work validators perform, so it stays honest as the
//!   backend is optimized or swapped.
//! - It is scheme-agnostic and extends cleanly to the planned post-quantum
//!   verifier (lattice/Akita path) — there is no "EIP" to copy for PQC, so a
//!   benchmark-derived model is the only one that generalizes.
//! - EIP-1108 numbers are 2019 Ethereum-gas figures tuned to a different gas
//!   budget; importing them would misprice relative to JunoClaw's capacity.
//!
//! # Measured inputs (criterion, `benches/bn254.rs`, release build)
//!
//! | Operation                | measured      | constant (µs) | VM gas      | SDK gas |
//! |--------------------------|---------------|---------------|-------------|---------|
//! | `bn254_add`              | ~8.6 µs       | 11            | 11 000 000  | ~73     |
//! | `bn254_scalar_mul`       | ~84 µs        | 105           | 105 000 000 | ~700    |
//! | `bn254_pairing` base     | ~1182 µs      | 1500          | 1.5 × 10⁹   | ~10 000 |
//! | `bn254_pairing` per-pair | ~898 µs       | 1150          | 1.15 × 10⁹  | ~7 667  |
//!
//! The pairing constants come from a linear fit over N = 2,3,4 pairs
//! (base ≈ 1182 µs, per-pair ≈ 898 µs); the chosen values upper-bound every
//! measured point with ~20–30% headroom for slower validator hardware. `N` is
//! the number of `(G1, G2)` pairs; the base covers the final exponentiation
//! and the per-pair cost covers decode + G2 subgroup check + one Miller loop.

/// Gas per microsecond of native work — mirrors `GAS_PER_US` in
/// `cosmwasm-vm`'s `environment.rs` (10¹² gas/second target).
const GAS_PER_US: u64 = 1_000_000;

/// Cost of a single G1 point addition (measured ~8.6 µs, priced at 11 µs).
pub const BN254_ADD_COST: u64 = 11 * GAS_PER_US;

/// Cost of a single G1 scalar multiplication (measured ~84 µs, priced at 105 µs).
pub const BN254_SCALAR_MUL_COST: u64 = 105 * GAS_PER_US;

/// Base cost of a pairing equality check (final exponentiation + fixed
/// overhead), priced at 1500 µs. Charged regardless of `N`, including `N = 0`.
pub const BN254_PAIRING_BASE_COST: u64 = 1500 * GAS_PER_US;

/// Per-pair cost of a pairing equality check (decode + G2 subgroup check +
/// one Miller loop), priced at 1150 µs per pair.
pub const BN254_PAIRING_PER_PAIR_COST: u64 = 1150 * GAS_PER_US;

/// Total cost for a pairing equality check over `n` `(G1, G2)` pairs.
///
/// Saturates at [`u64::MAX`] to avoid overflow on pathological input
/// lengths; the VM will then reject the call on gas exhaustion anyway.
#[inline]
pub const fn pairing_cost(n: usize) -> u64 {
    let n64 = n as u64;
    match BN254_PAIRING_PER_PAIR_COST.checked_mul(n64) {
        Some(per) => match BN254_PAIRING_BASE_COST.checked_add(per) {
            Some(total) => total,
            None => u64::MAX,
        },
        None => u64::MAX,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairing_cost_is_linear_and_sane() {
        // N=0: just the base cost.
        assert_eq!(pairing_cost(0), BN254_PAIRING_BASE_COST);
        // N=3 (typical Groth16): 1.5e9 + 3 * 1.15e9 = 4.95e9 VM gas.
        assert_eq!(pairing_cost(3), 4_950_000_000);
        // SDK equivalent at /150_000: 33 000.
        assert_eq!(pairing_cost(3) / 150_000, 33_000);
        // N=4: 1.5e9 + 4 * 1.15e9 = 6.1e9 VM gas -> ~40 667 SDK gas.
        assert_eq!(pairing_cost(4), 6_100_000_000);
    }

    #[test]
    fn pairing_cost_saturates_without_panic() {
        // Must not panic on overflow.
        let _ = pairing_cost(usize::MAX);
    }
}
