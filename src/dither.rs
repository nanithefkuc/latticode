//! The dither: shared randomness between encoder and decoder, as a wire
//! format.
//!
//! The dither is what makes the transmitted signal uniform over the shaping
//! Voronoi region and statistically independent of the message — the property
//! the shaping gain comes from. Because both peers must generate the identical
//! stream, the generator, the seed mixing, the draw order, and the draw formula
//! are format, frozen behind fingerprint fixtures.
//!
//! The stream produces raw unit draws in `[0, 1)`. The modem folds them into
//! the shaping Voronoi region (see [`crate::modem`]); the fold needs the
//! shaping lattice, which the stream deliberately does not know.

// The 53-bit draw narrows a shifted `u64` into `f64`; exact by construction.
#![allow(clippy::as_conversions, clippy::cast_precision_loss)]

use crate::ConfigError;

/// The xorshift64\* multiplier (Vigna's `xorshift64*`).
const STAR: u64 = 0x2545_F491_4F6C_DD1D;
/// The splitmix64 finalizer constants, for seed/usage mixing.
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// A seeded, domain-separated stream of unit draws.
///
/// One stream per `(seed, usage)` pair; advancing is explicit and in vector
/// order, so two peers that agree on the seed and the usage tag reproduce
/// the same stream forever. Zero seeds and `(seed, usage)` pairs whose mixed
/// initial state equals zero are rejected because zero is a fixed point of
/// `xorshift64*`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DitherStream {
    state: u64,
}

impl DitherStream {
    /// A stream from a nonzero seed and a usage tag.
    ///
    /// The usage tag domain-separates streams for distinct protocol roles
    /// (modulation dither now; anything else later) without sharing seed space:
    /// `seed` and `usage` are combined via the frozen splitmix64 mixer (domain
    /// separation for deterministic simulation/wire agreement, not a
    /// cryptographic PRF).
    ///
    /// # Errors
    ///
    /// [`ConfigError::ZeroSeed`] when `seed` is zero, and
    /// [`ConfigError::ZeroDitherState`] when the mixed initial generator state
    /// vanishes.
    pub fn new(seed: u64, usage: u64) -> Result<Self, ConfigError> {
        if seed == 0 {
            return Err(ConfigError::ZeroSeed);
        }
        let state = mix(seed ^ mix(usage));
        if state == 0 {
            return Err(ConfigError::ZeroDitherState);
        }
        Ok(Self { state })
    }

    /// The next unit draw, in `[0, 1)`.
    ///
    /// The top 53 bits of the scrambled state over `2^53` — every draw is
    /// exactly representable, so the stream is bit-identical on every
    /// platform.
    #[must_use]
    pub fn next_unit(&mut self) -> f64 {
        let out = self.next_raw().wrapping_mul(STAR);
        // The top 53 bits scaled by 2^-53: identical to the simulation
        // draw convention used across the stack.
        ((out >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Fills `out` with unit draws, in coordinate order.
    ///
    /// This is the per-vector call: coordinate `0` is drawn first, always.
    pub fn fill_unit_cube(&mut self, out: &mut [f64]) {
        for slot in out.iter_mut() {
            *slot = self.next_unit();
        }
    }

    /// The raw scrambled state advance.
    fn next_raw(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }
}

/// The splitmix64 finalizer, as the frozen mixer.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(GOLDEN);
    z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ z >> 31
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_seeds_are_rejected() {
        assert_eq!(DitherStream::new(0, 0).unwrap_err(), ConfigError::ZeroSeed);
        assert_eq!(DitherStream::new(0, 7).unwrap_err(), ConfigError::ZeroSeed);
    }

    #[test]
    fn zero_mixed_state_is_rejected() {
        // GOLDEN + 0x61C8_8646_80B5_83EB == 0 (mod 2^64), so `mix(usage) == 0`,
        // `seed ^ 0 == 0x61C8_8646_80B5_83EB`, and `mix(seed) == 0`.
        let vanishing = 0x61C8_8646_80B5_83EB_u64;
        assert_eq!(
            DitherStream::new(vanishing, vanishing).unwrap_err(),
            ConfigError::ZeroDitherState
        );
    }

    #[test]
    fn draws_are_units_and_deterministic() {
        let mut a = DitherStream::new(0xD17E, 0).unwrap();
        let mut b = DitherStream::new(0xD17E, 0).unwrap();
        for _ in 0..1000 {
            let (x, y) = (a.next_unit(), b.next_unit());
            assert_eq!(x.to_bits(), y.to_bits());
            assert!((0.0..1.0).contains(&x), "draw out of [0, 1): {x}");
        }

        let mut c = DitherStream::new(0xD17E, 0).unwrap();
        let mut cube = [0.0f64; 8];
        c.fill_unit_cube(&mut cube);
        let mut d = DitherStream::new(0xD17E, 0).unwrap();
        for slot in cube {
            assert_eq!(slot.to_bits(), d.next_unit().to_bits());
        }
    }

    #[test]
    fn usage_tags_separate_streams() {
        let mut a = DitherStream::new(0xD17E, 0).unwrap();
        let mut b = DitherStream::new(0xD17E, 1).unwrap();
        assert_ne!(a.next_unit().to_bits(), b.next_unit().to_bits());
    }
}
