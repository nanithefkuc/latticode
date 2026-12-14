//! Steady-state encode, decode, membership, and error paths allocate nothing
//! once caller-owned scratch buffers are warmed.
//!
//! The counter is thread-local rather than global so test-harness threads
//! cannot pollute the measurement. `Cell` with a `const` initializer keeps the
//! counting path allocation-free.

#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]
#![allow(clippy::cast_precision_loss)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use lattica::basis::{Basis, ScaledBasis};
use lattica_engine::{CodeMembership, Quantizer, Zn};
use latticode::{BinaryCode, CodecError, DitherStream, LatticeA, ModemScratch, VoronoiCodec};

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

// SAFETY:
// MEMORY VALIDITY
// SINCE: `Counting` delegates every `GlobalAlloc` operation unchanged to
// `std::alloc::System`, and `bump()` only updates a `const`-initialized
// `thread_local!` `Cell<usize>` via `try_with` without allocating or panicking.
// THUS: `Counting` satisfies `GlobalAlloc`'s contract with no recursive
// allocation and delegates block validity and disjointness to `System`.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        bump();
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `GlobalAlloc::alloc` guarantees `layout.size() > 0`, `bump()`
        // performs no allocation, and `layout` is forwarded unchanged to
        // `std::alloc::System`.
        // THUS: `System.alloc(layout)` is called with a valid non-zero layout
        // and no re-entrant allocator state.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `GlobalAlloc::dealloc` guarantees `ptr` was allocated by
        // `System` with `layout` and is no longer accessed, and `ptr` and
        // `layout` are forwarded unchanged to `std::alloc::System`.
        // THUS: `System.dealloc(ptr, layout)` frees a live `System` allocation
        // matching `layout` with no aliasing or double-free.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        bump();
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `GlobalAlloc::alloc_zeroed` guarantees `layout.size() > 0`,
        // `bump()` performs no allocation, and `layout` is forwarded unchanged
        // to `std::alloc::System`.
        // THUS: `System.alloc_zeroed(layout)` is called with a valid non-zero
        // layout and no re-entrant allocator state.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        bump();
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `GlobalAlloc::realloc` guarantees `ptr` was allocated by
        // `System` with `layout` and `new_size > 0` within `isize::MAX`,
        // `bump()` performs no allocation, and all arguments are forwarded
        // unchanged to `std::alloc::System`.
        // THUS: `System.realloc(ptr, layout, new_size)` satisfies all pointer,
        // layout, and size preconditions without re-entering the allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn bump() {
    let _ = ALLOCATIONS.try_with(|count| count.set(count.get().saturating_add(1)));
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Runs `body` and returns how many allocations it made on this thread.
fn allocations_during<F: FnOnce()>(body: F) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    body();
    ALLOCATIONS.with(Cell::get).saturating_sub(before)
}

/// Deterministic cost fill.
struct CostRng(u64);

impl CostRng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[test]
fn steady_state_decode_allocates_nothing() {
    let exhaustive = BinaryCode::extended_hamming(3)
        .unwrap()
        .with_strategy_exhaustive()
        .unwrap();
    let syndrome = BinaryCode::extended_hamming(3).unwrap();
    let mut costs = vec![0.0_f64; 2 * syndrome.length()];
    let mut out = vec![0_u32; syndrome.length()];
    let mut rng = CostRng(0xD00D);

    for cost in &mut costs {
        *cost = f64::from((rng.next() % 1024) as u32) / 256.0;
    }
    exhaustive.decode_costs(&costs, &mut out).unwrap();
    syndrome.decode_costs(&costs, &mut out).unwrap();

    let count = allocations_during(|| {
        for _ in 0..100 {
            exhaustive.decode_costs(&costs, &mut out).unwrap();
            syndrome.decode_costs(&costs, &mut out).unwrap();
        }
    });
    assert_eq!(count, 0, "200 decodes allocated {count} times");
}

#[test]
fn steady_state_encode_allocates_nothing() {
    let code = BinaryCode::hamming(4).unwrap();
    let message = [0b1011_u64];
    let mut out = vec![0_u32; code.length()];
    code.encode_into(&message, &mut out).unwrap();

    let count = allocations_during(|| {
        for _ in 0..100 {
            code.encode_into(&message, &mut out).unwrap();
        }
    });
    assert_eq!(count, 0, "100 encodes allocated {count} times");
}

#[test]
fn steady_state_binary_contains_allocates_nothing() {
    let code = BinaryCode::hamming(4).unwrap();
    let mut valid = vec![0_u32; code.length()];
    code.encode_u128(0b1011, &mut valid).unwrap();
    let mut invalid = valid.clone();
    invalid[0] ^= 1;

    let count = allocations_during(|| {
        for _ in 0..100 {
            assert!(code.contains(&valid));
            assert!(!code.contains(&invalid));
            assert!(!code.contains(&[0u32; 3]));
        }
    });
    assert_eq!(count, 0, "BinaryCode::contains allocated {count} times");
}

#[test]
fn decode_error_paths_do_not_allocate() {
    let code = BinaryCode::hamming(3).unwrap();
    let mut out = vec![0_u32; 7];
    let short = [0.0_f64; 13];
    let mut nan_costs = [0.0_f64; 14];
    nan_costs[0] = f64::NAN;
    let count = allocations_during(|| {
        assert!(code.decode_costs(&short, &mut out).is_err());
        assert!(code.decode_costs(&nan_costs, &mut out).is_err());
    });
    assert_eq!(count, 0, "the error path allocated {count} times");
}

#[test]
fn steady_state_construction_a_decode_allocates_nothing() {
    let lattice = LatticeA::new(
        BinaryCode::extended_hamming(3)
            .unwrap()
            .with_strategy_exhaustive()
            .unwrap(),
    )
    .unwrap();
    let n = lattice.code().length();
    let mut scratch = lattica_engine::Scratch::default();
    let mut out = vec![0_i64; n];
    let target: Vec<f64> = (0..n).map(|t| (t % 7) as f64 / 3.0 - 1.0).collect();

    lattice
        .quantizer()
        .nearest(&target, &mut out, &mut scratch)
        .unwrap();

    let count = allocations_during(|| {
        for _ in 0..100 {
            lattice
                .quantizer()
                .nearest(&target, &mut out, &mut scratch)
                .unwrap();
        }
    });
    assert_eq!(count, 0, "100 lattice decodes allocated {count} times");
}

#[test]
fn steady_state_modem_encode_decode_allocates_nothing() {
    let modem = VoronoiCodec::e8(4).unwrap();
    let mut scratch = ModemScratch::new(8);
    let mut stream = DitherStream::new(0x00A1_10C0, 0).unwrap();
    let mut dither = [0.0f64; 8];
    let mut x = [0.0f64; 8];
    let mut coords = [0i64; 8];

    modem
        .dither_into(&mut stream, &mut dither, &mut scratch)
        .unwrap();
    modem.encode_into(7, &dither, &mut x, &mut scratch).unwrap();
    assert_eq!(
        modem
            .decode_into(f64::INFINITY, &x, &dither, &mut coords, &mut scratch)
            .unwrap(),
        7
    );

    let count = allocations_during(|| {
        for message in 0..100u128 {
            modem
                .dither_into(&mut stream, &mut dither, &mut scratch)
                .unwrap();
            modem
                .encode_into(message, &dither, &mut x, &mut scratch)
                .unwrap();
            let recovered = modem
                .decode_into(f64::INFINITY, &x, &dither, &mut coords, &mut scratch)
                .unwrap();
            assert_eq!(recovered, message);
        }
    });
    assert_eq!(count, 0, "100 modem round trips allocated {count} times");
}

#[test]
fn steady_state_modem_batch_decode_allocates_nothing() {
    let modem = VoronoiCodec::e8(4).unwrap();

    let dim = 8usize;
    let count = 16usize;
    let mut scratch = ModemScratch::new(dim);
    let mut stream = DitherStream::new(0x00BA_7C40, 0).unwrap();
    let mut received = vec![0.0f64; count * dim];
    let mut dithers = vec![0.0f64; count * dim];
    let mut coords = vec![0i64; count * dim];
    let mut messages = vec![0u128; count];
    let expected: Vec<u128> = (0..count as u128).collect();

    for (v, &message) in expected.iter().enumerate() {
        let d = &mut dithers[v * dim..v * dim + dim];
        modem.dither_into(&mut stream, d, &mut scratch).unwrap();
        modem
            .encode_into(
                message,
                d,
                &mut received[v * dim..v * dim + dim],
                &mut scratch,
            )
            .unwrap();
    }

    modem
        .decode_batch_into(
            f64::INFINITY,
            &received,
            &dithers,
            &mut coords,
            &mut messages,
            &mut scratch,
        )
        .unwrap();
    assert_eq!(messages, expected);

    let allocs = allocations_during(|| {
        for _ in 0..50 {
            modem
                .decode_batch_into(
                    f64::INFINITY,
                    &received,
                    &dithers,
                    &mut coords,
                    &mut messages,
                    &mut scratch,
                )
                .unwrap();
            assert_eq!(messages, expected);
        }
    });
    assert_eq!(allocs, 0, "50 batch decodes allocated {allocs} times");
}

#[test]
fn steady_state_construction_a_modem_allocates_nothing() {
    let lattice = LatticeA::new(
        BinaryCode::extended_hamming(3)
            .unwrap()
            .with_strategy_exhaustive()
            .unwrap(),
    )
    .unwrap();
    let modem = VoronoiCodec::from_lattice_a(lattice, 2).unwrap();
    let mut scratch = ModemScratch::new(8);
    let mut stream = DitherStream::new(0x0CA0_0001, 0).unwrap();
    let mut dither = [0.0f64; 8];
    let mut x = [0.0f64; 8];
    let mut coords = [0i64; 8];

    modem
        .dither_into(&mut stream, &mut dither, &mut scratch)
        .unwrap();
    modem.encode_into(9, &dither, &mut x, &mut scratch).unwrap();
    assert_eq!(
        modem
            .decode_into(f64::INFINITY, &x, &dither, &mut coords, &mut scratch)
            .unwrap(),
        9
    );

    let count = allocations_during(|| {
        for message in 0..100u128 {
            modem
                .dither_into(&mut stream, &mut dither, &mut scratch)
                .unwrap();
            modem
                .encode_into(message, &dither, &mut x, &mut scratch)
                .unwrap();
            let recovered = modem
                .decode_into(f64::INFINITY, &x, &dither, &mut coords, &mut scratch)
                .unwrap();
            assert_eq!(recovered, message);
        }
    });
    assert_eq!(
        count, 0,
        "100 Construction A modem round trips allocated {count} times"
    );
}

#[test]
fn modem_error_paths_allocate_nothing() {
    let sub_basis = ScaledBasis::new(Basis::from_rows(2, 2, &[2, 0, 0, 2]).unwrap(), 1).unwrap();
    let sub_modem = VoronoiCodec::from_scaled_basis(Zn::new(2).unwrap(), sub_basis, 2).unwrap();
    let mut scratch = ModemScratch::new(2);
    let mut coords = [0i64; 2];
    let mut x = [0.0f64; 2];
    let mut batch_coords = [0i64; 4];
    let mut batch_msgs = [0u128; 2];

    sub_modem
        .encode_into(0, &[0.0; 2], &mut x, &mut scratch)
        .unwrap();
    sub_modem
        .decode_into(50.0, &x, &[0.0; 2], &mut coords, &mut scratch)
        .unwrap();
    sub_modem
        .decode_batch_into(
            50.0,
            &[0.0; 4],
            &[0.0; 4],
            &mut batch_coords,
            &mut batch_msgs,
            &mut scratch,
        )
        .unwrap();

    let allocs = allocations_during(|| {
        assert!(matches!(
            sub_modem.decode_into(-1.0, &x, &[0.0; 2], &mut coords, &mut scratch),
            Err(CodecError::InvalidSnr { .. })
        ));
        assert!(matches!(
            sub_modem.decode_with_alpha_into(f64::NAN, &x, &[0.0; 2], &mut coords, &mut scratch),
            Err(CodecError::InvalidAlpha { .. })
        ));
        assert!(matches!(
            sub_modem.encode_into(99, &[0.0; 2], &mut x, &mut scratch),
            Err(CodecError::CosetIndexOutOfRange { .. })
        ));
        assert!(matches!(
            sub_modem.residues_message(&[-1, 0]),
            Err(CodecError::ResidueOutOfRange { .. })
        ));
        assert!(matches!(
            sub_modem.decode_with_alpha_into(
                1.0,
                &[0.9, 0.9],
                &[0.0; 2],
                &mut coords,
                &mut scratch
            ),
            Err(CodecError::NotInLattice)
        ));
        assert!(matches!(
            sub_modem.decode_batch_with_alpha_into(
                1.0,
                &[0.0, 0.0, 0.9, 0.9],
                &[0.0; 4],
                &mut batch_coords,
                &mut batch_msgs,
                &mut scratch
            ),
            Err(CodecError::NotInLattice)
        ));
        assert!(matches!(
            sub_modem.decode_batch_with_alpha_into(
                1.0,
                &[0.0; 3],
                &[0.0; 4],
                &mut batch_coords,
                &mut batch_msgs,
                &mut scratch
            ),
            Err(CodecError::LengthMismatch { .. })
        ));
    });
    assert_eq!(allocs, 0, "modem error paths allocated {allocs} times");
}

#[test]
fn repeated_workload_allocations_are_counted() {
    let count = allocations_during(|| {
        let _ = BinaryCode::hamming(3).unwrap();
    });
    assert!(
        count > 0,
        "a construction allocating nothing is not credible"
    );
}
