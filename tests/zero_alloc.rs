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
use lattica_engine::{CodeMembership, Quantizer, Scratch, Zn};
use latticode::{
    BinaryCode, CodecError, ConstellationC, DitherStream, LatticeA, LatticeB, LatticeD,
    ModemScratch, VoronoiCodec,
};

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

#[test]
fn steady_state_wagner_plotkin_and_message_decode_allocate_nothing() {
    let spc16 = BinaryCode::single_parity_check(16).unwrap();
    let full8 = BinaryCode::full(8).unwrap();
    let rm25 = BinaryCode::reed_muller(2, 5).unwrap();
    assert_eq!(rm25.strategy(), latticode::Strategy::Plotkin);
    let rm14 = BinaryCode::reed_muller(1, 4).unwrap();
    let rm18 = BinaryCode::reed_muller(1, 8).unwrap();

    let mut costs_8 = vec![0.25_f64; 16];
    let mut costs_16 = vec![0.25_f64; 32];
    let mut costs_32 = vec![0.25_f64; 64];
    for t in 0..8 {
        costs_8[2 * t + 1] = if t % 2 == 0 { 0.05 } else { 0.85 };
    }
    for t in 0..16 {
        costs_16[2 * t + 1] = if t % 3 == 0 { 0.1 } else { 0.9 };
    }
    let mut out_8 = [0u32; 8];
    let mut out_16 = [0u32; 16];
    let mut out_32 = [0u32; 32];
    let mut out_256 = [0u32; 256];
    let mut costs_256 = vec![0.25_f64; 512];
    for t in 0..256 {
        costs_256[2 * t + 1] = if t % 5 == 0 { 0.1 } else { 0.9 };
    }

    let msg_rm = [0b1011_0100_1101_0010u64];
    rm25.encode_into(&msg_rm, &mut out_32).unwrap();
    for (t, &bit) in out_32.iter().enumerate() {
        costs_32[2 * t + usize::try_from(bit).unwrap()] = 0.05;
        costs_32[2 * t + usize::try_from(1 - bit).unwrap()] = 0.95;
    }

    let mut non_cw = out_32;
    non_cw[0] ^= 1;
    let mut bad_res = out_32;
    bad_res[0] = 2;
    let mut msg_out = [0u64; 1];

    full8.decode_costs(&costs_8, &mut out_8).unwrap();
    spc16.decode_costs(&costs_16, &mut out_16).unwrap();
    rm14.decode_costs(&costs_16, &mut out_16).unwrap();
    rm18.decode_costs(&costs_256, &mut out_256).unwrap();
    rm25.decode_costs(&costs_32, &mut out_32).unwrap();
    rm25.decode_message_into(&out_32, &mut msg_out).unwrap();
    assert_eq!(msg_out, msg_rm);

    let count = allocations_during(|| {
        for _ in 0..50 {
            full8.decode_costs(&costs_8, &mut out_8).unwrap();
            spc16.decode_costs(&costs_16, &mut out_16).unwrap();
            rm14.decode_costs(&costs_16, &mut out_16).unwrap();
            rm18.decode_costs(&costs_256, &mut out_256).unwrap();
            rm25.decode_costs(&costs_32, &mut out_32).unwrap();
            rm25.decode_message_into(&out_32, &mut msg_out).unwrap();
            assert_eq!(
                rm25.decode_message_into(&non_cw, &mut msg_out),
                Err(CodecError::NotACodeword)
            );
            assert_eq!(
                rm25.decode_message_into(&bad_res, &mut msg_out),
                Err(CodecError::ResidueOutOfRange {
                    found: 2,
                    modulus: 2
                })
            );
        }
    });
    assert_eq!(
        count, 0,
        "Wagner/Plotkin/decode_message_into allocated {count} times"
    );
}

#[test]
fn steady_state_lattice_a_quantizer_allocates_nothing() {
    let lat_a = LatticeA::new(
        BinaryCode::extended_hamming(3)
            .unwrap()
            .with_strategy_exhaustive()
            .unwrap(),
    )
    .unwrap();
    let mut scratch = Scratch::new(8);
    let mut out = [0i64; 8];
    let target = [0.4, -0.3, 1.2, -1.1, 0.2, 0.8, -0.7, 0.1];
    Quantizer::nearest(&lat_a, &target, &mut out, &mut scratch).unwrap();

    let count = allocations_during(|| {
        for _ in 0..100 {
            Quantizer::nearest(&lat_a, &target, &mut out, &mut scratch).unwrap();
        }
    });
    assert_eq!(count, 0, "Quantizer for LatticeA allocated {count} times");
}

#[test]
fn steady_state_lattice_b_operations_allocate_nothing() {
    let bw16 = LatticeB::new(BinaryCode::reed_muller(1, 4).unwrap()).unwrap();
    let eh4 = LatticeB::new(BinaryCode::extended_hamming(4).unwrap()).unwrap();
    let mut scratch = Scratch::new(16);
    let mut out = [0i64; 16];
    let mut coset = [0i64; 16];
    let msg = [0b10110u64];
    let parity = [0b010_1101_0011_1001u64];
    let mut dec_msg = [0u64; 1];
    let mut dec_par = [0u64; 1];
    let target = [0.25_f64; 16];
    let mut nan_target = target;
    nan_target[2] = f64::NAN;
    let mut not_in_lat = [0i64; 16];
    not_in_lat[0] = 1; // weight 1 -> not in RM(1, 4)

    bw16.nearest(&target, &mut out, &mut scratch).unwrap();
    eh4.nearest(&target, &mut out, &mut scratch).unwrap();
    bw16.encode_coset_into(&msg, &parity, &mut coset).unwrap();
    assert!(bw16.contains(&coset).unwrap());
    bw16.extract_coset_into(&coset, &mut dec_msg, &mut dec_par)
        .unwrap();

    let modem_b = VoronoiCodec::from_lattice_b(bw16.clone(), 4).unwrap();
    let mut mscratch = ModemScratch::new(16);
    let mut stream = DitherStream::new(0x0B0B_0001, 0).unwrap();
    let mut dither = [0.0_f64; 16];
    let mut tx = [0.0_f64; 16];
    let mut coords = [0i64; 16];
    modem_b
        .dither_into(&mut stream, &mut dither, &mut mscratch)
        .unwrap();
    modem_b
        .encode_into(9, &dither, &mut tx, &mut mscratch)
        .unwrap();
    assert_eq!(
        modem_b
            .decode_into(f64::INFINITY, &tx, &dither, &mut coords, &mut mscratch)
            .unwrap(),
        9
    );

    let count = allocations_during(|| {
        for m in 0..25u128 {
            bw16.nearest(&target, &mut out, &mut scratch).unwrap();
            eh4.nearest(&target, &mut out, &mut scratch).unwrap();
            assert!(bw16.nearest(&nan_target, &mut out, &mut scratch).is_err());
            assert!(bw16.contains(&coset).unwrap());
            assert!(!bw16.contains(&not_in_lat).unwrap());
            bw16.encode_coset_into(&msg, &parity, &mut coset).unwrap();
            bw16.extract_coset_into(&coset, &mut dec_msg, &mut dec_par)
                .unwrap();
            assert_eq!(
                bw16.extract_coset_into(&not_in_lat, &mut dec_msg, &mut dec_par),
                Err(CodecError::NotInLattice)
            );
            modem_b
                .dither_into(&mut stream, &mut dither, &mut mscratch)
                .unwrap();
            modem_b
                .encode_into(m, &dither, &mut tx, &mut mscratch)
                .unwrap();
            let got = modem_b
                .decode_into(f64::INFINITY, &tx, &dither, &mut coords, &mut mscratch)
                .unwrap();
            assert_eq!(got, m);
        }
    });
    assert_eq!(count, 0, "LatticeB operations allocated {count} times");
}

#[test]
fn steady_state_constellation_c_and_lattice_d_allocate_nothing() {
    let rm14 = BinaryCode::reed_muller(1, 4).unwrap();
    let rm34 = BinaryCode::reed_muller(3, 4).unwrap();
    let con_c = ConstellationC::new(vec![rm14.clone(), rm34.clone()]).unwrap();
    let lat_d = LatticeD::new(vec![rm14, rm34]).unwrap();

    let mut scratch = Scratch::new(16);
    let mut out = [0i64; 16];
    let mut coset_c = [0i64; 16];
    let mut coset_d = [0i64; 16];
    let m0 = [0b10101u64];
    let m1 = [0b011_0100_1110_0011_u64];
    let mut dec0 = [0u64; 1];
    let mut dec1 = [0u64; 1];
    let target = [0.35_f64; 16];
    let mut nan_target = target;
    nan_target[5] = f64::NAN;
    let mut bad_pt = [0i64; 16];
    bad_pt[0] = 1;

    con_c.nearest(&target, &mut out, &mut scratch).unwrap();
    lat_d.nearest(&target, &mut out, &mut scratch).unwrap();
    con_c.encode_coset_into(&[&m0, &m1], &mut coset_c).unwrap();
    lat_d.encode_coset_into(&[&m0, &m1], &mut coset_d).unwrap();
    assert!(con_c.contains(&coset_c).unwrap());
    assert!(lat_d.contains(&coset_d).unwrap());

    let lat_d1 = LatticeD::new(vec![
        BinaryCode::extended_hamming(3)
            .unwrap()
            .with_strategy_exhaustive()
            .unwrap(),
    ])
    .unwrap();
    let modem_d = VoronoiCodec::from_lattice_d(lat_d1, 4).unwrap();
    let mut mscratch = ModemScratch::new(8);
    let mut stream = DitherStream::new(0x0D0D_0001, 0).unwrap();
    let mut dither = [0.0_f64; 8];
    let mut tx = [0.0_f64; 8];
    let mut coords = [0i64; 8];
    modem_d
        .dither_into(&mut stream, &mut dither, &mut mscratch)
        .unwrap();
    modem_d
        .encode_into(3, &dither, &mut tx, &mut mscratch)
        .unwrap();
    assert_eq!(
        modem_d
            .decode_into(f64::INFINITY, &tx, &dither, &mut coords, &mut mscratch)
            .unwrap(),
        3
    );

    let count = allocations_during(|| {
        for m in 0..25u128 {
            con_c.nearest(&target, &mut out, &mut scratch).unwrap();
            lat_d.nearest(&target, &mut out, &mut scratch).unwrap();
            assert!(con_c.nearest(&nan_target, &mut out, &mut scratch).is_err());
            assert!(lat_d.nearest(&nan_target, &mut out, &mut scratch).is_err());
            assert!(con_c.contains(&coset_c).unwrap());
            assert!(!con_c.contains(&bad_pt).unwrap());
            assert!(lat_d.contains(&coset_d).unwrap());
            assert!(!lat_d.contains(&bad_pt).unwrap());
            con_c.encode_coset_into(&[&m0, &m1], &mut coset_c).unwrap();
            con_c
                .extract_coset_into(&coset_c, &mut [&mut dec0, &mut dec1])
                .unwrap();
            assert_eq!(
                con_c.extract_coset_into(&bad_pt, &mut [&mut dec0, &mut dec1]),
                Err(CodecError::NotInLattice)
            );
            lat_d.encode_coset_into(&[&m0, &m1], &mut coset_d).unwrap();
            lat_d
                .extract_coset_into(&coset_d, &mut [&mut dec0, &mut dec1])
                .unwrap();
            assert_eq!(
                lat_d.extract_coset_into(&bad_pt, &mut [&mut dec0, &mut dec1]),
                Err(CodecError::NotInLattice)
            );
            modem_d
                .dither_into(&mut stream, &mut dither, &mut mscratch)
                .unwrap();
            modem_d
                .encode_into(m, &dither, &mut tx, &mut mscratch)
                .unwrap();
            let got = modem_d
                .decode_into(f64::INFINITY, &tx, &dither, &mut coords, &mut mscratch)
                .unwrap();
            assert_eq!(got, m);
        }
    });
    assert_eq!(
        count, 0,
        "ConstellationC and LatticeD operations allocated {count} times"
    );
}

#[cfg(feature = "ldlc")]
#[test]
fn ldlc_steady_state_operations_allocate_nothing() {
    use latticode::ldlc::{LdlcModem, Schedule, TriangularLdlc, WeightProfile};

    let tri = TriangularLdlc::seeded(32, 4, &WeightProfile::OneAndInvSqrtD, 0x4E4F_414C).unwrap();
    let modem = LdlcModem::with_pinned_tail(tri.clone(), 4, 4).unwrap();
    let dec = modem.decoder(Schedule::Layered, 8).unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut mscratch = modem.scratch();
    let mut stream = DitherStream::new(0xD17E_9999, 0).unwrap();

    let mut dither = [0.0_f64; 32];
    let mut tx = [0.0_f64; 32];
    let mut x_lat = [0.0_f64; 32];
    let mut hx = [0.0_f64; 32];
    let mut b_out = [0_i64; 32];
    let mut msg = [0_i64; 32];
    let mut decoded = [0_i64; 32];
    for (i, slot) in msg[..28].iter_mut().enumerate() {
        *slot = i64::try_from(i % 4).unwrap();
    }

    // Warm buffers once before measuring.
    tri.encode_lattice_into(&msg, &mut x_lat).unwrap();
    tri.as_lattice().eval_checks_into(&x_lat, &mut hx).unwrap();
    tri.as_lattice()
        .round_integers_into(&x_lat, &mut b_out)
        .unwrap();
    modem
        .dither_into(&mut stream, &mut dither, &mut mscratch)
        .unwrap();
    modem.encode_into(&msg, &mut tx, &mut mscratch).unwrap();
    modem
        .encode_dithered_into(&msg, &dither, &mut tx, &mut mscratch)
        .unwrap();
    dec.decode_into(&tx, 0.01, &mut ws, &mut x_lat).unwrap();
    dec.decode_integers_into(&tx, 0.01, &mut ws, &mut x_lat, &mut b_out)
        .unwrap();
    modem
        .decode_into(&dec, &tx, 0.01, false, &mut ws, &mut decoded, &mut mscratch)
        .unwrap();
    modem
        .decode_dithered_into(
            &dec,
            &tx,
            &dither,
            0.01,
            true,
            &mut ws,
            &mut decoded,
            &mut mscratch,
        )
        .unwrap();

    let count = allocations_during(|| {
        for _ in 0..8 {
            tri.encode_lattice_into(&msg, &mut x_lat).unwrap();
            tri.as_lattice().eval_checks_into(&x_lat, &mut hx).unwrap();
            tri.as_lattice()
                .round_integers_into(&x_lat, &mut b_out)
                .unwrap();
            modem
                .dither_into(&mut stream, &mut dither, &mut mscratch)
                .unwrap();
            modem.encode_into(&msg, &mut tx, &mut mscratch).unwrap();
            modem
                .encode_dithered_into(&msg, &dither, &mut tx, &mut mscratch)
                .unwrap();
            modem.extract_symbols_into(&x_lat, &mut decoded).unwrap();
            dec.decode_into(&tx, 0.01, &mut ws, &mut x_lat).unwrap();
            dec.decode_integers_into(&tx, 0.01, &mut ws, &mut x_lat, &mut b_out)
                .unwrap();
            modem
                .decode_into(&dec, &tx, 0.01, false, &mut ws, &mut decoded, &mut mscratch)
                .unwrap();
            modem
                .decode_dithered_into(
                    &dec,
                    &tx,
                    &dither,
                    0.01,
                    true,
                    &mut ws,
                    &mut decoded,
                    &mut mscratch,
                )
                .unwrap();
            ws.reset();
        }
    });
    assert_eq!(
        count, 0,
        "LDLC steady-state operations allocated {count} times"
    );
}
