//! Invariant I5: steady-state encode and decode allocate nothing.
//!
//! A codec that allocates per received vector is not a codec for a
//! real-time channel, and the cost is invisible in a throughput benchmark
//! on an unloaded machine. This measures it directly.
//!
//! The counter is thread-local rather than global: the test harness
//! allocates on its own threads, and a global count would measure that
//! noise instead of the codec. `Cell` with a `const` initializer keeps the
//! counting path itself allocation-free, so it cannot recurse into the
//! allocator.

#![allow(unsafe_code)]
// Measured quantities narrow between integer types on bounded values.
#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]
#![allow(clippy::cast_precision_loss)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

// SAFETY: every method forwards to `System` unchanged; the only addition is
// a thread-local increment that performs no allocation of its own.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        bump();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn bump() {
    let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Runs `body` and returns how many allocations it made on this thread.
fn allocations_during<F: FnOnce()>(body: F) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    body();
    ALLOCATIONS.with(Cell::get) - before
}

use lattice_engine::CodeMembership;
use latticode::BinaryCode;

/// Deterministic cost fill, so the measurement is reproducible.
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

    // Warm-up: whatever one-time work exists happens here.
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
fn decode_error_paths_do_not_allocate() {
    let code = BinaryCode::hamming(3).unwrap();
    let mut out = vec![0_u32; 7];
    let short = [0.0_f64; 13];
    let count = allocations_during(|| {
        assert!(code.decode_costs(&short, &mut out).is_err());
    });
    assert_eq!(count, 0, "the error path allocated {count} times");
}

#[test]
fn steady_state_construction_a_decode_allocates_nothing() {
    use lattice_engine::Quantizer;
    use latticode::LatticeA;

    let lattice = LatticeA::new(
        BinaryCode::extended_hamming(3)
            .unwrap()
            .with_strategy_exhaustive()
            .unwrap(),
    )
    .unwrap();
    let n = lattice.code().length();
    let mut scratch = lattice_engine::Scratch::default();
    let mut out = vec![0_i64; n];
    let target: Vec<f64> = (0..n).map(|t| (t % 7) as f64 / 3.0 - 1.0).collect();

    // Warm the scratch's cost tables.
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
    use lattica::named::e8_generator;
    use lattice_engine::e8;
    use latticode::{DitherStream, ModemScratch, VoronoiCodec};

    let generator = e8_generator();
    let flat: Vec<f64> = generator.iter().flat_map(|r| r.iter().copied()).collect();
    let modem = VoronoiCodec::self_similar(e8(), &flat, 4).unwrap();
    let mut scratch = ModemScratch::new(8);
    let mut stream = DitherStream::new(0x00A1_10C0, 0).unwrap();
    let mut dither = [0.0f64; 8];
    let mut x = [0.0f64; 8];
    let mut coords = [0i64; 8];

    // Warm every buffer.
    modem
        .dither_into(&mut stream, &mut dither, &mut scratch)
        .unwrap();
    modem.encode_into(7, &dither, &mut x, &mut scratch).unwrap();
    modem
        .decode_into(50.0, &x, &dither, &mut coords, &mut scratch)
        .unwrap();

    let count = allocations_during(|| {
        for message in 0..100u128 {
            modem
                .dither_into(&mut stream, &mut dither, &mut scratch)
                .unwrap();
            modem
                .encode_into(message, &dither, &mut x, &mut scratch)
                .unwrap();
            modem
                .decode_into(50.0, &x, &dither, &mut coords, &mut scratch)
                .unwrap();
        }
    });
    assert_eq!(count, 0, "100 modem round trips allocated {count} times");
}

#[test]
fn steady_state_modem_batch_decode_allocates_nothing() {
    use lattica::named::e8_generator;
    use lattice_engine::e8;
    use latticode::{DitherStream, ModemScratch, VoronoiCodec};

    let generator = e8_generator();
    let flat: Vec<f64> = generator.iter().flat_map(|r| r.iter().copied()).collect();
    let modem = VoronoiCodec::self_similar(e8(), &flat, 4).unwrap();

    let dim = 8usize;
    let count = 16usize;
    let mut scratch = ModemScratch::new(dim);
    let mut stream = DitherStream::new(0x00BA_7C40, 0).unwrap();
    let mut single = [0.0f64; 8];
    let mut received = vec![0.0f64; count * dim];
    let dithers = vec![0.0f64; count * dim];
    let mut coords = vec![0i64; count * dim];
    let mut messages = vec![0u128; count];

    // Build a corpus of transmitted vectors.
    for v in 0..count {
        modem
            .dither_into(&mut stream, &mut single, &mut scratch)
            .unwrap();
        modem
            .encode_into(
                v as u128,
                &single,
                &mut received[v * dim..v * dim + dim],
                &mut scratch,
            )
            .unwrap();
    }

    // Warm the batch planes.
    modem
        .decode_batch_into(
            50.0,
            &received,
            &dithers,
            &mut coords,
            &mut messages,
            &mut scratch,
        )
        .unwrap();

    let allocs = allocations_during(|| {
        for _ in 0..50 {
            modem
                .decode_batch_into(
                    50.0,
                    &received,
                    &dithers,
                    &mut coords,
                    &mut messages,
                    &mut scratch,
                )
                .unwrap();
        }
    });
    assert_eq!(allocs, 0, "50 batch decodes allocated {allocs} times");
}

#[test]
fn repeated_workload_allocations_are_counted() {
    // The harness itself works: a fresh construction must allocate.
    let count = allocations_during(|| {
        let _ = BinaryCode::hamming(3).unwrap();
    });
    assert!(
        count > 0,
        "a construction allocating nothing is not credible"
    );
}
