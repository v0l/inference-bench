use cudarc::driver::CudaContext;
use specrt::statepool::{ElasticKv, PagedRange, StatePool};

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_kv_pool_takes_pages_from_another_range_and_leaves_the_rest_of_it_alone() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let mut lender = PagedRange::filled(&ctx, 8 << 20).unwrap();
    let page = lender.granularity();
    let pages = lender.covering(0..8 << 20).len();
    let mut lent = lender.slice::<u16>(&stream, pages * page / 2);
    stream.memcpy_htod(&vec![7u16; pages * page / 2], &mut lent).unwrap();
    let mut kv = ElasticKv::new(&ctx, vec![page, page / 2], 8).unwrap();
    let taken = std::cell::RefCell::new(vec![lender.unmap(pages - 1).unwrap(), lender.unmap(pages - 2).unwrap()]);
    let missing = kv.missing(&[0, 1]);
    assert_eq!(missing, [(0, 0), (0, 1), (1, 0)]);
    kv.map(&stream, &missing, |_| Ok(taken.borrow_mut().drain(..).collect())).unwrap();
    assert!(kv.missing(&[0, 1]).is_empty());
    assert_eq!((kv.mapped_bytes(), lender.mapped_bytes()), (3 * page, (pages - 2) * page));
    let caches = kv.slices(&stream, 8);
    assert!(stream.clone_dtoh(&caches[0].slice(..page)).unwrap().iter().all(|&v| v == 0));
    assert!(stream.clone_dtoh(&lent.slice(..(pages - 2) * page / 2)).unwrap().iter().all(|&v| v == 7));
    lent.leak();
    caches.into_iter().for_each(|c| {
        c.leak();
    });
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn moving_pages_between_two_ranges_stays_fast_over_many_cycles() {
    let ctx = CudaContext::new(0).unwrap();
    let bytes = 4usize << 30;
    let mut lender = PagedRange::filled(&ctx, 10 * bytes).unwrap();
    let mut taker = PagedRange::reserve(&ctx, bytes).unwrap();
    let pages = taker.pages();
    let secs: Vec<f64> = (0..6)
        .map(|_| {
            let started = std::time::Instant::now();
            for p in 0..pages {
                taker.map(p, lender.unmap(p)).unwrap();
            }
            for p in 0..pages {
                lender.map(p, taker.unmap(p)).unwrap();
            }
            started.elapsed().as_secs_f64()
        })
        .collect();
    println!("{pages} pages there and back: {secs:.3?} s");
    assert!(secs.iter().all(|s| *s < 10.0 * secs[0].max(0.05)), "{secs:?}");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_thousand_random_acquire_release_cycles_leave_no_memory_behind() {
    let ctx = CudaContext::new(0).unwrap();
    let stride = 3 * (1 << 20) + 4096;
    let mut pool = StatePool::new(&ctx, stride, 32).unwrap();
    assert_eq!(pool.mapped_bytes(), 0);
    let mut x = 99u64;
    let mut live: Vec<usize> = Vec::new();
    let mut peak = 0;
    for _ in 0..1000 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let slot = ((x >> 33) % 32) as usize;
        if live.contains(&slot) {
            pool.release(slot);
            live.retain(|&s| s != slot);
        } else {
            pool.acquire(slot).unwrap();
            live.push(slot);
        }
        peak = peak.max(pool.mapped_bytes());
        assert_eq!(pool.live_slots(), live.len());
        assert!(pool.mapped_bytes() <= live.len() * (stride.div_ceil(1 << 21) + 1) * (1 << 21));
    }
    assert!(pool.acquire(live.first().copied().unwrap_or(0)).is_err() || live.is_empty());
    for slot in live.drain(..) {
        pool.release(slot);
    }
    assert_eq!(pool.live_slots(), 0);
    assert_eq!(pool.mapped_bytes(), 0);
    assert_eq!(pool.outstanding_allocations(), 0);
    assert!(peak < 32 * stride);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_slot_can_be_acquired_released_and_reacquired_without_growth() {
    let ctx = CudaContext::new(0).unwrap();
    let mut pool = StatePool::new(&ctx, 5 << 20, 4).unwrap();
    for _ in 0..50 {
        pool.acquire(2).unwrap();
        let mapped = pool.mapped_bytes();
        pool.release(2);
        assert_eq!(pool.mapped_bytes(), 0);
        pool.acquire(2).unwrap();
        assert_eq!(pool.mapped_bytes(), mapped);
        pool.release(2);
    }
}
