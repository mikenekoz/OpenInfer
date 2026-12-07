use serde_json::json;

use super::*;

const MIB: u64 = 1 << 20;

fn spec() -> CacheSpec {
    let s = json!({"version": 1, "base_block_size": 4, "groups": [
        {"name": "kv", "kind": "paged", "block_size": 4, "entries": [
            {"name": "l0", "parts": [{"name": "k", "shape": [4, 2, 8], "dtype": "bf16"},
                                     {"name": "v", "shape": [4, 2, 8], "dtype": "bf16"}]},
            {"name": "l1", "parts": [{"name": "k", "shape": [4, 2, 8], "dtype": "bf16"},
                                     {"name": "v", "shape": [4, 2, 8], "dtype": "bf16"}]}]},
        {"name": "state", "kind": "state", "checkpoint_align": 4, "entries": [
            {"name": "l2", "parts": [{"name": "s", "shape": [3, 5], "dtype": "f32"},
                                     {"name": "conv", "shape": [2, 3], "dtype": "bf16"}]}]}]});
    CacheSpec::from_json(&s.to_string()).unwrap()
}

fn read(addr: u64, bytes: u64) -> Vec<u8> {
    let mut out = vec![0u8; bytes as usize];
    unsafe { backend::memcpy(out.as_mut_ptr() as u64, addr, bytes).unwrap() };
    out
}

#[test]
fn pools_follow_the_spec() {
    let arena = DeviceArena::with_capacity(0, MIB).unwrap();
    let pools = CachePools::carve(&arena, spec(), &[5, 3]).unwrap();
    assert_eq!(pools.pools().len(), 2);

    // paged, layer-part-major: four [5, 4, 2, 8] slabs of 5 * 128 B
    let kv = pools.pool(0);
    assert_eq!(kv.units(), 5);
    assert_eq!(kv.region().len(), kv.placement().bytes);
    assert_eq!(kv.region().ptr() % 256, 0);
    let (addr, shape, strides) = pools.part_tensor(CacheRef { group: 0, entry: 1, part: 0 });
    assert_eq!(addr, kv.region().ptr() + kv.placement().parts[1][0].offset);
    assert_eq!(shape, vec![5, 4, 2, 8]);
    assert_eq!(strides, vec![64, 16, 8, 1]);
    assert_eq!(kv.part_address(1, 0, 3), addr + 3 * 128);

    // state, unit-major: s (60 B) and conv (12 B, at 256) in one 512 B unit
    let st = pools.pool(1);
    let (addr, shape, strides) = pools.part_tensor(CacheRef { group: 1, entry: 0, part: 1 });
    assert_eq!(addr, st.region().ptr() + 256);
    assert_eq!(shape, vec![3, 2, 3]);
    assert_eq!(strides, vec![256, 3, 1]); // 512 B between units = 256 bf16
    assert_eq!(st.part_address(0, 1, 2), addr + 2 * 512);

    let by_tag = arena.usage().by_tag;
    assert_eq!(by_tag, vec![(MemTag::Kv, kv.placement().bytes), (MemTag::LinearState, 3 * 512)]);

    // bookkeeping: paged pools keep unit 0 as the null unit
    let mut s = kv.store();
    assert_eq!((s.capacity(), s.null_unit()), (5, Some(UnitId(0))));
    assert_eq!(s.alloc().unwrap(), UnitId(1));
    let s = st.store();
    assert_eq!((s.capacity(), s.null_unit(), s.free_count()), (3, None, 3));
}

#[test]
fn null_unit_is_zero() {
    let arena = DeviceArena::with_capacity(0, MIB).unwrap();
    // dirty the arena first so a fresh carve would not be zero by chance
    let junk = arena.carve(64 * 1024, MemTag::Activations).unwrap();
    let ones = vec![0xffu8; 64 * 1024];
    unsafe { backend::memcpy(junk.ptr(), ones.as_ptr() as u64, ones.len() as u64).unwrap() };
    drop(junk); // regions are never returned; carve a fresh one past it and check that

    let pools = CachePools::carve(&arena, spec(), &[4, 1]).unwrap();
    let kv = pools.pool(0);
    for e in 0..2 {
        for p in 0..2 {
            assert_eq!(read(kv.part_address(e, p, 0), 128), vec![0u8; 128]);
        }
    }
}

#[test]
fn carve_errors() {
    let arena = DeviceArena::with_capacity(0, MIB).unwrap();
    let e = CachePools::carve(&arena, spec(), &[4]).unwrap_err().to_string();
    assert!(e.contains("1 unit counts for 2 cache groups"), "{e}");
    let e = CachePools::carve(&arena, spec(), &[1, 1]).unwrap_err().to_string();
    assert!(e.contains("\"kv\": 1 units; needs 2"), "{e}");
    let e = CachePools::carve(&arena, spec(), &[2, 0]).unwrap_err().to_string();
    assert!(e.contains("\"state\": 0 units; needs 1"), "{e}");
    assert!(matches!(CachePools::carve(&arena, spec(), &[1 << 20, 1]), Err(PoolError::Arena(_))));
}
