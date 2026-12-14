//! External trace categories share the 56 free bits of a process. The registry is global, so this
//! runs in its own test binary.

use openinfer_api::trace::{category_mask, category_name, Category};

static LATE: Category = Category::external("ext.late");

#[test]
fn external_categories_are_limited_to_the_free_bits() {
    let masks: Vec<u64> = (0..56).map(|i| category_mask(&format!("ext.c{i}")).unwrap()).collect();
    assert_eq!((masks[0], masks[55]), (1 << 8, 1 << 63));
    // a full table refuses new names every time, without taking them in
    for _ in 0..3 {
        assert_eq!(category_mask("ext.more"), Err("more than 56 external trace categories".into()));
    }
    // registered names keep their bits
    assert_eq!(category_mask("ext.c55"), Ok(1 << 63));
    assert_eq!(category_name(1 << 63), Some("ext.c55"));
    assert_eq!(category_mask("kv"), Ok(1 << 3));
    // a component's category that finds no free bit fails loudly on first use
    let panic = std::panic::catch_unwind(|| LATE.mask()).unwrap_err();
    let message = panic.downcast_ref::<String>().unwrap();
    assert!(message.contains("\"ext.late\"") && message.contains("more than 56"), "{message}");
}
