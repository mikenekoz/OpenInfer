use super::*;
use HostInput::{F32, I32, I64};

const SAMPLING: Sampling =
    Sampling { temperature: 0.75, top_p: 0.9, top_k: 23, min_p: 0.1, seed: u64::MAX, top_logprobs: Some(2) };

static NO_INPUTS: RequestInputs = RequestInputs::NONE;

#[test]
fn packs_prefill_and_decode_across_paged_and_state_groups() {
    let layout = Layout {
        sampling: false,
        logprobs: false,
        inputs: vec![],
        paged: vec![
            PagedLayout { group: 2, name: "wide".into(), block_size: 3, max_blocks: 3 },
            PagedLayout { group: 0, name: "narrow".into(), block_size: 2, max_blocks: 4 },
        ],
        state: vec![StateLayout { group: 1, name: "ssm".into() }],
    };
    // The prefill ends exactly on both page boundaries. The decode starts on both boundaries.
    let rows = [
        LowerRow {
            tokens: &[17, 11, 15, 12, 14],
            start: 1,
            reuse_context: None,
            sample: true,
            sampling: &SAMPLING,
            inputs: &NO_INPUTS,
            pages: vec![&[UnitId(7), UnitId(2)], &[UnitId(4), UnitId(1), UnitId(8)]],
            state: vec![(None, Some(UnitId(5)))],
            checkpoints: vec![(2, &[Some(UnitId(1))]), (6, &[Some(UnitId(2))])],
        },
        LowerRow {
            tokens: &[19],
            start: 6,
            reuse_context: None,
            sample: true,
            sampling: &SAMPLING,
            inputs: &NO_INPUTS,
            pages: vec![&[UnitId(3), UnitId(9), UnitId(1)], &[UnitId(6), UnitId(2), UnitId(5), UnitId(3)]],
            state: vec![(Some(UnitId(8)), None)],
            checkpoints: vec![],
        },
    ];
    let result = lower(&layout, &rows, None).unwrap();
    assert_eq!(result.bindings, Bindings { t: Some(6), b: Some(2), p: None });
    assert_eq!(
        result.inputs,
        vec![
            ("oi.token_ids".into(), I32(vec![17, 11, 15, 12, 14, 19])),
            ("oi.positions".into(), I32(vec![1, 2, 3, 4, 5, 6])),
            ("oi.cu_seqlens_q".into(), I32(vec![0, 5, 6])),
            ("oi.seq_lens".into(), I32(vec![6, 7])),
            ("oi.sample_indices".into(), I32(vec![4, 5])),
            ("oi.cache.wide.block_table".into(), I32(vec![7, 2, 0, 3, 9, 1])),
            ("oi.cache.wide.write_slots".into(), I32(vec![22, 23, 6, 7, 8, 3])),
            ("oi.cache.narrow.block_table".into(), I32(vec![4, 1, 8, 0, 6, 2, 5, 3])),
            ("oi.cache.narrow.write_slots".into(), I32(vec![9, 2, 3, 16, 17, 6])),
            ("oi.cache.ssm.in_slots".into(), I32(vec![-1, 8])),
            ("oi.cache.ssm.out_slots".into(), I32(vec![5, -1])),
            ("oi.cache.ssm.ckpt_slots".into(), I32(vec![1, -1, -1, -1, 2, -1])),
        ]
    );
}

fn layout() -> Layout {
    Layout {
        sampling: false,
        logprobs: false,
        inputs: vec![],
        paged: vec![PagedLayout { group: 0, name: "kv".into(), block_size: 2, max_blocks: 2 }],
        state: vec![StateLayout { group: 1, name: "ssm".into() }],
    }
}

fn row() -> LowerRow<'static> {
    LowerRow {
        tokens: &[31],
        start: 1,
        reuse_context: None,
        sample: false,
        sampling: &SAMPLING,
        inputs: &NO_INPUTS,
        pages: vec![&[UnitId(4)]],
        state: vec![(Some(UnitId(0)), Some(UnitId(3)))],
        checkpoints: vec![],
    }
}

#[test]
fn pads_each_added_row_with_one_token_and_unused_cache_slots() {
    let prefill = LowerRow {
        tokens: &[31, 29],
        start: 0,
        pages: vec![&[UnitId(2)]],
        state: vec![(None, Some(UnitId(6)))],
        checkpoints: vec![(2, &[Some(UnitId(5))])],
        ..row()
    };
    let pad = Bindings { t: Some(4), b: Some(3), p: Some(7) };
    let result = lower(&layout(), &[row(), prefill], Some(pad)).unwrap();
    assert_eq!(result.bindings, Bindings { p: None, ..pad });
    assert_eq!(
        result.inputs,
        vec![
            ("oi.token_ids".into(), I32(vec![31, 31, 29, 0])),
            ("oi.positions".into(), I32(vec![1, 0, 1, 0])),
            ("oi.cu_seqlens_q".into(), I32(vec![0, 1, 3, 4])),
            ("oi.seq_lens".into(), I32(vec![2, 2, 1])),
            ("oi.sample_indices".into(), I32(vec![-1, -1, -1])),
            ("oi.cache.kv.block_table".into(), I32(vec![4, 0, 2, 0, 0, 0])),
            ("oi.cache.kv.write_slots".into(), I32(vec![9, 4, 5, -1])),
            ("oi.cache.ssm.in_slots".into(), I32(vec![0, -1, -1])),
            ("oi.cache.ssm.out_slots".into(), I32(vec![3, 6, -1])),
            ("oi.cache.ssm.ckpt_slots".into(), I32(vec![-1, -1, 5, -1])),
        ]
    );
}

#[test]
fn sampler_inputs_follow_the_layout_and_only_active_sampling_rows_get_parameters() {
    let rows = [LowerRow { sample: true, ..row() }, row()];
    let pad = Bindings { t: Some(3), b: Some(3), p: None };
    for sampling in [false, true] {
        for logprobs in [false, true] {
            let layout = Layout { sampling, logprobs, ..layout() };
            let result = lower(&layout, &rows, Some(pad)).unwrap();
            let actual: Vec<_> = result.inputs.into_iter().filter(|(name, _)| name.starts_with("oi.sample.")).collect();
            let mut expected = Vec::new();
            if sampling {
                expected.extend([
                    (TEMPERATURE.into(), F32(vec![0.75, 0.0, 0.0])),
                    (TOP_P.into(), F32(vec![0.9, 1.0, 1.0])),
                    (TOP_K.into(), I32(vec![23, 0, 0])),
                    (MIN_P.into(), F32(vec![0.1, 0.0, 0.0])),
                    (SEED.into(), I64(vec![-1, 0, 0])),
                ]);
            }
            if logprobs {
                expected.push((TOP_LOGPROBS.into(), I32(vec![2, -1, -1])));
            }
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn rejects_empty_steps_and_tokenless_rows() {
    assert_eq!(lower(&layout(), &[], None), Err(LowerError::Empty));
    let rows = [row(), LowerRow { tokens: &[], ..row() }];
    assert_eq!(lower(&layout(), &rows, None), Err(LowerError::NoTokens { row: 1 }));
}

#[test]
fn requires_one_entry_per_layout_group() {
    for (invalid, what, have) in [
        (LowerRow { pages: vec![], ..row() }, "paged", 0),
        (LowerRow { state: vec![(None, None); 2], ..row() }, "state", 2),
        (LowerRow { checkpoints: vec![(2, &[])], ..row() }, "checkpoint", 0),
    ] {
        let result = lower(&layout(), &[row(), invalid], None);
        assert_eq!(result, Err(LowerError::Groups { row: 1, have, want: 1, what }));
    }
}

#[test]
fn requires_exact_page_coverage_within_table_width() {
    for (start, pages, error) in [
        (2, &[UnitId(5)][..], LowerError::Pages { row: 1, group: "kv".into(), have: 1, len: 3, block_size: 2 }),
        (1, &[UnitId(5), UnitId(2)], LowerError::Pages { row: 1, group: "kv".into(), have: 2, len: 2, block_size: 2 }),
        (
            4,
            &[UnitId(5), UnitId(2), UnitId(1)],
            LowerError::TooManyPages { row: 1, group: "kv".into(), pages: 3, max_blocks: 2 },
        ),
    ] {
        let rows = [row(), LowerRow { start, pages: vec![pages], ..row() }];
        assert_eq!(lower(&layout(), &rows, None), Err(error));
    }
}

#[test]
fn rejects_incompatible_bucket_dimensions() {
    for (t, b) in [(Some(0), Some(0)), (Some(3), Some(2)), (Some(2), Some(3)), (None, Some(1)), (Some(1), None)] {
        let pad = Bindings { t, b, p: None };
        assert_eq!(lower(&layout(), &[row()], Some(pad)), Err(LowerError::Pad { t: 1, b: 1, pad }));
    }
}

#[test]
fn reusing_an_interior_slice_keeps_the_full_readable_context() {
    let middle = LowerRow {
        reuse_context: Some(ReuseContext { len: 4, rewrite_kv: false }),
        pages: vec![&[UnitId(4), UnitId(8)]],
        ..row()
    };
    let step = lower(&layout(), &[middle], None).unwrap();
    let inputs: std::collections::HashMap<_, _> = step.inputs.into_iter().collect();
    assert_eq!(inputs[POSITIONS], I32(vec![1]));
    assert_eq!(inputs[SEQ_LENS], I32(vec![4]));
    assert_eq!(inputs["oi.cache.kv.block_table"], I32(vec![4, 8]));
    assert_eq!(inputs["oi.cache.kv.write_slots"], I32(vec![-1]));
}
