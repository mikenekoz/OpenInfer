use super::read::stats;
use super::*;

fn parse(json: &str) -> Result<Summary, SummaryError> {
    summarize_reader(json.as_bytes())
}

#[test]
fn unfinalized_and_format_errors() {
    let truncated_after_event = concat!(
        "{\"traceEvents\":[\n",
        r#"{"ph":"M","pid":1,"tid":0,"name":"process_name","args":{"name":"openinfer"}}"#
    );
    assert_eq!(parse(truncated_after_event), Err(SummaryError::Unfinalized));

    let truncated_mid_object = r#"{"traceEvents":[{"ph":"X","name":"decode B="#;
    assert_eq!(parse(truncated_mid_object), Err(SummaryError::Unfinalized));

    assert!(matches!(parse("{}"), Err(SummaryError::Format(_))));
    assert!(matches!(parse("not json"), Err(SummaryError::Format(_))));
    assert!(matches!(parse(r#"{"traceEvents":123}"#), Err(SummaryError::Format(_))));
}

#[test]
fn missing_status_uses_event_bounds() {
    let json = r#"{"traceEvents":[
        {"ph":"M","pid":1,"tid":0,"name":"process_name","args":{"name":"openinfer"}},
        {"ph":"M","pid":1,"tid":0,"name":"process_sort_index","args":{"sort_index":1}},
        {"ph":"M","pid":1,"tid":1,"name":"thread_name","args":{"name":"oi-engine"}},
        {"ph":"M","pid":1,"tid":1,"name":"thread_sort_index","args":{"sort_index":1}},
        {"ph":"X","cat":"engine","name":"idle","pid":1,"tid":1,"ts":100.000,"dur":50.000,"args":{"now":1}},
        {"ph":"X","cat":"engine","name":"idle","pid":1,"tid":1,"ts":200.000,"dur":75.500,"args":{"now":2}}
    ]}"#;
    let s = parse(json).unwrap();
    assert_eq!(s.schema_version, SCHEMA_VERSION);
    assert!(!s.window.has_status);
    assert_eq!(s.window.start_ns, 100_000);
    assert_eq!(s.window.end_ns, 275_500);
    assert_eq!(s.window.duration_ns, 175_500);
    assert_eq!(s.quality.events, 2);
    assert_eq!(s.quality.unknown_events, 0);
    assert_eq!(s.rounds.all.count, 2);
    assert_eq!(s.rounds.idle.count, 2);
}

#[test]
fn unknown_and_external_events_counted() {
    let json = r#"{"traceEvents":[
        {"ph":"M","pid":1,"tid":0,"name":"process_name","args":{"name":"openinfer"}},
        {"ph":"M","pid":1,"tid":0,"name":"process_sort_index","args":{"sort_index":1}},
        {"ph":"X","cat":"engine","name":"engine.future","pid":1,"tid":1,"ts":10.000,"dur":5.000},
        {"ph":"X","cat":"custom.ext","name":"work","pid":2,"tid":2,"ts":20.000,"dur":5.000},
        {"ph":"i","s":"t","cat":"custom.ext","name":"mark","pid":2,"tid":2,"ts":25.000},
        {"ph":"C","name":"unknown.counter","pid":4,"ts":30.000,"args":{"x":1}},
        {"ph":"M","pid":1,"tid":0,"name":"trace.status","args":{"events":4,"dropped":2,"truncated":1,"window_start":0.000,"window_end":50.000}}
    ]}"#;
    let s = parse(json).unwrap();
    assert!(s.window.has_status);
    assert_eq!(s.quality.events, 4);
    assert_eq!(s.quality.dropped, 2);
    assert_eq!(s.quality.truncated, 1);
    assert_eq!(s.quality.unknown_events, 2);
    assert_eq!(s.quality.external_events.get("custom.ext"), Some(&2));
    assert_eq!(s.quality.external_events.len(), 1);
    let text = format!("{s}");
    assert!(text.starts_with("WARNING: dropped=2, truncated=1, unknown=2"));
}

#[test]
fn keys_in_any_order() {
    let json = r#"{
        "other": {"nested": [1, 2, 3]},
        "traceEvents": [
            {"args":{"now":7},"dur":25.000,"ts":10.000,"tid":1,"pid":1,"name":"idle","cat":"engine","ph":"X"},
            {"args":{"window_end":40.000,"window_start":5.000,"truncated":0,"dropped":0,"events":1},"tid":0,"pid":1,"name":"trace.status","ph":"M"}
        ]
    }"#;
    let s = parse(json).unwrap();
    assert!(s.window.has_status);
    assert_eq!(s.window.start_ns, 5_000);
    assert_eq!(s.window.end_ns, 40_000);
    assert_eq!(s.rounds.all.count, 1);
    assert_eq!(s.rounds.all.total_ns, 25_000);
    assert_eq!(s.quality.unknown_events, 0);
}

#[test]
fn stats_nearest_rank_and_empty() {
    assert_eq!(stats::<u64>(vec![]), Stats::default());
    assert_eq!(stats::<i64>(vec![]), Stats::default());
    assert_eq!(stats::<f64>(vec![]), Stats::default());

    let one = stats(vec![42u64]);
    assert_eq!(one, Stats { count: 1, min: 42, mean: 42.0, p50: 42, p90: 42, p99: 42, max: 42 });

    let ten = stats(vec![100u64, 10, 90, 20, 80, 30, 70, 40, 60, 50]);
    assert_eq!(ten, Stats { count: 10, min: 10, mean: 55.0, p50: 50, p90: 90, p99: 100, max: 100 });
}

#[test]
fn timestamp_rounding_and_integers() {
    let json = r#"{"traceEvents":[
        {"ph":"X","cat":"engine","name":"idle","pid":1,"tid":1,"ts":1234.005,"dur":10.004},
        {"ph":"X","cat":"engine","name":"idle","pid":1,"tid":1,"ts":2000,"dur":5}
    ]}"#;
    let s = parse(json).unwrap();
    assert_eq!(s.window.start_ns, 1_234_005);
    assert_eq!(s.window.end_ns, 2_005_000);
    assert_eq!(s.rounds.all.duration_ns.min, 5_000);
    assert_eq!(s.rounds.all.duration_ns.max, 10_004);
}

#[test]
fn round_with_device_step_and_gpu_spans() {
    // Engine children arrive before their enclosing round (end-time order); GPU spans for a step
    // arrive in order (`gpu.h2d`, `gpu.graph B=..`, each stage then its ops, `gpu.d2h`).
    let json = r#"{"traceEvents":[
        {"ph":"M","pid":1,"tid":0,"name":"process_name","args":{"name":"openinfer"}},
        {"ph":"M","pid":1,"tid":0,"name":"process_sort_index","args":{"sort_index":1}},
        {"ph":"M","pid":1,"tid":1,"name":"thread_name","args":{"name":"oi-engine"}},
        {"ph":"M","pid":1,"tid":1,"name":"thread_sort_index","args":{"sort_index":1}},
        {"ph":"M","pid":1,"tid":2,"name":"thread_name","args":{"name":"gpu stream 0"}},
        {"ph":"M","pid":1,"tid":2,"name":"thread_sort_index","args":{"sort_index":2}},
        {"ph":"X","cat":"sched","name":"sched.decide","pid":1,"tid":1,"ts":110.000,"dur":50.000,"args":{"requests":3}},
        {"ph":"X","cat":"kv","name":"kv.evict","pid":1,"tid":1,"ts":180.000,"dur":30.000,"args":{"group":"attn","units":4}},
        {"ph":"X","cat":"engine","name":"engine.admit","pid":1,"tid":1,"ts":170.000,"dur":80.000,"args":{"admit":1,"rows":3}},
        {"ph":"X","cat":"engine","name":"engine.lower","pid":1,"tid":1,"ts":260.000,"dur":40.000,"args":{"rows":3}},
        {"ph":"X","cat":"exec","name":"exec.stage","pid":1,"tid":1,"ts":320.000,"dur":30.000},
        {"ph":"X","cat":"exec","name":"exec.submit","pid":1,"tid":1,"ts":350.000,"dur":50.000,"args":{"step":0}},
        {"ph":"X","cat":"gpu","name":"gpu.h2d","pid":1,"tid":2,"ts":370.000,"dur":30.000,"args":{"step":0}},
        {"ph":"s","cat":"flow","name":"launch","id":0,"pid":1,"tid":1,"ts":375.000},
        {"ph":"f","bp":"e","cat":"flow","name":"launch","id":0,"pid":1,"tid":2,"ts":385.000},
        {"ph":"X","cat":"gpu","name":"gpu.graph B=4","pid":1,"tid":2,"ts":400.000,"dur":500.000,"args":{"step":0,"t":4,"b":4}},
        {"ph":"X","cat":"gpu","name":"embed","pid":1,"tid":2,"ts":400.000,"dur":100.000,"args":{"step":0,"group":0,"stage":"embed"}},
        {"ph":"X","cat":"gpu","name":"L0 paged_attention","pid":1,"tid":2,"ts":500.000,"dur":400.000,"args":{"step":0,"group":1,"stage":"layers.0"}},
        {"ph":"X","cat":"gpu","name":"qkv · matmul","pid":1,"tid":2,"ts":500.000,"dur":300.000,"args":{"node":1,"op":"matmul","scope":"layers.0"}},
        {"ph":"X","cat":"gpu","name":"add","pid":1,"tid":2,"ts":800.000,"dur":100.000,"args":{"node":2,"op":"add","scope":"layers.0"}},
        {"ph":"X","cat":"gpu","name":"gpu.d2h","pid":1,"tid":2,"ts":900.000,"dur":40.000,"args":{"step":0}},
        {"ph":"X","cat":"exec","name":"exec.wait","pid":1,"tid":1,"ts":410.000,"dur":550.000},
        {"ph":"X","cat":"exec","name":"exec.read","pid":1,"tid":1,"ts":970.000,"dur":30.000},
        {"ph":"X","cat":"engine","name":"engine.commit","pid":1,"tid":1,"ts":1020.000,"dur":60.000,"args":{"rows":3}},
        {"ph":"X","cat":"engine","name":"entry 0 loop","pid":1,"tid":1,"ts":100.000,"dur":1000.000,"args":{"now":1,"t":4,"b":4}},
        {"ph":"M","pid":4,"tid":0,"name":"process_name","args":{"name":"openinfer · counters"}},
        {"ph":"M","pid":4,"tid":0,"name":"process_sort_index","args":{"sort_index":4}},
        {"ph":"C","name":"kv.units attn","pid":4,"ts":1100.000,"args":{"free":100,"evictable":20}},
        {"ph":"C","name":"requests","pid":4,"ts":1100.000,"args":{"waiting":1,"running":3}},
        {"ph":"M","pid":1,"tid":0,"name":"trace.status","args":{"events":21,"dropped":0,"truncated":0,"window_start":0.000,"window_end":2000.000}}
    ]}"#;

    let s = parse(json).unwrap();
    assert_eq!(s.quality.events, 21);
    assert_eq!(s.quality.unknown_events, 0);
    assert_eq!(s.quality.orphan_spans, 0);
    assert_eq!(s.quality.unmatched_gpu_steps, 0);

    assert_eq!(s.rounds.all.count, 1);
    assert_eq!(s.rounds.operations["entry 0 loop"].count, 1);
    assert_eq!(s.rounds.loop_buckets.len(), 1);
    assert_eq!(s.rounds.loop_buckets[0].rows, 4);
    assert!((s.rounds.loop_buckets[0].fill_pct - 75.0).abs() < 1e-9);
    assert_eq!(s.rounds.loop_buckets[0].gpu_compute_ns.p50, 500_000);

    // Leaf CPU sum (excluding kv.evict) = 50+80+40+30+50+550+30+60 = 890 us -> other = 110 us.
    assert_eq!(s.cpu.other.total_ns, 110_000);
    assert!((s.cpu.other.share_pct - 11.0).abs() < 1e-9);
    let evict_phase = s.cpu.phases.iter().find(|p| p.name == "kv.evict").unwrap();
    assert_eq!(evict_phase.parent.as_deref(), Some("engine.admit"));
    assert_eq!(evict_phase.total_ns, 30_000);
    let leaf_share_sum: f64 =
        s.cpu.phases.iter().filter(|p| p.parent.is_none()).map(|p| p.share_pct).sum::<f64>() + s.cpu.other.share_pct;
    assert!((leaf_share_sum - 100.0).abs() < 1e-9);

    let gpu = s.gpu.as_ref().unwrap();
    assert_eq!(gpu.steps, 1);
    assert_eq!(gpu.graph_steps, 1);
    assert_eq!(gpu.eager_steps, 0);
    assert_eq!(gpu.step_ns.p50, 570_000);
    assert_eq!(gpu.launch_gap_ns.p50, 20_000);
    assert_eq!(gpu.wake_gap_ns.p50, 20_000);
    assert!((gpu.coverage_pct - 28.5).abs() < 1e-9);
    assert!((gpu.round_busy_pct.p50 - 57.0).abs() < 1e-9);
    // Explained union (non-wait leaves + GPU spans) = 880 us -> unexplained = 120 us (12%).
    assert_eq!(gpu.unexplained_ns.p50, 120_000);
    assert!((gpu.unexplained_pct.p50 - 12.0).abs() < 1e-9);

    let detail = s.detail.as_ref().unwrap();
    assert_eq!(detail.level, "op");
    assert_eq!(detail.tables.len(), 1);
    assert_eq!(detail.tables[0].kind, "entry 0 loop");
    assert_eq!(detail.tables[0].tiling_ns.p50, 0);
    assert_eq!(detail.tables[0].stages.len(), 2);
    assert_eq!(detail.tables[0].stages[0].name, "embed");
    assert_eq!(detail.tables[0].stages[1].name, "layers.0");
    assert_eq!(detail.tables[0].ops[0].op, "matmul");
    assert_eq!(detail.tables[0].top_nodes[0].node, 1);

    let kv = s.counters.kv_units.get("attn").unwrap();
    assert_eq!(kv.evictions, 1);
    assert_eq!(kv.evicted_units, 4);
    assert_eq!(kv.free.p50, 100);

    let text = format!("{s}");
    assert!(!text.contains("NaN"));
    assert!(!text.contains("inf"));
    assert!(!text.starts_with("WARNING:"));
}

#[test]
fn request_metrics_and_cancelled_exclusion() {
    let json = r#"{"traceEvents":[
        {"ph":"M","pid":3,"tid":0,"name":"process_name","args":{"name":"openinfer · requests"}},
        {"ph":"M","pid":3,"tid":0,"name":"process_sort_index","args":{"sort_index":3}},
        {"ph":"n","cat":"request","id2":{"local":"0x1"},"name":"request #1","pid":3,"ts":900.000},
        {"ph":"n","cat":"request","id2":{"local":"0x1"},"name":"http.received","pid":3,"ts":900.000,"args":{"chat":true}},
        {"ph":"M","pid":2,"tid":0,"name":"process_name","args":{"name":"openinfer · server"}},
        {"ph":"M","pid":2,"tid":0,"name":"process_sort_index","args":{"sort_index":2}},
        {"ph":"M","pid":2,"tid":2,"name":"thread_name","args":{"name":"http"}},
        {"ph":"M","pid":2,"tid":2,"name":"thread_sort_index","args":{"sort_index":2}},
        {"ph":"X","cat":"server","name":"http.template","pid":2,"tid":2,"ts":910.000,"dur":20.000},
        {"ph":"X","cat":"server","name":"http.tokenize","pid":2,"tid":2,"ts":930.000,"dur":30.000},
        {"ph":"n","cat":"request","id2":{"local":"0x1"},"name":"http.submitted","pid":3,"ts":980.000,"args":{"prompt_tokens":100}},
        {"ph":"b","cat":"request","id2":{"local":"0x1"},"name":"request","pid":3,"ts":1000.000,"args":{"prompt_tokens":100}},
        {"ph":"n","cat":"request","id2":{"local":"0x1"},"name":"request.admitted","pid":3,"ts":3500.000,"args":{"cached":80}},
        {"ph":"n","cat":"request","id2":{"local":"0x1"},"name":"request.admitted","pid":3,"ts":1200.000,"args":{"cached":40}},
        {"ph":"n","cat":"request","id2":{"local":"0x1"},"name":"request.first_token","pid":3,"ts":2000.000},
        {"ph":"n","cat":"request","id2":{"local":"0x1"},"name":"http.first_content","pid":3,"ts":2500.000},
        {"ph":"n","cat":"request","id2":{"local":"0x1"},"name":"request.preempted","pid":3,"ts":3000.000},
        {"ph":"e","cat":"request","id2":{"local":"0x1"},"name":"request","pid":3,"ts":5000.000,"args":{"tokens":11,"finish":"stop"}},
        {"ph":"n","cat":"request","id2":{"local":"0x1"},"name":"http.done","pid":3,"ts":5100.000},
        {"ph":"n","cat":"request","id2":{"local":"0x2"},"name":"request #2","pid":3,"ts":6000.000},
        {"ph":"n","cat":"request","id2":{"local":"0x2"},"name":"http.received","pid":3,"ts":6000.000,"args":{"chat":false}},
        {"ph":"b","cat":"request","id2":{"local":"0x2"},"name":"request","pid":3,"ts":6100.000,"args":{"prompt_tokens":50}},
        {"ph":"e","cat":"request","id2":{"local":"0x2"},"name":"request","pid":3,"ts":7000.000,"args":{"tokens":5,"finish":"cancelled"}},
        {"ph":"n","cat":"request","id2":{"local":"0x2"},"name":"http.done","pid":3,"ts":7100.000},
        {"ph":"M","pid":1,"tid":0,"name":"trace.status","args":{"events":18,"dropped":0,"truncated":0,"window_start":0.000,"window_end":10000.000}}
    ]}"#;

    let s = parse(json).unwrap();
    assert_eq!(s.quality.events, 18);
    assert_eq!(s.quality.unknown_events, 0);

    let req = s.requests.as_ref().unwrap();
    assert_eq!(req.complete, 2);
    assert_eq!(req.finish.get("stop"), Some(&1));
    assert_eq!(req.finish.get("cancelled"), Some(&1));
    assert_eq!(req.queue_ns.count, 1);
    assert_eq!(req.queue_ns.p50, 200_000);
    assert_eq!(req.ttft_ns.count, 1);
    assert_eq!(req.ttft_ns.p50, 1_000_000);
    assert_eq!(req.tpot_ns.count, 1);
    assert_eq!(req.tpot_ns.p50, 300_000);
    assert_eq!(req.latency_ns.count, 1);
    assert_eq!(req.latency_ns.p50, 4_000_000);
    assert_eq!(req.output_tokens.count, 1);
    assert_eq!(req.output_tokens.p50, 11);
    assert_eq!(req.cached_tokens.p50, 40);
    assert!((req.prefix_hit_pct - 40.0).abs() < 1e-9);
    assert_eq!(req.preemptions, 1);
    assert_eq!(req.preempted_requests, 1);

    let srv = s.server.as_ref().unwrap();
    assert_eq!(srv.received, 2);
    assert_eq!(srv.complete, 2);
    assert_eq!(srv.chat, 1);
    assert_eq!(srv.ttft_ns.p50, 1_600_000);
    assert_eq!(srv.latency_ns.count, 1);
    assert_eq!(srv.latency_ns.p50, 4_200_000);
    assert_eq!(srv.prep_ns.p50, 80_000);
    assert_eq!(srv.template_ns.p50, 20_000);
    assert_eq!(srv.tokenize_ns.p50, 30_000);
    assert_eq!(srv.first_token_to_content_ns.p50, 500_000);

    let text = format!("{s}");
    assert!(!text.contains("NaN"));
    assert!(!text.contains("inf"));
}

#[test]
fn display_empty_trace_never_panics() {
    let s = parse(r#"{"traceEvents":[]}"#).unwrap();
    assert!(s.gpu.is_none());
    assert!(s.detail.is_none());
    assert!(s.requests.is_none());
    assert!(s.server.is_none());
    let text = format!("{s}");
    assert!(!text.is_empty());
    assert!(!text.contains("NaN"));
    assert!(!text.contains("inf"));
    assert!(!text.contains("\nGPU\n"));
    assert!(!text.contains("\nRequests\n"));
    assert!(!text.contains("\nServer\n"));
}

#[test]
fn missing_counter_series_read_as_zero() {
    let json = r#"{"traceEvents":[
        {"ph":"M","pid":4,"tid":0,"name":"process_name","args":{"name":"openinfer · counters"}},
        {"ph":"M","pid":4,"tid":0,"name":"process_sort_index","args":{"sort_index":4}},
        {"ph":"C","name":"requests","pid":4,"ts":100.000,"args":{"running":2}},
        {"ph":"C","name":"requests","pid":4,"ts":200.000,"args":{"waiting":4,"running":2}},
        {"ph":"C","name":"requests","pid":4,"ts":300.000,"args":{"waiting":0}},
        {"ph":"C","name":"kv.units attn","pid":4,"ts":100.000,"args":{"free":64}},
        {"ph":"C","name":"kv.units attn","pid":4,"ts":200.000,"args":{"free":40,"evictable":10}},
        {"ph":"M","pid":1,"tid":0,"name":"trace.status","args":{"events":5,"dropped":0,"truncated":0,"window_start":0.000,"window_end":500.000}}
    ]}"#;

    let s = parse(json).unwrap();
    assert_eq!(s.quality.events, 5);
    assert_eq!(s.quality.unknown_events, 0);

    assert_eq!(s.counters.waiting.count, 3);
    assert_eq!(s.counters.waiting.min, 0);
    assert_eq!(s.counters.waiting.p50, 0);
    assert_eq!(s.counters.waiting.max, 4);
    assert!((s.counters.waiting.mean - 4.0 / 3.0).abs() < 1e-9);

    assert_eq!(s.counters.running.count, 3);
    assert_eq!(s.counters.running.min, 0);
    assert_eq!(s.counters.running.p50, 2);
    assert_eq!(s.counters.running.max, 2);

    let kv = s.counters.kv_units.get("attn").unwrap();
    assert_eq!(kv.free.count, 2);
    assert_eq!(kv.free.min, 40);
    assert_eq!(kv.free.max, 64);
    assert!((kv.free.mean - 52.0).abs() < 1e-9);
    assert_eq!(kv.evictable.count, 2);
    assert_eq!(kv.evictable.min, 0);
    assert_eq!(kv.evictable.max, 10);
    assert!((kv.evictable.mean - 5.0).abs() < 1e-9);
}

#[test]
fn markers_and_flows_are_skipped() {
    let only_markers_and_flows = r#"{"traceEvents":[
        {"ph":"M","pid":1,"tid":0,"name":"process_name","args":{"name":"openinfer"}},
        {"ph":"M","pid":1,"tid":0,"name":"process_sort_index","args":{"sort_index":1}},
        {"ph":"M","pid":1,"tid":1,"name":"thread_name","args":{"name":"oi-engine"}},
        {"ph":"M","pid":1,"tid":1,"name":"thread_sort_index","args":{"sort_index":1}},
        {"ph":"M","pid":1,"tid":2,"name":"thread_name","args":{"name":"gpu stream 0"}},
        {"ph":"M","pid":1,"tid":2,"name":"thread_sort_index","args":{"sort_index":2}},
        {"ph":"M","pid":3,"tid":0,"name":"process_name","args":{"name":"openinfer · requests"}},
        {"ph":"M","pid":3,"tid":0,"name":"process_sort_index","args":{"sort_index":3}},
        {"ph":"n","cat":"request","id2":{"local":"0x9"},"name":"request #9","pid":3,"ts":100.000},
        {"ph":"s","cat":"flow","name":"launch","id":0,"pid":1,"tid":1,"ts":200.000},
        {"ph":"f","bp":"e","cat":"flow","name":"launch","id":0,"pid":1,"tid":2,"ts":210.000},
        {"ph":"M","pid":1,"tid":0,"name":"trace.status","args":{"events":3,"dropped":0,"truncated":0,"window_start":0.000,"window_end":300.000}}
    ]}"#;

    let s = parse(only_markers_and_flows).unwrap();
    assert_eq!(s.quality.events, 3);
    assert_eq!(s.quality.unknown_events, 0);
    assert!(s.requests.is_none());
    assert!(s.server.is_none());

    let repeated_markers = r#"{"traceEvents":[
        {"ph":"n","cat":"request","id2":{"local":"0x1"},"name":"request #1","pid":3,"ts":200.000},
        {"ph":"b","cat":"request","id2":{"local":"0x1"},"name":"request","pid":3,"ts":200.000,"args":{"prompt_tokens":8}},
        {"ph":"n","cat":"request","id2":{"local":"0x1"},"name":"request #1","pid":3,"ts":100.000},
        {"ph":"n","cat":"request","id2":{"local":"0x1"},"name":"http.received","pid":3,"ts":100.000,"args":{"chat":false}},
        {"ph":"e","cat":"request","id2":{"local":"0x1"},"name":"request","pid":3,"ts":500.000,"args":{"tokens":2,"finish":"stop"}},
        {"ph":"M","pid":1,"tid":0,"name":"trace.status","args":{"events":5,"dropped":0,"truncated":0,"window_start":0.000,"window_end":600.000}}
    ]}"#;

    let s = parse(repeated_markers).unwrap();
    assert_eq!(s.quality.events, 5);
    assert_eq!(s.quality.unknown_events, 0);
    let req = s.requests.as_ref().unwrap();
    assert_eq!(req.complete, 1);
    assert_eq!(req.incomplete, Incomplete::default());
    assert_eq!(s.server.as_ref().unwrap().received, 1);
}

#[test]
fn op_spans_inherit_step_from_enclosing_stage() {
    let json = r#"{"traceEvents":[
        {"ph":"M","pid":1,"tid":0,"name":"process_name","args":{"name":"openinfer"}},
        {"ph":"M","pid":1,"tid":2,"name":"thread_name","args":{"name":"gpu stream 0"}},
        {"ph":"X","cat":"engine","name":"entry 0 loop","pid":1,"tid":1,"ts":90,"dur":250},
        {"ph":"X","cat":"exec","name":"exec.submit","pid":1,"tid":1,"ts":95,"dur":1,"args":{"step":0}},
        {"ph":"X","cat":"engine","name":"entry 0 scan","pid":1,"tid":1,"ts":380,"dur":580},
        {"ph":"X","cat":"exec","name":"exec.submit","pid":1,"tid":1,"ts":385,"dur":1,"args":{"step":1}},
        {"ph":"X","cat":"gpu","name":"gpu.h2d","pid":1,"tid":2,"ts":100.000,"dur":10.000,"args":{"step":0}},
        {"ph":"X","cat":"gpu","name":"gpu.graph B=2","pid":1,"tid":2,"ts":110.000,"dur":200.000,"args":{"step":0,"t":2,"b":2}},
        {"ph":"X","cat":"gpu","name":"L0 gated_delta_rule","pid":1,"tid":2,"ts":110.000,"dur":120.000,"args":{"step":0,"group":0,"stage":"layers.0"}},
        {"ph":"X","cat":"gpu","name":"qkv · linear","pid":1,"tid":2,"ts":110.000,"dur":80.000,"args":{"node":1,"op":"linear_bf16","scope":"layers.0.qkv"}},
        {"ph":"X","cat":"gpu","name":"add","pid":1,"tid":2,"ts":190.000,"dur":40.000,"args":{"node":2,"op":"add_bf16","scope":"layers.0"}},
        {"ph":"X","cat":"gpu","name":"lm_head","pid":1,"tid":2,"ts":230.000,"dur":80.000,"args":{"step":0,"group":1,"stage":"lm_head"}},
        {"ph":"X","cat":"gpu","name":"proj · linear","pid":1,"tid":2,"ts":230.000,"dur":80.000,"args":{"node":3,"op":"linear_bf16","scope":"lm_head"}},
        {"ph":"X","cat":"gpu","name":"gpu.d2h","pid":1,"tid":2,"ts":310.000,"dur":10.000,"args":{"step":0}},
        {"ph":"X","cat":"gpu","name":"gpu.h2d","pid":1,"tid":2,"ts":400.000,"dur":10.000,"args":{"step":1}},
        {"ph":"X","cat":"gpu","name":"gpu.eager","pid":1,"tid":2,"ts":410.000,"dur":500.000,"args":{"step":1,"t":16,"b":2}},
        {"ph":"X","cat":"gpu","name":"L0 gated_delta_rule","pid":1,"tid":2,"ts":410.000,"dur":500.000,"args":{"step":1,"group":0,"stage":"layers.0"}},
        {"ph":"X","cat":"gpu","name":"qkv · linear","pid":1,"tid":2,"ts":410.000,"dur":500.000,"args":{"node":1,"op":"linear_bf16","scope":"layers.0.qkv"}},
        {"ph":"X","cat":"gpu","name":"gpu.d2h","pid":1,"tid":2,"ts":910.000,"dur":10.000,"args":{"step":1}},
        {"ph":"M","pid":1,"tid":0,"name":"trace.status","args":{"events":17,"dropped":0,"truncated":0,"window_start":0.000,"window_end":1000.000}}
    ]}"#;

    let s = parse(json).unwrap();
    assert_eq!(s.quality.events, 17);
    assert_eq!(s.quality.unknown_events, 0);

    let detail = s.detail.as_ref().unwrap();
    assert_eq!(detail.level, "op");
    assert_eq!(detail.tables.len(), 2);

    let decode = &detail.tables[0];
    assert_eq!(decode.kind, "entry 0 loop");
    assert_eq!(decode.steps, 1);
    assert_eq!(decode.compute_ns, 200_000);
    assert_eq!(decode.tiling_ns.p50, 0);
    assert_eq!(decode.stages.len(), 2);
    assert_eq!(decode.stages[0].name, "layers.0");
    assert_eq!(decode.stages[0].total_ns, 120_000);
    assert_eq!(decode.stages[1].name, "lm_head");
    assert_eq!(decode.stages[1].total_ns, 80_000);
    assert_eq!(decode.ops.len(), 2);
    assert_eq!(decode.ops[0].op, "linear_bf16");
    assert_eq!(decode.ops[0].nodes, 2);
    assert_eq!(decode.ops[0].total_ns, 160_000);
    assert_eq!(decode.ops[1].op, "add_bf16");
    assert_eq!(decode.ops[1].nodes, 1);
    assert_eq!(decode.ops[1].total_ns, 40_000);

    let prefill = &detail.tables[1];
    assert_eq!(prefill.kind, "entry 0 scan");
    assert_eq!(prefill.steps, 1);
    assert_eq!(prefill.compute_ns, 500_000);
    assert_eq!(prefill.stages.len(), 1);
    assert_eq!(prefill.stages[0].name, "layers.0");
    assert_eq!(prefill.ops.len(), 1);
    assert_eq!(prefill.ops[0].op, "linear_bf16");
    assert_eq!(prefill.ops[0].nodes, 1);
    assert_eq!(prefill.ops[0].total_ns, 500_000);
    assert_eq!(prefill.top_nodes[0].node, 1);
    assert_eq!(prefill.top_nodes[0].op, "linear_bf16");
    assert_eq!(prefill.top_nodes[0].total_ns, 500_000);
}

#[test]
fn rounds_classified_by_name() {
    let json = r#"{"traceEvents":[
        {"ph":"M","pid":1,"tid":0,"name":"process_name","args":{"name":"openinfer"}},
        {"ph":"M","pid":1,"tid":1,"name":"thread_name","args":{"name":"oi-engine"}},
        {"ph":"X","cat":"engine","name":"idle","pid":1,"tid":1,"ts":100.000,"dur":20.000,"args":{"now":1}},
        {"ph":"X","cat":"engine","name":"engine.commit","pid":1,"tid":1,"ts":230.000,"dur":10.000,"args":{"rows":1}},
        {"ph":"X","cat":"engine","name":"entry 0 loop","pid":1,"tid":1,"ts":200.000,"dur":50.000,"args":{"now":2,"t":2,"b":2}},
        {"ph":"X","cat":"engine","name":"engine.commit","pid":1,"tid":1,"ts":360.000,"dur":10.000,"args":{"rows":2}},
        {"ph":"X","cat":"engine","name":"entry 0 scan","pid":1,"tid":1,"ts":300.000,"dur":80.000,"args":{"now":3,"t":16,"b":2}},
        {"ph":"X","cat":"engine","name":"engine.commit","pid":1,"tid":1,"ts":450.000,"dur":10.000,"args":{"rows":3}},
        {"ph":"X","cat":"engine","name":"entry 0 scan","pid":1,"tid":1,"ts":400.000,"dur":70.000,"args":{"now":4,"t":10,"b":3}},
        {"ph":"M","pid":1,"tid":0,"name":"trace.status","args":{"events":7,"dropped":0,"truncated":0,"window_start":0.000,"window_end":1000.000}}
    ]}"#;

    let s = parse(json).unwrap();
    assert_eq!(s.quality.events, 7);
    assert_eq!(s.quality.unknown_events, 0);
    assert_eq!(s.quality.orphan_spans, 0);
    assert_eq!(s.quality.unmatched_gpu_steps, 0);
    assert!(s.gpu.is_none());

    assert_eq!(s.rounds.all.count, 4);
    assert_eq!(s.rounds.all.total_ns, 220_000);
    assert_eq!(s.rounds.idle.count, 1);
    assert_eq!(s.rounds.idle.total_ns, 20_000);
    assert_eq!(s.rounds.idle.tokens.max, 0);

    assert_eq!(s.rounds.operations["entry 0 loop"].count, 1);
    assert_eq!(s.rounds.operations["entry 0 loop"].total_ns, 50_000);
    assert_eq!(s.rounds.operations["entry 0 loop"].tokens.p50, 2);
    assert_eq!(s.rounds.loop_buckets.len(), 1);
    assert_eq!(s.rounds.loop_buckets[0].rows, 2);
    assert_eq!(s.rounds.loop_buckets[0].rounds, 1);
    assert!((s.rounds.loop_buckets[0].fill_pct - 50.0).abs() < 1e-9);

    assert_eq!(s.rounds.operations["entry 0 scan"].count, 2);
    assert_eq!(s.rounds.operations["entry 0 scan"].total_ns, 150_000);
    assert_eq!(s.rounds.operations["entry 0 scan"].tokens.count, 2);
    assert_eq!(s.rounds.operations["entry 0 scan"].tokens.min, 10);
    assert_eq!(s.rounds.operations["entry 0 scan"].tokens.max, 16);
    assert!((s.rounds.operations["entry 0 scan"].tokens.mean - 13.0).abs() < 1e-9);
    assert!((s.rounds.committed_rows_per_s - 6000.0).abs() < 1e-9);
}

#[test]
fn detail_tables_use_whole_steps_only() {
    // step 0 is whole; step 1 lost its graph and stage spans (full buffers) but not an op span,
    // which must not land on step 0; step 2 is cut short by the byte budget after its first stage
    let json = r#"{"traceEvents":[
        {"ph":"M","pid":1,"tid":2,"name":"thread_name","args":{"name":"gpu stream 0"}},
        {"ph":"X","cat":"gpu","name":"gpu.h2d","pid":1,"tid":2,"ts":100.000,"dur":10.000,"args":{"step":0}},
        {"ph":"X","cat":"gpu","name":"gpu.graph B=1","pid":1,"tid":2,"ts":110.000,"dur":200.000,"args":{"step":0,"t":1,"b":1}},
        {"ph":"X","cat":"gpu","name":"L0","pid":1,"tid":2,"ts":110.000,"dur":120.000,"args":{"step":0,"group":0,"stage":"layers.0"}},
        {"ph":"X","cat":"gpu","name":"qkv · linear","pid":1,"tid":2,"ts":110.000,"dur":120.000,"args":{"node":0,"op":"linear_bf16","scope":"layers.0.qkv"}},
        {"ph":"X","cat":"gpu","name":"lm_head","pid":1,"tid":2,"ts":230.000,"dur":80.000,"args":{"step":0,"group":1,"stage":"lm_head"}},
        {"ph":"X","cat":"gpu","name":"proj · linear","pid":1,"tid":2,"ts":230.000,"dur":80.000,"args":{"node":1,"op":"linear_bf16","scope":"lm_head"}},
        {"ph":"X","cat":"gpu","name":"gpu.d2h","pid":1,"tid":2,"ts":310.000,"dur":10.000,"args":{"step":0}},
        {"ph":"X","cat":"gpu","name":"gpu.h2d","pid":1,"tid":2,"ts":400.000,"dur":10.000,"args":{"step":1}},
        {"ph":"X","cat":"gpu","name":"qkv · linear","pid":1,"tid":2,"ts":410.000,"dur":999.000,"args":{"node":0,"op":"linear_bf16","scope":"layers.0.qkv"}},
        {"ph":"X","cat":"gpu","name":"gpu.d2h","pid":1,"tid":2,"ts":1409.000,"dur":10.000,"args":{"step":1}},
        {"ph":"X","cat":"gpu","name":"gpu.h2d","pid":1,"tid":2,"ts":1500.000,"dur":10.000,"args":{"step":2}},
        {"ph":"X","cat":"gpu","name":"gpu.graph B=1","pid":1,"tid":2,"ts":1510.000,"dur":200.000,"args":{"step":2,"t":1,"b":1}},
        {"ph":"X","cat":"gpu","name":"L0","pid":1,"tid":2,"ts":1510.000,"dur":120.000,"args":{"step":2,"group":0,"stage":"layers.0"}},
        {"ph":"X","cat":"gpu","name":"qkv · linear","pid":1,"tid":2,"ts":1510.000,"dur":120.000,"args":{"node":0,"op":"linear_bf16","scope":"layers.0.qkv"}},
        {"ph":"M","pid":1,"tid":0,"name":"trace.status","args":{"events":14,"dropped":2,"truncated":3,"window_start":0.000,"window_end":2000.000}}
    ]}"#;
    let s = parse(json).unwrap();
    assert_eq!(s.quality.unknown_events, 0);
    let detail = s.detail.as_ref().unwrap();
    assert_eq!(detail.tables.len(), 1);
    let decode = &detail.tables[0];
    assert_eq!((decode.steps, decode.compute_ns), (1, 200_000));
    assert_eq!(decode.tiling_ns.max, 0);
    let stages: Vec<_> = decode.stages.iter().map(|r| (r.name.as_str(), r.total_ns, r.share_pct)).collect();
    assert_eq!(stages, [("layers.0", 120_000, 60.0), ("lm_head", 80_000, 40.0)]);
    let nodes: Vec<_> = decode.top_nodes.iter().map(|n| (n.node, n.total_ns)).collect();
    assert_eq!(nodes, [(0, 120_000), (1, 80_000)]);
}
