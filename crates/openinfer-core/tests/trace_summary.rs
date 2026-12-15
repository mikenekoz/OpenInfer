//! Golden and contract tests for offline trace summaries (`openinfer_core::trace::summary`).

use std::fs;
use std::path::{Path, PathBuf};

use openinfer_core::trace::summary::{summarize, Summary, SummaryError};
use serde_json::Value;

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/trace")
}

/// Recursively verify that every key and element in `expected` matches `actual`.
fn assert_subset(path: &str, expected: &Value, actual: &Value) {
    match (expected, actual) {
        (Value::Object(exp_map), Value::Object(act_map)) => {
            for (key, exp_val) in exp_map {
                let child = format!("{path}.{key}");
                let act_val = act_map.get(key).unwrap_or_else(|| panic!("{child}: missing key in actual object"));
                assert_subset(&child, exp_val, act_val);
            }
        }
        (Value::Array(exp_arr), Value::Array(act_arr)) => {
            assert_eq!(
                act_arr.len(),
                exp_arr.len(),
                "{path}: array length mismatch (expected {}, got {})",
                exp_arr.len(),
                act_arr.len()
            );
            for (idx, (exp_item, act_item)) in exp_arr.iter().zip(act_arr).enumerate() {
                assert_subset(&format!("{path}[{idx}]"), exp_item, act_item);
            }
        }
        (Value::Number(exp_num), Value::Number(act_num)) => {
            if !exp_num.is_f64() {
                assert!(
                    !act_num.is_f64() && exp_num.as_i64() == act_num.as_i64() && exp_num.as_u64() == act_num.as_u64(),
                    "{path}: expected integer {exp_num}, got {act_num}"
                );
            } else {
                let exp_f = exp_num.as_f64().unwrap();
                let act_f = act_num.as_f64().unwrap_or_else(|| panic!("{path}: expected float {exp_f}, got {act_num}"));
                let tol = 1e-9_f64.max(1e-9 * exp_f.abs());
                assert!(
                    act_f.is_finite() && (act_f - exp_f).abs() <= tol,
                    "{path}: expected {exp_f} (+/- {tol:e}), got {act_f}"
                );
            }
        }
        _ => assert_eq!(actual, expected, "{path}: value mismatch"),
    }
}

fn check_fixture(name: &str) {
    let dir = fixtures_dir();
    let summary = summarize(&dir.join(format!("{name}.json"))).unwrap();

    if std::env::var_os("UPDATE_GOLDENS").is_some_and(|v| !v.is_empty()) {
        let full = serde_json::to_string_pretty(&summary).unwrap() + "\n";
        fs::write(dir.join(format!("{name}.full.json")), full).unwrap();
    }

    let encoded = serde_json::to_string(&summary).unwrap();
    let decoded: Summary = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, summary, "{name}: Summary failed JSON round-trip");

    let expected: Value =
        serde_json::from_str(&fs::read_to_string(dir.join(format!("{name}.expected.json"))).unwrap()).unwrap();
    let actual = serde_json::to_value(&summary).unwrap();
    assert_subset(name, &expected, &actual);

    let report = format!("{summary}");
    assert!(!report.is_empty(), "{name}: Display report is empty");
    assert!(!report.contains("NaN"), "{name}: Display contains NaN:\n{report}");
    assert!(!report.contains("inf"), "{name}: Display contains inf:\n{report}");

    let lower = report.to_ascii_lowercase();
    if name == "degraded" {
        assert!(lower.contains("warn"), "degraded report missing warning line:\n{report}");
        assert!(
            lower.contains("dropped") && lower.contains("truncated"),
            "degraded warning missing dropped/truncated counts:\n{report}"
        );
    } else {
        assert!(!lower.contains("warn"), "{name}: unexpected warning line:\n{report}");
    }
}

#[test]
fn fixture_engine_op() {
    check_fixture("engine_op");
}

#[test]
fn fixture_serve_requests() {
    check_fixture("serve_requests");
}

#[test]
fn fixture_degraded() {
    check_fixture("degraded");
}

#[test]
fn unfinalized_trace() {
    let raw = fs::read_to_string(fixtures_dir().join("engine_op.json")).unwrap();
    let prefix = raw.lines().take(12).collect::<Vec<_>>().join("\n");
    let cut = prefix.trim_end_matches(',');

    let tmp = std::env::temp_dir().join(format!("openinfer_unfinalized_{}.json", std::process::id()));
    fs::write(&tmp, cut).unwrap();
    let result = summarize(&tmp);
    let _ = fs::remove_file(&tmp);

    assert_eq!(result, Err(SummaryError::Unfinalized));
}
