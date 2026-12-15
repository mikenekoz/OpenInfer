//! The text report: [`Summary`]'s `Display`.

use std::fmt;

use super::*;

// ---------------------------------------------------------------------------
// Text report formatting
// ---------------------------------------------------------------------------

fn finite(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn fmt_ns(ns: f64) -> String {
    if !ns.is_finite() {
        return "0 ns".to_string();
    }
    let sign = if ns < 0.0 { "-" } else { "" };
    let a = ns.abs();
    if a == 0.0 {
        return "0 ns".to_string();
    }
    let (val, unit) = if a < 1_000.0 {
        (a, "ns")
    } else if a < 1_000_000.0 {
        (a / 1e3, "us")
    } else if a < 1_000_000_000.0 {
        (a / 1e6, "ms")
    } else {
        (a / 1e9, "s")
    };
    if unit == "ns" && val.fract() == 0.0 {
        format!("{sign}{val:.0} ns")
    } else if val >= 100.0 {
        format!("{sign}{val:.0} {unit}")
    } else if val >= 10.0 {
        format!("{sign}{val:.1} {unit}")
    } else {
        format!("{sign}{val:.2} {unit}")
    }
}

fn write_stats_header(f: &mut fmt::Formatter<'_>, label_col: &str, extra_col: &str) -> fmt::Result {
    writeln!(f, "  {label_col:<24} {:>7} {:>10} {:>10} {:>10} {:>10}{extra_col}", "n", "mean", "p50", "p99", "max")
}

fn write_dur_u64_row(f: &mut fmt::Formatter<'_>, label: &str, s: &Stats<u64>, extra: &str) -> fmt::Result {
    if s.count == 0 {
        writeln!(f, "  {label:<24} {:>7} {:>10} {:>10} {:>10} {:>10}{extra}", 0, "-", "-", "-", "-")
    } else {
        writeln!(
            f,
            "  {label:<24} {:>7} {:>10} {:>10} {:>10} {:>10}{extra}",
            s.count,
            fmt_ns(s.mean),
            fmt_ns(s.p50 as f64),
            fmt_ns(s.p99 as f64),
            fmt_ns(s.max as f64),
        )
    }
}

fn write_dur_i64_row(f: &mut fmt::Formatter<'_>, label: &str, s: &Stats<i64>) -> fmt::Result {
    if s.count == 0 {
        writeln!(f, "  {label:<24} {:>7} {:>10} {:>10} {:>10} {:>10}", 0, "-", "-", "-", "-")
    } else {
        writeln!(
            f,
            "  {label:<24} {:>7} {:>10} {:>10} {:>10} {:>10}",
            s.count,
            fmt_ns(s.mean),
            fmt_ns(s.p50 as f64),
            fmt_ns(s.p99 as f64),
            fmt_ns(s.max as f64),
        )
    }
}

fn write_pct_row(f: &mut fmt::Formatter<'_>, label: &str, s: &Stats<f64>) -> fmt::Result {
    if s.count == 0 {
        writeln!(f, "  {label:<24} {:>7} {:>10} {:>10} {:>10} {:>10}", 0, "-", "-", "-", "-")
    } else {
        writeln!(
            f,
            "  {label:<24} {:>7} {:>9.1}% {:>9.1}% {:>9.1}% {:>9.1}%",
            s.count,
            finite(s.mean),
            finite(s.p50),
            finite(s.p99),
            finite(s.max),
        )
    }
}

fn write_u64_row(f: &mut fmt::Formatter<'_>, label: &str, s: &Stats<u64>) -> fmt::Result {
    if s.count == 0 {
        writeln!(f, "  {label:<24} {:>7} {:>10} {:>10} {:>10} {:>10}", 0, "-", "-", "-", "-")
    } else {
        writeln!(f, "  {label:<24} {:>7} {:>10.1} {:>10} {:>10} {:>10}", s.count, finite(s.mean), s.p50, s.p99, s.max,)
    }
}

impl fmt::Display for Summary {
    /// The text report: a warning banner when events were dropped, truncated or unknown, then the
    /// window, rounds, CPU phases, GPU, requests, server, counters, and the stage / op tables last
    /// (they can be long). Durations scaled to us / ms / s; shows count, mean, p50, p99, max.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut warnings = Vec::new();
        if self.quality.dropped > 0 {
            warnings.push(format!("dropped={}", self.quality.dropped));
        }
        if self.quality.truncated > 0 {
            warnings.push(format!("truncated={}", self.quality.truncated));
        }
        if self.quality.unknown_events > 0 {
            warnings.push(format!("unknown={}", self.quality.unknown_events));
        }
        if self.quality.orphan_spans > 0 {
            warnings.push(format!("orphans={}", self.quality.orphan_spans));
        }
        if !warnings.is_empty() {
            writeln!(f, "WARNING: {}", warnings.join(", "))?;
        }

        // Window & quality
        writeln!(f, "Window & quality")?;
        let status_note = if self.window.has_status { "" } else { " [no trace.status]" };
        writeln!(
            f,
            "  window: {} ({} .. {}){status_note}",
            fmt_ns(self.window.duration_ns as f64),
            fmt_ns(self.window.start_ns as f64),
            fmt_ns(self.window.end_ns as f64),
        )?;
        writeln!(
            f,
            "  events: {}, dropped: {}, truncated: {}, unknown: {}, orphans: {}, unmatched_gpu_steps: {}",
            self.quality.events,
            self.quality.dropped,
            self.quality.truncated,
            self.quality.unknown_events,
            self.quality.orphan_spans,
            self.quality.unmatched_gpu_steps,
        )?;
        if !self.quality.external_events.is_empty() {
            let ext: Vec<String> = self.quality.external_events.iter().map(|(k, v)| format!("{k}={v}")).collect();
            writeln!(f, "  external: {}", ext.join(", "))?;
        }
        if let Some(clock) = &self.quality.clock {
            writeln!(
                f,
                "  clock: {} calibrations, max_half_width: {}, offset_drift: {}",
                clock.calibrations,
                fmt_ns(clock.max_half_width_ns as f64),
                fmt_ns(clock.offset_drift_ns as f64),
            )?;
            if clock.calibrate_ns.count > 0 {
                write_stats_header(f, "clock", "")?;
                write_dur_u64_row(f, "gpu.calibrate", &clock.calibrate_ns, "")?;
            }
        }

        // Rounds
        writeln!(f, "\nRounds")?;
        writeln!(f, "  committed_rows/s: {:.1}", finite(self.rounds.committed_rows_per_s))?;
        write_stats_header(f, "kind", "      total")?;
        for (label, rk) in [
            ("all", &self.rounds.all),
            ("idle", &self.rounds.idle),
            ("decode", &self.rounds.decode),
            ("prefill", &self.rounds.prefill),
        ] {
            let total_col = format!(" {:>10}", fmt_ns(rk.total_ns as f64));
            write_dur_u64_row(f, label, &rk.duration_ns, &total_col)?;
        }
        if !self.rounds.decode_buckets.is_empty() {
            writeln!(
                f,
                "  decode buckets:\n  {:>6} {:>7} {:>9} {:>7} {:>10} {:>10} {:>10}",
                "rows", "rounds", "real_avg", "fill%", "dur_p50", "dur_p99", "gpu_p50"
            )?;
            for b in &self.rounds.decode_buckets {
                let gpu_p50 =
                    if b.gpu_compute_ns.count == 0 { "-".to_string() } else { fmt_ns(b.gpu_compute_ns.p50 as f64) };
                writeln!(
                    f,
                    "  {:>6} {:>7} {:>9.1} {:>6.1}% {:>10} {:>10} {:>10}",
                    b.rows,
                    b.rounds,
                    finite(b.real_rows.mean),
                    finite(b.fill_pct),
                    fmt_ns(b.duration_ns.p50 as f64),
                    fmt_ns(b.duration_ns.p99 as f64),
                    gpu_p50,
                )?;
            }
        }

        // CPU phases
        writeln!(f, "\nCPU phases")?;
        write_stats_header(f, "phase", "   share")?;
        for p in &self.cpu.phases {
            let label = if p.parent.is_some() { format!("  {}", p.name) } else { p.name.clone() };
            let share = format!(" {:>6.1}%", finite(p.share_pct));
            write_dur_u64_row(f, &label, &p.duration_ns, &share)?;
        }
        let other_share = format!(" {:>6.1}%", finite(self.cpu.other.share_pct));
        write_dur_u64_row(f, &self.cpu.other.name, &self.cpu.other.duration_ns, &other_share)?;

        // GPU
        if let Some(gpu) = &self.gpu {
            writeln!(f, "\nGPU")?;
            writeln!(
                f,
                "  steps: {} (graph {}, eager {}), stream_coverage: {:.1}%",
                gpu.steps,
                gpu.graph_steps,
                gpu.eager_steps,
                finite(gpu.coverage_pct),
            )?;
            write_stats_header(f, "metric", "")?;
            write_dur_u64_row(f, "h2d", &gpu.h2d_ns, "")?;
            if gpu.graph_ns.count > 0 {
                write_dur_u64_row(f, "graph", &gpu.graph_ns, "")?;
            }
            if gpu.eager_ns.count > 0 {
                write_dur_u64_row(f, "eager", &gpu.eager_ns, "")?;
            }
            write_dur_u64_row(f, "d2h", &gpu.d2h_ns, "")?;
            write_dur_u64_row(f, "step", &gpu.step_ns, "")?;
            write_dur_i64_row(f, "launch_gap", &gpu.launch_gap_ns)?;
            write_dur_i64_row(f, "wake_gap", &gpu.wake_gap_ns)?;
            write_pct_row(f, "round_busy%", &gpu.round_busy_pct)?;
            write_dur_u64_row(f, "unexplained", &gpu.unexplained_ns, "")?;
            write_pct_row(f, "unexplained%", &gpu.unexplained_pct)?;
        }

        // Requests
        if let Some(req) = &self.requests {
            writeln!(f, "\nRequests")?;
            writeln!(
                f,
                "  complete: {} ({:.2}/s), output: {:.1} tok/s, prefix_hit: {:.1}%, preemptions: {} ({} reqs)",
                req.complete,
                finite(req.completed_per_s),
                finite(req.output_tokens_per_s),
                finite(req.prefix_hit_pct),
                req.preemptions,
                req.preempted_requests,
            )?;
            if !req.finish.is_empty() {
                let parts: Vec<String> = req.finish.iter().map(|(k, v)| format!("{k}={v}")).collect();
                writeln!(f, "  finish: {}", parts.join(", "))?;
            }
            if req.incomplete.start_only > 0 || req.incomplete.end_only > 0 || req.incomplete.middle_only > 0 {
                writeln!(
                    f,
                    "  incomplete: start_only={}, end_only={}, middle_only={}",
                    req.incomplete.start_only, req.incomplete.end_only, req.incomplete.middle_only,
                )?;
            }
            write_stats_header(f, "latency", "")?;
            write_dur_u64_row(f, "queue", &req.queue_ns, "")?;
            write_dur_u64_row(f, "ttft", &req.ttft_ns, "")?;
            write_dur_u64_row(f, "tpot", &req.tpot_ns, "")?;
            write_dur_u64_row(f, "latency", &req.latency_ns, "")?;
            write_stats_header(f, "tokens", "")?;
            write_u64_row(f, "prompt_tokens", &req.prompt_tokens)?;
            write_u64_row(f, "cached_tokens", &req.cached_tokens)?;
            write_u64_row(f, "output_tokens", &req.output_tokens)?;
        }

        // Server
        if let Some(srv) = &self.server {
            writeln!(f, "\nServer")?;
            writeln!(f, "  received: {}, complete: {}, chat: {}", srv.received, srv.complete, srv.chat)?;
            write_stats_header(f, "metric", "")?;
            write_dur_u64_row(f, "ttft", &srv.ttft_ns, "")?;
            write_dur_u64_row(f, "latency", &srv.latency_ns, "")?;
            write_dur_u64_row(f, "prep", &srv.prep_ns, "")?;
            write_dur_u64_row(f, "template", &srv.template_ns, "")?;
            write_dur_u64_row(f, "tokenize", &srv.tokenize_ns, "")?;
            write_dur_u64_row(f, "first_token_to_content", &srv.first_token_to_content_ns, "")?;
        }

        // Counters
        writeln!(f, "\nCounters")?;
        if self.counters.waiting.count == 0 && self.counters.running.count == 0 && self.counters.kv_units.is_empty() {
            writeln!(f, "  (none)")?;
        } else {
            if self.counters.waiting.count > 0 || self.counters.running.count > 0 {
                write_stats_header(f, "requests", "")?;
                write_u64_row(f, "waiting", &self.counters.waiting)?;
                write_u64_row(f, "running", &self.counters.running)?;
            }
            for (group, kv) in &self.counters.kv_units {
                writeln!(f, "  kv.units {group}:")?;
                write_stats_header(f, "series", "")?;
                write_u64_row(f, "free", &kv.free)?;
                write_u64_row(f, "evictable", &kv.evictable)?;
                if kv.evictions > 0 {
                    writeln!(f, "    evictions: {}, evicted_units: {}", kv.evictions, kv.evicted_units)?;
                    write_dur_u64_row(f, "evict", &kv.evict_ns, "")?;
                }
            }
        }

        // Detail tables (last)
        if let Some(detail) = &self.detail {
            writeln!(f, "\nGPU detail ({})", detail.level)?;
            for table in &detail.tables {
                writeln!(f, "  {} ({} steps, compute {})", table.kind, table.steps, fmt_ns(table.compute_ns as f64),)?;
                write_stats_header(f, "check", "")?;
                write_dur_i64_row(f, "tiling", &table.tiling_ns)?;

                write_stats_header(f, "stage", "   share")?;
                for st in &table.stages {
                    let label = format!("[{}] {}", st.group, st.name);
                    let share = format!(" {:>6.1}%", finite(st.share_pct));
                    write_dur_u64_row(f, &label, &st.per_step_ns, &share)?;
                }

                if !table.ops.is_empty() {
                    write_stats_header(f, "op", "   share")?;
                    for op in &table.ops {
                        let label = format!("{} (x{})", op.op, op.nodes);
                        let share = format!(" {:>6.1}%", finite(op.share_pct));
                        write_dur_u64_row(f, &label, &op.per_step_ns, &share)?;
                    }
                }

                if !table.top_nodes.is_empty() {
                    write_stats_header(f, "top_node", "   share")?;
                    for n in &table.top_nodes {
                        let label = if n.scope.is_empty() {
                            format!("#{} {}", n.node, n.op)
                        } else {
                            format!("#{} {} ({})", n.node, n.op, n.scope)
                        };
                        let share = format!(" {:>6.1}%", finite(n.share_pct));
                        write_dur_u64_row(f, &label, &n.per_step_ns, &share)?;
                    }
                }
            }
        }

        Ok(())
    }
}
