//! Rendering. All view logic derives purely from [`App`] state.

use super::app::{App, InputMode, Screen, Status, SPINNER};
use super::ollama::ChatTurn;
use ratatui::prelude::*;
use engramdb::HybridHit;
use ratatui::widgets::{
    Block, Borders, Clear, Gauge, List, ListItem, ListState, Padding, Paragraph, Tabs, Wrap,
};

pub fn render(f: &mut Frame, app: &App) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // tabs
            Constraint::Min(3),    // body
            Constraint::Length(1), // status bar
        ])
        .split(f.area());

    render_tabs(f, app, chunks[0]);
    match app.screen {
        Screen::Chat => render_chat(f, app, chunks[1]),
        Screen::Library => render_library(f, app, chunks[1]),
        Screen::Collections => render_collections(f, app, chunks[1]),
        Screen::Models => render_models(f, app, chunks[1]),
        Screen::Stats => render_stats(f, app, chunks[1]),
        Screen::Logs => render_logs(f, app, chunks[1]),
    }
    render_status(f, app, chunks[2]);

    match app.mode {
        InputMode::PathPrompt => {
            render_prompt(f, app, " Ingest path (file or folder) — Enter: go  Esc: cancel ")
        }
        InputMode::NewCollection => {
            render_prompt(f, app, " New collection name — Enter: create  Esc: cancel ")
        }
        InputMode::Normal => {}
    }
}

fn render_tabs(f: &mut Frame, app: &App, area: Rect) {
    let titles: Vec<Line> = Screen::ALL.iter().map(|s| Line::from(s.title())).collect();
    let selected = Screen::ALL.iter().position(|s| *s == app.screen).unwrap_or(0);
    let tabs = Tabs::new(titles)
        .select(selected)
        .style(Style::default().fg(Color::Gray))
        .highlight_style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))
        .divider("│");
    f.render_widget(tabs, area);
}

/// Cached layout of the *settled* conversation prefix (every message except the
/// last). Rebuilding the whole transcript's lines — and re-measuring their wrap
/// — every frame is O(total text), and frames fire on every keystroke, streamed
/// token, and 120 ms tick. Streaming only ever appends to the final turn, so
/// everything before it is immutable and can be laid out once.
pub struct ChatLayout {
    /// (settled message count, retrieved source count, wrap width) this cache
    /// was built for. Sources matter because they drive citation styling.
    key: (usize, usize, u16),
    lines: Vec<Line<'static>>,
    rows: u16,
}

fn render_chat(f: &mut Frame, app: &App, area: Rect) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(68), Constraint::Percentage(32)])
        .split(area);

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(3), Constraint::Length(3)])
        .split(cols[0]);

    // Text width = pane width minus borders (2) and left+right padding (2+1).
    let inner_w = rows[0].width.saturating_sub(5);
    let view_h = rows[0].height.saturating_sub(2);

    // Conversation: settled prefix from the cache, mutable tail (the streaming
    // last message plus the spinner) rebuilt fresh — it's small.
    let settled = app.messages.len().saturating_sub(1);
    let key = (settled, app.retrieved.len(), inner_w);
    let mut cache = app.chat_layout.borrow_mut();
    if cache.as_ref().map(|c| c.key) != Some(key) {
        let mut lines: Vec<Line<'static>> = Vec::new();
        for turn in &app.messages[..settled] {
            push_turn(&mut lines, turn, app.retrieved.len());
        }
        let rows = wrapped_rows(&lines, inner_w);
        *cache = Some(ChatLayout { key, lines, rows });
    }
    let cached = cache.as_ref().expect("cache built above");

    let mut tail: Vec<Line<'static>> = Vec::new();
    if let Some(turn) = app.messages.last() {
        push_turn(&mut tail, turn, app.retrieved.len());
    }
    if matches!(app.status, Status::Generating | Status::Retrieving) {
        let label = app.status.label().unwrap_or_default();
        tail.push(Line::from(vec![Span::styled(
            format!("{} {label}…", SPINNER[app.spinner]),
            Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
        )]));
    }

    // A left margin via block padding (not a per-line space prefix) so that
    // *every* visual row — including wrapped continuations — is inset evenly.
    // Prefixing spaces only indents the first row, leaving wraps flush against
    // the border.
    let block = Block::default()
        .borders(Borders::ALL)
        .padding(Padding::new(2, 1, 0, 0))
        .title(" Conversation ");

    // Scroll to the true bottom even when long lines wrap. Wrapped heights are
    // measured with ratatui's *own* wrapper (`line_count`) rather than estimated
    // — an estimate that disagrees with the renderer by even one row leaves the
    // bottom of an answer unreachable. The renderer publishes the max scroll
    // back to the app so input handlers can clamp.
    let total_rows = cached.rows.saturating_add(wrapped_rows(&tail, inner_w));
    let base = total_rows.saturating_sub(view_h);
    app.max_scroll.set(base);
    let offset = base.saturating_sub(app.chat_scroll);

    let mut lines = cached.lines.clone();
    lines.extend(tail);
    let convo = Paragraph::new(lines).block(block).wrap(Wrap { trim: false });
    f.render_widget(convo.scroll((offset, 0)), rows[0]);
    drop(cache);

    // Input.
    let input = Paragraph::new(Line::from(vec![
        Span::raw(&app.input),
        Span::styled("▏", Style::default().fg(Color::Cyan)),
    ]))
    .block(
        Block::default()
            .borders(Borders::ALL)
            .title(" Message — Enter: send  Esc: cancel "),
    );
    f.render_widget(input, rows[1]);

    // Citations. Sources actually referenced by the latest answer (via [n]
    // markers) are highlighted; the rest are dimmed, so the panel doubles as a
    // legend for the inline citations in the conversation.
    let cited = last_answer_citations(&app.messages, app.retrieved.len());
    let items: Vec<ListItem> = if app.retrieved.is_empty() {
        vec![ListItem::new(Line::from(Span::styled(
            "no sources yet",
            Style::default().fg(Color::DarkGray),
        )))]
    } else {
        app.retrieved
            .iter()
            .enumerate()
            .map(|(i, h)| {
                let is_cited = cited.contains(&(i + 1));
                let (num_style, src_style) = if is_cited {
                    (
                        Style::default().fg(CITE_FG).add_modifier(Modifier::BOLD),
                        Style::default().fg(Color::Green).add_modifier(Modifier::BOLD),
                    )
                } else {
                    (
                        Style::default().fg(Color::DarkGray),
                        Style::default().fg(Color::DarkGray),
                    )
                };
                let mut head_spans = vec![
                    Span::styled(format!("[{}] ", i + 1), num_style),
                    Span::styled(short(&h.hit.chunk.source, 24), src_style),
                ];
                // Mark OCR-derived chunks — their text is lower-confidence.
                if h.hit.chunk.metadata.get("ocr").map(|v| v == "true").unwrap_or(false) {
                    head_spans.push(Span::styled(
                        " ocr",
                        Style::default().fg(Color::Magenta).add_modifier(Modifier::DIM),
                    ));
                }
                let head = Line::from(head_spans);
                // Provenance: which retrieval arm found this, at what rank, plus
                // the fused score — so the hybrid ranking is legible.
                let prov = Line::from(vec![Span::styled(
                    format!("  {}  fused {:.3}", provenance(h), h.hit.score),
                    Style::default().fg(Color::DarkGray),
                )]);
                let body = Line::from(Span::styled(
                    format!("  {}", short(&h.hit.chunk.text, 60)),
                    Style::default().fg(Color::Gray),
                ));
                ListItem::new(vec![head, prov, body])
            })
            .collect()
    };
    let citations = List::new(items)
        .block(Block::default().borders(Borders::ALL).title(" Sources "));
    f.render_widget(citations, cols[1]);
}

fn render_library(f: &mut Frame, app: &App, area: Rect) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(3), Constraint::Length(1)])
        .split(area);

    let items: Vec<ListItem> = if app.library.is_empty() {
        vec![ListItem::new(Line::from(Span::styled(
            "library empty — press 'i' to ingest a file or folder",
            Style::default().fg(Color::DarkGray),
        )))]
    } else {
        app.library
            .iter()
            .map(|(src, n)| {
                ListItem::new(Line::from(vec![
                    Span::styled(format!("{n:>5} "), Style::default().fg(Color::Yellow)),
                    Span::raw(short(src, 80)),
                ]))
            })
            .collect()
    };
    let mut state = ListState::default();
    if !app.library.is_empty() {
        state.select(Some(app.lib_sel));
    }
    let list = List::new(items)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(format!(
                    " Library [{}] — {} documents ",
                    app.collection,
                    app.library.len()
                )),
        )
        .highlight_style(Style::default().bg(Color::DarkGray).add_modifier(Modifier::BOLD))
        .highlight_symbol("› ");
    f.render_stateful_widget(list, rows[0], &mut state);

    let hint = Paragraph::new(Line::from(Span::styled(
        " ↑/↓: select   i: ingest path   d: delete document ",
        Style::default().fg(Color::DarkGray),
    )));
    f.render_widget(hint, rows[1]);
}

fn render_collections(f: &mut Frame, app: &App, area: Rect) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(2), Constraint::Min(3), Constraint::Length(1)])
        .split(area);

    let header = Paragraph::new(vec![
        Line::from(vec![
            Span::styled("Active collection: ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                &app.collection,
                Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(Span::styled(
            "separate folders keep unrelated corpora apart (no cross-topic bleed)",
            Style::default().fg(Color::DarkGray),
        )),
    ]);
    f.render_widget(header, rows[0]);

    let active = crate::collection::canonical_name(&app.collection);
    let items: Vec<ListItem> = if app.collections.is_empty() {
        vec![ListItem::new(Line::from(Span::styled(
            "no collections yet — press 'n' to create one",
            Style::default().fg(Color::DarkGray),
        )))]
    } else {
        app.collections
            .iter()
            .map(|c| {
                let current = c.name == active;
                let mark = if current { "● " } else { "  " };
                let style = if current {
                    Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)
                } else {
                    Style::default()
                };
                ListItem::new(Line::from(vec![
                    Span::styled(mark, Style::default().fg(Color::Cyan)),
                    Span::styled(format!("{:<24}", short(&c.name, 24)), style),
                    Span::styled(
                        format!("{:>7} chunks", c.chunks),
                        Style::default().fg(Color::Yellow),
                    ),
                ]))
            })
            .collect()
    };
    let mut state = ListState::default();
    if !app.collections.is_empty() {
        state.select(Some(app.coll_sel));
    }
    let list = List::new(items)
        .block(Block::default().borders(Borders::ALL).title(" Collections "))
        .highlight_style(Style::default().bg(Color::DarkGray))
        .highlight_symbol("› ");
    f.render_stateful_widget(list, rows[1], &mut state);

    let hint = Paragraph::new(Line::from(Span::styled(
        " ↑/↓: select   Enter: switch   n: new   d: delete   r: refresh ",
        Style::default().fg(Color::DarkGray),
    )));
    f.render_widget(hint, rows[2]);
}

fn render_models(f: &mut Frame, app: &App, area: Rect) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(2), Constraint::Min(3), Constraint::Length(1)])
        .split(area);

    let locked = Paragraph::new(vec![
        Line::from(vec![
            Span::styled("Embedding model (locked): ", Style::default().fg(Color::DarkGray)),
            Span::styled(&app.embed_model, Style::default().fg(Color::Magenta).add_modifier(Modifier::BOLD)),
            Span::styled(format!("  dim {}", app.dim), Style::default().fg(Color::DarkGray)),
        ]),
        Line::from(Span::styled(
            "switching it requires re-indexing — it defines the vector space",
            Style::default().fg(Color::DarkGray),
        )),
    ]);
    f.render_widget(locked, rows[0]);

    let items: Vec<ListItem> = if app.models.is_empty() {
        vec![ListItem::new(Line::from(Span::styled(
            "no models — press 'r' to refresh (is Ollama running?)",
            Style::default().fg(Color::DarkGray),
        )))]
    } else {
        app.models
            .iter()
            .map(|m| {
                let current = *m == app.chat_model;
                let mark = if current { "● " } else { "  " };
                let style = if current {
                    Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)
                } else {
                    Style::default()
                };
                ListItem::new(Line::from(vec![
                    Span::styled(mark, Style::default().fg(Color::Cyan)),
                    Span::styled(m.clone(), style),
                ]))
            })
            .collect()
    };
    let mut state = ListState::default();
    if !app.models.is_empty() {
        state.select(Some(app.model_sel));
    }
    let list = List::new(items)
        .block(Block::default().borders(Borders::ALL).title(" Chat models "))
        .highlight_style(Style::default().bg(Color::DarkGray))
        .highlight_symbol("› ");
    f.render_stateful_widget(list, rows[1], &mut state);

    let hint = Paragraph::new(Line::from(Span::styled(
        " ↑/↓: select   Enter: switch chat model   r: refresh ",
        Style::default().fg(Color::DarkGray),
    )));
    f.render_widget(hint, rows[2]);
}

fn render_stats(f: &mut Frame, app: &App, area: Rect) {
    let s = &app.stats_view;

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // CPU gauge
            Constraint::Length(3), // memory gauge
            Constraint::Min(3),    // detail table
        ])
        .split(area);

    // CPU: gauge filled relative to total capacity (cores × 100%), but the label
    // shows the raw percentage, which can exceed 100 under parallel work.
    let cap = (s.cores.max(1) as f32) * 100.0;
    let cpu_ratio = (s.cpu_pct / cap).clamp(0.0, 1.0) as f64;
    let cpu_color = if s.cpu_pct >= cap * 0.7 {
        Color::Red
    } else if s.cpu_pct >= cap * 0.3 {
        Color::Yellow
    } else {
        Color::Green
    };
    let cpu = Gauge::default()
        .block(Block::default().borders(Borders::ALL).title(" CPU — this process "))
        .gauge_style(Style::default().fg(cpu_color).bg(Color::Rgb(30, 30, 40)))
        .ratio(cpu_ratio)
        .label(format!("{:.1}%  ({} cores)", s.cpu_pct, s.cores));
    f.render_widget(cpu, rows[0]);

    // Memory: physical footprint as a fraction of total RAM.
    let mem_ratio = if s.total_ram > 0 {
        (s.mem_footprint as f64 / s.total_ram as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mem = Gauge::default()
        .block(Block::default().borders(Borders::ALL).title(" Memory — footprint "))
        .gauge_style(Style::default().fg(Color::Cyan).bg(Color::Rgb(30, 30, 40)))
        .ratio(mem_ratio)
        .label(format!(
            "{} / {}",
            fmt_bytes(s.mem_footprint),
            fmt_bytes(s.total_ram)
        ));
    f.render_widget(mem, rows[1]);

    let kv = |k: &str, v: String| {
        Line::from(vec![
            Span::styled(format!("  {k:<20}"), Style::default().fg(Color::DarkGray)),
            Span::styled(v, Style::default().fg(Color::Gray)),
        ])
    };
    let bytes_per_vec = if s.vectors > 0 {
        fmt_bytes(s.db_bytes / s.vectors as u64)
    } else {
        "—".to_string()
    };
    let mut lines = vec![
        kv("Vectors (chunks)", fmt_count(s.vectors)),
        kv("Documents", fmt_count(s.documents)),
        kv("DB on disk", fmt_bytes(s.db_bytes)),
        kv("Avg bytes / vector", bytes_per_vec),
        Line::from(""),
        kv("Resident memory", fmt_bytes(s.mem_resident)),
        kv("Process footprint", fmt_bytes(s.mem_footprint)),
        kv("Total system RAM", fmt_bytes(s.total_ram)),
        Line::from(""),
        kv("Uptime", fmt_duration(s.uptime_secs)),
        kv("Sample interval", "1s".to_string()),
    ];
    if !s.supported {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "  live CPU/memory metrics require macOS",
            Style::default().fg(Color::Yellow),
        )));
    }
    let table = Paragraph::new(lines)
        .block(Block::default().borders(Borders::ALL).title(" Collection & process "));
    f.render_widget(table, rows[2]);
}

fn render_logs(f: &mut Frame, app: &App, area: Rect) {
    let lines: Vec<Line> = app.logs.iter().map(|l| Line::from(l.as_str())).collect();
    let total = lines.len() as u16;
    let view_h = area.height.saturating_sub(2);
    let base = total.saturating_sub(view_h);
    let offset = base.saturating_sub(app.log_scroll);
    let p = Paragraph::new(lines)
        .block(Block::default().borders(Borders::ALL).title(" Logs (↑/↓ scroll) "))
        .scroll((offset, 0));
    f.render_widget(p, area);
}

fn render_status(f: &mut Frame, app: &App, area: Rect) {
    let activity = match app.status.label() {
        Some(label) => Span::styled(
            format!(" {} {label}… ", SPINNER[app.spinner]),
            Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
        ),
        None => Span::styled(" idle ", Style::default().fg(Color::DarkGray)),
    };

    let left = Line::from(vec![
        Span::styled(" chat: ", Style::default().fg(Color::DarkGray)),
        Span::styled(&app.chat_model, Style::default().fg(Color::Cyan)),
        Span::styled("  embed: ", Style::default().fg(Color::DarkGray)),
        Span::styled(&app.embed_model, Style::default().fg(Color::Magenta)),
        Span::styled(format!("  chunks: {}", app.vdb.len()), Style::default().fg(Color::Gray)),
        Span::styled(format!("  [{}]", app.collection), Style::default().fg(Color::DarkGray)),
        Span::raw("  "),
        activity,
    ]);
    f.render_widget(
        Paragraph::new(left).style(Style::default().bg(Color::Rgb(20, 20, 28))),
        area,
    );
}

fn render_prompt(f: &mut Frame, app: &App, title: &str) {
    let area = centered_rect(60, 3, f.area());
    f.render_widget(Clear, area);
    let p = Paragraph::new(Line::from(vec![
        Span::raw(&app.path_input),
        Span::styled("▏", Style::default().fg(Color::Cyan)),
    ]))
    .block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Cyan))
            .title(title.to_string()),
    );
    f.render_widget(p, area);
}

fn centered_rect(width_pct: u16, height: u16, area: Rect) -> Rect {
    let w = area.width * width_pct / 100;
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + area.height.saturating_sub(height) / 2;
    Rect { x, y, width: w, height }
}

// Code-block styling.
const CODE_FG: Color = Color::Rgb(226, 222, 168);
const CODE_BG: Color = Color::Rgb(38, 40, 52);
const INLINE_BG: Color = Color::Rgb(48, 50, 64);
const BAR: Color = Color::Magenta;
/// Colour for inline `[n]` citation markers — matches the Sources panel.
const CITE_FG: Color = Color::Yellow;

/// Compact retrieval provenance for a hybrid hit: which arm(s) found it and at
/// what 1-based rank, e.g. `d1·s3` (both), `d2` (dense only), `s1` (sparse only).
fn provenance(h: &HybridHit) -> String {
    match (h.dense_rank, h.sparse_rank) {
        (Some(d), Some(s)) => format!("d{}·s{}", d + 1, s + 1),
        (Some(d), None) => format!("d{}", d + 1),
        (None, Some(s)) => format!("s{}", s + 1),
        (None, None) => "—".to_string(),
    }
}

/// Whether a `[n]` citation marker refers to a real retrieved source. Sources
/// are numbered `1..=sources`; anything outside that range is a model
/// hallucination and must not be treated as a citation.
fn cite_valid(n: usize, sources: usize) -> bool {
    n >= 1 && n <= sources
}

/// The set of source numbers cited (via `[n]` markers) by the most recent
/// non-empty assistant message, restricted to the `sources` actually retrieved.
/// Drives the "which sources were used" highlighting in the Sources panel;
/// out-of-range markers (hallucinated citations) are ignored.
fn last_answer_citations(
    messages: &[ChatTurn],
    sources: usize,
) -> std::collections::HashSet<usize> {
    messages
        .iter()
        .rev()
        .find(|m| m.role == "assistant" && !m.content.is_empty())
        .map(|m| {
            let mut out = std::collections::HashSet::new();
            scan_citations(&m.content, |n, _, _| {
                if cite_valid(n, sources) {
                    out.insert(n);
                }
            });
            out
        })
        .unwrap_or_default()
}

/// Scan `text` for `[n]` citation markers (n = one or more ASCII digits),
/// invoking `f(n, start, end)` with the parsed number and the marker's byte
/// span (inclusive of the brackets). The bracket and digits are ASCII, so the
/// reported offsets are always valid char boundaries for slicing.
fn scan_citations(text: &str, mut f: impl FnMut(usize, usize, usize)) {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            // Require at least one digit and a closing bracket.
            if j > i + 1 && j < bytes.len() && bytes[j] == b']' {
                if let Ok(n) = text[i + 1..j].parse::<usize>() {
                    f(n, i, j + 1);
                }
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
}

/// Append `text` to `spans`, styling any `[n]` citation markers so they stand
/// out and visually link to the numbered Sources panel. Only markers referring
/// to a real retrieved source (`1..=sources`) are styled; a hallucinated `[n]`
/// beyond the source count is left as plain prose so it can't masquerade as a
/// real citation.
fn push_with_citations(spans: &mut Vec<Span<'static>>, text: &str, sources: usize) {
    let mut plain_start = 0;
    scan_citations(text, |n, start, end| {
        if !cite_valid(n, sources) {
            // Leave the marker in the pending plain run; don't style it.
            return;
        }
        if plain_start < start {
            spans.push(Span::raw(text[plain_start..start].to_string()));
        }
        spans.push(Span::styled(
            text[start..end].to_string(),
            Style::default().fg(CITE_FG).add_modifier(Modifier::BOLD),
        ));
        plain_start = end;
    });
    if plain_start < text.len() {
        spans.push(Span::raw(text[plain_start..].to_string()));
    }
}

/// Append one chat turn's rendered lines: role prefix, body (markdown-styled
/// for assistant turns), and a trailing blank separator.
fn push_turn(lines: &mut Vec<Line<'static>>, turn: &ChatTurn, sources: usize) {
    let (prefix, color) = match turn.role.as_str() {
        "user" => ("You", Color::Green),
        "assistant" => ("AI", Color::Cyan),
        _ => ("·", Color::DarkGray),
    };
    lines.push(Line::from(vec![Span::styled(
        format!("{prefix}: "),
        Style::default().fg(color).add_modifier(Modifier::BOLD),
    )]));
    if turn.role == "assistant" {
        // Render markdown so code blocks stand apart from explanation.
        lines.extend(message_lines(&turn.content, sources));
    } else {
        for l in turn.content.split('\n') {
            lines.push(Line::from(sanitize_inline(l)));
        }
    }
    lines.push(Line::from(""));
}

/// Wrapped row count of `lines` at `width`, measured with ratatui's own wrapper
/// (`line_count`) so the scroll math can never disagree with the renderer.
/// Measured bare (no block); the caller passes the block's *inner* width and
/// sizes the viewport to the inner height. Row counts of separate line runs are
/// additive because wrapping never crosses a logical `Line` boundary.
fn wrapped_rows(lines: &[Line<'static>], width: u16) -> u16 {
    Paragraph::new(lines.to_vec())
        .wrap(Wrap { trim: false })
        .line_count(width)
        .min(u16::MAX as usize) as u16
}

/// Render an assistant message as styled lines, separating fenced code blocks
/// (```` ```lang ````) and inline `code` from prose. Tolerates an unclosed
/// fence (still streaming): everything after the opening fence renders as code.
fn message_lines(content: &str, sources: usize) -> Vec<Line<'static>> {
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut in_code = false;

    for raw in content.split('\n') {
        // Drop control bytes that would corrupt rendering (see `sanitize_inline`).
        let cleaned = sanitize_inline(raw);
        let raw = cleaned.as_str();
        let trimmed = raw.trim_start();
        if trimmed.starts_with("```") {
            in_code = !in_code;
            if in_code {
                let lang = trimmed.trim_start_matches('`').trim();
                let label = if lang.is_empty() { "code".to_string() } else { lang.to_string() };
                out.push(Line::from(vec![
                    Span::styled("▌ ", Style::default().fg(BAR)),
                    Span::styled(
                        label,
                        Style::default().fg(Color::DarkGray).add_modifier(Modifier::ITALIC),
                    ),
                ]));
            } else {
                out.push(Line::from(Span::styled("▌", Style::default().fg(BAR))));
            }
            continue;
        }

        if in_code {
            // Preserve whitespace exactly; mark with a colored gutter.
            out.push(Line::from(vec![
                Span::styled("▌ ", Style::default().fg(BAR)),
                Span::styled(raw.to_string(), Style::default().fg(CODE_FG).bg(CODE_BG)),
            ]));
        } else {
            out.push(prose_line(raw, sources));
        }
    }
    out
}

/// A prose line with inline `code` spans highlighted. The left margin comes
/// from the conversation block's padding, so no leading indent is added here
/// (which keeps wrapped continuation rows aligned with the first row).
fn prose_line(raw: &str, sources: usize) -> Line<'static> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    // Split on backticks: even segments are normal text, odd are inline code.
    for (i, part) in raw.split('`').enumerate() {
        if part.is_empty() {
            continue;
        }
        if i % 2 == 1 {
            spans.push(Span::styled(
                part.to_string(),
                Style::default().fg(CODE_FG).bg(INLINE_BG),
            ));
        } else {
            push_with_citations(&mut spans, part, sources);
        }
    }
    Line::from(spans)
}

/// Human-readable byte size (binary units).
fn fmt_bytes(b: u64) -> String {
    const K: f64 = 1024.0;
    let b = b as f64;
    if b < K {
        format!("{b:.0} B")
    } else if b < K * K {
        format!("{:.1} KB", b / K)
    } else if b < K * K * K {
        format!("{:.1} MB", b / (K * K))
    } else {
        format!("{:.2} GB", b / (K * K * K))
    }
}

/// Integer with thousands separators (e.g. `12,345`).
fn fmt_count(n: usize) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &c) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c as char);
    }
    out
}

/// Compact duration like `1h 02m 03s` / `2m 03s` / `45s`.
fn fmt_duration(secs: u64) -> String {
    let (h, m, s) = (secs / 3600, (secs % 3600) / 60, secs % 60);
    if h > 0 {
        format!("{h}h {m:02}m {s:02}s")
    } else if m > 0 {
        format!("{m}m {s:02}s")
    } else {
        format!("{s}s")
    }
}

/// Strip terminal-corrupting control characters from a single line of text.
///
/// PDF/OCR-extracted text frequently contains stray control bytes (ESC, form
/// feed, NUL, carriage returns, …). ratatui writes span content to the terminal
/// verbatim, so an ESC byte would hijack the cursor and bleed one pane's text
/// into another. Whitespace-ish controls (newline/CR/tab) collapse to a space to
/// keep word separation; all other C0/C1 controls are dropped.
fn sanitize_inline(s: &str) -> String {
    s.chars()
        .filter_map(|c| match c {
            '\n' | '\r' | '\t' => Some(' '),
            c if c.is_control() => None,
            c => Some(c),
        })
        .collect()
}

/// Truncate a string to `max` chars with an ellipsis, sanitizing control
/// characters and collapsing whitespace runs to a single line.
fn short(s: &str, max: usize) -> String {
    let s = sanitize_inline(s);
    if s.chars().count() <= max {
        s
    } else {
        let mut t: String = s.chars().take(max.saturating_sub(1)).collect();
        t.push('…');
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line_text(l: &Line) -> String {
        l.spans.iter().map(|s| s.content.as_ref()).collect()
    }

    #[test]
    fn code_block_separated_from_prose() {
        let md = "Here is code:\n```rust\nfn main() {}\n```\nDone.";
        let lines = message_lines(md, 0);
        let texts: Vec<String> = lines.iter().map(line_text).collect();

        // Code content is preserved verbatim.
        assert!(texts.iter().any(|t| t.contains("fn main() {}")));

        // The code line carries the gutter marker; the prose line does not.
        let code = lines.iter().find(|l| line_text(l).contains("fn main")).unwrap();
        assert!(code.spans.iter().any(|s| s.content.contains('▌')));
        let prose = lines.iter().find(|l| line_text(l).contains("Done.")).unwrap();
        assert!(!prose.spans.iter().any(|s| s.content.contains('▌')));
    }

    #[test]
    fn unclosed_fence_still_renders_as_code() {
        // Mid-stream: fence opened but not yet closed.
        let md = "explanation\n```python\nprint(1)";
        let lines = message_lines(md, 0);
        let code = lines.iter().find(|l| line_text(l).contains("print(1)")).unwrap();
        assert!(code.spans.iter().any(|s| s.content.contains('▌')));
    }

    #[test]
    fn inline_code_highlighted() {
        let line = prose_line("use the `foo` function", 0);
        // Three logical spans: indent+text, code, text (plus the leading indent).
        assert!(line.spans.iter().any(|s| s.content.as_ref() == "foo"));
    }

    #[test]
    fn citation_markers_styled_in_prose() {
        let line = prose_line("This is in your docs [2] and also [3].", 3);
        // The marker text is preserved...
        let marker = line.spans.iter().find(|s| s.content.as_ref() == "[2]").unwrap();
        // ...and carries the citation colour, while surrounding prose does not.
        assert_eq!(marker.style.fg, Some(CITE_FG));
        let prose = line.spans.iter().find(|s| s.content.contains("This is")).unwrap();
        assert_ne!(prose.style.fg, Some(CITE_FG));
    }

    #[test]
    fn sanitize_strips_control_bytes() {
        // ESC and NUL (which would corrupt the terminal) are removed; tab/CR
        // become spaces; printable text and unicode survive.
        let dirty = "ab\x1b[31mc\x00d\te\rf • ✓";
        let clean = sanitize_inline(dirty);
        assert!(!clean.contains('\x1b') && !clean.contains('\x00') && !clean.contains('\r'));
        assert!(clean.contains("• ✓"));
        assert!(clean.contains("e f"), "CR collapses to space: {clean:?}");
    }

    #[test]
    fn message_lines_strip_control_bytes() {
        // A stray ESC inside an assistant message must not reach a rendered span.
        let lines = message_lines("hello \x1b]0;evil\x07 world", 0);
        let any_esc = lines
            .iter()
            .flat_map(|l| l.spans.iter())
            .any(|s| s.content.contains('\x1b'));
        assert!(!any_esc, "control bytes must be stripped before rendering");
    }

    #[test]
    fn citations_not_confused_with_brackets() {
        let mut spans = Vec::new();
        // Non-numeric brackets must stay plain text.
        push_with_citations(&mut spans, "an array[idx] and a note [TODO]", 9);
        assert!(spans.iter().all(|s| s.style.fg != Some(CITE_FG)));
    }

    #[test]
    fn last_answer_citations_reads_latest_assistant() {
        let msgs = vec![
            ChatTurn::assistant("old answer cited [9]"),
            ChatTurn::user("follow-up"),
            ChatTurn::assistant("new answer using [1] and [3]"),
        ];
        let cited = last_answer_citations(&msgs, 3);
        assert!(cited.contains(&1) && cited.contains(&3));
        assert!(!cited.contains(&9), "must read only the most recent answer");
    }

    #[test]
    fn out_of_range_citation_not_styled() {
        // Only 2 sources were retrieved; a "[5]" the model invented must render
        // as plain prose, not a citation.
        let line = prose_line("real [1] but fake [5] here", 2);
        let good = line.spans.iter().find(|s| s.content.as_ref() == "[1]").unwrap();
        assert_eq!(good.style.fg, Some(CITE_FG), "[1] is a real source");
        assert!(
            line.spans.iter().all(|s| s.content.as_ref() != "[5]"
                || s.style.fg != Some(CITE_FG)),
            "[5] exceeds the source count and must not be styled as a citation"
        );
    }

    #[test]
    fn last_answer_citations_drops_out_of_range() {
        let msgs = vec![ChatTurn::assistant("uses [1] and hallucinates [4]")];
        let cited = last_answer_citations(&msgs, 2);
        assert!(cited.contains(&1));
        assert!(!cited.contains(&4), "citation beyond the source count is dropped");
    }

    #[test]
    fn no_sources_means_no_citations() {
        // A general-knowledge answer (nothing retrieved) must not surface any
        // citation, even if the model emitted a bracketed number.
        let cited = last_answer_citations(&[ChatTurn::assistant("general fact [1]")], 0);
        assert!(cited.is_empty());
    }

    #[test]
    fn wrapped_rows_additive_across_line_runs() {
        // The chat scroll math sums the cached settled-prefix height and the
        // fresh tail height. That is only sound if wrapping never crosses a
        // logical Line, i.e. row counts of concatenated runs are additive.
        let a: Vec<Line<'static>> = vec![
            Line::from("aaaa bbbb cccc dddd eeee ffff".to_string()),
            Line::from(""),
        ];
        let b: Vec<Line<'static>> = vec![Line::from("gggg hhhh iiii jjjj".to_string())];
        let mut both = a.clone();
        both.extend(b.clone());
        let w = 10;
        assert_eq!(
            wrapped_rows(&a, w) + wrapped_rows(&b, w),
            wrapped_rows(&both, w),
            "wrap heights must be additive across line runs"
        );
    }

    #[test]
    fn line_count_measures_wrapped_height() {
        // The chat scroll math derives `total_rows` from `Paragraph::line_count`
        // minus the block's two border rows. Verify that a long line wrapping to
        // several rows is counted, and that the border offset is exactly 2.
        let long = "aaaa bbbb cccc dddd eeee ffff gggg"; // wraps several times at width 12
        let bordered = Paragraph::new(long)
            .block(Block::default().borders(Borders::ALL))
            .wrap(Wrap { trim: false });
        let bare = Paragraph::new(long).wrap(Wrap { trim: false });

        let width = 12u16;
        let content_rows = bordered.line_count(width).saturating_sub(2);
        assert_eq!(content_rows, bare.line_count(width), "border offset must be 2");
        assert!(content_rows >= 3, "expected multi-row wrap, got {content_rows}");
    }
}
