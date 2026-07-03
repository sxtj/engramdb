//! Markdown chunking.
//!
//! Markdown is split along its heading structure: each section (a heading plus
//! the content beneath it, until the next heading of equal-or-higher level)
//! becomes a unit, and oversized sections are further divided by the shared
//! recursive splitter. Every chunk records the heading path it came from so
//! retrieval can show where a passage lives in the document.

use super::text::{RecursiveSplitter, SplitConfig};
use super::Chunk;
use pulldown_cmark::{Event, HeadingLevel, Parser, Tag, TagEnd};

struct Section {
    heading_path: Vec<String>,
    body: String,
}

pub fn chunk_markdown(text: &str, source: &str, base: &SplitConfig) -> Vec<Chunk> {
    let sections = split_into_sections(text);

    let splitter = RecursiveSplitter::new(base.clone());
    let mut chunks = Vec::new();
    let mut idx = 0usize;

    for section in sections {
        let heading = section.heading_path.join(" > ");
        // Prefix the body with its heading path so the embedding has context.
        let unit = if heading.is_empty() {
            section.body.clone()
        } else {
            format!("{heading}\n\n{}", section.body)
        };

        for mut c in splitter.split(&unit, source) {
            c.index = idx;
            if !heading.is_empty() {
                c.metadata.insert("heading".into(), heading.clone());
            }
            chunks.push(c);
            idx += 1;
        }
    }

    if chunks.is_empty() {
        // Fall back to plain splitting if the document had no extractable text.
        return RecursiveSplitter::new(base.clone()).split(text, source);
    }
    chunks
}

fn split_into_sections(text: &str) -> Vec<Section> {
    let parser = Parser::new(text);
    let mut sections: Vec<Section> = Vec::new();
    let mut heading_stack: Vec<(u8, String)> = Vec::new();

    let mut current = Section {
        heading_path: Vec::new(),
        body: String::new(),
    };
    let mut in_heading = false;
    let mut heading_level = 0u8;
    let mut heading_text = String::new();

    for event in parser {
        match event {
            Event::Start(Tag::Heading { level, .. }) => {
                // Finish the previous section.
                if !current.body.trim().is_empty() || !current.heading_path.is_empty() {
                    sections.push(std::mem::replace(
                        &mut current,
                        Section {
                            heading_path: Vec::new(),
                            body: String::new(),
                        },
                    ));
                }
                in_heading = true;
                heading_level = level_to_u8(level);
                heading_text.clear();
            }
            Event::End(TagEnd::Heading(_)) => {
                in_heading = false;
                // Maintain a stack of active headings to build the path.
                heading_stack.retain(|(lvl, _)| *lvl < heading_level);
                heading_stack.push((heading_level, heading_text.clone()));
                current.heading_path = heading_stack.iter().map(|(_, t)| t.clone()).collect();
            }
            Event::Text(t) | Event::Code(t) => {
                if in_heading {
                    heading_text.push_str(&t);
                } else {
                    current.body.push_str(&t);
                }
            }
            Event::SoftBreak | Event::HardBreak => {
                if !in_heading {
                    current.body.push('\n');
                }
            }
            Event::End(TagEnd::Paragraph) | Event::End(TagEnd::Item) => {
                if !in_heading {
                    current.body.push_str("\n\n");
                }
            }
            _ => {}
        }
    }
    if !current.body.trim().is_empty() || !current.heading_path.is_empty() {
        sections.push(current);
    }
    sections
}

fn level_to_u8(level: HeadingLevel) -> u8 {
    match level {
        HeadingLevel::H1 => 1,
        HeadingLevel::H2 => 2,
        HeadingLevel::H3 => 3,
        HeadingLevel::H4 => 4,
        HeadingLevel::H5 => 5,
        HeadingLevel::H6 => 6,
    }
}
