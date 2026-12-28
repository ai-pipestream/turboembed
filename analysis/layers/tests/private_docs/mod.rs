//! Compares the pages of a `--document-private-items` build with what the
//! public build writes.
//!
//! Where a private build puts the page of an item that a module re-exports
//! from a private one depends on the Rust version: 1.101 writes it in the
//! private module alone, earlier versions at the re-export too. So a page is
//! found through the re-export, and two links are the same when they open the
//! same entry of the same page.

use std::fs;
use std::path::Path;

/// The text of the page that the public build writes at `public_place`, a
/// path from `doc_root`, with its links written from there.
pub fn page(doc_root: &Path, public_place: &str) -> String {
    let place = private_place(doc_root, public_place);
    link_targets(&read(doc_root, &place), &place, |file, _| file)
}

/// `snippet`, a piece of the public page at `public_place`, as `page` gives it
/// when each link opens the item that it opens in the public build.
pub fn snippet(doc_root: &Path, public_place: &str, snippet: &str) -> String {
    link_targets(snippet, public_place, |file, entry| {
        let place = private_place(doc_root, &file);
        if let Some(entry) = entry {
            let id = format!(r#"id="{entry}""#);
            assert!(opened(doc_root, &place).contains(&id), "{place} has no entry {entry}, linked from {public_place}");
        }
        place
    })
}

/// Where the private build writes the page that the public build writes at
/// `public_place`: there, or where the re-export of its item leads.
fn private_place(doc_root: &Path, public_place: &str) -> String {
    if doc_root.join(public_place).is_file() {
        return public_place.to_owned();
    }
    let (module, file) = public_place.rsplit_once('/').unwrap_or((".", public_place));
    let index = resolve("", &format!("{module}/index.html"));
    let item = file.split('.').nth(1).unwrap_or_else(|| panic!("{public_place} is not the page of an item"));
    let html = read(doc_root, &index);
    let (_, entry) = html
        .split_once(&format!(r#"id="reexport.{item}""#))
        .unwrap_or_else(|| panic!("there is no page {public_place}, and {index} does not re-export {item}"));
    let (_, link) = entry.split_once(r#"href=""#).unwrap_or_else(|| panic!("{index} re-exports {item} without a link"));
    let (address, _) = link.split_once('"').expect("an address ends");
    let place = resolve(&index, address);
    assert!(place.ends_with(&format!("/{file}")), "{index} re-exports {item} from {place}, not from a {file}");
    place
}

/// `html`, a piece of the page at `page`, with each address of a page here
/// written as `target` gives it for the path from the root and the entry.
/// The titles of the links, which spell out the path again, are left out.
fn link_targets(html: &str, page: &str, target: impl Fn(String, Option<&str>) -> String) -> String {
    let mut out = String::with_capacity(html.len());
    let mut rest = html;
    while let Some((before, link)) = rest.split_once(r#"href=""#) {
        let (address, after) = link.split_once('"').expect("an address ends");
        out.push_str(before);
        out.push_str(r#"href=""#);
        if address.contains("://") || address.starts_with('#') {
            out.push_str(address);
        } else {
            let (file, entry) = address.split_once('#').map_or((address, None), |(file, entry)| (file, Some(entry)));
            out.push_str(&target(resolve(page, file), entry));
            if let Some(entry) = entry {
                out.push('#');
                out.push_str(entry);
            }
        }
        out.push('"');
        rest = after;
        if let Some((_, after_title)) = after.strip_prefix(r#" title=""#).and_then(|title| title.split_once('"')) {
            rest = after_title;
        }
    }
    out.push_str(rest);
    out
}

/// The path from the root that `address` has on the page at `page`.
fn resolve(page: &str, address: &str) -> String {
    let mut parts: Vec<&str> = page.split('/').collect();
    parts.pop();
    for part in address.split('/') {
        match part {
            "." => {}
            ".." if parts.last().is_some_and(|last| *last != "..") => {
                parts.pop();
            }
            _ => parts.push(part),
        }
    }
    parts.join("/")
}

/// The text of the page that a browser shows for `place`. Where an item is
/// defined in a private module, a public build writes a page that forwards to
/// the re-export.
fn opened(doc_root: &Path, place: &str) -> String {
    let html = read(doc_root, place);
    match html.split_once(r#"<meta http-equiv="refresh" content="0;URL="#).and_then(|(_, to)| to.split_once('"')) {
        Some((address, _)) => read(doc_root, &resolve(place, address)),
        None => html,
    }
}

fn read(doc_root: &Path, place: &str) -> String {
    let path = doc_root.join(place);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read the page {}: {e}", path.display()))
}
