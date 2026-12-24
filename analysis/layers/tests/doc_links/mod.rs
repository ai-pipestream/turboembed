//! Checks on `rustdoc` pages built with private items. Rustdoc releases
//! differ in where they put a re-exported item there: some keep it at its
//! public path, and Rust 1.101 puts it in the private module that defines
//! it. So these checks hold the prose and the link texts, and follow each
//! link to the page and the fragment it names, rather than holding one path.

use std::fs;
use std::path::{Path, PathBuf};

/// The generated page for `rel_path` (a public path): the page there, or
/// else the only page of that file name in a module below it.
pub fn private_page(doc_root: &Path, rel_path: &str) -> PathBuf {
    let public = doc_root.join(rel_path);
    if public.is_file() {
        return public;
    }
    let name = public.file_name().expect("a doc page has a file name");
    let mut found = Vec::new();
    let mut dirs = vec![public.parent().expect("a doc page has a directory").to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(&dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display())) {
            let path = entry.expect("read doc directory entry").path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.file_name() == Some(name) {
                found.push(path);
            }
        }
    }
    assert_eq!(found.len(), 1, "expected one generated page for {rel_path}, found {found:?}");
    found.remove(0)
}

/// Every `<a href="...">` in `html`, as (href, link text).
fn links(html: &str) -> Vec<(&str, &str)> {
    let mut found = Vec::new();
    let mut rest = html;
    while let Some(start) = rest.find("<a href=\"") {
        rest = &rest[start + "<a href=\"".len()..];
        let (href, tag) = rest.split_once('"').expect("href is closed");
        let (_, body) = tag.split_once('>').expect("link tag is closed");
        let (text, _) = body.split_once("</a>").expect("link is closed");
        found.push((href, text));
    }
    found
}

/// `html` with each link's opening tag cut down to `<a>`.
fn without_targets(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut rest = html;
    while let Some((before, tag)) = rest.split_once("<a href=\"") {
        out.push_str(before);
        out.push_str("<a>");
        rest = tag.split_once('>').expect("link tag is closed").1;
    }
    out + rest
}

/// Whether `href` on `page` names a generated page and, with a fragment, an
/// element on it. A public item's defining module has a page that only
/// sends the reader on to the public one, fragment included.
fn resolves(page: &Path, href: &str) -> bool {
    let (file, fragment) = href.split_once('#').map_or((href, None), |(file, id)| (file, Some(id)));
    let mut target = if file.is_empty() { page.to_path_buf() } else { page.with_file_name(file) };
    let Ok(mut html) = fs::read_to_string(&target) else { return false };
    if let Some((_, redirect)) = html.split_once("http-equiv=\"refresh\" content=\"0;URL=") {
        let (to, _) = redirect.split_once('"').expect("redirect target is closed");
        target = target.with_file_name(to);
        let Ok(next) = fs::read_to_string(&target) else { return false };
        html = next;
    }
    fragment.is_none_or(|id| html.contains(&format!("id=\"{id}\"")))
}

/// Asserts that `scope`, a part of `page`, has the text of `expected`, and
/// that each link in it with the text of a link in `expected` resolves.
pub fn assert_text_and_links(page: &Path, scope: &str, expected: &str, mode: &str) {
    let page_name = page.display();
    let text = without_targets(expected);
    assert!(without_targets(scope).contains(&text), "({mode}) {page_name} missing {text:?}");
    for (_, name) in links(expected) {
        for (href, _) in links(scope).into_iter().filter(|&(_, link)| link == name) {
            assert!(resolves(page, href), "({mode}) {page_name} links {name} to {href}, which does not resolve");
        }
    }
}
