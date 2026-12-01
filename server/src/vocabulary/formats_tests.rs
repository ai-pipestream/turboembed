use turbo_glossary::{Case, Glossary, MappedGlossaryWriter};

use super::{find, headwords};

fn seed(id: &str, bytes: &[u8], language: &str, has_header_row: bool) -> Result<Vec<String>, String> {
    headwords(find(id).unwrap(), bytes, language, has_header_row)
}

#[test]
fn glossary_csv_tbx_and_mapped_extract_normalized_terms() {
    let csv = "g1,  New\tYork  \ng2,\"Big\u{a0}Apple\"\n".as_bytes();
    assert_eq!(seed("glossary-csv", csv, "", false).unwrap(), ["New York", "Big Apple"]);

    let csv_with_header = b"id,term\ng1,New York\ng2,Big Apple\n";
    assert_eq!(seed("glossary-csv", csv_with_header, "", true).unwrap(), ["New York", "Big Apple"]);
    assert!(seed("glossary-csv", b"g1,\"unterminated\n", "", false).is_err());

    let tbx = br#"<?xml version="1.0"?>
        <martif type="TBX-Default" xml:lang="en">
          <text><body>
            <termEntry id="c1">
              <langSet xml:lang="en"><tig><term>  New  York </term></tig></langSet>
              <langSet xml:lang="fr"><tig><term>Nouvelle   Orl&#233;ans</term></tig></langSet>
            </termEntry>
          </body></text>
        </martif>"#;
    assert_eq!(seed("glossary-tbx", tbx, "en", false).unwrap(), ["New York"]);
    assert_eq!(seed("glossary-tbx", tbx, "fr", false).unwrap(), ["Nouvelle Orl\u{e9}ans"]);
    assert_eq!(seed("glossary-tbx", tbx, "   ", false), Err("glossary-tbx needs a language".into()));
    assert!(seed("glossary-tbx", b"<martif><text>", "en", false).is_err());

    let mut g = Glossary::new();
    g.push("g1", "New  York").unwrap();
    g.push("g2", "Big\u{a0}Apple").unwrap();
    let image = MappedGlossaryWriter::write(&g, Case::Sensitive).unwrap();
    // Prepend one byte so the input slice is intentionally misaligned.
    let mut unaligned = vec![0xFF];
    unaligned.extend_from_slice(&image);
    assert_eq!(seed("glossary-mapped", &unaligned[1..], "", false).unwrap(), ["New York", "Big Apple"]);
    assert!(seed("glossary-mapped", b"not a mapped glossary", "", false).is_err());
}

#[test]
fn line_and_tsv_formats_normalize_unicode_whitespace_and_drop_blank_heads() {
    let words = "\u{feff}  Bonjour  \r\n\n  Cour  Supr\u{ea}me \n  New \u{a0} York  \ndix\u{3000}mille\nSan\tFrancisco\n \u{a0}\t ";
    assert_eq!(
        seed("plain-word-list", words.as_bytes(), "", false).unwrap(),
        ["Bonjour", "Cour Supr\u{ea}me", "New York", "dix mille", "San Francisco"],
    );
    assert_eq!(seed("plain-word-list", b"caf\xC3", "", false), Err("not UTF-8 at byte 3".into()));

    let tsv = "\u{feff}  New \u{a0} York  \ta city\r\n \u{a0} \tblank headword\n\tempty headword\ncat\ta feline\n";
    assert_eq!(seed("headword-definition-tsv", tsv.as_bytes(), "", false).unwrap(), ["New York", "cat"]);
    assert_eq!(seed("headword-definition-tsv", b"caf\xC3\tx", "", false), Err("not UTF-8 at byte 3".into()));

    let lemmas = "\u{feff}  cats \tNNS\tcat\r\n  ice\u{3000}cream  \tNN\tice cream\n \u{a0} \tNN\tnone\n";
    assert_eq!(seed("lemmatizer-dictionary", lemmas.as_bytes(), "", false).unwrap(), ["cats", "ice cream"]);
    assert_eq!(seed("lemmatizer-dictionary", b"caf\xC3\tNN\tcafe", "", false), Err("not UTF-8 at byte 3".into()));
}

#[test]
fn xml_and_unseedable_formats_normalize_tokens_lemmas_and_refusals() {
    let opennlp = br#"<dictionary case_sensitive="true">
        <entry><token>   </token></entry>
        <entry><token>  New </token><token>  York  </token></entry>
        <entry><token>San	Francisco</token></entry>
    </dictionary>"#;
    let mut opennlp_got = seed("opennlp-dictionary-xml", opennlp, "", false).unwrap();
    opennlp_got.sort();
    assert_eq!(opennlp_got, ["New York", "San Francisco"]);
    assert!(seed("opennlp-dictionary-xml", b"<dictionary><entry>", "", false).is_err());

    let pos = "<dictionary>\
        <entry tags=\"NN VB\"><token>  run\u{a0}fast  </token></entry>\
        <entry tags=\"NN\"><token>   </token></entry>\
        <entry tags=\"NN\"><token>cat</token></entry>\
    </dictionary>";
    let mut pos_got = seed("pos-tag-dictionary-xml", pos.as_bytes(), "", false).unwrap();
    pos_got.sort();
    assert_eq!(pos_got, ["cat", "run fast"]);
    assert!(seed("pos-tag-dictionary-xml", b"<dictionary><entry tags=\"NN\"/></dictionary>", "", false).is_err());

    let lmf = br#"<?xml version="1.0"?>
        <LexicalResource><Lexicon id="t" label="t" language="en" version="1">
          <LexicalEntry id="e1"><Lemma writtenForm="cat" partOfSpeech="n"/>
            <Sense id="s1" synset="syn1"/></LexicalEntry>
          <LexicalEntry id="e2"><Lemma writtenForm="tom_cat" partOfSpeech="n"/>
            <Sense id="s2" synset="syn1"/></LexicalEntry>
          <LexicalEntry id="e3"><Lemma writtenForm="ice__cream" partOfSpeech="n"/>
            <Sense id="s3" synset="syn1"/></LexicalEntry>
          <LexicalEntry id="e4"><Lemma writtenForm="___" partOfSpeech="n"/>
            <Sense id="s4" synset="syn1"/></LexicalEntry>
          <Synset id="syn1" partOfSpeech="n"><Definition>test</Definition></Synset>
        </Lexicon></LexicalResource>"#;
    let mut lmf_got = seed("wordnet-lmf-xml", lmf, "en", false).unwrap();
    lmf_got.sort();
    assert_eq!(lmf_got, ["cat", "ice cream", "tom cat"]);
    assert!(seed("wordnet-lmf-xml", b"<LexicalResource>", "en", false).is_err());

    for id in ["morfologik-fsa", "hunspell-aff-dic"] {
        assert_eq!(seed(id, b"", "", false), Err(format!("{id} has no headwords to seed with")));
    }
}
