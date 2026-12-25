//! `PiiPacksTest`, `CompositePiiExtractorTest`, `PiiCompositionTest`,
//! `PiiPackCoverageTest`, `PiiTypePriorityTest`, `PiiTypeSelectionTest`,
//! `PiiAnnotatorTest` and the golden corpora of true and false positives.
//!
//! The Java composes any `PiiExtractor`, its own or a caller's. Here a
//! detector is a list of the built in scanners, and composing two is
//! joining their lists; the cases with made up extractors and type names
//! become cases of the candidate order in `analysis/pii/src/hits.rs`.

mod support;

use support::*;
use turbo_analysis::{Analyzer, Annotator, Document, Layer};
use turbo_pii::rewrite::mask_all;
use turbo_pii::{Extractor, Pack, Pii, PiiDetector, PiiKind, PiiKinds, Scanner, ScannerError};

const LEGACY: &str = "1Pjk7c5ipz7ZpbVT3VKwcFNGeqgBFpbQdw";

fn everything() -> String {
    format!(
        "mail jane@example.com call (555) 123-4567 iban DE89 3704 0044 0532 0130 00 card 4111 1111 1111 1111 routing 021000021 \
         host 10.1.2.3 peer 2001:db8::1 mac 00:1b:44:11:3a:b7 key AKIAIOSFODNN7EXAMPLE url https://u:p@example.com/ \
         github ghp_{} jwt eyJhbGciOiJIUzI1NiJ9.e30.YQ btc {LEGACY} eth 0x5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAed \
         ssn 123-45-6789 itin 900-70-1234 nhs 943 476 5919 idnr 65929970489 dni 12345678Z nie X1234567L cif A58818501 \
         npa T220001293 nir 2 94 03 2A 123 456 92 siren 732 829 320 siret 732 829 320 00074 BIC: DEUTDEFF500 \
         cpf 529.982.247-25 cnpj 11.222.333/0001-81 SIN: 046 454 286 IMEI: 490154203237518 \
         vin 1FTFW1E51NFA00001 ups 1Z999AA10123456784 ein 12-3456789 site www.example.net/help \
         tel +1 202-555-0143 ext 12 passport X12345678 US passport 538194027 DL D1234567 Springfield, IL 62704 \
         aged 41 at 8 Oak Lane born July 4, 1952 paid $1,250.00 in Cook County, Illinois, near Springfield, Illinois, \
         pesel 44051401359 personnummer 811228-9874 cpr 070761-4285 f\u{f8}dselsnummer 15044560191 hetu 131052-308T \
         bsn 111222333 codice fiscale RSSMRA85T10A562S rodn\u{e9} \u{10d}\u{ed}slo 736028/5163",
        "a".repeat(36)
    )
}

fn kinds_found(d: &PiiDetector) -> PiiKinds {
    let mut out = PiiKinds::EMPTY;
    for m in layer(d, &everything()).mentions() {
        out = out.union(PiiKinds::of(&[m.kind]));
    }
    out
}

#[test]
fn every_pack_is_in_order_and_finds_its_kinds_only() {
    use PiiKind::*;
    // The dates, money and places packs are opt-in, not in AllStructured.
    let all_kinds: Vec<PiiKind> =
        PiiKind::builtins().filter(|k| !matches!(k, Date | Currency | State | County | City)).collect();
    let expected: [(Pack, &[PiiKind]); 16] = [
        (Pack::Payment, &[Iban, Card, AbaRouting]),
        (Pack::Contact, &[Email, Phone, PhoneExtension, StreetAddress]),
        (Pack::Network, &[Ipv4, Ipv6, Mac]),
        (Pack::Secrets, &[AwsAccessKey, UrlCredential, GithubToken, Jwt]),
        (Pack::Crypto, &[BtcAddress, EthAddress]),
        (Pack::UsIdentity, &[UsSsn, UsItin, UsEin, UsPassport, UsDriversLicence, UsZip, PassportNumber]),
        (
            Pack::EuIdentity,
            &[
                UkNhs,
                DeSteuerId,
                EsDni,
                EsNie,
                EsCif,
                DePersonalausweis,
                FrNir,
                FrSiren,
                FrSiret,
                Bic,
                PlPesel,
                SePersonnummer,
                DkCpr,
                NoFodselsnummer,
                FiHenkilotunnus,
                NlBsn,
                ItCodiceFiscale,
                CzRodneCislo,
            ],
        ),
        (Pack::BrIdentity, &[BrCpf, BrCnpj]),
        (Pack::CaIdentity, &[CaSin]),
        (Pack::Device, &[Imei]),
        (Pack::Logistics, &[Vin, TrackingNumber]),
        (Pack::Web, &[Url]),
        (Pack::AllStructured, &all_kinds),
        (Pack::Dates, &[Date]),
        (Pack::Money, &[Currency]),
        (Pack::Places, &[State, County, City]),
    ];
    for (p, kinds) in expected {
        let d = pack(p);
        let pii = layer(&d, &everything());
        assert_eq!(pii.check(), Ok(()), "{}", p.name());
        assert_eq!(kinds_found(&d), PiiKinds::of(kinds), "{}", p.name());
        assert_eq!(d.kinds(), PiiKinds::of(kinds), "{}", p.name());
        assert_none(&d, "nothing to find in this sentence");
        assert_eq!(Pack::parse(p.name()), Some(p));
    }
    assert_eq!(Pack::parse("nothing"), None);
}

#[test]
fn the_wide_pack_keeps_every_mention_of_the_narrow_ones() {
    let text = everything();
    let wide_parity = rows(&wide().keeping_nested(), &text);
    let wide_default = rows(&wide(), &text);
    // The opt-in packs are not part of the wide one.
    for p in Pack::ALL.into_iter().filter(|p| !matches!(p, Pack::Dates | Pack::Money | Pack::Places)) {
        // Digits that are a phone in a pack with no numbers of persons are one
        // of those in the wide pack.
        let persons =
            |row: &Row| row.2 == "phone" && wide_parity.iter().any(|w| (w.0, w.1, w.2) == (row.0, row.1, "dk-cpr"));
        for row in rows(&pack(p).keeping_nested(), &text) {
            assert!(wide_parity.contains(&row) || persons(&row), "{}: {row:?}", p.name());
        }
        for row in rows(&pack(p), &text).into_iter().filter(|row| !persons(row)) {
            let nested = wide_default.iter().any(|w| w.0 <= row.0 && row.1 <= w.1 && (w.0 < row.0 || row.1 < w.1));
            assert!(wide_default.contains(&row) || nested, "{}: {row:?}", p.name());
        }
    }
}

#[test]
fn nested_identifiers_are_dropped_by_default_and_kept_in_parity() {
    let d = wide();
    let parity = wide().keeping_nested();
    assert!(!d.keeps_nested() && parity.keeps_nested());
    assert_ne!(d.config_hash(), parity.config_hash());

    let iban = "Please use IBAN DE56 2352 0016 5606 2427 58)";
    assert_found(&d, iban, &[(16, 43, "iban", "DE56235200165606242758")]);
    assert_found(&parity, iban, &[(16, 43, "iban", "DE56235200165606242758"), (21, 40, "card", "2352001656062427")]);

    let us_phone = "Call +1 617-555-0129 today.";
    assert_found(&d, us_phone, &[(5, 20, "phone", "+16175550129")]);
    assert_found(&parity, us_phone, &[(5, 20, "phone", "+16175550129"), (8, 20, "uk-nhs", "6175550129")]);
}

#[test]
fn the_default_extractor_finds_the_four_classic_kinds() {
    use PiiKind::*;
    assert_eq!(kinds_found(&PiiDetector::cursor()), PiiKinds::of(&[Email, Phone, Iban, Card]));
    let contact = pack(Pack::Contact);
    for text in [
        "ssn 123-45-6789",
        "itin 900-70-1234",
        "idnr 65929970489",
        "SIN: 046 454 286",
        "IMEI: 490154203237518",
        "routing 021000021",
        "key AKIAIOSFODNN7EXAMPLE",
        &format!("btc {LEGACY}"),
    ] {
        assert_none(&contact, text);
    }
}

fn joined(packs: &[Pack]) -> PiiDetector {
    PiiDetector::new(packs.iter().flat_map(|p| p.scanners()).collect())
}

#[test]
fn packs_join() {
    let text = "mail jane@example.com from 10.1.2.3";
    assert_eq!(kinds(&joined(&[Pack::Contact, Pack::Network]), text), ["email", "ipv4"]);
    let text = "mail jane@example.com call (555) 123-4567";
    assert_eq!(rows(&joined(&[Pack::Contact, Pack::Contact]), text), rows(&pack(Pack::Contact), text));
    let text = "record 943 476 5919 today";
    assert_eq!(kinds(&pack(Pack::Contact), text), ["phone"]);
    assert_eq!(kinds(&wide(), text), ["uk-nhs", "phone"]);
}

#[test]
fn an_imei_is_no_card_in_either_order() {
    for order in [[Pack::Payment, Pack::Device], [Pack::Device, Pack::Payment]] {
        let text = "IMEI: 490154203237518.";
        let d = joined(&order);
        assert_found(&d, text, &[(6, 21, "imei", "490154203237518")]);
        assert_eq!(mask_all(text, &layer(&d, text), '*').unwrap(), "IMEI: ***************.");
    }
}

#[test]
fn single_kind_scanners_compose_to_the_default() {
    let text =
        "Mail jane@example.com, call (555) 123-4567, IBAN DE89 3704 0044 0532 0130 00, card 4111 1111 1111 1111.";
    let parts = [PiiKind::Email, PiiKind::Iban, PiiKind::Card, PiiKind::Phone]
        .map(|k| Scanner::with_kinds(Extractor::Cursor, PiiKinds::of(&[k])).unwrap());
    assert_eq!(rows(&PiiDetector::new(parts.to_vec()), text), rows(&PiiDetector::cursor(), text));
    let two = PiiDetector::new(vec![
        Scanner::with_kinds(Extractor::Cursor, PiiKinds::of(&[PiiKind::Email])).unwrap(),
        Scanner::with_kinds(Extractor::Cursor, PiiKinds::of(&[PiiKind::Card])).unwrap(),
    ]);
    assert_eq!(kinds(&two, "card 4111 1111 1111 1111 for jane@example.com"), ["card", "email"]);
    assert_eq!(rows(&two, "jane@example.com paid with 4111 1111 1111 1111").len(), 2);
    for text in ["", "nothing to see here", "1 + 1 = 2"] {
        assert_none(&PiiDetector::cursor(), text);
    }
}

#[test]
fn crossing_mentions_are_kept_and_masked() {
    for prefix in ["", "Contact: ", "😀 ", "e\u{301} "] {
        for (text, address) in [
            (format!("{prefix}https://john:pass@example.com/path"), "pass@example.com"),
            (format!("{prefix}https://john:pa.ss@example.com/path"), "pa.ss@example.com"),
            (format!("{prefix}https://john:pass@example.com/path jane@example.org"), "jane@example.org"),
        ] {
            let start = text.find(address).unwrap() as u32;
            let want = (start, start + address.len() as u32, "email", address.to_owned());
            assert!(rows(&pack(Pack::Contact), &text).contains(&want), "{text}");
            assert!(rows(&wide(), &text).contains(&want), "{text}");
            let masked = mask_all(&text, &layer(&wide(), &text), '*').unwrap();
            assert_eq!(&masked[want.0 as usize..want.1 as usize], "*".repeat(address.len()));
        }
    }
}

#[test]
fn kind_ids_and_priorities() {
    let names: Vec<&str> = PiiKind::TABLE.iter().map(|r| r.name).collect();
    assert_eq!(
        names,
        [
            "jwt",
            "aws-access-key",
            "github-token",
            "url-credential",
            "email",
            "iban",
            "imei",
            "card",
            "btc-address",
            "eth-address",
            "mac",
            "ipv6",
            "ipv4",
            "us-ssn",
            "us-itin",
            "uk-nhs",
            "de-steuer-id",
            "es-dni",
            "es-nie",
            "es-cif",
            "de-personalausweis",
            "fr-nir",
            "fr-siren",
            "fr-siret",
            "br-cpf",
            "br-cnpj",
            "bic",
            "ca-sin",
            "aba-routing",
            "phone",
            "vin",
            "tracking-number",
            "us-ein",
            "url",
            "us-passport",
            "us-drivers-licence",
            "us-zip",
            "phone-extension",
            "age",
            "street-address",
            "date",
            "currency",
            "state",
            "county",
            "city",
            "passport-number",
            "pl-pesel",
            "se-personnummer",
            "dk-cpr",
            "no-fodselsnummer",
            "fi-henkilotunnus",
            "nl-bsn",
            "it-codice-fiscale",
            "cz-rodne-cislo"
        ]
    );
    for (i, r) in PiiKind::TABLE.iter().enumerate() {
        assert_eq!(usize::from(r.id), i + 1);
        assert_eq!(PiiKind::parse(r.name), Some(r.kind));
    }
    for (stronger, weaker) in [
        ("email", "phone"),
        ("iban", "card"),
        ("card", "aba-routing"),
        ("jwt", "github-token"),
        ("aws-access-key", "email"),
        ("ipv6", "ipv4"),
        ("mac", "ipv6"),
        ("btc-address", "us-ssn"),
        ("us-ssn", "phone"),
        ("de-steuer-id", "phone"),
        ("url-credential", "url"),
        ("email", "url"),
        ("card", "tracking-number"),
    ] {
        assert!(PiiKind::parse(stronger).unwrap().priority() < PiiKind::parse(weaker).unwrap().priority());
    }
    for name in ["custom", "person", "email ", "EMAIL", "", "  "] {
        assert_eq!(PiiKind::parse(name), None);
    }
}

#[test]
fn kind_selection() {
    let samples: [(Extractor, &str); 9] = [
        (Extractor::Cursor, "jane@example.com"),
        (Extractor::Network, "10.1.2.3"),
        (Extractor::Secrets, "AKIAIOSFODNN7EXAMPLE"),
        (Extractor::Crypto, LEGACY),
        (Extractor::UsIdentity, "123-45-6789"),
        (Extractor::EuIdentity, "943 476 5919"),
        (Extractor::BrIdentity, "529.982.247-25"),
        (Extractor::UsIdentity, "12-3456789"),
        (Extractor::Logistics, "1FTFW1E51NFA00001"),
    ];
    for (extractor, sample) in samples {
        let all: Vec<PiiKind> = extractor.kinds().iter().collect();
        let first = rows(&PiiDetector::new(vec![Scanner::all(extractor)]), sample)[0].2;
        for mask in 1u32..1 << all.len() {
            let chosen: Vec<PiiKind> =
                all.iter().enumerate().filter(|(i, _)| mask & 1 << i != 0).map(|(_, &k)| k).collect();
            let d = PiiDetector::new(vec![Scanner::with_kinds(extractor, PiiKinds::of(&chosen)).unwrap()]);
            let found = kinds(&d, sample);
            if chosen.iter().any(|k| k.builtin_name() == Some(first)) {
                assert_eq!(found, [first], "{} {chosen:?}", extractor.java_name());
            } else {
                assert!(found.is_empty(), "{} {chosen:?}", extractor.java_name());
            }
        }
        assert_eq!(Scanner::with_kinds(extractor, PiiKinds::EMPTY), Err(ScannerError::NoKinds(extractor)));
        let foreign = PiiKind::builtins().find(|k| !extractor.kinds().contains(*k)).unwrap();
        assert_eq!(
            Scanner::with_kinds(extractor, PiiKinds::of(&[foreign])),
            Err(ScannerError::Foreign(extractor, foreign))
        );
    }
}

#[test]
fn the_annotator_writes_the_layer() {
    let analyzer = Analyzer::builder().add(PiiDetector::cursor()).build().expect("the analyzer");
    let mut docs = vec![
        Document::new("Invoice for jane@example.com, card 4111 1111 1111 1111."),
        Document::new("The quick brown fox jumps over the lazy dog."),
    ];
    for result in analyzer.run(&mut docs) {
        result.unwrap();
    }
    let kinds =
        |d: &Document| d.get::<Pii>().map(|p| p.mentions().map(|m| m.kind.builtin_name().unwrap()).collect::<Vec<_>>());
    assert_eq!(kinds(&docs[0]), Some(vec!["email", "card"]));
    assert_eq!(kinds(&docs[1]), Some(vec![]));
    assert_eq!(Pii::ID, "turbo:pii");
}

#[test]
fn every_pack_on_every_thread() {
    for p in Pack::ALL {
        let d = pack(p);
        std::thread::scope(|s| {
            for worker in 0..4 {
                let d = &d;
                s.spawn(move || {
                    let text = format!("{}{}", "😀 ".repeat(worker + 1), everything());
                    let want = rows(d, &text);
                    assert!(!want.is_empty());
                    for _ in 0..16 {
                        assert_eq!(rows(d, &text), want);
                    }
                });
            }
        });
    }
}

fn data(name: &str) -> String {
    std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)).unwrap()
}

fn fixtures(name: &str) -> Vec<String> {
    data(name).lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')).map(str::to_owned).collect()
}

#[test]
fn golden_true_positives() {
    // Rows grouped by source text, in file order.
    type Mention = (u32, u32, String, String);
    let mut groups: Vec<(String, Vec<Mention>)> = Vec::new();
    for line in fixtures("golden-true-positives.tsv") {
        let f: Vec<&str> = line.splitn(4, '\t').collect();
        let (kind, covered, norm, text) = (f[0], f[1], f[2], f[3]);
        let start = text.find(covered).expect("covered text in the source");
        assert_eq!(text.matches(covered).count(), 1, "{covered}");
        let row = (start as u32, (start + covered.len()) as u32, kind.to_owned(), norm.to_owned());
        match groups.iter_mut().find(|g| g.0 == text) {
            Some(g) => g.1.push(row),
            None => groups.push((text.to_owned(), vec![row])),
        }
    }
    assert!(groups.len() >= 15);
    for (text, want) in groups {
        let got_parity: Vec<(u32, u32, String, String)> =
            rows(&wide().keeping_nested(), &text).into_iter().map(|r| (r.0, r.1, r.2.to_owned(), r.3)).collect();
        assert_eq!(got_parity, want, "{text}");
        let unnested: Vec<(u32, u32, String, String)> = want
            .iter()
            .filter(|m| !want.iter().any(|o| o.0 <= m.0 && m.1 <= o.1 && (o.0 < m.0 || m.1 < o.1)))
            .cloned()
            .collect();
        let got: Vec<(u32, u32, String, String)> =
            rows(&wide(), &text).into_iter().map(|r| (r.0, r.1, r.2.to_owned(), r.3)).collect();
        assert_eq!(got, unnested, "{text}");
    }
}

#[test]
fn golden_false_positives() {
    let lines = fixtures("golden-false-positives.txt");
    assert!(lines.len() >= 120, "{}", lines.len());
    // The corpus predates the url kind: its URL credential near misses
    // (`https://example.com:8443/path`) are real web addresses, which the
    // web scanner reports as `url` and nothing else. Every other scanner
    // of the widest pack still finds nothing.
    let without_web = PiiDetector::new(
        Pack::AllStructured.scanners().into_iter().filter(|s| s.extractor() != Extractor::Web).collect(),
    );
    let mut urls = 0;
    for line in &lines {
        assert_none(&without_web, line);
        assert_none(&PiiDetector::cursor(), line);
        for row in rows(&wide(), line) {
            assert_eq!(row.2, "url", "{line:?}");
            urls += 1;
        }
    }
    assert_eq!(urls, 3);
    assert_none(&without_web, &lines.join("\n"));
}

#[test]
fn layers_pass_their_check() {
    let pii = layer(&wide(), &everything());
    assert_eq!(pii.check(), Ok(()));
    assert!(pii.mentions().count() > 20);
}

/// Pinned under stable kind ids (#1901): a pack's configuration hash keys on
/// kind ids, so adding a kind (or a pack) leaves the hash of every pack that
/// does not report the new kind unchanged.
#[test]
fn pack_config_hashes_are_pinned_on_kind_ids() {
    let hashes: Vec<(&str, u64)> =
        Pack::ALL.into_iter().map(|p| (p.name(), PiiDetector::pack(p).config_hash())).collect();
    assert_eq!(
        hashes,
        [
            ("payment", 8739323326071888652),
            ("contact", 12937747398393370238),
            ("network", 576834619351109183),
            ("secrets", 591634045867018468),
            ("crypto", 588546617215948105),
            ("us-identity", 598575666491834400),
            ("eu-identity", 10064766818935679387),
            ("br-identity", 600249775195443079),
            ("ca-identity", 587814459240793714),
            ("device", 598477406239679157),
            ("logistics", 599294178023009374),
            ("web", 594502895042755729),
            ("all-structured", 17947440901265618262),
            ("dates", 606945844798268029),
            ("money", 603119544333418324),
            ("places", 9144388598758258024),
        ]
    );
}

#[test]
fn kind_allow_lists_are_ordered_by_kind_id_whatever_the_insertion_order() {
    // Phone (id 30) is given first, Jwt (id 1) next, Email (id 5) last.
    let d = PiiDetector::pack(Pack::AllStructured)
        .allow_kind_term(PiiKind::Phone, "x")
        .unwrap()
        .allow_kind_term(PiiKind::Jwt, "x")
        .unwrap()
        .allow_kind_term(PiiKind::Email, "x")
        .unwrap();
    let kinds: Vec<PiiKind> = d.kind_allow_lists().iter().map(|(k, _)| *k).collect();
    assert_eq!(kinds, [PiiKind::Jwt, PiiKind::Email, PiiKind::Phone]);
}
