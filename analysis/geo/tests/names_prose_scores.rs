//! The scores of the names in running text, and which of them are written.

use turbo_analysis::{Analyzer, Annotator, Document, Key};
use turbo_analysis_layers::{Entities, Tokens};
use turbo_geo::{
    BundledGazetteer, NameAnnotator, NameFinder, NameKind, NamePolicy, NameScratch, PLACE_SCORE, least_entity_score,
};
use turbo_glossary::ImageBuf;
use turbo_tokenize::uax29::UntypedWordTokenizer;

fn bundled() -> NameFinder<'static> {
    static IMAGE: std::sync::OnceLock<ImageBuf> = std::sync::OnceLock::new();
    let image = IMAGE.get_or_init(|| ImageBuf::copy_from(&BundledGazetteer::get().name_image().unwrap()));
    NameFinder::from_bytes(image.bytes()).unwrap()
}

fn scored(text: &str) -> Vec<(&str, f64)> {
    let mut found = Vec::new();
    bundled().find_in_prose(text, &mut NameScratch::new(), &mut found);
    found.retain(|m| m.kind == NameKind::Location);
    found.iter().map(|m| (&text[m.span.range()], m.score)).collect()
}

#[track_caller]
fn check(rows: &[(&str, &[(&str, f64)])]) {
    for (text, want) in rows {
        assert_eq!(scored(text), *want, "{text:?}");
    }
}

#[test]
fn each_reading_of_a_name_has_its_score() {
    assert_eq!(PLACE_SCORE, 0.80);
    check(&[
        // Evidence before the name, after it and in a list.
        ("We live in Boston.", &[("Boston", 0.94)]),
        ("Reading, MA; we visited Shanghai.", &[("Reading", 0.94), ("Shanghai", 0.94)]),
        ("They like Boston, Austin and Phoenix", &[("Boston", 0.80), ("Austin", 0.94), ("Phoenix", 0.94)]),
        // Elsewhere in the text, for a name that is seldom a person's.
        ("She lives in Houston. Houston is hot.", &[("Houston", 0.94), ("Houston", 0.94)]),
        ("i moved to austin, texas", &[("austin", 0.94)]),
        (
            "Mrs. Dallas came. We live in Dallas. Dallas is hot.",
            &[("Dallas", 0.01), ("Dallas", 0.94), ("Dallas", 0.22)],
        ),
        // More words, one word.
        ("They like New York.", &[("New York", 0.90)]),
        ("they like new york.", &[("new york", 0.90)]),
        ("They like Boston.", &[("Boston", 0.80)]),
        // A word, a family name, a first name.
        ("Reading is fun. They like Castro.", &[("Reading", 0.22), ("Castro", 0.22)]),
        ("they like little rock.", &[("little rock", 0.22)]),
        ("They like Florence.", &[("Florence", 0.15)]),
        // The start of an organisation's name.
        ("She reads the New York Times.", &[("New York", 0.19)]),
        ("he reads the boston globe.", &[("boston", 0.19)]),
        // A person's name, there and elsewhere.
        ("Mr. Ogden came. Ogden was tired.", &[("Ogden", 0.01), ("Ogden", 0.01)]),
        ("Then Jack London wrote. London was a writer.", &[("London", 0.01), ("London", 0.80)]),
        // A title alone leaves a large city what it is elsewhere.
        ("Miss London smiled. London is big.", &[("London", 0.01), ("London", 0.80)]),
        // A title at one mention and a first name at another do not.
        (
            "Donna Hanover is his wife. Hanover would not say. Ms. Hanover plans to talk.",
            &[("Hanover", 0.01), ("Hanover", 0.01), ("Hanover", 0.01)],
        ),
        (
            "Mr. London and his wife came. Jack London said no. London left.",
            &[("London", 0.01), ("London", 0.01), ("London", 0.01)],
        ),
        // Of two cities, each with one of the signs.
        (
            "Mr. London met Jack Oslo. London and Oslo are cold.",
            &[("London", 0.01), ("Oslo", 0.01), ("London", 0.80), ("Oslo", 0.80)],
        ),
        // Ordinary words, letters and first names in a line without capitals.
        ("It was a nice day for reading, 20 C. Bo came.", &[]),
        ("it is nice to be in reading", &[]),
    ]);
}

/// The labelled texts and the treebanks have seven large cities after a
/// first name that is no place, and all seven are people.
#[test]
fn a_first_name_makes_a_person_of_a_large_city() {
    check(&[
        ("The Whitney London show. London cheered.", &[("London", 0.01), ("London", 0.80)]),
        (
            "Sir Christopher Columbus sailed. Columbus was born in Genoa.",
            &[("Columbus", 0.01), ("Columbus", 0.01), ("Genoa", 0.94)],
        ),
        // Mary and Sydney are places too, and Grant is a word.
        ("The Sydney London route", &[("Sydney", 0.22), ("London", 0.80)]),
        ("Grant London more money.", &[("London", 0.80)]),
        // The text shows the city elsewhere.
        ("Jack London left London. We met in London.", &[("London", 0.01), ("London", 0.80), ("London", 0.94)]),
    ]);
}

/// A place wins over a doubtful name that it shares a word with, however
/// long that is, and among names of the same kind the longest does.
#[test]
fn a_place_wins_over_a_doubtful_name() {
    check(&[
        ("They like Lake Charles.", &[("Lake Charles", 0.90)]),
        ("The San Gabriel Valley Tribune came.", &[("San Gabriel", 0.19)]),
        ("They like Prince Albert.", &[("Prince Albert", 0.90)]),
    ]);
}

fn written(step: NameAnnotator, text: &str) -> Vec<(String, f64)> {
    let mut doc = Document::new(text);
    let analyzer = Analyzer::builder().add(UntypedWordTokenizer::default()).add(step).build().unwrap();
    analyzer.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
    let entities = doc.get::<Entities>().unwrap();
    entities.spans.iter().zip(&entities.score).map(|((_, s), &p)| (text[s.range()].to_string(), p)).collect()
}

#[test]
fn the_step_writes_the_scores_from_a_least_one_up() {
    let text = "Mr. Ogden read the Boston Globe in Paris, a nice city like New York or Boston.";
    let sure = || NameAnnotator::new(bundled()).with_policy(NamePolicy::Prose);
    let prose = || sure().with_min_score(0.0);
    let names = |step| written(step, text).into_iter().map(|(name, _)| name).collect::<Vec<_>>();
    let all = [("Ogden", 0.01), ("Boston", 0.19), ("Paris", 0.94), ("New York", 0.90), ("Boston", 0.80)];
    assert_eq!(written(prose(), text), all.map(|(name, score)| (name.to_string(), score)));
    assert_eq!(names(sure()), ["Paris", "New York", "Boston"]);
    assert_eq!(names(prose().with_min_score(0.19)), ["Boston", "Paris", "New York", "Boston"]);
    assert_eq!(names(prose().with_min_score(PLACE_SCORE)), ["Paris", "New York", "Boston"]);
    assert_eq!(names(prose().with_min_score(0.91)), ["Paris"]);
    // Every name of the other policy, and no score.
    let every = written(NameAnnotator::new(bundled()).with_min_score(PLACE_SCORE), text);
    assert!(every.len() > 5 && every.iter().all(|(_, score)| *score == 0.0), "{every:?}");
    let hash = |step: NameAnnotator| step.config_hash();
    assert_ne!(hash(prose()), hash(prose().with_min_score(PLACE_SCORE)), "a graph names the least score");
    assert_eq!(hash(sure()), hash(prose().with_min_score(PLACE_SCORE)));
    // Stored graphs have the hash, so new rules need a new one (`prose-18`
    // in `annotate.rs`), and so does a new gazetteer.
    assert_eq!(hash(sure()), 13_066_359_542_224_294_238);
}

/// The least score that the readers of a document take is that of this
/// step's places, by the step's name in the provenance.
#[test]
fn a_document_says_the_least_score_of_its_place_names() {
    let mut doc = Document::new("Mr. Ogden went to Paris.");
    let step = NameAnnotator::new(bundled()).with_policy(NamePolicy::Prose).with_both_readings();
    let analyzer = Analyzer::builder().add(UntypedWordTokenizer::default()).add(step).build().unwrap();
    analyzer.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
    let least = least_entity_score(&doc, Key::<Entities>::DEFAULT.id());
    let entities = doc.get::<Entities>().unwrap();
    assert_eq!((least, entities.is_below(0, least), entities.is_below(1, least)), (PLACE_SCORE, true, true));
    assert!(!entities.is_below(2, least) && entities.score.len() == 3, "the person, the place in the name and Paris");
    assert_eq!(least_entity_score(&doc, Key::<Entities>::named("other").id()), 0.0);
    assert_eq!(least_entity_score(&doc, Key::<Tokens>::DEFAULT.id()), 0.0);
}

/// A distance can identify a pair of cities without a preposition (#5072, #5105).
#[test]
fn a_distance_between_large_cities_is_local_to_the_pair() {
    check(&[
        ("Santiago and Valencia are far apart.", &[("Santiago", 0.94), ("Valencia", 0.94)]),
        ("Valencia and Santiago lie 8000 kilometres apart.", &[("Valencia", 0.94), ("Santiago", 0.94)]),
        ("Boston and Valencia are miles apart.", &[("Boston", 0.80), ("Valencia", 0.94)]),
        (
            "Houston and Denver are 900 miles apart. Houston laughed.",
            &[("Houston", 0.94), ("Denver", 0.94), ("Houston", 0.22)],
        ),
        ("Santiago and Valencia", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        ("Santiago and Valencia are far apart on policy.", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        ("Santiago and Valencia are far apartness.", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        ("Santiago and Valencia are years apart.", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        ("Santiago and Valencia are far apart‐politically.", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        ("Charlotte and Florence are far apart.", &[("Charlotte", 0.15), ("Florence", 0.15)]),
        ("Mr. Houston and Denver are far apart.", &[("Houston", 0.01), ("Denver", 0.22)]),
        ("The actors Houston and Denver are far apart.", &[("Houston", 0.22), ("Denver", 0.22)]),
        ("Houston and Houston are far apart.", &[("Houston", 0.22), ("Houston", 0.22)]),
    ]);
    let text = "距離: Denver and Dallas are 800 km apart.";
    let mut found = Vec::new();
    bundled().find_in_prose(text, &mut NameScratch::new(), &mut found);
    let spans: Vec<_> = found.iter().map(|m| (m.span.range(), m.kind, m.score)).collect();
    assert_eq!(spans, [(8..14, NameKind::Location, 0.94), (19..25, NameKind::Location, 0.94)]);
}

/// Distance evidence does not depend on side order, already-settled cities
/// or nested names, and needs a number before `km`.
#[test]
fn a_distance_pair_is_symmetric_and_reads_english_numerals() {
    check(&[
        (
            "In Santiago it rained. Santiago and Valencia are far apart.",
            &[("Santiago", 0.94), ("Santiago", 0.94), ("Valencia", 0.94)],
        ),
        (
            "Santiago and Valencia are far apart. Later we met in Santiago.",
            &[("Santiago", 0.94), ("Valencia", 0.94), ("Santiago", 0.94)],
        ),
        (
            "She moved to Dallas. Dallas and Austin are 200 miles apart.",
            &[("Dallas", 0.94), ("Dallas", 0.94), ("Austin", 0.94)],
        ),
        ("New York and Valencia are far apart.", &[("New York", 0.90), ("Valencia", 0.94)]),
        ("Valencia and New York are far apart.", &[("Valencia", 0.94), ("New York", 0.90)]),
        ("Buenos Aires and Valencia are far apart.", &[("Buenos Aires", 0.90), ("Valencia", 0.94)]),
        ("Rio de Janeiro and Salvador are far apart.", &[("Rio de Janeiro", 0.90), ("Salvador", 0.94)]),
        ("Valencia and Santiago lie 8,000 kilometres apart.", &[("Valencia", 0.94), ("Santiago", 0.94)]),
        ("Houston and Denver are 1,030 miles apart.", &[("Houston", 0.94), ("Denver", 0.94)]),
        ("Dallas and Houston are 239.5 miles apart.", &[("Dallas", 0.94), ("Houston", 0.94)]),
        ("Valencia and Dallas are 1 mile apart.", &[("Valencia", 0.94), ("Dallas", 0.94)]),
        ("Geography\n\nSantiago and Valencia are far apart.", &[("Santiago", 0.94), ("Valencia", 0.94)]),
        ("\"Hello.\" Santiago and Valencia are far apart.", &[("Santiago", 0.94), ("Valencia", 0.94)]),
        ("(See map.) Santiago and Valencia are far apart.", &[("Santiago", 0.94), ("Valencia", 0.94)]),
        ("\u{201c}Hello.\u{201d} Santiago and Valencia are far apart.", &[("Santiago", 0.94), ("Valencia", 0.94)]),
        ("Mr. New York and Valencia are far apart.", &[("New York", 0.90), ("Valencia", 0.15)]),
        ("Denver and Dallas are km apart.", &[("Denver", 0.22), ("Dallas", 0.22)]),
        ("Denver and Dallas lie km apart.", &[("Denver", 0.22), ("Dallas", 0.22)]),
        ("Santiago and Valencia are 1,20 km apart.", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        ("Santiago and Valencia are 12,3456 km apart.", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        ("Santiago and Valencia are 1.2.3 km apart.", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        ("Geography\nSantiago and Valencia are far apart.", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        ("Geography; Santiago and Valencia are far apart.", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        // Initialed person names are not sentence breaks.
        ("J. R. Houston and Denver are far apart.", &[("Houston", 0.22), ("Denver", 0.22)]),
        ("Dr. J. Houston and Denver are far apart.", &[("Houston", 0.22), ("Denver", 0.22)]),
        ("A. Santiago and Valencia are far apart.", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        // Zero and leading-zero comma-grouped distances do not promote.
        ("Santiago and Valencia are 0 km apart.", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        ("Santiago and Valencia are 0.0 miles apart.", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        ("Santiago and Valencia are 0,000 km apart.", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        ("Santiago and Valencia are 00,000 km apart.", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        ("Santiago and Valencia are 01,000 km apart.", &[("Santiago", 0.22), ("Valencia", 0.15)]),
        // Positive fractional distance still promotes.
        ("Santiago and Valencia are 0.5 miles apart.", &[("Santiago", 0.94), ("Valencia", 0.94)]),
    ]);
}
