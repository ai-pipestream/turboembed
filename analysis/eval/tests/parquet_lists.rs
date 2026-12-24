//! List columns read from files pyarrow and DuckDB wrote, and from files
//! the test writer in `common/parquet.rs` writes.
//!
//! The `lists-*.parquet` files under `tests/data/parquet` were written by
//! pyarrow 27.0.0 and DuckDB 2.0.1 with this script, given that folder:
//!
//! ```text
//! import sys
//! import duckdb, pyarrow as pa, pyarrow.parquet as pq
//! out = sys.argv[1]
//! long = ["w%d" % i for i in range(60)]
//! tokens = [["In", "Zürich"], [], None, ["x", None, "z"], long, ["solo"], None, [], ["a", "b", "a"], [None]]
//! tags = [[1, 2], [], None, [3, None, 5], list(range(60)), [7], None, [], [-1, 0, 1], [None]]
//! small = [[-1], [], None, [None, -2], [i * 7 % 13 for i in range(60)], [2147483647], None, [],
//!          [-2147483648], [None]]
//! table = pa.table({
//!     "id": pa.array(["s%d" % i for i in range(10)], pa.string()),
//!     "tokens": pa.array(tokens, pa.list_(pa.string())),
//!     "tags": pa.array(tags, pa.list_(pa.int64())),
//!     "small": pa.array(small, pa.list_(pa.int32())),
//! })
//! tiny = dict(row_group_size=4, data_page_size=40, dictionary_pagesize_limit=24, write_batch_size=2)
//! pq.write_table(table, out + "/lists-snappy-dict-v1.parquet", compression="snappy", **tiny)
//! pq.write_table(table, out + "/lists-gzip-plain-v2.parquet", compression="gzip", data_page_version="2.0",
//!                use_dictionary=False, **tiny)
//! req_tokens = [[e if e is not None else "" for e in (t or [])] for t in tokens]
//! schema = pa.schema([pa.field("tokens", pa.list_(pa.field("element", pa.string(), nullable=False)),
//!                              nullable=False)])
//! req = pa.table({"tokens": pa.array(req_tokens, schema.field("tokens").type)}, schema=schema)
//! pq.write_table(req, out + "/lists-required-uncompressed.parquet", compression="none",
//!                use_dictionary=False, data_page_size=64, write_batch_size=3)
//! con = duckdb.connect()
//! con.execute("""CREATE TABLE t AS SELECT * FROM (VALUES
//!   (0, ['In', 'Zürich'], [1, 2]), (1, [], []), (2, NULL, NULL), (3, ['x', NULL, 'z'], [3, NULL, 5]),
//!   (4, (SELECT list('w' || i ORDER BY i) FROM range(60) r(i)), (SELECT list(i ORDER BY i) FROM range(60) r(i))),
//!   (5, ['solo'], [7])) v(id, tokens, tags)""")
//! con.execute(f"COPY (SELECT tokens, tags FROM t ORDER BY id) TO '{out}/lists-duckdb.parquet' "
//!             "(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 4)")
//! ```
//!
//! The pyarrow files have three row groups, and the long list of 60
//! elements fills pages of its own, past the 40 byte page size. Neither
//! writer starts a page inside a list, which version 1 pages allow, so
//! the test writer makes such a file.

mod common;

use std::fs;

use common::parquet::{ListPage, write_lists};
use common::{data, scratch};
use turbo_eval::read::parquet::Parquet;

fn tokens() -> Vec<Option<Vec<Option<String>>>> {
    let s = |v: &[Option<&str>]| Some(v.iter().map(|e| e.map(str::to_owned)).collect::<Vec<_>>());
    let long = Some((0..60).map(|i| Some(format!("w{i}"))).collect());
    vec![
        s(&[Some("In"), Some("Zürich")]),
        s(&[]),
        None,
        s(&[Some("x"), None, Some("z")]),
        long,
        s(&[Some("solo")]),
        None,
        s(&[]),
        s(&[Some("a"), Some("b"), Some("a")]),
        s(&[None]),
    ]
}

fn ints(long: impl Fn(i64) -> i64, rows: [&[Option<i64>]; 9]) -> Vec<Option<Vec<Option<i64>>>> {
    let mut out: Vec<Option<Vec<Option<i64>>>> = rows.iter().map(|r| Some(r.to_vec())).collect();
    out.insert(4, Some((0..60).map(|i| Some(long(i))).collect()));
    // Rows 2 and 6 are null lists.
    out[2] = None;
    out[6] = None;
    out
}

fn tags() -> Vec<Option<Vec<Option<i64>>>> {
    ints(
        |i| i,
        [
            &[Some(1), Some(2)],
            &[],
            &[],
            &[Some(3), None, Some(5)],
            &[Some(7)],
            &[],
            &[],
            &[Some(-1), Some(0), Some(1)],
            &[None],
        ],
    )
}

fn small() -> Vec<Option<Vec<Option<i64>>>> {
    let max = Some(i64::from(i32::MAX));
    let min = Some(i64::from(i32::MIN));
    ints(|i| i * 7 % 13, [&[Some(-1)], &[], &[], &[None, Some(-2)], &[max], &[], &[], &[min], &[None]])
}

fn string_rows(t: &Parquet, column: &str) -> Vec<Option<Vec<Option<String>>>> {
    let l = t.string_lists(column).unwrap();
    (0..l.len()).map(|r| l.get(r).map(|v| v.into_iter().map(|e| e.map(str::to_owned)).collect())).collect()
}

fn int_rows(t: &Parquet, column: &str) -> Vec<Option<Vec<Option<i64>>>> {
    let l = t.int_lists(column).unwrap();
    (0..l.len()).map(|r| l.get(r)).collect()
}

fn check_pyarrow(file: &str) {
    let bytes = fs::read(data("parquet").join(file)).unwrap();
    let t = Parquet::open(file, &bytes).unwrap();
    assert_eq!(t.rows(), 10);
    // A flat column read beside lists: the leaves of the groups before
    // a column are counted.
    let id = t.strings("id").unwrap();
    assert_eq!(
        (0..10).map(|r| id.at(r).unwrap().to_owned()).collect::<Vec<_>>(),
        (0..10).map(|i| format!("s{i}")).collect::<Vec<_>>()
    );
    assert_eq!(string_rows(&t, "tokens"), tokens(), "{file}");
    assert_eq!(int_rows(&t, "tags"), tags(), "{file}");
    assert_eq!(int_rows(&t, "small"), small(), "{file}");
}

#[test]
fn reads_pyarrow_lists_from_dictionary_pages_v1() {
    check_pyarrow("lists-snappy-dict-v1.parquet");
}

#[test]
fn reads_pyarrow_lists_from_plain_pages_v2() {
    check_pyarrow("lists-gzip-plain-v2.parquet");
}

#[test]
fn reads_a_required_list_of_required_elements() {
    let bytes = fs::read(data("parquet").join("lists-required-uncompressed.parquet")).unwrap();
    let t = Parquet::open("r.parquet", &bytes).unwrap();
    let want: Vec<_> = tokens()
        .into_iter()
        .map(|r| Some(r.unwrap_or_default().into_iter().map(|e| Some(e.unwrap_or_default())).collect::<Vec<_>>()))
        .collect();
    assert_eq!(string_rows(&t, "tokens"), want);
    let l = t.string_lists("tokens").unwrap();
    assert_eq!(l.at(3).unwrap(), ["x", "", "z"]);
}

#[test]
fn reads_duckdb_lists() {
    let bytes = fs::read(data("parquet").join("lists-duckdb.parquet")).unwrap();
    let t = Parquet::open("d.parquet", &bytes).unwrap();
    assert_eq!(string_rows(&t, "tokens"), tokens()[..6]);
    assert_eq!(int_rows(&t, "tags"), tags()[..6]);
}

#[test]
fn nulls_are_errors_where_values_are_needed() {
    let bytes = fs::read(data("parquet").join("lists-snappy-dict-v1.parquet")).unwrap();
    let t = Parquet::open("t.parquet", &bytes).unwrap();
    let l = t.string_lists("tokens").unwrap();
    assert_eq!(l.at(0).unwrap(), ["In", "Zürich"]);
    assert!(l.at(1).unwrap().is_empty());
    assert_eq!(l.at(2).unwrap_err(), "t.parquet: column tokens row 2 is null");
    assert_eq!(l.at(3).unwrap_err(), "t.parquet: column tokens row 3 element 1 is null");
    let n = t.int_lists("tags").unwrap();
    assert_eq!(n.at(8).unwrap(), [-1, 0, 1]);
    assert_eq!(n.at(9).unwrap_err(), "t.parquet: column tags row 9 element 0 is null");
}

#[test]
fn columns_of_other_shapes_and_types_are_refused() {
    let bytes = fs::read(data("parquet").join("lists-snappy-dict-v1.parquet")).unwrap();
    let t = Parquet::open("t.parquet", &bytes).unwrap();
    assert_eq!(t.strings("tokens").unwrap_err(), "t.parquet: column tokens is nested, which is not read");
    assert_eq!(t.string_lists("id").unwrap_err(), "t.parquet: column id is not a list");
    assert_eq!(t.int_lists("tokens").unwrap_err(), "t.parquet: column tokens is not a list of INT32 or INT64");
    assert_eq!(t.string_lists("tags").unwrap_err(), "t.parquet: column tags is not a list of BYTE_ARRAY");
    assert_eq!(t.string_lists("nope").unwrap_err(), "t.parquet: no column nope");

    let dir = scratch("parquet-list-shapes");
    let path = dir.join("s.parquet");
    let page = || vec![ListPage { reps: vec![0], defs: vec![3], values: vec![1] }];
    write_lists(&path, "n", "list", true, 1, &page());
    let bytes = fs::read(&path).unwrap();
    assert_eq!(int_rows(&Parquet::open("s", &bytes).unwrap(), "n"), [Some(vec![Some(1)])]);
    write_lists(&path, "n", "list", false, 1, &page());
    let bytes = fs::read(&path).unwrap();
    let e = Parquet::open("s", &bytes).unwrap().int_lists("n").unwrap_err();
    assert_eq!(e, "s: column n is nested but not a list, which is not read");
    for legacy in ["array", "n_tuple"] {
        write_lists(&path, "n", legacy, true, 1, &page());
        let bytes = fs::read(&path).unwrap();
        let e = Parquet::open("s", &bytes).unwrap().int_lists("n").unwrap_err();
        assert_eq!(e, "s: column n is a list of a shape other than three levels, which is not read", "{legacy}");
    }
}

#[test]
fn a_list_that_starts_in_one_page_ends_in_the_next() {
    let dir = scratch("parquet-list-pages");
    let path = dir.join("p.parquet");
    let pages = [
        ListPage { reps: vec![0, 1], defs: vec![3, 3], values: vec![10, 11] },
        ListPage { reps: vec![1, 1, 0, 0, 0], defs: vec![2, 3, 0, 1, 3], values: vec![13, 20] },
    ];
    write_lists(&path, "n", "list", true, 4, &pages);
    let bytes = fs::read(&path).unwrap();
    let t = Parquet::open("p", &bytes).unwrap();
    assert_eq!(
        int_rows(&t, "n"),
        [Some(vec![Some(10), Some(11), None, Some(13)]), None, Some(vec![]), Some(vec![Some(20)])]
    );
}

#[test]
fn malformed_levels_in_a_file_are_refused() {
    let dir = scratch("parquet-list-levels");
    let path = dir.join("m.parquet");
    let read = |rows: usize, pages: &[ListPage]| {
        write_lists(&path, "n", "list", true, rows, pages);
        let bytes = fs::read(&path).unwrap();
        Parquet::open("m", &bytes).unwrap().int_lists("n").unwrap_err()
    };
    let page = |reps: Vec<u32>, defs: Vec<u32>, values: Vec<i64>| ListPage { reps, defs, values };
    assert_eq!(
        read(1, &[page(vec![1], vec![3], vec![1])]),
        "m: column n: row group 0: value 0 continues a list that is null, empty or in an earlier row group"
    );
    assert_eq!(
        read(1, &[page(vec![0, 1], vec![0, 3], vec![1])]),
        "m: column n: row group 0: value 1 continues a list that is null, empty or in an earlier row group"
    );
    assert_eq!(
        read(1, &[page(vec![0, 1], vec![3, 1], vec![1])]),
        "m: column n: row group 0: value 1 continues a list with no element: definition level 1"
    );
    // A repetition level of 2 does not fit the 1 bit a level up to 1 takes.
    let e = read(1, &[page(vec![2], vec![3], vec![1])]);
    assert!(
        e.starts_with("m: column n: row group 0: page at byte 4: ") && e.ends_with("a run of 2, wider than 1 bits"),
        "{e}"
    );
    assert_eq!(read(2, &[page(vec![0, 1], vec![3, 3], vec![1, 2])]), "m: column n: row group 0 has 1 lists for 2 rows");
    // Fewer values than the levels say are present.
    let e = read(1, &[page(vec![0, 1], vec![3, 3], vec![1])]);
    assert!(e.contains("PLAIN values end before the page's value count"), "{e}");
}
