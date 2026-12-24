use super::*;

/// One INT64 value for each level, a 0 standing in where the level is
/// below `max_def`, as the page reader leaves them.
fn values(defs: &[u32], max_def: u32) -> Values {
    let v = defs.iter().enumerate().map(|(i, &d)| if d == max_def { 10 + i as i64 } else { 0 }).collect();
    Values { kind: Kind::Ints(v), nulls: defs.iter().map(|&d| d != max_def).collect() }
}

fn rows(reps: &[u32], defs: &[u32], max_def: u32, optional: bool) -> Result<Rows> {
    let log = LevelLog { reps: reps.to_vec(), defs: defs.to_vec() };
    let mut out = Rows { items: Values::new(Physical::Int64).unwrap(), ends: Vec::new(), nulls: Vec::new() };
    assemble(&log, &values(defs, max_def), max_def, optional, &mut out)?;
    Ok(out)
}

fn lists(r: Rows) -> Vec<Option<Vec<Option<i64>>>> {
    let Kind::Ints(v) = &r.items.kind else { unreachable!() };
    (0..r.nulls.len())
        .map(|row| {
            (!r.nulls[row]).then(|| {
                let (a, b) = span(&r.ends, row);
                (a..b).map(|i| (!r.items.nulls[i]).then_some(v[i])).collect()
            })
        })
        .collect()
}

#[test]
fn null_empty_and_null_element_rows_are_told_apart() {
    // An optional list of optional elements: 0 null list, 1 empty, 2
    // null element, 3 element.
    let (reps, defs) = ([0, 1, 1, 0, 0, 0], [3, 2, 3, 0, 1, 2]);
    let got = lists(rows(&reps, &defs, 3, true).unwrap());
    assert_eq!(got, [Some(vec![Some(10), None, Some(12)]), None, Some(vec![]), Some(vec![None])]);
    // A required list of required elements: 0 empty, 1 element.
    let got = lists(rows(&[0, 1, 0, 0], &[1, 1, 0, 1], 1, false).unwrap());
    assert_eq!(got, [Some(vec![Some(10), Some(11)]), Some(vec![]), Some(vec![Some(13)])]);
}

/// Repetition and definition levels, the maximum definition level,
/// whether the list is optional, and the error.
type Case = (&'static [u32], &'static [u32], u32, bool, &'static str);

#[test]
fn malformed_levels_are_refused() {
    let cases: [Case; 8] = [
        (&[1, 0], &[3, 3], 3, true, "value 0 continues a list that is null, empty or in an earlier row group"),
        (&[0, 1], &[0, 3], 3, true, "value 1 continues a list that is null, empty or in an earlier row group"),
        (&[0, 1], &[1, 3], 3, true, "value 1 continues a list that is null, empty or in an earlier row group"),
        (&[0, 1], &[3, 1], 3, true, "value 1 continues a list with no element: definition level 1"),
        (&[0, 1], &[0, 1], 1, false, "value 1 continues a list that is null, empty or in an earlier row group"),
        (&[0, 1], &[1, 0], 1, false, "value 1 continues a list with no element: definition level 0"),
        (&[0, 0], &[3, 4], 3, true, "levels 0 and 4 at value 1, past their maximums 1 and 3"),
        (&[0, 2], &[3, 3], 3, true, "levels 2 and 3 at value 1, past their maximums 1 and 3"),
    ];
    for (reps, defs, max_def, optional, want) in cases {
        let e = rows(reps, defs, max_def, optional).err().unwrap();
        assert_eq!(e, want, "{reps:?} {defs:?}");
    }
    let log = LevelLog { reps: vec![0], defs: vec![1] };
    let mut out = Rows { items: Values::new(Physical::Int64).unwrap(), ends: Vec::new(), nulls: Vec::new() };
    assert_eq!(assemble(&log, &values(&[1, 1], 1), 1, false, &mut out).unwrap_err(), "2 values for 1 levels");
}

#[test]
fn level_widths_follow_the_maximum() {
    assert_eq!([0, 1, 2, 3, 4].map(Levels::width), [0, 1, 2, 2, 3]);
}
