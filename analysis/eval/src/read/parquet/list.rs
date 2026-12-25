//! List columns of strings and of integers, in the three-level shape
//! Parquet's `LogicalTypes.md` gives a LIST:
//!
//! ```text
//! <optional | required> group <name> (LIST) {
//!   repeated group <list> {
//!     <optional | required> <BYTE_ARRAY | INT32 | INT64> <element>;
//!   }
//! }
//! ```
//!
//! A row is a null list (when the list is optional), an empty list, or
//! elements, any of which may be null when the element is optional. The
//! two-level shapes of older writers (a repeated leaf, or a repeated
//! group named `array` or `<name>_tuple`), lists of groups and lists of
//! other types are refused.
//!
//! The levels are checked as the rows are put together: a level past its
//! maximum, a level that continues a list that is null, empty or in an
//! earlier row group, a continuation with no element, and a row group
//! whose lists do not number its rows are refused.

use super::column::{Kind, LevelLog, Levels, Values, read_levels};
use super::meta::{Physical, Repetition};
use super::{Parquet, utf8};
use crate::Result;

/// The rows of one list column: every element, a null where an element
/// is null; and for each row where its elements end and whether it is
/// null.
struct Rows {
    items: Values,
    ends: Vec<usize>,
    nulls: Vec<bool>,
}

/// Where row `row`'s elements start and end in a column whose rows end
/// at `ends`.
fn span(ends: &[usize], row: usize) -> (usize, usize) {
    (if row == 0 { 0 } else { ends[row - 1] }, ends[row])
}

/// A list column's leaf and levels, as its schema gives them.
struct Shape {
    leaf: usize,
    levels: Levels,
    optional: bool,
    path: [String; 3],
    physical: Physical,
}

/// One list of strings column.
#[derive(Debug)]
pub struct StringLists {
    file: String,
    column: String,
    text: String,
    item_ends: Vec<usize>,
    item_nulls: Vec<bool>,
    ends: Vec<usize>,
    nulls: Vec<bool>,
}

/// One list of integers (INT32 or INT64) column.
#[derive(Debug)]
pub struct IntLists {
    file: String,
    column: String,
    values: Vec<i64>,
    item_nulls: Vec<bool>,
    ends: Vec<usize>,
    nulls: Vec<bool>,
}

impl Parquet<'_> {
    fn list_shape(&self, name: &str) -> Result<Shape> {
        let (at, leaf) = self.top(name)?;
        let schema = &self.meta.schema;
        let refuse = |why: &str| format!("{}: column {name} {why}", self.file);
        let e = &schema[at];
        if !e.is_group() {
            return Err(refuse("is not a list"));
        }
        if !e.list {
            return Err(refuse("is nested but not a list, which is not read"));
        }
        let optional = match e.repetition {
            Some(Repetition::Required) => false,
            Some(Repetition::Optional) => true,
            _ => return Err(refuse("is a repeated list, which is not read")),
        };
        let shape = || refuse("is a list of a shape other than three levels, which is not read");
        let repeated = schema.get(at + 1).filter(|_| e.num_children == 1).ok_or_else(shape)?;
        let legacy = repeated.name == "array" || repeated.name == format!("{name}_tuple");
        if repeated.repetition != Some(Repetition::Repeated)
            || !repeated.is_group()
            || repeated.num_children != 1
            || legacy
        {
            return Err(shape());
        }
        let element = schema.get(at + 2).ok_or_else(shape)?;
        if element.is_group() {
            return Err(refuse("is a list of nested elements, which is not read"));
        }
        let element_optional = match element.repetition {
            Some(Repetition::Required) => false,
            Some(Repetition::Optional) => true,
            _ => return Err(shape()),
        };
        Ok(Shape {
            leaf,
            levels: Levels { max_rep: 1, max_def: u32::from(optional) + 1 + u32::from(element_optional) },
            optional,
            path: [e.name.clone(), repeated.name.clone(), element.name.clone()],
            physical: element.physical.unwrap_or(Physical::Other(-1)),
        })
    }

    /// Every row of the list column `name`, across row groups in order.
    fn list_rows(&self, name: &str) -> Result<Rows> {
        let shape = self.list_shape(name)?;
        let err = |e: String| format!("{}: column {name}: {e}", self.file);
        let mut rows = Rows { items: Values::new(shape.physical).map_err(err)?, ends: Vec::new(), nulls: Vec::new() };
        for (g, group) in self.meta.row_groups.iter().enumerate() {
            let meta =
                group.columns.get(shape.leaf).ok_or_else(|| err(format!("row group {g} has too few columns")))?;
            if meta.path[..] != shape.path[..] || meta.physical != shape.physical {
                return Err(err(format!("row group {g} disagrees with the schema")));
            }
            let mut values = Values::new(shape.physical).map_err(err)?;
            let mut log = LevelLog::default();
            let in_group = |e: String| err(format!("row group {g}: {e}"));
            read_levels(self.bytes, meta, shape.levels, &mut values, &mut log).map_err(in_group)?;
            let before = rows.nulls.len();
            assemble(&log, &values, shape.levels.max_def, shape.optional, &mut rows).map_err(in_group)?;
            let n = rows.nulls.len() - before;
            if n as u64 != group.num_rows {
                return Err(err(format!("row group {g} has {n} lists for {} rows", group.num_rows)));
            }
        }
        Ok(rows)
    }

    /// The list column `name` of BYTE_ARRAY elements, as UTF-8 text.
    pub fn string_lists(&self, name: &str) -> Result<StringLists> {
        let Rows { items, ends, nulls } = self.list_rows(name)?;
        let Kind::Bytes { data, ends: item_ends } = items.kind else {
            return Err(format!("{}: column {name} is not a list of BYTE_ARRAY", self.file));
        };
        let text = utf8(data, &item_ends).map_err(|item| {
            let row = ends.partition_point(|&end| end <= item);
            let element = item - span(&ends, row).0;
            format!("{}: column {name} row {row} element {element} is not UTF-8", self.file)
        })?;
        Ok(StringLists {
            file: self.file.to_owned(),
            column: name.to_owned(),
            text,
            item_ends,
            item_nulls: items.nulls,
            ends,
            nulls,
        })
    }

    /// The list column `name` of INT32 or INT64 elements.
    pub fn int_lists(&self, name: &str) -> Result<IntLists> {
        let Rows { items, ends, nulls } = self.list_rows(name)?;
        let Kind::Ints(values) = items.kind else {
            return Err(format!("{}: column {name} is not a list of INT32 or INT64", self.file));
        };
        Ok(IntLists {
            file: self.file.to_owned(),
            column: name.to_owned(),
            values,
            item_nulls: items.nulls,
            ends,
            nulls,
        })
    }
}

/// Puts the levels of one column chunk, in `log`, and its values
/// together into rows appended to `rows`. `values` has one entry for each
/// level; the entries whose definition level is `max_def` are elements.
fn assemble(log: &LevelLog, values: &Values, max_def: u32, optional: bool, rows: &mut Rows) -> Result<()> {
    if log.reps.len() != values.len() || log.defs.len() != values.len() {
        return Err(format!("{} values for {} levels", values.len(), log.defs.len()));
    }
    // The definition level of an empty list; below it the list is null.
    let empty = u32::from(optional);
    // Whether the last row started can take more elements.
    let mut open = false;
    for (i, (&rep, &def)) in log.reps.iter().zip(&log.defs).enumerate() {
        if def > max_def || rep > 1 {
            return Err(format!("levels {rep} and {def} at value {i}, past their maximums 1 and {max_def}"));
        }
        if rep == 0 {
            rows.nulls.push(def < empty);
            open = def > empty;
        } else if !open {
            return Err(format!("value {i} continues a list that is null, empty or in an earlier row group"));
        } else if def <= empty {
            return Err(format!("value {i} continues a list with no element: definition level {def}"));
        }
        if def > empty {
            if def == max_def { rows.items.push_from(values, i)? } else { rows.items.push_null() }
        }
        if rep == 0 {
            rows.ends.push(rows.items.len());
        } else {
            *rows.ends.last_mut().expect("an open list has a row") = rows.items.len();
        }
    }
    Ok(())
}

macro_rules! list_rows {
    ($ty:ident, $item:ty, $value:ident) => {
        impl $ty {
            pub fn len(&self) -> usize {
                self.nulls.len()
            }

            pub fn is_empty(&self) -> bool {
                self.nulls.is_empty()
            }

            /// Row `row`: `None` when the list is null, else its elements,
            /// `None` where an element is null.
            pub fn get(&self, row: usize) -> Option<Vec<Option<$item>>> {
                if self.nulls[row] {
                    return None;
                }
                let (start, end) = span(&self.ends, row);
                Some((start..end).map(|i| (!self.item_nulls[i]).then(|| self.$value(i))).collect())
            }

            /// Row `row`'s elements; a null list or a null element is an
            /// error naming the file, column, row and element.
            pub fn at(&self, row: usize) -> Result<Vec<$item>> {
                let list =
                    self.get(row).ok_or_else(|| format!("{}: column {} row {row} is null", self.file, self.column))?;
                list.into_iter()
                    .enumerate()
                    .map(|(e, v)| {
                        v.ok_or_else(|| format!("{}: column {} row {row} element {e} is null", self.file, self.column))
                    })
                    .collect()
            }
        }
    };
}

list_rows!(StringLists, &str, item);
list_rows!(IntLists, i64, item);

impl StringLists {
    fn item(&self, i: usize) -> &str {
        let (start, end) = span(&self.item_ends, i);
        &self.text[start..end]
    }
}

impl IntLists {
    fn item(&self, i: usize) -> i64 {
        self.values[i]
    }
}

#[cfg(test)]
mod tests;
