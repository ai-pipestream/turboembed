//! Tests of a revoke whose rename meets a held reserved name (#2573).

use std::cell::RefCell;
use std::collections::HashMap;
use std::time::{Duration, Instant};

use turbo_scratch::Scratch;
use turbo_zoo::Licence;

use super::*;

fn scratch(name: &str) -> Scratch {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-kserve-revoke-{name}-{}", std::process::id())));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn names(data: &DataDir) -> Vec<String> {
    let mut v: Vec<String> =
        fs::read_dir(data.records()).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    v.sort();
    v
}

fn pending(e: &std::io::Error) -> bool {
    is_delete_pending_code(e.raw_os_error())
}

/// One recorded acceptance: the directory, the record's name and path.
fn one(name: &str) -> (Scratch, DataDir, String, PathBuf) {
    let dir = scratch(name);
    let data = DataDir::open(&*dir).unwrap();
    let r = Requirement::of(Licence::CcBySa40).unwrap();
    let alice: UserId = "alice".parse().unwrap();
    data.record(&alice, &r, &Shown::default()).unwrap();
    let (key, path) = data.key(&alice, &r);
    (dir, data, key, path)
}

/// A scanner that opens each new file holds it for its first `hold`: a
/// rename onto a reserved name younger than that is refused with code 5,
/// as Windows refuses a target that is held. The revoke must get through
/// once the holder lets go, on the name it reserved, and leave nothing.
#[test]
fn a_rename_onto_a_young_held_target_gets_through_once_the_holder_lets_go() {
    for hold in [1, 2, 5, 10, 15, 40] {
        let (_dir, data, key, path) = one(&format!("young-{hold}"));
        let hold = Duration::from_millis(hold);
        let born = RefCell::new(HashMap::new());
        let got = remove_by_rename_with(
            &path,
            |p| {
                create_new(p)?;
                born.borrow_mut().insert(p.to_path_buf(), Instant::now());
                Ok(())
            },
            pending,
            |from, to| {
                if born.borrow()[to].elapsed() < hold {
                    Err(std::io::Error::from_raw_os_error(5))
                } else {
                    fs::rename(from, to)
                }
            },
            |p| fs::remove_file(p),
        );
        assert!(got.unwrap(), "a hold of {hold:?} is waited out");
        assert_eq!(born.borrow().len(), 1, "a hold of {hold:?} is waited out on the name reserved");
        assert!(record(&path, &key).unwrap().is_none());
        assert!(names(&data).is_empty(), "nothing is left behind: {:?}", names(&data));
    }
}

/// A reserved name that stays refused (a listing removed it and a reader
/// keeps it pending its delete) is given up for a fresh one.
#[test]
fn a_reserved_name_refused_for_good_is_given_up_for_a_fresh_one() {
    let (_dir, data, key, path) = one("refused-name");
    let mut asked: Vec<PathBuf> = Vec::new();
    let got = remove_by_rename_with(
        &path,
        create_new,
        pending,
        |from, to| {
            asked.push(to.to_path_buf());
            if to == asked[0] { Err(std::io::Error::from_raw_os_error(5)) } else { fs::rename(from, to) }
        },
        |p| fs::remove_file(p),
    );
    assert!(got.unwrap());
    asked.dedup();
    assert_eq!(asked.len(), 2, "the first reserved name is passed over once, for one fresh name");
    assert!(record(&path, &key).unwrap().is_none());
    assert!(names(&data).is_empty(), "the refused reservation is not left behind: {:?}", names(&data));
}

/// A lasting denial still surfaces, bounded in time, with the record in
/// place and no reservation left behind.
#[test]
fn a_rename_denied_on_every_reserved_name_surfaces_and_leaves_no_reservation() {
    let (_dir, data, key, path) = one("denied");
    let start = Instant::now();
    let e = remove_by_rename_with(
        &path,
        create_new,
        pending,
        |_, _| Err(std::io::Error::from_raw_os_error(5)),
        |p| fs::remove_file(p),
    )
    .unwrap_err();
    assert!(matches!(&e, ZooError::Io { path: p, .. } if *p == path), "{e}");
    assert!(start.elapsed() < Duration::from_secs(5), "bounded: {:?}", start.elapsed());
    assert!(record(&path, &key).unwrap().is_some(), "the record is still there");
    assert_eq!(names(&data), [key], "no reservation is left behind");
}

/// An empty reservation stamped far in the future (a clock that jumped,
/// or a file server ahead of this one) is a leftover, not a rename in
/// flight: the listing sweeps it rather than keep it until the clock
/// catches up.
#[test]
fn a_listing_sweeps_an_empty_reservation_stamped_in_the_future() {
    let (_dir, data, key, _) = one("future");
    let ahead = data.records().join("ahead.json.revoked.1.0");
    let now = data.records().join("now.json.revoked.1.0");
    for p in [&ahead, &now] {
        fs::write(p, b"").unwrap();
    }
    let t = SystemTime::now();
    fs::File::options().write(true).open(&ahead).unwrap().set_modified(t + Duration::from_secs(7200)).unwrap();
    fs::File::options().write(true).open(&now).unwrap().set_modified(t).unwrap();
    data.acceptances().unwrap();
    let mut want = vec![key, "now.json.revoked.1.0".to_string()];
    want.sort();
    assert_eq!(names(&data), want);
}

/// The forced case on a real Windows file system: something opens each
/// newly reserved file without sharing delete and holds it for 40 ms, as
/// a scanner can. The real rename is refused while it holds; the revoke
/// must still get through, with nothing left once the holders close.
#[cfg(windows)]
#[test]
fn a_revoke_gets_past_a_real_handle_held_on_each_new_reservation() {
    use std::os::windows::fs::OpenOptionsExt;

    let (_dir, data, key, path) = one("held-win");
    let holders = RefCell::new(Vec::new());
    let refused = RefCell::new(Vec::new());
    let got = remove_by_rename_with(
        &path,
        |p| {
            create_new(p)?;
            let f = fs::OpenOptions::new().read(true).share_mode(1 | 2).open(p)?; // no FILE_SHARE_DELETE
            holders.borrow_mut().push(std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(40));
                drop(f);
            }));
            Ok(())
        },
        is_delete_pending,
        |from, to| fs::rename(from, to).inspect_err(|e| refused.borrow_mut().push(e.raw_os_error())),
        |p| fs::remove_file(p),
    );
    for h in holders.take() {
        h.join().unwrap();
    }
    let refused = refused.take();
    assert!(got.is_ok(), "{got:?}; the renames were refused with {refused:?}");
    assert!(got.unwrap());
    assert!(!refused.is_empty(), "the held target was refused at least once, so the case was forced");
    assert!(record(&path, &key).unwrap().is_none());
    assert!(names(&data).is_empty(), "nothing is left behind: {:?}", names(&data));
}
