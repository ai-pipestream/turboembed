//! The seconds after midnight of a clock range.

use super::*;

/// The readings of a clock range as seconds after midnight, the end on
/// the next day when it comes before the start: the halves of the day an
/// open bound reads in follow from the other bound, and two open bounds
/// read in both halves.
pub(super) fn clock_pairs(s: &Clock, e: &Clock) -> Vec<(u32, u32, u8, u8)> {
    let secs = |c: &Clock, h: u8| c.seconds_at(h);
    let after = |c: &Clock, from: u32| -> (u32, u8) {
        let (hours, n) = c.hours();
        let mut best: Option<(u32, u8)> = None;
        for &h in &hours[..n] {
            for wrap in [0, 86_400] {
                let t = secs(c, h) + wrap;
                if t > from && best.is_none_or(|(b, _)| t < b) {
                    best = Some((t, h));
                }
            }
        }
        best.unwrap_or((secs(c, hours[0]) + 86_400, hours[0]))
    };
    let (sh, sn) = s.hours();
    match (known(s) || sn == 1, known(e)) {
        (true, true) => {
            let eh = e.hours().0[0];
            let et = secs(e, eh);
            let st = secs(s, sh[0]);
            let et = if et <= st { et + 86_400 } else { et };
            vec![(st, et, sh[0], eh)]
        }
        (false, true) => {
            let eh = e.hours().0[0];
            let et = secs(e, eh);
            // Hour 24 is the end of the day, so every reading of an open
            // start falls before it. Keep the first reading: `9h` to `24h`
            // is 09:00 to 24:00.
            let pick = if eh == 24 {
                sh[0]
            } else {
                sh[..sn].iter().copied().filter(|&h| secs(s, h) < et).max_by_key(|&h| secs(s, h)).unwrap_or(sh[0])
            };
            let st = secs(s, pick);
            vec![(st, if et <= st { et + 86_400 } else { et }, pick, eh)]
        }
        (true, false) => {
            let st = secs(s, sh[0]);
            let (et, eh) = after(e, st);
            vec![(st, et, sh[0], eh)]
        }
        // `10:30 to 3`: a morning start and an afternoon end.
        (false, false) if s.hour > e.hour && e.hour < 12 && s.shown != Shown::Hour && e.shown == Shown::Hour => {
            let (st, eh) = (secs(s, sh[0]), e.hour + 12);
            vec![(st, secs(e, eh), sh[0], eh)]
        }
        (false, false) => sh[..sn]
            .iter()
            .map(|&h| {
                let st = secs(s, h);
                let (et, eh) = after(e, st);
                (st, et, h, eh)
            })
            .collect(),
    }
}
