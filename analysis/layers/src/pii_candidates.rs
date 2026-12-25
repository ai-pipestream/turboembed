//! Every candidate a PII detector considered, with the decision it took:
//! the `turbo:pii-candidates` layer behind `turbo:pii`. One item per
//! candidate in mention order, each with its kind, detector, evidence and
//! optional score, and a [`PiiDisposition`] saying whether it became a
//! mention and if not, why. The layer carries no values: a kept candidate
//! points at its mention in `turbo:pii`, and a dropped one has nothing to
//! point at. Candidate locations and evidence are still sensitive and are
//! released under the same disclosure decision as mentions.

use std::any::TypeId;

use turbo_analysis::{Document, Fnv1a, Ix, Key, KeyId, Layer, Overlap, Span, Spans, ViewId};

use crate::pii::{
    CustomKinds, EvidenceList, Pii, PiiDetectorRef, PiiDetectors, PiiEvidence, PiiKind, PiiScore, mention_order,
};

/// Which allow list suppressed a candidate.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AllowScope {
    /// The detector's global allow list.
    Global,
    /// The allow list scoped to the candidate's kind.
    Kind,
    /// No list of the candidate's own: it is a person's name strictly
    /// inside a span an allow rule suppressed, so that rule suppressed it
    /// too. Its rule is always [`AllowRule::Owner`], the row of this layer
    /// that the rule suppressed.
    Enclosing,
}

/// The allow rule that matched: an exact term or a pattern, by its index
/// in its list's registration order, or, under [`AllowScope::Enclosing`]
/// only, the earlier row of the same candidates layer whose rule it was.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AllowRule {
    Term(u32),
    Pattern(u32),
    /// The index of the owner row: an earlier candidate of the same layer,
    /// `AllowedByRule` under the `Global` or `Kind` scope, whose span
    /// contains this one. Its own rule names the term or pattern.
    Owner(u32),
}

/// Why a candidate was rejected by a detector rule.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RejectReason {
    /// The kind requires a context label and none was in the window.
    LabelRequired,
    /// The score is below the detector's threshold.
    Threshold,
    /// A candidate that yielded to the other side's reading of its span.
    /// Four uses share this reason: the third and the fourth are told apart
    /// from the others by their rule detector and missing score, and from
    /// each other by their kind. The first two are both scored model
    /// candidates, and the answer does not always separate them: the
    /// first overlapped a rule mention when it was decided, but that
    /// mention can itself end allow-suppressed, leaving no overlapping
    /// mention in the result. First, a model's scored candidate that
    /// overlaps a mention a rule found, other than as its repeat, or
    /// strictly inside it when nested mentions are not kept. Second, a
    /// model's scored city candidate on a name the city scanner's person
    /// rules refuse as a bare city (a person word around it, and not one
    /// the scanner reads as a city before a state or after a city
    /// label), though no rule mention overlaps it. Third, a bare city a
    /// rule found (an unscored rule row that no following state or
    /// preceding city label anchors) that lies inside a person span of
    /// the model: the city yields to that person candidate, which can
    /// itself end allow-suppressed. Fourth, a phone whose digits are those of
    /// a person's number that a rule found, and a payment card, a passport
    /// number or a street of the second pass where the first has its own
    /// reading of that kind.
    RulePrecedence,
}

impl RejectReason {
    /// The stable id: label required 1, threshold 2, rule precedence 3.
    pub const fn id(self) -> u8 {
        match self {
            RejectReason::LabelRequired => 1,
            RejectReason::Threshold => 2,
            RejectReason::RulePrecedence => 3,
        }
    }

    pub const fn from_id(id: u32) -> Option<RejectReason> {
        match id {
            1 => Some(RejectReason::LabelRequired),
            2 => Some(RejectReason::Threshold),
            3 => Some(RejectReason::RulePrecedence),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            RejectReason::LabelRequired => "label-required",
            RejectReason::Threshold => "threshold",
            RejectReason::RulePrecedence => "rule-precedence",
        }
    }
}

/// What the detector did with a candidate.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PiiDisposition {
    /// Became this mention of `turbo:pii`.
    Kept { mention: Ix<Pii> },
    /// Suppressed by an allow rule.
    AllowedByRule { scope: AllowScope, rule: AllowRule },
    /// Dropped as strictly nested inside this mention of `turbo:pii`.
    NestedIn { mention: Ix<Pii> },
    /// Rejected by a detector rule.
    RejectedByRule { reason: RejectReason },
    /// Dropped as a repeat (same span, kind and value) of this mention.
    Repeats { mention: Ix<Pii> },
}

impl PiiDisposition {
    /// The stable tag: kept 1, allowed 2, nested 3, rejected 4, repeats 5.
    pub const fn tag(self) -> u8 {
        match self {
            PiiDisposition::Kept { .. } => 1,
            PiiDisposition::AllowedByRule { .. } => 2,
            PiiDisposition::NestedIn { .. } => 3,
            PiiDisposition::RejectedByRule { .. } => 4,
            PiiDisposition::Repeats { .. } => 5,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            PiiDisposition::Kept { .. } => "kept",
            PiiDisposition::AllowedByRule { .. } => "allowed-by-rule",
            PiiDisposition::NestedIn { .. } => "nested-in",
            PiiDisposition::RejectedByRule { .. } => "rejected-by-rule",
            PiiDisposition::Repeats { .. } => "repeats",
        }
    }

    /// Whether the candidate was dropped by an allow rule.
    pub const fn is_suppressed(self) -> bool {
        matches!(self, PiiDisposition::AllowedByRule { .. })
    }

    /// The mention this decision refers to, when it refers to one.
    pub const fn mention(self) -> Option<Ix<Pii>> {
        match self {
            PiiDisposition::Kept { mention }
            | PiiDisposition::NestedIn { mention }
            | PiiDisposition::Repeats { mention } => Some(mention),
            PiiDisposition::AllowedByRule { .. } | PiiDisposition::RejectedByRule { .. } => None,
        }
    }

    pub fn fold_hash(self, h: &mut Fnv1a) {
        h.u8(self.tag());
        match self {
            PiiDisposition::Kept { mention }
            | PiiDisposition::NestedIn { mention }
            | PiiDisposition::Repeats { mention } => {
                h.usize(mention.get());
            }
            PiiDisposition::AllowedByRule { scope, rule } => {
                h.u8(match scope {
                    AllowScope::Global => 1,
                    AllowScope::Kind => 2,
                    AllowScope::Enclosing => 3,
                });
                match rule {
                    AllowRule::Term(i) => h.u8(1).u32(i),
                    AllowRule::Pattern(i) => h.u8(2).u32(i),
                    AllowRule::Owner(i) => h.u8(3).u32(i),
                };
            }
            PiiDisposition::RejectedByRule { reason } => {
                h.u8(reason.id());
            }
        }
    }
}

/// One candidate, as handed to [`PiiCandidates::push`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PiiCandidate<'a> {
    pub span: Span,
    pub kind: PiiKind,
    pub detector: PiiDetectorRef,
    pub evidence: &'a [PiiEvidence],
    pub score: Option<PiiScore>,
    pub disposition: PiiDisposition,
}

/// Every candidate of one detection run, in mention order.
pub struct PiiCandidates {
    pub spans: Spans<PiiCandidates>,
    /// The same tables as the `turbo:pii` layer of the run.
    pub custom_kinds: CustomKinds,
    pub detectors: PiiDetectors,
    pub kind: Vec<PiiKind>,
    pub detector: Vec<PiiDetectorRef>,
    pub evidence: EvidenceList,
    pub score: Vec<Option<PiiScore>>,
    pub disposition: Vec<PiiDisposition>,
}

impl PiiCandidates {
    pub fn new(view: ViewId) -> PiiCandidates {
        PiiCandidates::with_tables(view, CustomKinds::new(), PiiDetectors::new())
    }

    pub fn with_tables(view: ViewId, custom_kinds: CustomKinds, detectors: PiiDetectors) -> PiiCandidates {
        PiiCandidates {
            spans: Spans::new(view),
            custom_kinds,
            detectors,
            kind: Vec::new(),
            detector: Vec::new(),
            evidence: EvidenceList::default(),
            score: Vec::new(),
            disposition: Vec::new(),
        }
    }

    pub fn kind_name(&self, kind: PiiKind) -> Option<&str> {
        self.custom_kinds.name(kind)
    }

    pub fn push(&mut self, c: PiiCandidate<'_>) -> Ix<PiiCandidates> {
        self.kind.push(c.kind);
        self.detector.push(c.detector);
        self.evidence.push(c.evidence);
        self.score.push(c.score);
        self.disposition.push(c.disposition);
        self.spans.push(c.span)
    }

    pub fn get(&self, i: Ix<PiiCandidates>) -> PiiCandidate<'_> {
        let at = i.get();
        PiiCandidate {
            span: self.spans.get(i),
            kind: self.kind[at],
            detector: self.detector[at],
            evidence: self.evidence.get(at),
            score: self.score[at],
            disposition: self.disposition[at],
        }
    }

    pub fn candidates(&self) -> impl Iterator<Item = PiiCandidate<'_>> {
        self.spans.iter().map(|(i, _)| self.get(i))
    }

    /// How many candidates of each kind an allow rule suppressed, ordered
    /// by kind name as the audit report orders its kinds.
    pub fn suppressed_by_kind(&self) -> Vec<(PiiKind, usize)> {
        let mut counts: Vec<(PiiKind, usize)> = Vec::new();
        for c in self.candidates().filter(|c| c.disposition.is_suppressed()) {
            match counts.iter_mut().find(|(k, _)| *k == c.kind) {
                Some((_, n)) => *n += 1,
                None => counts.push((c.kind, 1)),
            }
        }
        counts.sort_by(|(a, _), (b, _)| self.kind_name(*a).cmp(&self.kind_name(*b)));
        counts
    }

    /// Checks every mention reference against `pii`, the layer of the same
    /// run.
    pub fn check_against(&self, pii: &Pii) -> Result<(), String> {
        for (i, d) in self.disposition.iter().enumerate() {
            if let Some(m) = d.mention()
                && m.get() >= pii.len()
            {
                return Err(format!("pii candidate {i} refers to mention {} of {} mentions", m.get(), pii.len()));
            }
        }
        Ok(())
    }
}

impl Layer for PiiCandidates {
    const ID: &'static str = "turbo:pii-candidates";
    const OVERLAP: Overlap = Overlap::Any;
    positional!(PiiCandidates);

    /// The `turbo:pii` layer of the same run, which kept, nested and
    /// repeated candidates point into; the document bounds every
    /// reference and binds the instance.
    fn indexes(&self) -> Vec<(KeyId, usize)> {
        let bound = self.disposition.iter().filter_map(|d| d.mention()).map(|m| m.get() + 1).max().unwrap_or(0);
        vec![(Key::<Pii>::DEFAULT.id(), bound)]
    }

    /// Label spans lie in the view text, and every mention reference lands
    /// in the `turbo:pii` instance the document bound this layer to.
    fn check_document(&self, doc: &Document, on: &[KeyId]) -> Result<(), String> {
        self.evidence.check_text(doc.text(self.spans.view()), "pii candidate")?;
        let key = on.iter().find(|k| k.ty == TypeId::of::<Pii>()).ok_or("pii candidates need their pii layer")?;
        let pii = doc.require(&Key::<Pii>::named(key.name)).map_err(|e| e.to_string())?;
        if pii.spans.view() != self.spans.view() {
            return Err(format!(
                "pii candidates over view {} but their pii layer over view {}",
                self.spans.view().0,
                pii.spans.view().0
            ));
        }
        self.check_against(pii)
    }

    fn content_hash(&self) -> Option<u64> {
        let mut h = Fnv1a::new();
        h.usize(self.kind.len()).usize(self.custom_kinds.len());
        for name in self.custom_kinds.names() {
            h.str(name);
        }
        self.detectors.fold_hash(&mut h);
        self.evidence.fold_hash(&mut h);
        for ((&k, &d), &disp) in self.kind.iter().zip(&self.detector).zip(&self.disposition) {
            h.u32(k.code()).u16(d.index());
            disp.fold_hash(&mut h);
        }
        for s in &self.score {
            match s {
                None => {
                    h.u8(0);
                }
                Some(s) => {
                    h.u8(1);
                    s.fold_hash(&mut h);
                }
            }
        }
        Some(h.finish())
    }

    fn check(&self) -> Result<(), String> {
        let n = self.spans.len();
        if self.kind.len() != n
            || self.detector.len() != n
            || self.evidence.len() != n
            || self.score.len() != n
            || self.disposition.len() != n
        {
            return Err("every column as long as the spans".into());
        }
        self.spans.check(Self::OVERLAP)?;
        self.evidence.check()?;
        let mut previous = None;
        for (i, c) in self.candidates().enumerate() {
            if c.span.is_empty() {
                return Err(format!("pii candidate {i} is empty at {}", c.span.start));
            }
            self.custom_kinds.check(c.kind).map_err(|e| format!("pii candidate {i}: {e}"))?;
            self.detectors.check(c.detector).map_err(|e| format!("pii candidate {i}: {e}"))?;
            if let Some(s) = c.score {
                s.check().map_err(|e| format!("pii candidate {i}: {e}"))?;
                self.detectors.check(s.model).map_err(|e| format!("pii candidate {i} score model: {e}"))?;
            }
            let key = mention_order(c.span.start, c.span.end, c.kind);
            if previous.is_some_and(|p| p > key) {
                return Err(format!(
                    "pii candidate {i} is out of order: by start, longer first, then by kind priority"
                ));
            }
            previous = Some(key);
            if let PiiDisposition::AllowedByRule { scope, rule } = c.disposition {
                check_owner(self, i, scope, rule)?;
            }
        }
        Ok(())
    }
}

/// An enclosing row names an earlier row a `Global` or `Kind` rule
/// allowed, whose span contains its own; no other row names an owner.
fn check_owner(layer: &PiiCandidates, i: usize, scope: AllowScope, rule: AllowRule) -> Result<(), String> {
    match (scope, rule) {
        (AllowScope::Enclosing, AllowRule::Owner(o)) => {
            let me = layer.get(Ix::new(i as u32)).span;
            let ok = (o as usize) < i
                && {
                    let w = layer.get(Ix::new(o));
                    let allowed = matches!(w.disposition, PiiDisposition::AllowedByRule { scope, .. } if scope != AllowScope::Enclosing);
                    allowed && w.span.start <= me.start && me.end <= w.span.end
                };
            if ok {
                Ok(())
            } else {
                Err(format!("pii candidate {i} names owner {o}, not an earlier allowed row around it"))
            }
        }
        (AllowScope::Enclosing, _) | (_, AllowRule::Owner(_)) => {
            Err(format!("pii candidate {i}: only an enclosing row names an owner row, and it always does"))
        }
        _ => Ok(()),
    }
}
