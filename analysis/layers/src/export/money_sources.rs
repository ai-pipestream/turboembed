use super::*;
use crate::{CountryEvidence, CountryNames, CountryVote, CurrencySource, MoneySources, Undecided};

impl LayerCodec for MoneySources {
    fn export(&self, cx: &ExportCx) -> Result<Vec<u8>, ExportError> {
        let mut w = Writer::new();
        put_spans(&mut w, &self.spans, cx)?;
        for source in &self.source {
            w.str(source.name())?;
        }
        put_f64s(&mut w, &self.confidence)?;
        for &mentions in &self.mentions {
            w.u32(mentions);
        }
        for why in self.undecided.iter() {
            w.str(why.map_or("", Undecided::name))?;
            if let Some(country) = why.and_then(Undecided::country) {
                w.str(country.as_str())?;
            }
        }
        w.str(self.least.name())?;
        Ok(w.finish())
    }

    fn import(data: &[u8], cx: &mut ImportCx, _doc: &Document) -> Result<Self, ExportError> {
        let mut r = Reader::new(data);
        let spans = get_spans(&mut r, cx)?;
        let mut source = Vec::new();
        for _ in 0..spans.len() {
            source.push(get_source(&mut r)?);
        }
        let confidence = get_f64s(&mut r)?;
        want_len(confidence.len(), spans.len(), "confidences")?;
        let mentions = (0..spans.len()).map(|_| r.u32()).collect::<Result<_, _>>()?;
        let undecided = (0..spans.len()).map(|_| get_reason(&mut r)).collect::<Result<_, _>>()?;
        let least = get_source(&mut r)?;
        done(&r, "money sources")?;
        Ok(MoneySources { spans, source, confidence, mentions, undecided, least })
    }
}

pub(super) fn get_source(r: &mut Reader<'_>) -> Result<CurrencySource, ExportError> {
    let name = r.string()?;
    CurrencySource::parse(&name).ok_or_else(|| malformed(format!("an unknown source of a currency {name:?}")))
}

/// The reason of one amount, an empty name for none.
fn get_reason(r: &mut Reader<'_>) -> Result<Option<Undecided>, ExportError> {
    let name = r.string()?;
    if name.is_empty() {
        return Ok(None);
    }
    let country = if name == "other-country" { Some(get_country(r)?) } else { None };
    let why = Undecided::parse(&name, country);
    why.map(Some).ok_or_else(|| malformed(format!("an unknown reason of an open currency {name:?}")))
}

fn get_country(r: &mut Reader<'_>) -> Result<RegionCode, ExportError> {
    RegionCode::parse(&r.string()?).map_err(|e| malformed(e.to_string()))
}

impl LayerCodec for CountryEvidence {
    fn export(&self, _cx: &ExportCx) -> Result<Vec<u8>, ExportError> {
        let mut w = Writer::new();
        w.usize(self.country.len())?;
        for vote in self.votes() {
            w.str(vote.country.as_str())?;
            w.u32(vote.mentions);
            w.u32(vote.words);
        }
        put_f64s(&mut w, &self.share)?;
        w.u8(u8::from(self.dateline.is_some()));
        if let Some(country) = self.dateline {
            w.str(country.as_str())?;
        }
        w.u8(u8::from(self.international_agency));
        w.u8(u8::from(self.foreign_dateline));
        w.usize(self.names.len())?;
        for names in &self.names {
            w.str(names.country.as_str())?;
            w.u32(names.sure);
            w.u32(names.sentences);
            w.u32(names.doubtful);
            w.u32(names.left_out);
        }
        Ok(w.finish())
    }

    fn import(data: &[u8], _cx: &mut ImportCx, _doc: &Document) -> Result<Self, ExportError> {
        let mut r = Reader::new(data);
        let mut evidence = CountryEvidence::default();
        for _ in 0..r.usize()? {
            let (country, mentions, words) = (get_country(&mut r)?, r.u32()?, r.u32()?);
            evidence.push(CountryVote { country, share: 0.0, mentions, words });
        }
        evidence.share = get_f64s(&mut r)?;
        want_len(evidence.share.len(), evidence.country.len(), "shares")?;
        evidence.dateline = match r.u8()? {
            0 => None,
            1 => Some(get_country(&mut r)?),
            tag => return Err(malformed(format!("a dateline tag of {tag}"))),
        };
        let mut flag = |of: &str| match r.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            tag => Err(malformed(format!("{of} tag of {tag}"))),
        };
        evidence.international_agency = flag("an agency")?;
        evidence.foreign_dateline = flag("a foreign dateline")?;
        for _ in 0..r.usize()? {
            let (country, sure) = (get_country(&mut r)?, r.u32()?);
            let (sentences, doubtful, left_out) = (r.u32()?, r.u32()?, r.u32()?);
            evidence.names.push(CountryNames { country, sure, sentences, doubtful, left_out });
        }
        done(&r, "country evidence")?;
        Ok(evidence)
    }
}
