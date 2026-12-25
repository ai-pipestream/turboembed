//! The steps of the document's country on a normalized view: each runs on
//! the text as normalized, with the layers it reads projected there, and
//! what it writes is projected back to the source text.

use std::any::Any;

use turbo_analysis::annotate::{AnchorUse, Step};
use turbo_analysis::{Annotator, Document, Error, Key, KeyId, Layer, View, ViewId};
use turbo_analysis_layers::{CountryEvidence, Entities, Money, MoneySources, Regions, Tokens};
use turbo_geo::{CountryAnnotator, DocumentCountryAnnotator, GeocodeAnnotator, Geocoder, Locations};
use turbo_numeric::DocumentMoneyAnnotator;

use super::super::super::normalize::{check_required_inputs, store_single};

type Run<A, W> = Box<dyn Fn(&A, &Document, &View) -> Result<W, Error> + Send + Sync>;

/// The layers a step writes, one or two of them.
pub(super) trait Written: Sized + Send + 'static {
    type Keys: Copy + Send + Sync + 'static;

    fn ids(keys: Self::Keys) -> Vec<KeyId>;

    fn store<A: Annotator>(
        out: Vec<Result<Self, Error>>,
        keys: Self::Keys,
        annotator: &A,
        reads: &dyn Fn(&Document) -> Vec<KeyId>,
        docs: &mut [Document],
        status: &mut [Result<(), Error>],
    );
}

impl<L: Layer> Written for (L,) {
    type Keys = Key<L>;

    fn ids(key: Key<L>) -> Vec<KeyId> {
        vec![key.id()]
    }

    fn store<A: Annotator>(
        out: Vec<Result<Self, Error>>,
        key: Key<L>,
        annotator: &A,
        reads: &dyn Fn(&Document) -> Vec<KeyId>,
        docs: &mut [Document],
        status: &mut [Result<(), Error>],
    ) {
        let out: Vec<Option<Result<L, Error>>> = out.into_iter().map(|r| Some(r.map(|(layer,)| layer))).collect();
        store_single(Box::new(out), key, annotator, reads, docs, status);
    }
}

impl<L: Layer, M: Layer> Written for (L, M) {
    type Keys = (Key<L>, Key<M>);

    fn ids((one, two): Self::Keys) -> Vec<KeyId> {
        vec![one.id(), two.id()]
    }

    fn store<A: Annotator>(
        out: Vec<Result<Self, Error>>,
        (one, two): Self::Keys,
        annotator: &A,
        reads: &dyn Fn(&Document) -> Vec<KeyId>,
        docs: &mut [Document],
        status: &mut [Result<(), Error>],
    ) {
        let split = out.into_iter().map(|r| match r {
            Ok((l, m)) => (Ok((l,)), Ok((m,))),
            Err(e) => (Err(e.clone()), Err(e)),
        });
        let (first, second): (Vec<_>, Vec<_>) = split.unzip();
        <(L,)>::store(first, one, annotator, reads, docs, status);
        <(M,)>::store(second, two, annotator, reads, docs, status);
    }
}

/// The step of `annotator` on the view `view`.
pub(super) struct CasedStep<A, W: Written> {
    annotator: A,
    view: &'static str,
    /// The layers read beside the view, each with whether it is needed.
    inputs: Vec<(KeyId, bool)>,
    outputs: W::Keys,
    run: Run<A, W>,
}

impl CasedStep<CountryAnnotator, (Entities,)> {
    /// The country names of the text with the entities of `places`, into
    /// the instance `output`.
    pub(super) fn countries(
        annotator: CountryAnnotator,
        view: &'static str,
        places: &'static str,
        output: &'static str,
    ) -> Self {
        let places = Key::<Entities>::named(places);
        CasedStep {
            annotator,
            view,
            inputs: vec![(Key::<Tokens>::DEFAULT.id(), true), (places.id(), true)],
            outputs: Key::named(output),
            run: Box::new(move |annotator, doc, view| {
                let tokens = doc.project_layer(doc.require(&Key::<Tokens>::DEFAULT)?, view.id())?;
                let places = doc.project_layer(doc.require(&places)?, view.id())?;
                let (entities,) = annotator.annotate((view, &tokens, Some(&places)))?;
                Ok((doc.project_layer(&entities, ViewId::SOURCE)?,))
            }),
        }
    }
}

impl<G: Geocoder + Send + Sync + 'static> CasedStep<GeocodeAnnotator<G>, (Locations,)> {
    pub(super) fn locations(annotator: GeocodeAnnotator<G>, view: &'static str, entities: &'static str) -> Self {
        let entities = Key::<Entities>::named(entities);
        CasedStep {
            annotator,
            view,
            inputs: vec![(entities.id(), true)],
            outputs: Key::DEFAULT,
            run: Box::new(move |annotator, doc, view| {
                let entities = doc.project_layer(doc.require(&entities)?, view.id())?;
                let (locations,) = annotator.annotate((view, &entities))?;
                Ok((doc.project_layer(&locations, ViewId::SOURCE)?,))
            }),
        }
    }
}

impl CasedStep<DocumentCountryAnnotator, (Regions, CountryEvidence)> {
    pub(super) fn country(annotator: DocumentCountryAnnotator, view: &'static str, entities: &'static str) -> Self {
        let entities = Key::<Entities>::named(entities);
        CasedStep {
            annotator,
            view,
            inputs: vec![(entities.id(), true), (Key::<Locations>::DEFAULT.id(), true)],
            outputs: (Key::DEFAULT, Key::DEFAULT),
            run: Box::new(move |annotator, doc, view| {
                let entities = doc.project_layer(doc.require(&entities)?, view.id())?;
                let locations = doc.project_layer(doc.require(&Key::<Locations>::DEFAULT)?, view.id())?;
                annotator.annotate((view, &entities, &locations))
            }),
        }
    }
}

impl CasedStep<DocumentMoneyAnnotator, (Money, MoneySources)> {
    pub(super) fn money(annotator: DocumentMoneyAnnotator, view: &'static str) -> Self {
        CasedStep {
            annotator,
            view,
            inputs: vec![(Key::<CountryEvidence>::DEFAULT.id(), false)],
            outputs: (Key::DEFAULT, Key::DEFAULT),
            run: Box::new(|annotator, doc, view| {
                let (money, sources) = annotator.annotate((view, doc.get::<CountryEvidence>()))?;
                Ok((doc.project_layer(&money, ViewId::SOURCE)?, doc.project_layer(&sources, ViewId::SOURCE)?))
            }),
        }
    }
}

impl<A: Annotator, W: Written> Step for CasedStep<A, W> {
    fn id(&self) -> &'static str {
        A::ID
    }

    fn version(&self) -> &'static str {
        A::VERSION
    }

    fn reads(&self) -> Vec<KeyId> {
        let view = Key::<View>::named(self.view).id();
        std::iter::once(view).chain(self.inputs.iter().map(|&(key, _)| key)).collect()
    }

    fn required(&self) -> Vec<bool> {
        std::iter::once(true).chain(self.inputs.iter().map(|&(_, needed)| needed)).collect()
    }

    fn writes(&self) -> Vec<KeyId> {
        W::ids(self.outputs)
    }

    fn anchors(&self) -> Vec<AnchorUse> {
        vec![AnchorUse::None; self.writes().len()]
    }

    fn config_hash(&self) -> u64 {
        self.annotator.config_hash()
    }

    fn compute(&self, docs: &[Document]) -> Box<dyn Any + Send> {
        let view = Key::<View>::named(self.view);
        let needed: Vec<KeyId> =
            self.reads().into_iter().zip(self.required()).filter(|&(_, needed)| needed).map(|(key, _)| key).collect();
        let one = |doc: &Document| match check_required_inputs(doc, &needed) {
            Some(why) => Err(Error::Skipped(why)),
            None => (self.run)(&self.annotator, doc, doc.require(&view)?),
        };
        let out: Vec<Result<W, Error>> = docs.iter().map(one).collect();
        Box::new(out)
    }

    fn store(&self, out: Box<dyn Any + Send>, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        let out = *out.downcast::<Vec<Result<W, Error>>>().expect("the output of this step");
        let there = |doc: &Document| -> Vec<KeyId> {
            let keys = self.reads().into_iter().zip(self.required());
            keys.filter(|&(key, needed)| needed || doc.present(key)).map(|(key, _)| key).collect()
        };
        W::store(out, self.outputs, &self.annotator, &there, docs, status);
    }
}
