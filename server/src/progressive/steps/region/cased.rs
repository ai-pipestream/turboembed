//! The steps of the document's country on a normalized view: each runs on
//! the text as normalized, with the layers it reads projected there, and
//! what it writes is projected back to the source text.

use std::any::Any;

use turbo_analysis::annotate::{AnchorUse, Step};
use turbo_analysis::{Annotator, Document, Error, Key, KeyId, Layer, View, ViewId};
use turbo_analysis_layers::{Entities, Money, Regions, Tokens};
use turbo_geo::{CountryAnnotator, DocumentRegionAnnotator, GeocodeAnnotator, Geocoder, Locations};
use turbo_numeric::RegionAwareMoneyAnnotator;

use super::super::super::normalize::{check_required_inputs, store_single};

type Run<A, L> = Box<dyn Fn(&A, &Document, &View) -> Result<L, Error> + Send + Sync>;

/// The step of `annotator` on the view `view`.
pub(super) struct CasedStep<A, L> {
    annotator: A,
    view: &'static str,
    /// The layers read beside the view, all of them needed.
    inputs: Vec<KeyId>,
    output: Key<L>,
    run: Run<A, L>,
}

impl CasedStep<CountryAnnotator, Entities> {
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
            inputs: vec![Key::<Tokens>::DEFAULT.id(), places.id()],
            output: Key::named(output),
            run: Box::new(move |annotator, doc, view| {
                let tokens = doc.project_layer(doc.require(&Key::<Tokens>::DEFAULT)?, view.id())?;
                let places = doc.project_layer(doc.require(&places)?, view.id())?;
                let (entities,) = annotator.annotate((view, &tokens, Some(&places)))?;
                doc.project_layer(&entities, ViewId::SOURCE)
            }),
        }
    }
}

impl<G: Geocoder + Send + Sync + 'static> CasedStep<GeocodeAnnotator<G>, Locations> {
    pub(super) fn locations(annotator: GeocodeAnnotator<G>, view: &'static str, entities: &'static str) -> Self {
        let entities = Key::<Entities>::named(entities);
        CasedStep {
            annotator,
            view,
            inputs: vec![entities.id()],
            output: Key::DEFAULT,
            run: Box::new(move |annotator, doc, view| {
                let entities = doc.project_layer(doc.require(&entities)?, view.id())?;
                let (locations,) = annotator.annotate((view, &entities))?;
                doc.project_layer(&locations, ViewId::SOURCE)
            }),
        }
    }
}

impl CasedStep<DocumentRegionAnnotator, Regions> {
    pub(super) fn regions(annotator: DocumentRegionAnnotator, view: &'static str, entities: &'static str) -> Self {
        let entities = Key::<Entities>::named(entities);
        CasedStep {
            annotator,
            view,
            inputs: vec![entities.id(), Key::<Locations>::DEFAULT.id()],
            output: Key::DEFAULT,
            run: Box::new(move |annotator, doc, view| {
                let entities = doc.project_layer(doc.require(&entities)?, view.id())?;
                let locations = doc.project_layer(doc.require(&Key::<Locations>::DEFAULT)?, view.id())?;
                annotator.annotate((view, &entities, &locations)).map(|(regions,)| regions)
            }),
        }
    }
}

impl CasedStep<RegionAwareMoneyAnnotator, Money> {
    pub(super) fn money(annotator: RegionAwareMoneyAnnotator, view: &'static str) -> Self {
        CasedStep {
            annotator,
            view,
            inputs: vec![Key::<Regions>::DEFAULT.id()],
            output: Key::DEFAULT,
            run: Box::new(|annotator, doc, view| {
                let (money,) = annotator.annotate((view, doc.require(&Key::<Regions>::DEFAULT)?))?;
                doc.project_layer(&money, ViewId::SOURCE)
            }),
        }
    }
}

impl<A: Annotator, L: Layer> Step for CasedStep<A, L> {
    fn id(&self) -> &'static str {
        A::ID
    }

    fn version(&self) -> &'static str {
        A::VERSION
    }

    fn reads(&self) -> Vec<KeyId> {
        let view = Key::<View>::named(self.view).id();
        std::iter::once(view).chain(self.inputs.iter().copied()).collect()
    }

    fn required(&self) -> Vec<bool> {
        vec![true; self.inputs.len() + 1]
    }

    fn writes(&self) -> Vec<KeyId> {
        vec![self.output.id()]
    }

    fn anchors(&self) -> Vec<AnchorUse> {
        vec![AnchorUse::None]
    }

    fn config_hash(&self) -> u64 {
        self.annotator.config_hash()
    }

    fn compute(&self, docs: &[Document]) -> Box<dyn Any + Send> {
        let (reads, view) = (self.reads(), Key::<View>::named(self.view));
        let one = |doc: &Document| match check_required_inputs(doc, &reads) {
            Some(why) => Err(Error::Skipped(why)),
            None => (self.run)(&self.annotator, doc, doc.require(&view)?),
        };
        let out: Vec<Option<Result<L, Error>>> = docs.iter().map(|doc| Some(one(doc))).collect();
        Box::new(out)
    }

    fn store(&self, out: Box<dyn Any + Send>, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        store_single(out, self.output, &self.annotator, |_| self.reads(), docs, status);
    }
}
