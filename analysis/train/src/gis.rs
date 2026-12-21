//! `opennlp.tools.ml.maxent.GISTrainer`: generalized iterative scaling,
//! the trainer behind `Algorithm=MAXENT`, computed in the order the JVM
//! computes it. The JVM's `StrictMath` is not reproduced: `exp` and `ln`
//! are the platform's, so a parameter can differ from the JVM's in its
//! last bits.
//!
//! What the port keeps from the Java code, because the numbers depend on
//! it:
//!
//! - `float` where OpenNLP has `float`: the predicate counts are summed in
//!   `f32` (`numTimesEventsSeen * value` as a `float` product), and the
//!   correction constant of real valued events is an `f32` sum of the
//!   event's values, compared and kept as a `double`.
//! - `f64::ln` and `f64::exp` for
//!   the prior, the probabilities, the log likelihood and the update.
//! - The order of every sum: the expectations accumulate event by event
//!   in index order, with the event's count multiplied last
//!   (`dist * value * seen`), the log likelihood and the correct count
//!   accumulate over the events. `Threads` above one computes each
//!   iteration's expectations on that many threads without changing the
//!   order of any sum (see [`threads`]), so every thread count trains the
//!   same model, bit for bit, as one thread.
//! - The stopping rules: training stops early when the log likelihood
//!   falls (OpenNLP logs "Model Diverging"), or when the stop criterion
//!   says so (by default, a rise under `LLThreshold`), tested from the
//!   second iteration on.
//!
//! The values an `OnePassRealValue` index keeps are the values of the
//! event's full context (see [`crate::index`]); the trainer reads them by
//! position as the JVM does, so after a cutoff drop it uses the same wrong
//! values the JVM uses.

use crate::error::{Error, ONE_OUTCOME, Result};
use crate::event::{Event, EventChecksum};
use crate::index::{DataIndex, IndexParams};
use crate::java_string::JavaString;
use crate::monitor::{
    DefaultProgressMonitor, LogLikelihoodThresholdBreached, ProgressMonitor, StopCriteria, TrainingConfiguration,
    TrainingMeasure,
};
use crate::params::{DEFAULT_CUTOFF, DEFAULT_ITERATIONS, Key, TrainerType, TrainingParameters};

mod threads;

/// `GISTrainer`'s smoothing: none (the default), the simple kind that
/// gives every predicate every outcome with `SmoothingObservation` as the
/// observed count of the unseen ones, or the Gaussian prior with sigma.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Smoothing {
    None,
    Simple { observation: f64 },
    Gaussian { sigma: f64 },
}

/// `SmoothingObservation`'s default.
pub const DEFAULT_SMOOTHING_OBSERVATION: f64 = 0.1;
/// `GaussianSmoothingSigma`'s default.
pub const DEFAULT_GAUSSIAN_SIGMA: f64 = 2.0;

/// What `GISTrainer` reads from the training parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GisParams {
    /// `Iterations`, default 100.
    pub iterations: i32,
    /// `Threads`, default 1: the threads each iteration's expectations are
    /// computed on. The trained model does not depend on it.
    pub threads: i32,
    pub smoothing: Smoothing,
}

impl Default for GisParams {
    fn default() -> GisParams {
        GisParams { iterations: DEFAULT_ITERATIONS, threads: 1, smoothing: Smoothing::None }
    }
}

impl GisParams {
    /// `GISTrainer.init` and `doTrain`: `Iterations`, `Threads`,
    /// `Smoothing` with `SmoothingObservation`, `GaussianSmoothing` with
    /// `GaussianSmoothingSigma`. Both smoothings at once is an error, as is
    /// a thread count below one.
    pub fn from_training_parameters(params: &TrainingParameters) -> Result<GisParams> {
        let simple = params.get_bool(Key::SMOOTHING)?.unwrap_or(false);
        let gaussian = params.get_bool(Key::GAUSSIAN_SMOOTHING)?.unwrap_or(false);
        let smoothing = match (simple, gaussian) {
            (true, true) => return Err(Error::BothSmoothings),
            (true, false) => Smoothing::Simple {
                observation: params.get_double(Key::SMOOTHING_OBSERVATION)?.unwrap_or(DEFAULT_SMOOTHING_OBSERVATION),
            },
            (false, true) => Smoothing::Gaussian {
                sigma: params.get_double(Key::GAUSSIAN_SMOOTHING_SIGMA)?.unwrap_or(DEFAULT_GAUSSIAN_SIGMA),
            },
            (false, false) => Smoothing::None,
        };
        let threads = params.get_int(Key::THREADS)?.unwrap_or(1);
        if threads <= 0 {
            return Err(Error::Threads(threads));
        }
        Ok(GisParams { iterations: params.get_int(Key::ITERATIONS)?.unwrap_or(DEFAULT_ITERATIONS), threads, smoothing })
    }
}

/// A trained GIS model: `GISModel`'s data structures. Predicate `p` has
/// the outcome pattern `outcomes[pattern_starts[p]..pattern_starts[p+1]]`
/// and one parameter per pattern entry at the same positions of
/// `parameters`.
#[derive(Debug, Clone, PartialEq)]
pub struct GisModel {
    outcome_labels: Vec<JavaString>,
    pred_labels: Vec<JavaString>,
    pattern_starts: Vec<u32>,
    outcomes: Vec<u32>,
    parameters: Vec<f64>,
}

impl GisModel {
    pub fn outcome_labels(&self) -> &[JavaString] {
        &self.outcome_labels
    }

    /// The predicates in the index's order, which is `pmap`'s order.
    pub fn pred_labels(&self) -> &[JavaString] {
        &self.pred_labels
    }

    pub fn num_predicates(&self) -> usize {
        self.pred_labels.len()
    }

    /// The outcome ids predicate `p` has parameters for (`Context.getOutcomes`).
    pub fn pattern(&self, p: usize) -> &[u32] {
        &self.outcomes[self.pattern_starts[p] as usize..self.pattern_starts[p + 1] as usize]
    }

    /// Predicate `p`'s parameters, one per entry of its pattern
    /// (`Context.getParameters`).
    pub fn parameters(&self, p: usize) -> &[f64] {
        &self.parameters[self.pattern_starts[p] as usize..self.pattern_starts[p + 1] as usize]
    }

    /// Every parameter, predicates in order, each predicate's in pattern
    /// order.
    pub fn all_parameters(&self) -> &[f64] {
        &self.parameters
    }
}

/// What `AbstractEventTrainer.train(ObjectStream<Event>)` adds to the
/// report map that becomes manifest entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrainingReport {
    /// `Training-Eventhash`: the event checksum; absent when the trainer
    /// was given an index rather than events.
    pub event_hash: Option<u32>,
    /// `TrainerType`.
    pub trainer_type: TrainerType,
}

impl TrainingReport {
    /// The manifest entries, as `(key, value)` in the order OpenNLP adds them.
    pub fn manifest_entries(&self) -> Vec<(&'static str, String)> {
        let mut entries = Vec::new();
        if let Some(hash) = self.event_hash {
            entries.push(("Training-Eventhash", hash.to_string()));
        }
        entries.push((Key::TRAINER_TYPE, self.trainer_type.value().to_owned()));
        entries
    }
}

/// `TrainerFactory.getEventTrainer(...).train(events)` for `MAXENT`: the
/// checksum over the events, the indexer named by the parameters with
/// `sort` on and the default cutoff when none is given, then
/// [`train`]. `config` supplies the monitor and the stop criterion; a
/// missing one is the trainer's default.
pub fn train_events(
    events: &[Event],
    params: &TrainingParameters,
    config: &mut TrainingConfiguration,
) -> Result<(GisModel, TrainingReport)> {
    let mut checksum = EventChecksum::new();
    for e in events {
        checksum.update(e);
    }
    // AbstractTrainer.validate, before the indexer runs: Cutoff and
    // Iterations must parse (the indexer reads Cutoff itself).
    params.get_int(Key::ITERATIONS)?;
    let mut indexing = params.clone();
    indexing.put(Key::SORT, true);
    if indexing.get_int(Key::CUTOFF)?.unwrap_or(-1) == -1 {
        indexing.put(Key::CUTOFF, DEFAULT_CUTOFF);
    }
    let index = DataIndex::index(events, &IndexParams::from_training_parameters(&indexing)?)?;
    let model = train(&index, params, config)?;
    Ok((model, TrainingReport { event_hash: Some(checksum.value()), trainer_type: TrainerType::Event }))
}

/// `AbstractEventTrainer.train(DataIndexer)` for `MAXENT`: refuses an
/// index with one outcome, then trains with [`GisParams`] read from the
/// parameters and the stop criterion's threshold from them too.
pub fn train(index: &DataIndex, params: &TrainingParameters, config: &mut TrainingConfiguration) -> Result<GisModel> {
    if index.outcome_labels().len() <= 1 {
        return Err(Error::InsufficientTrainingData(ONE_OUTCOME));
    }
    let gis = GisParams::from_training_parameters(params)?;
    let default_stop = LogLikelihoodThresholdBreached::from_parameters(params)?;
    train_model(index, &gis, config, &default_stop, &mut |_, _| {})
}

/// `GISTrainer.trainModel(iterations, indexer, threads)`: trains without
/// the outcome check, with `default_stop` where `config` has no criterion
/// and the default monitor where it has none. After every iteration,
/// `observe` is given the iteration number and every parameter (the layout
/// of [`GisModel::all_parameters`]). A thread count under one is refused
/// as `trainModel` refuses it (`IllegalArgumentException`,
/// [`Error::Threads`]).
pub fn train_model(
    index: &DataIndex,
    params: &GisParams,
    config: &mut TrainingConfiguration,
    default_stop: &dyn StopCriteria,
    observe: &mut dyn FnMut(i32, &[f64]),
) -> Result<GisModel> {
    if params.threads <= 0 {
        return Err(Error::Threads(params.threads));
    }
    // "Incorporating indexed data": the first read of values[ei][ci].
    index.check_values()?;
    let mut default_monitor = DefaultProgressMonitor::new();
    let monitor: &mut dyn ProgressMonitor = config.monitor.as_deref_mut().unwrap_or(&mut default_monitor);
    let stop: &dyn StopCriteria = config.stop.as_deref().unwrap_or(default_stop);
    let mut trainer = Trainer::new(index, params);
    trainer.find_parameters(params.iterations, monitor, stop, observe)?;
    Ok(GisModel {
        outcome_labels: index.outcome_labels().to_vec(),
        pred_labels: index.pred_labels().to_vec(),
        pattern_starts: trainer.pattern_starts,
        outcomes: trainer.outcomes,
        parameters: trainer.params,
    })
}

/// The trainer's state between iterations: the per predicate arrays
/// `params`, `observedExpects` and `modelExpects` share one layout, that
/// of [`GisModel`].
struct Trainer<'i> {
    index: &'i DataIndex,
    num_outcomes: usize,
    threads: usize,
    smoothing: Smoothing,
    correction_constant: f64,
    pattern_starts: Vec<u32>,
    outcomes: Vec<u32>,
    params: Vec<f64>,
    /// The observed expectations: with the Gaussian prior the counts, and
    /// otherwise their logarithms, which is all the update reads of them.
    observed: Vec<f64>,
    /// The model expectations, as long as `params`.
    expects: Vec<f64>,
    /// `UniformPrior`'s log prior: `StrictMath.log(1.0 / numOutcomes)`.
    log_prior: f64,
    /// Where each predicate occurs, made by the first pass on several
    /// threads.
    occurrences: std::sync::OnceLock<threads::Occurrences>,
}

/// An iteration's pass over the events: the log likelihood, the events
/// counted (each as often as it was seen) and how many of those the
/// model's best outcome got right.
struct Chunk {
    log_likelihood: f64,
    events: i32,
    correct: i32,
}

/// An event's terms added to one predicate's expectations: the
/// probability of each of the predicate's `outcomes`, times the
/// predicate's value in the event when it has one, times the event's
/// count. A predicate with every outcome has them in order, so its
/// expectations line up with `dist`.
#[inline(always)]
fn add_expectations(expects: &mut [f64], outcomes: &[u32], dist: &[f64], value: Option<f64>, seen: f64) {
    if expects.len() == dist.len() {
        match value {
            Some(v) => expects.iter_mut().zip(dist).for_each(|(e, &d)| *e += d * v * seen),
            None => expects.iter_mut().zip(dist).for_each(|(e, &d)| *e += d * seen),
        }
    } else {
        match value {
            Some(v) => expects.iter_mut().zip(outcomes).for_each(|(e, &oi)| *e += dist[oi as usize] * v * seen),
            None => expects.iter_mut().zip(outcomes).for_each(|(e, &oi)| *e += dist[oi as usize] * seen),
        }
    }
}

impl<'i> Trainer<'i> {
    fn new(index: &'i DataIndex, params: &GisParams) -> Trainer<'i> {
        let num_outcomes = index.outcome_labels().len();
        let num_preds = index.pred_labels().len();
        let n = index.num_unique_events();

        // The correction constant: the longest context, or for real valued
        // events the largest float sum of an event's values.
        let mut correction_constant = 0.0f64;
        for ei in 0..n {
            let len = match index.values(ei) {
                None => index.context(ei).len() as f64,
                Some(v) => f64::from(v[1..].iter().fold(v[0], |acc, &x| acc + x)),
            };
            if len > correction_constant {
                correction_constant = len;
            }
        }

        // predCount[pred][outcome], a float.
        let mut pred_count = vec![0.0f32; num_preds * num_outcomes];
        for ei in 0..n {
            let outcome = index.outcome(ei) as usize;
            let seen = index.seen(ei) as f32;
            let values = index.values(ei);
            for (j, &p) in index.context(ei).iter().enumerate() {
                pred_count[p as usize * num_outcomes + outcome] += values.map_or(seen, |v| seen * v[j]);
            }
        }

        // The outcome patterns, and the observed expectations.
        let mut pattern_starts = Vec::with_capacity(num_preds + 1);
        let mut outcomes = Vec::new();
        let mut observed = Vec::new();
        for p in 0..num_preds {
            pattern_starts.push(outcomes.len() as u32);
            let counts = &pred_count[p * num_outcomes..(p + 1) * num_outcomes];
            for (oi, &count) in counts.iter().enumerate() {
                if count > 0.0 {
                    outcomes.push(oi as u32);
                    observed.push(f64::from(count));
                } else if let Smoothing::Simple { observation } = params.smoothing {
                    outcomes.push(oi as u32);
                    observed.push(observation);
                }
            }
        }
        pattern_starts.push(outcomes.len() as u32);
        if !matches!(params.smoothing, Smoothing::Gaussian { .. }) {
            for o in observed.iter_mut() {
                *o = o.ln();
            }
        }
        // Checked by train_model, as trainModel checks it. The model does
        // not depend on the count, so it is bounded by the processors and
        // the events.
        let threads = crate::threads::bounded(params.threads as usize, index.num_unique_events());
        Trainer {
            index,
            num_outcomes,
            threads,
            smoothing: params.smoothing,
            correction_constant,
            params: vec![0.0; outcomes.len()],
            expects: vec![0.0; outcomes.len()],
            pattern_starts,
            outcomes,
            observed,
            log_prior: (1.0 / num_outcomes as f64).ln(),
            occurrences: std::sync::OnceLock::new(),
        }
    }

    #[inline]
    fn pattern_range(&self, p: u32) -> std::ops::Range<usize> {
        self.pattern_starts[p as usize] as usize..self.pattern_starts[p as usize + 1] as usize
    }

    /// Predicate `p`'s parameters times `value` added to its outcomes'
    /// entries of `sums`. A predicate with every outcome has them in
    /// order, so its parameters line up with `sums`.
    #[inline(always)]
    fn add_parameters(&self, p: u32, value: f64, sums: &mut [f64]) {
        let range = self.pattern_range(p);
        if range.len() == sums.len() {
            for (sum, param) in sums.iter_mut().zip(&self.params[range]) {
                *sum += param * value;
            }
        } else {
            for (oid, param) in self.outcomes[range.clone()].iter().zip(&self.params[range]) {
                sums[*oid as usize] += param * value;
            }
        }
    }

    /// `findParameters`.
    fn find_parameters(
        &mut self,
        iterations: i32,
        monitor: &mut dyn ProgressMonitor,
        stop: &dyn StopCriteria,
        observe: &mut dyn FnMut(i32, &[f64]),
    ) -> Result<()> {
        let mut prev_ll = 0.0;
        for i in 1..=iterations {
            let curr_ll = self.next_iteration(i, monitor)?;
            observe(i, &self.params);
            if i > 1 {
                if prev_ll > curr_ll {
                    // OpenNLP logs "Model Diverging: loglikelihood decreased".
                    break;
                }
                if stop.test(curr_ll - prev_ll) {
                    monitor.finished_training(iterations, Some(stop));
                    break;
                }
            }
            prev_ll = curr_ll;
        }
        if !monitor.is_training_finished() {
            monitor.finished_training(iterations, None);
        }
        monitor.display(true);
        Ok(())
    }

    /// The single threaded pass over every event into the expectations.
    /// `dist` is a parameter rather than a local so that the compiler
    /// knows the expectation writes never touch it.
    #[inline]
    fn pass(&mut self, dist: &mut [f64]) -> Chunk {
        let index = self.index;
        let mut out = Chunk { log_likelihood: 0.0, events: 0, correct: 0 };
        for ei in 0..index.num_unique_events() {
            let context = index.context(ei);
            let values = index.values(ei);
            // UniformPrior.logPrior, then GISModel.eval: sumFeatures and the
            // normalized exponentials.
            dist.fill(self.log_prior);
            for (ci, &p) in context.iter().enumerate() {
                let value = values.map_or(1.0, |v| f64::from(v[ci]));
                self.add_parameters(p, value, dist);
            }
            let mut normal = 0.0;
            for d in dist.iter_mut() {
                *d = d.exp();
                normal += *d;
            }
            for d in dist.iter_mut() {
                *d /= normal;
            }
            let seen = index.seen(ei);
            let seen_f = f64::from(seen);
            for (j, &p) in context.iter().enumerate() {
                let range = self.pattern_range(p);
                let expects = &mut self.expects[range.clone()];
                add_expectations(expects, &self.outcomes[range], dist, values.map(|v| f64::from(v[j])), seen_f);
            }
            let outcome = index.outcome(ei) as usize;
            out.log_likelihood += dist[outcome].ln() * seen_f;
            out.events += seen as i32;
            // ArrayMath.argmax: the first of the largest.
            let mut max = 0;
            for (i, &d) in dist.iter().enumerate().skip(1) {
                if dist[max] < d {
                    max = i;
                }
            }
            if max == outcome {
                out.correct += seen as i32;
            }
        }
        out
    }

    /// `GISModel.eval` of event `ei` under the current parameters into
    /// `dist` (the normalized probabilities), with the event's log
    /// likelihood term, its count and whether the best outcome is right.
    #[inline(always)]
    fn eval(&self, ei: usize, dist: &mut [f64]) -> (f64, i32, bool) {
        let index = self.index;
        let context = index.context(ei);
        let values = index.values(ei);
        // UniformPrior.logPrior, then sumFeatures and the normalized
        // exponentials.
        dist.fill(self.log_prior);
        for (ci, &p) in context.iter().enumerate() {
            let value = values.map_or(1.0, |v| f64::from(v[ci]));
            self.add_parameters(p, value, dist);
        }
        let mut normal = 0.0;
        for d in dist.iter_mut() {
            *d = d.exp();
            normal += *d;
        }
        for d in dist.iter_mut() {
            *d /= normal;
        }
        let seen = index.seen(ei);
        let outcome = index.outcome(ei) as usize;
        // ArrayMath.argmax: the first of the largest.
        let mut max = 0;
        for (i, &d) in dist.iter().enumerate().skip(1) {
            if dist[max] < d {
                max = i;
            }
        }
        (dist[outcome].ln() * f64::from(seen), seen as i32, max == outcome)
    }

    /// `nextIteration`: the expectations under the current parameters,
    /// then the parameter update; returns the log likelihood, or the error
    /// of a worker thread the OS could not start.
    fn next_iteration(&mut self, iteration: i32, monitor: &mut dyn ProgressMonitor) -> Result<f64> {
        let Chunk { log_likelihood, events, correct } = if self.threads == 1 {
            self.pass(&mut vec![0.0; self.num_outcomes])
        } else {
            let mut expects = std::mem::take(&mut self.expects);
            let out = self.expectations_on_threads(&mut expects);
            self.expects = expects;
            out?
        };
        if self.threads == 1 {
            update(self.smoothing, self.correction_constant, &mut self.params, &mut self.expects, &self.observed);
        } else {
            self.update_on_threads()?;
        }
        monitor.finished_iteration(iteration, correct, events, TrainingMeasure::LogLikelihood, log_likelihood);
        Ok(log_likelihood)
    }
}

/// The end of `nextIteration` for a run of parameters: each moves by its
/// update and its expectation returns to zero. `observed` holds what
/// the trainer's `observed` holds for them.
fn update(smoothing: Smoothing, constant: f64, params: &mut [f64], expects: &mut [f64], observed: &[f64]) {
    match smoothing {
        Smoothing::Gaussian { sigma } => {
            for ((param, expect), &observed) in params.iter_mut().zip(expects.iter_mut()).zip(observed) {
                *param += gaussian_update(*param, *expect, observed, constant, sigma);
                *expect = 0.0;
            }
        }
        // OpenNLP logs "Model expects == 0" when the model expectation
        // is zero and divides anyway.
        _ => {
            for ((param, expect), &log_observed) in params.iter_mut().zip(expects.iter_mut()).zip(observed) {
                *param += (log_observed - expect.ln()) / constant;
                *expect = 0.0;
            }
        }
    }
}

/// `gaussianUpdate`: Newton's method on the penalized update, at most
/// fifty steps.
fn gaussian_update(param: f64, model_value: f64, observed_value: f64, correction_constant: f64, sigma: f64) -> f64 {
    let mut x0 = 0.0;
    for _ in 0..50 {
        let tmp = model_value * (correction_constant * x0).exp();
        let f = tmp + (param + x0) / sigma - observed_value;
        let fp = tmp * correction_constant + 1.0 / sigma;
        if fp == 0.0 {
            break;
        }
        let x = x0 - f / fp;
        if (x - x0).abs() < 0.000001 {
            x0 = x;
            break;
        }
        x0 = x;
    }
    x0
}
