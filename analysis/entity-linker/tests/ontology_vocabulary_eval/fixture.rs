//! Seed SKOS concept scheme (12 concepts across 4 top branches), 8 held-out
//! gold concepts, 4 held-out `altLabel`s on seed concepts, and 24-document
//! domain corpus for hold-out vocabulary capture evaluation.

pub const SCHEME_ID: &str = "https://purl.org/open-energy/skos#Scheme";

/// Seed SKOS Turtle scheme: 12 concepts across 4 branches (`SolarSystem`,
/// `EnergyStorage`, `ElectricalGrid`, `Sensor`), with 8 concepts and 4 seed
/// `skos:altLabel`s held out.
pub const SEED_SCHEME_TTL: &str = r#"
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix sosa: <http://www.w3.org/ns/sosa/> .
@prefix oeo: <https://purl.org/open-energy/skos#> .

oeo:Scheme a skos:ConceptScheme ;
    skos:prefLabel "Open Clean Energy and Grid Telemetry Scheme"@en .

oeo:SolarSystem a skos:Concept ;
    skos:inScheme oeo:Scheme ;
    skos:prefLabel "Solar power system"@en ;
    skos:definition "Photovoltaic solar electricity generation plant."@en .

oeo:PvModule a skos:Concept ;
    skos:inScheme oeo:Scheme ;
    skos:broader oeo:SolarSystem ;
    skos:prefLabel "Photovoltaic module"@en ;
    skos:definition "Framed assembly of solar cells generating direct current electric power."@en .

oeo:SolarInverter a skos:Concept ;
    skos:inScheme oeo:Scheme ;
    skos:broader oeo:SolarSystem ;
    skos:prefLabel "Solar inverter"@en ;
    skos:definition "Power electronic converter turning direct current solar output into alternating current grid power."@en .

oeo:EnergyStorage a skos:Concept ;
    skos:inScheme oeo:Scheme ;
    skos:prefLabel "Energy storage system"@en ;
    skos:definition "Grid-connected installation storing energy for later dispatch."@en .

oeo:BatteryStorage a skos:Concept ;
    skos:inScheme oeo:Scheme ;
    skos:broader oeo:EnergyStorage ;
    skos:prefLabel "Battery energy storage"@en ;
    skos:definition "Stationary rechargeable electrochemical battery bank for grid balancing."@en .

oeo:ThermalStorage a skos:Concept ;
    skos:inScheme oeo:Scheme ;
    skos:broader oeo:EnergyStorage ;
    skos:prefLabel "Thermal energy storage"@en ;
    skos:definition "Insulated molten-salt or sensible-heat reservoir storing thermal energy."@en .

oeo:ElectricalGrid a skos:Concept ;
    skos:inScheme oeo:Scheme ;
    skos:prefLabel "Electrical grid"@en ;
    skos:altLabel "Power grid"@en ;
    skos:definition "High-voltage power transmission and distribution network."@en .

oeo:PowerTransformer a skos:Concept ;
    skos:inScheme oeo:Scheme ;
    skos:broader oeo:ElectricalGrid ;
    skos:prefLabel "Power transformer"@en ;
    skos:definition "Electromagnetic voltage transformation apparatus in substations."@en .

oeo:ProtectionRelay a skos:Concept ;
    skos:inScheme oeo:Scheme ;
    skos:broader oeo:ElectricalGrid ;
    skos:prefLabel "Protection relay"@en ;
    skos:definition "Substation protection device detecting fault currents and tripping breakers."@en .

sosa:Sensor a skos:Concept ;
    skos:inScheme oeo:Scheme ;
    skos:prefLabel "Telemetry sensor"@en ;
    skos:altLabel "Transducer"@en ;
    skos:definition "Instrument measuring physical properties to produce telemetry observations."@en .

oeo:IrradianceSensor a skos:Concept ;
    skos:inScheme oeo:Scheme ;
    skos:broader sosa:Sensor ;
    skos:prefLabel "Irradiance sensor"@en ;
    skos:definition "Optical radiometer measuring incident solar irradiance on an array plane."@en .

oeo:ScadaSystem a skos:Concept ;
    skos:inScheme oeo:Scheme ;
    skos:related sosa:Sensor ;
    skos:prefLabel "SCADA system"@en ;
    skos:altLabel "SCADA"@en ;
    skos:definition "Supervisory control and real-time telemetry data acquisition software."@en .
"#;

/// Gold held-out concept specification.
pub struct HeldOutConcept {
    pub pref_label: &'static str,
    pub alt_labels: &'static [&'static str],
    pub expected_broader_iri: &'static str,
}

/// 8 held-out concepts removed from the full 20-concept SKOS scheme.
pub const HELD_OUT_CONCEPTS: &[HeldOutConcept] = &[
    HeldOutConcept {
        pref_label: "string inverter",
        alt_labels: &["string inverters"],
        expected_broader_iri: "https://purl.org/open-energy/skos#SolarInverter",
    },
    HeldOutConcept {
        pref_label: "microinverter",
        alt_labels: &["microinverters"],
        expected_broader_iri: "https://purl.org/open-energy/skos#SolarInverter",
    },
    HeldOutConcept {
        pref_label: "bifacial photovoltaic module",
        alt_labels: &["bifacial photovoltaic modules"],
        expected_broader_iri: "https://purl.org/open-energy/skos#PvModule",
    },
    HeldOutConcept {
        pref_label: "battery management system",
        alt_labels: &["BMS"],
        expected_broader_iri: "https://purl.org/open-energy/skos#BatteryStorage",
    },
    HeldOutConcept {
        pref_label: "vanadium redox flow battery",
        alt_labels: &["VRFB"],
        expected_broader_iri: "https://purl.org/open-energy/skos#EnergyStorage",
    },
    HeldOutConcept {
        pref_label: "circuit breaker",
        alt_labels: &["circuit breakers"],
        expected_broader_iri: "https://purl.org/open-energy/skos#ElectricalGrid",
    },
    HeldOutConcept {
        pref_label: "phasor measurement unit",
        alt_labels: &["synchrophasor", "PMU"],
        expected_broader_iri: "http://www.w3.org/ns/sosa/Sensor",
    },
    HeldOutConcept {
        pref_label: "maximum power point tracking",
        alt_labels: &["MPPT"],
        expected_broader_iri: "https://purl.org/open-energy/skos#SolarInverter",
    },
];

/// 4 held-out `skos:altLabel`s belonging to existing seed concepts.
pub const HELD_OUT_SEED_ALT_LABELS: &[(&str, &str)] = &[
    ("https://purl.org/open-energy/skos#PvModule", "solar panel"),
    ("https://purl.org/open-energy/skos#BatteryStorage", "BESS"),
    ("https://purl.org/open-energy/skos#ProtectionRelay", "protective relay"),
    ("https://purl.org/open-energy/skos#IrradianceSensor", "pyranometer"),
];

pub type EntitySpec = (&'static str, &'static str, Option<(&'static str, f64)>);

pub struct CorpusDocSpec {
    pub doc_id: &'static str,
    pub date_iso: &'static str,
    pub category: &'static str,
    pub text: &'static str,
    /// `(surface, ner_kind, optional_seed_kb_link)`
    pub entities: &'static [EntitySpec],
    /// `(surface, singular_lemma)`
    pub plural_nouns: &'static [(&'static str, &'static str)],
    /// Copula `(subject_np, predicate_np)` for `"X is a Y"` dependency arcs
    pub copulas: &'static [(&'static str, &'static str)],
    /// Apposition `(head_np, appos_np)`
    pub appositions: &'static [(&'static str, &'static str)],
    /// Abbreviation `(long_form, short_form)`
    pub abbreviations: &'static [(&'static str, &'static str)],
    /// Coref chain `[mention_a, mention_b]`
    pub coref_pairs: &'static [(&'static str, &'static str)],
    /// Relation `(subj_entity_surface, rel_kind, obj_entity_surface)`
    pub relations: &'static [(&'static str, &'static str, &'static str)],
}

pub const CORPUS_DOCS: &[CorpusDocSpec] = &[
    CorpusDocSpec {
        doc_id: "energy-01",
        date_iso: "2026-02-01",
        category: "solar-engineering",
        text: "A string inverter is a solar inverter converting series DC strings into balanced three-phase AC output.",
        entities: &[
            ("string inverter", "INVERTER", None),
            ("solar inverter", "INVERTER", Some(("https://purl.org/open-energy/skos#SolarInverter", 0.96))),
        ],
        plural_nouns: &[],
        copulas: &[("string inverter", "solar inverter")],
        appositions: &[],
        abbreviations: &[],
        coref_pairs: &[],
        relations: &[],
    },
    CorpusDocSpec {
        doc_id: "energy-02",
        date_iso: "2026-02-03",
        category: "solar-engineering",
        text: "Commercial rooftop arrays deploy string inverters beside each solar panel to simplify field maintenance.",
        entities: &[
            ("string inverters", "INVERTER", None),
            ("solar panel", "EQUIPMENT", Some(("https://purl.org/open-energy/skos#PvModule", 0.89))),
        ],
        plural_nouns: &[("string inverters", "string inverter")],
        copulas: &[],
        appositions: &[],
        abbreviations: &[],
        coref_pairs: &[],
        relations: &[],
    },
    CorpusDocSpec {
        doc_id: "energy-03",
        date_iso: "2026-02-05",
        category: "solar-engineering",
        text: "Each string inverter regulates array voltage across photovoltaic module strings under cloud transients.",
        entities: &[
            ("string inverter", "INVERTER", None),
            ("photovoltaic module", "EQUIPMENT", Some(("https://purl.org/open-energy/skos#PvModule", 0.97))),
        ],
        plural_nouns: &[],
        copulas: &[],
        appositions: &[],
        abbreviations: &[],
        coref_pairs: &[],
        relations: &[("string inverter", "regulates", "photovoltaic module")],
    },
    CorpusDocSpec {
        doc_id: "energy-04",
        date_iso: "2026-02-08",
        category: "solar-engineering",
        text: "A microinverter is a solar inverter mounted behind an individual solar panel for module-level conversion.",
        entities: &[
            ("microinverter", "INVERTER", None),
            ("solar inverter", "INVERTER", Some(("https://purl.org/open-energy/skos#SolarInverter", 0.96))),
            ("solar panel", "EQUIPMENT", Some(("https://purl.org/open-energy/skos#PvModule", 0.91))),
        ],
        plural_nouns: &[],
        copulas: &[("microinverter", "solar inverter")],
        appositions: &[],
        abbreviations: &[],
        coref_pairs: &[],
        relations: &[],
    },
    CorpusDocSpec {
        doc_id: "energy-05",
        date_iso: "2026-02-10",
        category: "solar-engineering",
        text: "Residential canopies install microinverters to isolate partial shading losses across roof planes.",
        entities: &[("microinverters", "INVERTER", None)],
        plural_nouns: &[("microinverters", "microinverter")],
        copulas: &[],
        appositions: &[],
        abbreviations: &[],
        coref_pairs: &[],
        relations: &[],
    },
    CorpusDocSpec {
        doc_id: "energy-06",
        date_iso: "2026-02-12",
        category: "solar-engineering",
        text: "A bifacial photovoltaic module captures reflected albedo light on its rear glass cell surface.",
        entities: &[("bifacial photovoltaic module", "EQUIPMENT", None)],
        plural_nouns: &[],
        copulas: &[],
        appositions: &[],
        abbreviations: &[],
        coref_pairs: &[],
        relations: &[],
    },
    CorpusDocSpec {
        doc_id: "energy-07",
        date_iso: "2026-02-14",
        category: "solar-engineering",
        text: "Desert trackers pair bifacial photovoltaic modules with high-albedo crushed gravel ground cover.",
        entities: &[("bifacial photovoltaic modules", "EQUIPMENT", None)],
        plural_nouns: &[("bifacial photovoltaic modules", "bifacial photovoltaic module")],
        copulas: &[],
        appositions: &[],
        abbreviations: &[],
        coref_pairs: &[],
        relations: &[],
    },
    CorpusDocSpec {
        doc_id: "energy-08",
        date_iso: "2026-02-16",
        category: "energy-storage",
        text: "A battery management system (BMS) monitors cell temperatures and state of charge in battery energy storage.",
        entities: &[
            ("battery management system", "CONTROLLER", None),
            ("battery energy storage", "STORAGE", Some(("https://purl.org/open-energy/skos#BatteryStorage", 0.97))),
        ],
        plural_nouns: &[],
        copulas: &[],
        appositions: &[],
        abbreviations: &[("battery management system", "BMS")],
        coref_pairs: &[("battery management system", "BMS")],
        relations: &[("battery management system", "is_a", "battery energy storage")],
    },
    CorpusDocSpec {
        doc_id: "energy-09",
        date_iso: "2026-02-18",
        category: "energy-storage",
        text: "Every utility battery energy storage (BESS) container integrates a redundant battery management system.",
        entities: &[
            ("battery energy storage", "STORAGE", Some(("https://purl.org/open-energy/skos#BatteryStorage", 0.97))),
            ("battery management system", "CONTROLLER", None),
        ],
        plural_nouns: &[],
        copulas: &[],
        appositions: &[],
        abbreviations: &[("battery energy storage", "BESS")],
        coref_pairs: &[("battery energy storage", "BESS")],
        relations: &[],
    },
    CorpusDocSpec {
        doc_id: "energy-10",
        date_iso: "2026-02-20",
        category: "energy-storage",
        text: "The BMS isolates over-temperature racks inside the BESS enclosure before thermal runaway starts.",
        entities: &[
            ("BMS", "CONTROLLER", None),
            ("BESS", "STORAGE", Some(("https://purl.org/open-energy/skos#BatteryStorage", 0.88))),
        ],
        plural_nouns: &[],
        copulas: &[],
        appositions: &[],
        abbreviations: &[],
        coref_pairs: &[],
        relations: &[],
    },
    CorpusDocSpec {
        doc_id: "energy-11",
        date_iso: "2026-02-22",
        category: "energy-storage",
        text: "A vanadium redox flow battery (VRFB) is an energy storage system storing charge in liquid electrolyte tanks.",
        entities: &[
            ("vanadium redox flow battery", "STORAGE", None),
            ("energy storage system", "STORAGE", Some(("https://purl.org/open-energy/skos#EnergyStorage", 0.96))),
        ],
        plural_nouns: &[],
        copulas: &[("vanadium redox flow battery", "energy storage system")],
        appositions: &[],
        abbreviations: &[("vanadium redox flow battery", "VRFB")],
        coref_pairs: &[("vanadium redox flow battery", "VRFB")],
        relations: &[],
    },
    CorpusDocSpec {
        doc_id: "energy-12",
        date_iso: "2026-02-25",
        category: "energy-storage",
        text: "Long-duration microgrids deploy VRFB stacks for multi-hour peak shifting without electrode degradation.",
        entities: &[("VRFB", "STORAGE", None)],
        plural_nouns: &[],
        copulas: &[],
        appositions: &[],
        abbreviations: &[],
        coref_pairs: &[],
        relations: &[],
    },
    CorpusDocSpec {
        doc_id: "energy-13",
        date_iso: "2026-03-01",
        category: "grid-protection",
        text: "A circuit breaker interrupts fault currents on the electrical grid when triggered by a protective relay.",
        entities: &[
            ("circuit breaker", "GRID_DEVICE", None),
            ("electrical grid", "GRID", Some(("https://purl.org/open-energy/skos#ElectricalGrid", 0.97))),
            ("protective relay", "GRID_DEVICE", Some(("https://purl.org/open-energy/skos#ProtectionRelay", 0.87))),
        ],
        plural_nouns: &[],
        copulas: &[],
        appositions: &[],
        abbreviations: &[],
        coref_pairs: &[],
        relations: &[
            ("circuit breaker", "is_a", "electrical grid"),
            ("circuit breaker", "protects", "electrical grid"),
        ],
    },
    CorpusDocSpec {
        doc_id: "energy-14",
        date_iso: "2026-03-04",
        category: "grid-protection",
        text: "Substation bays coordinate circuit breakers and each protective relay around the power transformer.",
        entities: &[
            ("circuit breakers", "GRID_DEVICE", None),
            ("protective relay", "GRID_DEVICE", Some(("https://purl.org/open-energy/skos#ProtectionRelay", 0.88))),
            ("power transformer", "GRID_DEVICE", Some(("https://purl.org/open-energy/skos#PowerTransformer", 0.97))),
        ],
        plural_nouns: &[("circuit breakers", "circuit breaker")],
        copulas: &[],
        appositions: &[],
        abbreviations: &[],
        coref_pairs: &[],
        relations: &[("circuit breakers", "protects", "power transformer")],
    },
    CorpusDocSpec {
        doc_id: "energy-15",
        date_iso: "2026-03-07",
        category: "grid-telemetry",
        text: "A phasor measurement unit (PMU) is a telemetry sensor sampling voltage and current synchrophasors.",
        entities: &[
            ("phasor measurement unit", "SENSOR", None),
            ("telemetry sensor", "SENSOR", Some(("http://www.w3.org/ns/sosa/Sensor", 0.96))),
        ],
        plural_nouns: &[],
        copulas: &[("phasor measurement unit", "telemetry sensor")],
        appositions: &[],
        abbreviations: &[("phasor measurement unit", "PMU")],
        coref_pairs: &[("phasor measurement unit", "PMU")],
        relations: &[],
    },
    CorpusDocSpec {
        doc_id: "energy-16",
        date_iso: "2026-03-10",
        category: "grid-telemetry",
        text: "Each phasor measurement unit, or synchrophasor, streams GPS-synchronized phase angles to the SCADA system.",
        entities: &[
            ("phasor measurement unit", "SENSOR", None),
            ("synchrophasor", "SENSOR", None),
            ("SCADA system", "SOFTWARE", Some(("https://purl.org/open-energy/skos#ScadaSystem", 0.97))),
        ],
        plural_nouns: &[],
        copulas: &[],
        appositions: &[("phasor measurement unit", "synchrophasor")],
        abbreviations: &[],
        coref_pairs: &[("phasor measurement unit", "synchrophasor")],
        relations: &[("phasor measurement unit", "connects_to", "SCADA system")],
    },
    CorpusDocSpec {
        doc_id: "energy-17",
        date_iso: "2026-03-12",
        category: "grid-telemetry",
        text: "An irradiance sensor, or pyranometer, measures plane-of-array solar flux beside the weather mast.",
        entities: &[
            ("irradiance sensor", "SENSOR", Some(("https://purl.org/open-energy/skos#IrradianceSensor", 0.97))),
            ("pyranometer", "SENSOR", Some(("https://purl.org/open-energy/skos#IrradianceSensor", 0.86))),
        ],
        plural_nouns: &[],
        copulas: &[],
        appositions: &[("irradiance sensor", "pyranometer")],
        abbreviations: &[],
        coref_pairs: &[],
        relations: &[],
    },
    CorpusDocSpec {
        doc_id: "energy-18",
        date_iso: "2026-03-15",
        category: "solar-engineering",
        text: "Maximum power point tracking (MPPT) continuously sweeps array voltage inside every solar inverter.",
        entities: &[
            ("Maximum power point tracking", "CONTROL", None),
            ("solar inverter", "INVERTER", Some(("https://purl.org/open-energy/skos#SolarInverter", 0.96))),
        ],
        plural_nouns: &[],
        copulas: &[],
        appositions: &[],
        abbreviations: &[("Maximum power point tracking", "MPPT")],
        coref_pairs: &[("Maximum power point tracking", "MPPT")],
        relations: &[("Maximum power point tracking", "is_a", "solar inverter")],
    },
    CorpusDocSpec {
        doc_id: "energy-19",
        date_iso: "2026-03-18",
        category: "solar-engineering",
        text: "Dual-channel MPPT stages allow maximum power point tracking across east-west rooftop strings.",
        entities: &[("MPPT", "CONTROL", None), ("maximum power point tracking", "CONTROL", None)],
        plural_nouns: &[],
        copulas: &[],
        appositions: &[],
        abbreviations: &[],
        coref_pairs: &[("maximum power point tracking", "MPPT")],
        relations: &[],
    },
    CorpusDocSpec {
        doc_id: "energy-20",
        date_iso: "2026-03-20",
        category: "grid-telemetry",
        text: "Calibrated pyranometer readings validate photovoltaic module performance ratios in SCADA telemetry.",
        entities: &[
            ("pyranometer", "SENSOR", Some(("https://purl.org/open-energy/skos#IrradianceSensor", 0.85))),
            ("photovoltaic module", "EQUIPMENT", Some(("https://purl.org/open-energy/skos#PvModule", 0.97))),
        ],
        plural_nouns: &[],
        copulas: &[],
        appositions: &[],
        abbreviations: &[],
        coref_pairs: &[],
        relations: &[],
    },
];
