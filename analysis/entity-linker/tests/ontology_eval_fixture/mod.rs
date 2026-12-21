//! Permissively modeled W3C SOSA/SSN, W3C DCAT, and Open-Energy SKOS Turtle
//! concept scheme and gold mention-to-IRI evaluation benchmark.

pub struct EvalCase {
    pub text: &'static str,
    /// `(mention_surface, ner_kind, expected_concept_iri)`
    pub mentions: &'static [(&'static str, &'static str, Option<&'static str>)],
}

pub const EVAL_SCHEME_ID: &str = "https://purl.org/open-energy/skos#TelemetryAndGridScheme";

pub const EVAL_SCHEME_TTL: &str = r#"
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix sosa: <http://www.w3.org/ns/sosa/> .
@prefix dcat: <http://www.w3.org/ns/dcat#> .
@prefix oeo:  <https://purl.org/open-energy/skos#> .

oeo:TelemetryAndGridScheme a skos:ConceptScheme ;
    skos:prefLabel "Open Energy and W3C SOSA Telemetry Concept Scheme"@en .

# --- Solar & Photovoltaics ---
oeo:SolarPowerSystem a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Solar power system"@en , "Système solaire"@fr ;
    skos:definition "Renewable electricity generation system harvesting solar irradiance."@en .

oeo:PhotovoltaicCell a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Photovoltaic cell"@en , "Cellule photovoltaïque"@fr ;
    skos:altLabel "Solar cell"@en , "Cell"@en ;
    skos:hiddenLabel "PV cell"@en ;
    skos:broader oeo:SolarPowerSystem ;
    skos:related oeo:SolarInverter , oeo:Pyranometer ;
    skos:definition "Semiconductor p-n junction diode converting sunlight photons and solar irradiance into direct current electricity."@en .

oeo:PhotovoltaicModule a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Photovoltaic module"@en ;
    skos:altLabel "Solar panel"@en ;
    skos:hiddenLabel "PV array"@en ;
    skos:broader oeo:SolarPowerSystem ;
    skos:related oeo:PhotovoltaicCell , oeo:SolarInverter ;
    skos:definition "Laminated weatherproof panel of interconnected solar semiconductor cells generating electric power from sunlight."@en .

oeo:SolarInverter a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Solar inverter"@en ;
    skos:altLabel "PV inverter"@en ;
    skos:broader oeo:SolarPowerSystem ;
    skos:related oeo:PhotovoltaicModule ;
    skos:definition "Power electronic converter transforming direct current from photovoltaic solar arrays into utility alternating current."@en .

oeo:MaximumPowerPointTracker a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Maximum power point tracker"@en ;
    skos:altLabel "MPPT"@en ;
    skos:broader oeo:SolarPowerSystem ;
    skos:definition "DC-to-DC solar charge controller tracking optimal voltage and current to extract maximum photovoltaic wattage."@en .

# --- Electrochemical & Gravity Energy Storage ---
oeo:EnergyStorageSystem a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Energy storage system"@en ;
    skos:definition "Facility capturing produced energy for dispatch at a later time."@en .

oeo:ElectrochemicalCell a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Electrochemical battery cell"@en , "Cellule électrochimique"@fr ;
    skos:altLabel "Cell"@en ;
    skos:broader oeo:EnergyStorageSystem ;
    skos:related oeo:BatteryManagementSystem , oeo:BatteryEnergyStorage ;
    skos:definition "Rechargeable lithium ion electrochemical unit storing energy between anode and cathode electrodes in electrolyte."@en .

oeo:BatteryEnergyStorage a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Battery energy storage system"@en ;
    skos:altLabel "BESS"@en ;
    skos:hiddenLabel "LiFePO4 bank"@en ;
    skos:broader oeo:EnergyStorageSystem ;
    skos:related oeo:ElectrochemicalCell , oeo:BatteryManagementSystem ;
    skos:definition "Stationary rechargeable lithium iron phosphate battery bank supplying grid frequency reserve and peak shaving."@en .

oeo:BatteryManagementSystem a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Battery management system"@en ;
    skos:altLabel "BMS"@en ;
    skos:broader oeo:EnergyStorageSystem ;
    skos:related oeo:ElectrochemicalCell ;
    skos:definition "Electronic controller monitoring rechargeable battery state of charge, cell voltage balancing, and thermal protection."@en .

oeo:PumpedHydroStorage a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Pumped hydroelectric storage"@en ;
    skos:altLabel "Pumped hydro"@en ;
    skos:broader oeo:EnergyStorageSystem ;
    skos:definition "Hydroelectric gravity storage pumping water uphill between lower and upper reservoirs to balance electric demand."@en .

# --- Wind & Electrical Transmission Grid ---
oeo:ElectricalGrid a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Electrical transmission grid"@en ;
    skos:altLabel "Power grid"@en ;
    skos:definition "Interconnected network of high voltage overhead power lines, substations, and transformers delivering electricity."@en .

oeo:WindTurbine a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Wind turbine"@en ;
    skos:altLabel "WTG"@en ;
    skos:broader oeo:ElectricalGrid ;
    skos:related oeo:Anemometer ;
    skos:definition "Rotary aerodynamic generator whose rotor blades capture wind kinetic airflow to drive a nacelle electrical generator."@en .

oeo:ElectricalBusbar a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Electrical busbar"@en ;
    skos:altLabel "Bus"@en ;
    skos:broader oeo:ElectricalGrid ;
    skos:related oeo:PowerTransformer , oeo:CircuitBreaker ;
    skos:definition "Rigid copper conductor bar inside high voltage substation switchgear distributing alternating current across feeders."@en .

oeo:PowerTransformer a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Power transformer"@en ;
    skos:altLabel "Step-up transformer"@en ;
    skos:broader oeo:ElectricalGrid ;
    skos:related oeo:ElectricalBusbar , oeo:SubstationNode ;
    skos:definition "Electromagnetic apparatus stepping alternating voltage levels up or down between primary and secondary coils."@en .

oeo:SubstationNode a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Transmission substation"@en ;
    skos:altLabel "Node"@en ;
    skos:broader oeo:ElectricalGrid ;
    skos:related oeo:PowerTransformer , oeo:CircuitBreaker ;
    skos:definition "High voltage grid switching yard and transformer station interconnecting regional electric transmission corridors."@en .

oeo:CircuitBreaker a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "High voltage circuit breaker"@en ;
    skos:altLabel "Fault interrupter"@en ;
    skos:broader oeo:ElectricalGrid ;
    skos:related oeo:ElectricalBusbar ;
    skos:definition "Protective switchgear device automatically interrupting electrical short-circuit fault currents and arc discharges."@en .

# --- W3C SOSA Telemetry & Industrial Field Networks ---
sosa:Sensor a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Sensor"@en ;
    skos:altLabel "Transducer"@en ;
    skos:related sosa:Observation , sosa:Platform ;
    skos:definition "Instrument or device detecting a physical stimulus to produce a quantitative observation of an observable property."@en .

sosa:Observation a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Observation"@en ;
    skos:altLabel "Sensor reading"@en ;
    skos:related sosa:Sensor ;
    skos:definition "Act of measuring or estimating the value of an observable physical property with a sensor at a timestamp."@en .

sosa:Actuator a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Actuator"@en ;
    skos:altLabel "Control actuator"@en ;
    skos:related sosa:Actuation ;
    skos:definition "Motorized or hydraulic mechanism modifying the physical state of a plant valve or damper on command."@en .

sosa:Actuation a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Actuation"@en ;
    skos:related sosa:Actuator ;
    skos:definition "Control procedure executed by an actuator to change an actuatable physical property."@en .

sosa:Platform a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Sensor platform"@en ;
    skos:altLabel "Mounting platform"@en ;
    skos:related sosa:Sensor ;
    skos:definition "Physical tower, meteorological mast, buoy, or satellite carrying mounted sensors and instruments."@en .

sosa:Sampler a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Sampler"@en ;
    skos:related sosa:Sample ;
    skos:definition "Device extracting a representative physical fluid or core specimen from an environmental medium."@en .

sosa:Sample a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Physical sample"@en ;
    skos:related sosa:Sampler ;
    skos:definition "Representative physical specimen collected from a feature of interest for laboratory observation."@en .

oeo:TelemetryNode a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Wireless telemetry node"@en ;
    skos:altLabel "Node"@en ;
    skos:broader sosa:Sensor ;
    skos:related oeo:FieldbusProtocol , oeo:ScadaSystem ;
    skos:definition "Low-power embedded radio sensor endpoint transmitting remote packet telemetry over industrial networks."@en .

oeo:FieldbusProtocol a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Industrial fieldbus"@en ;
    skos:altLabel "Bus"@en ;
    skos:hiddenLabel "Modbus RTU"@en ;
    skos:related oeo:TelemetryNode , oeo:ScadaSystem ;
    skos:definition "Deterministic serial digital communication bus protocol connecting programmable controllers, sensors, and actuators."@en .

oeo:ScadaSystem a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Supervisory control and data acquisition"@en ;
    skos:altLabel "SCADA"@en ;
    skos:related oeo:FieldbusProtocol , oeo:TelemetryNode ;
    skos:definition "Industrial control room software acquiring real-time telemetry from remote units and dispatching operator commands."@en .

oeo:Pyranometer a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Pyranometer"@en ;
    skos:broader sosa:Sensor ;
    skos:related oeo:PhotovoltaicCell ;
    skos:definition "Thermopile radiometer measuring global horizontal solar irradiance flux in watts per square meter."@en .

oeo:Anemometer a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Anemometer"@en ;
    skos:broader sosa:Sensor ;
    skos:related oeo:WindTurbine ;
    skos:definition "Ultrasonic or cup meteorological instrument measuring wind speed and airflow direction on turbine masts."@en .

# --- W3C DCAT & Secure Data Exchange ---
dcat:Catalog a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Data catalog"@en ;
    skos:narrower dcat:Dataset , dcat:DataService ;
    skos:definition "Curated collection of metadata records describing published datasets and network data services."@en .

dcat:Dataset a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Dataset"@en ;
    skos:broader dcat:Catalog ;
    skos:related dcat:DataService ;
    skos:definition "Structured collection of data records curated by an agent and published for download or analysis."@en .

dcat:DataService a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Data service"@en ;
    skos:broader dcat:Catalog ;
    skos:related dcat:Dataset , oeo:TransportLayerSecurity ;
    skos:definition "Network API endpoint serving operations that provide access to cataloged datasets."@en .

oeo:TransportLayerSecurity a skos:Concept ;
    skos:inScheme oeo:TelemetryAndGridScheme ;
    skos:prefLabel "Transport Layer Security"@en ;
    skos:altLabel "TLS"@en ;
    skos:hiddenLabel "mTLS"@en ;
    skos:related dcat:DataService ;
    skos:definition "Cryptographic protocol authenticating endpoints with X.509 certificates and encrypting network socket traffic."@en .
"#;

/// 40 gold mentions across 24 sentences:
/// - 8 exact prefLabels
/// - 6 altLabel / hiddenLabel acronyms
/// - 14 paraphrased / surface-divergent mentions (no alias match)
/// - 6 polysemous ambiguous mentions ("Cell", "Bus", "Node") disambiguated by dense + coherence
/// - 6 out-of-domain NIL distractors
pub const EVAL_CASES: &[EvalCase] = &[
    // 1. Exact prefLabels & altLabel / hiddenLabel acronyms
    EvalCase {
        text: "The Pyranometer recorded peak irradiance beside the PV array and MPPT.",
        mentions: &[
            ("Pyranometer", "CONCEPT", Some("https://purl.org/open-energy/skos#Pyranometer")),
            ("PV array", "CONCEPT", Some("https://purl.org/open-energy/skos#PhotovoltaicModule")),
            ("MPPT", "CONCEPT", Some("https://purl.org/open-energy/skos#MaximumPowerPointTracker")),
        ],
    },
    EvalCase {
        text: "Operators upgraded the LiFePO4 bank and BMS connected to SCADA over Modbus RTU.",
        mentions: &[
            ("LiFePO4 bank", "CONCEPT", Some("https://purl.org/open-energy/skos#BatteryEnergyStorage")),
            ("BMS", "CONCEPT", Some("https://purl.org/open-energy/skos#BatteryManagementSystem")),
            ("SCADA", "CONCEPT", Some("https://purl.org/open-energy/skos#ScadaSystem")),
            ("Modbus RTU", "CONCEPT", Some("https://purl.org/open-energy/skos#FieldbusProtocol")),
        ],
    },
    EvalCase {
        text: "The Data catalog published each Dataset through a Data service secured with mTLS.",
        mentions: &[
            ("Data catalog", "CONCEPT", Some("http://www.w3.org/ns/dcat#Catalog")),
            ("Dataset", "CONCEPT", Some("http://www.w3.org/ns/dcat#Dataset")),
            ("Data service", "CONCEPT", Some("http://www.w3.org/ns/dcat#DataService")),
            ("mTLS", "CONCEPT", Some("https://purl.org/open-energy/skos#TransportLayerSecurity")),
        ],
    },
    EvalCase {
        text: "An Anemometer mounted on the Sensor platform triggered an Actuation.",
        mentions: &[
            ("Anemometer", "CONCEPT", Some("https://purl.org/open-energy/skos#Anemometer")),
            ("Sensor platform", "CONCEPT", Some("http://www.w3.org/ns/sosa/Platform")),
            ("Actuation", "CONCEPT", Some("http://www.w3.org/ns/sosa/Actuation")),
        ],
    },
    // 2. Paraphrased / morphological mentions without alias match
    EvalCase {
        text: "Roofers installed solar semiconductor panels generating electricity from sunlight.",
        mentions: &[(
            "solar semiconductor panels",
            "CONCEPT",
            Some("https://purl.org/open-energy/skos#PhotovoltaicModule"),
        )],
    },
    EvalCase {
        text: "The grid operator dispatched rechargeable lithium iron phosphate battery banks for peak shaving.",
        mentions: &[(
            "rechargeable lithium iron phosphate battery banks",
            "CONCEPT",
            Some("https://purl.org/open-energy/skos#BatteryEnergyStorage"),
        )],
    },
    EvalCase {
        text: "Offshore rotor blades capturing wind kinetic airflow spun the nacelle generator.",
        mentions: &[(
            "rotor blades capturing wind kinetic airflow",
            "CONCEPT",
            Some("https://purl.org/open-energy/skos#WindTurbine"),
        )],
    },
    EvalCase {
        text: "A power electronic converter transforming solar direct current into alternating current tripped offline.",
        mentions: &[(
            "power electronic converter transforming solar direct current",
            "CONCEPT",
            Some("https://purl.org/open-energy/skos#SolarInverter"),
        )],
    },
    EvalCase {
        text: "Surplus night power drove gravity storage pumping water between upper and lower reservoirs.",
        mentions: &[(
            "gravity storage pumping water between upper and lower reservoirs",
            "CONCEPT",
            Some("https://purl.org/open-energy/skos#PumpedHydroStorage"),
        )],
    },
    EvalCase {
        text: "Switchgear protective interrupters clearing short-circuit fault currents isolated the line.",
        mentions: &[(
            "protective interrupters clearing short-circuit fault currents",
            "CONCEPT",
            Some("https://purl.org/open-energy/skos#CircuitBreaker"),
        )],
    },
    EvalCase {
        text: "Technicians inspected the electromagnetic coils stepping alternating voltage levels up.",
        mentions: &[(
            "electromagnetic coils stepping alternating voltage levels up",
            "CONCEPT",
            Some("https://purl.org/open-energy/skos#PowerTransformer"),
        )],
    },
    EvalCase {
        text: "Every telemetry stream uses X.509 certificate encryption for network socket traffic.",
        mentions: &[(
            "X.509 certificate encryption for network socket traffic",
            "CONCEPT",
            Some("https://purl.org/open-energy/skos#TransportLayerSecurity"),
        )],
    },
    EvalCase {
        text: "Control room supervisory telemetry acquisition software alerted the shift engineer.",
        mentions: &[(
            "supervisory telemetry acquisition software",
            "CONCEPT",
            Some("https://purl.org/open-energy/skos#ScadaSystem"),
        )],
    },
    EvalCase {
        text: "A motorized mechanism opening the plant damper valve executed the command.",
        mentions: &[(
            "motorized mechanism opening the plant damper valve",
            "CONCEPT",
            Some("http://www.w3.org/ns/sosa/Actuator"),
        )],
    },
    EvalCase {
        text: "Field hydrologists lowered an environmental fluid specimen extraction apparatus into the river.",
        mentions: &[(
            "environmental fluid specimen extraction apparatus",
            "CONCEPT",
            Some("http://www.w3.org/ns/sosa/Sampler"),
        )],
    },
    EvalCase {
        text: "The lab analyzed the collected physical core specimen for mineral content.",
        mentions: &[("collected physical core specimen", "CONCEPT", Some("http://www.w3.org/ns/sosa/Sample"))],
    },
    EvalCase {
        text: "An ultrasonic wind speed meteorological instrument sat atop the mast.",
        mentions: &[(
            "ultrasonic wind speed meteorological instrument",
            "CONCEPT",
            Some("https://purl.org/open-energy/skos#Anemometer"),
        )],
    },
    EvalCase {
        text: "A thermopile radiometer measuring global horizontal solar irradiance was calibrated.",
        mentions: &[(
            "thermopile radiometer measuring global horizontal solar irradiance",
            "CONCEPT",
            Some("https://purl.org/open-energy/skos#Pyranometer"),
        )],
    },
    // 3. Polysemous ambiguous mentions ("Cell", "Bus", "Node") disambiguated by dense + ontology coherence
    EvalCase {
        text: "Each Cell was wired to the Solar inverter beside the Pyranometer.",
        mentions: &[
            ("Cell", "CONCEPT", Some("https://purl.org/open-energy/skos#PhotovoltaicCell")),
            ("Solar inverter", "CONCEPT", Some("https://purl.org/open-energy/skos#SolarInverter")),
            ("Pyranometer", "CONCEPT", Some("https://purl.org/open-energy/skos#Pyranometer")),
        ],
    },
    EvalCase {
        text: "The BMS balanced each Cell inside the BESS rack.",
        mentions: &[
            ("BMS", "CONCEPT", Some("https://purl.org/open-energy/skos#BatteryManagementSystem")),
            ("Cell", "CONCEPT", Some("https://purl.org/open-energy/skos#ElectrochemicalCell")),
            ("BESS", "CONCEPT", Some("https://purl.org/open-energy/skos#BatteryEnergyStorage")),
        ],
    },
    EvalCase {
        text: "The Power transformer energized the copper Bus before the Fault interrupter.",
        mentions: &[
            ("Power transformer", "CONCEPT", Some("https://purl.org/open-energy/skos#PowerTransformer")),
            ("Bus", "CONCEPT", Some("https://purl.org/open-energy/skos#ElectricalBusbar")),
            ("Fault interrupter", "CONCEPT", Some("https://purl.org/open-energy/skos#CircuitBreaker")),
        ],
    },
    EvalCase {
        text: "SCADA polled every remote Node across the serial Bus.",
        mentions: &[
            ("SCADA", "CONCEPT", Some("https://purl.org/open-energy/skos#ScadaSystem")),
            ("Node", "CONCEPT", Some("https://purl.org/open-energy/skos#TelemetryNode")),
            ("Bus", "CONCEPT", Some("https://purl.org/open-energy/skos#FieldbusProtocol")),
        ],
    },
    // 4. Out-of-domain NIL distractors (must remain unlinked NIL, not false-positive links)
    EvalCase {
        text: "Curators restored Renaissance oil frescoes and Baroque harpsichord sonatas.",
        mentions: &[("Renaissance oil frescoes", "CONCEPT", None), ("Baroque harpsichord sonatas", "CONCEPT", None)],
    },
    EvalCase {
        text: "Sommeliers toured Bordeaux cabernet vineyards near Jurassic sauropod fossils.",
        mentions: &[("Bordeaux cabernet vineyards", "CONCEPT", None), ("Jurassic sauropod fossils", "CONCEPT", None)],
    },
];
