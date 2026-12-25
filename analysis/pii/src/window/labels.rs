//! Built-in terms and their pre-split context labels.

use turbo_analysis_layers::PiiKind;

/// Default context-label terms for `kind` (lowercase ASCII words or phrases).
pub const fn default_labels(kind: PiiKind) -> &'static [&'static str] {
    match kind {
        PiiKind::Email => &["email", "e-mail", "mail"],
        PiiKind::Phone => &[
            "phone",
            "tel",
            "telephone",
            "mobile",
            "cell",
            "fax",
            "call",
            "dial",
            "hotline",
            "helpline",
            "toll free",
            "whatsapp",
            "telefon",
            "telefonnummer",
            "rufnummer",
            "handynummer",
            "mobilnummer",
            "t\u{e9}l\u{e9}phone",
            "t\u{e9}l",
            "tel\u{e9}fono",
            "tel\u{e9}fonos",
            "m\u{f3}vil",
            "celular",
            "telefono",
            "cellulare",
            "telefone",
            "telem\u{f3}vel",
            "telefoon",
            "telefoonnummer",
        ],
        PiiKind::UsSsn => &["ssn", "social security", "social security number", "social security no"],
        PiiKind::UsItin => &["itin", "taxpayer identification", "taxpayer identification number", "tax id"],
        PiiKind::UkNhs => &["nhs", "nhs number", "nhs no"],
        PiiKind::CaSin => &["social insurance number", "social insurance no", "sin"],
        PiiKind::DeSteuerId => {
            &["steuer-id", "steuer id", "steueridentifikationsnummer", "identifikationsnummer", "idnr"]
        }
        PiiKind::Iban => &["iban"],
        PiiKind::AbaRouting => &["aba", "routing", "routing number", "rtn"],
        PiiKind::Card => &[
            "card",
            "credit card",
            "debit card",
            "pan",
            "cc",
            "kreditkarte",
            "carte bancaire",
            "carte de cr\u{e9}dit",
            "tarjeta",
            "tarjeta de cr\u{e9}dito",
            "carta di credito",
            "cart\u{e3}o",
            "creditcard",
            "american express",
            "amex",
            "visa",
            "mastercard",
        ],
        PiiKind::Imei => &["imei", "imei number", "imei no", "imei code"],
        PiiKind::Ipv4 | PiiKind::Ipv6 => &["ip", "ip address", "ipv4", "ipv6"],
        PiiKind::Mac => &["mac", "mac address", "bssid", "hwaddr"],
        PiiKind::BtcAddress => &["btc", "bitcoin", "bitcoin address"],
        PiiKind::EthAddress => &["eth", "ethereum", "ethereum address"],
        PiiKind::AwsAccessKey => &["aws", "access key", "aws access key"],
        PiiKind::GithubToken => &["github", "github token", "gh token", "pat"],
        PiiKind::Jwt => &["jwt", "bearer", "id token", "access token"],
        PiiKind::UrlCredential => &["url", "uri", "dsn", "connection string"],
        PiiKind::EsDni => &["dni"],
        PiiKind::EsNie => &["nie"],
        PiiKind::EsCif => &["cif"],
        PiiKind::DePersonalausweis => &["personalausweis", "ausweisnummer"],
        PiiKind::FrNir => &["nir"],
        PiiKind::FrSiren => &["siren"],
        PiiKind::FrSiret => &["siret"],
        PiiKind::BrCpf => &["cpf"],
        PiiKind::BrCnpj => &["cnpj"],
        PiiKind::Bic => &["bic/swift", "swift/bic", "bic code", "swift code", "swift", "bic"],
        PiiKind::Vin => &["vin", "vehicle identification number", "vehicle id", "chassis number"],
        PiiKind::TrackingNumber => {
            &["tracking number", "tracking no", "tracking", "ups", "fedex", "usps", "shipment", "waybill"]
        }
        PiiKind::UsEin => &["ein", "fein", "employer identification number", "employer id", "tax id"],
        PiiKind::Url => &["url", "link", "website", "web site", "site"],
        PiiKind::UsPassport | PiiKind::PassportNumber => {
            &["passport number", "passport no", "passport card", "passport"]
        }
        PiiKind::UsDriversLicence => &[
            "driver's license",
            "driver\u{2019}s license",
            "drivers license",
            "driver license",
            "driver's licence",
            "drivers licence",
            "driver licence",
            "driving licence",
            "license number",
            "licence number",
            "license no",
            "licence no",
            "dl",
            "dln",
        ],
        PiiKind::UsZip => &["zip code", "zip", "zipcode", "postal code"],
        PiiKind::PhoneExtension => &["ext", "extn", "extension"],
        PiiKind::Age => &["age", "aged"],
        PiiKind::StreetAddress => &["address", "street address", "mailing address", "home address"],
        PiiKind::Date => &["date", "date of birth", "dob", "born"],
        PiiKind::Currency => &["amount", "balance", "salary", "payment"],
        PiiKind::State => &["state", "state of residence"],
        PiiKind::County => &["county", "county of residence"],
        PiiKind::City => &["city", "city of residence", "town"],
        PiiKind::Custom(_) => &[],
    }
}

/// Pre-split default label phrases for `kind`, avoiding per-candidate phrase
/// segmentation during detection.
pub(super) const fn default_label_phrases(kind: PiiKind) -> &'static [&'static [&'static str]] {
    match kind {
        PiiKind::Email => &[&["email"], &["e", "mail"], &["mail"]],
        PiiKind::Phone => &[
            &["phone"],
            &["tel"],
            &["telephone"],
            &["mobile"],
            &["cell"],
            &["fax"],
            &["call"],
            &["dial"],
            &["hotline"],
            &["helpline"],
            &["toll", "free"],
            &["whatsapp"],
            &["telefon"],
            &["telefonnummer"],
            &["rufnummer"],
            &["handynummer"],
            &["mobilnummer"],
            &["t\u{e9}l\u{e9}phone"],
            &["t\u{e9}l"],
            &["tel\u{e9}fono"],
            &["tel\u{e9}fonos"],
            &["m\u{f3}vil"],
            &["celular"],
            &["telefono"],
            &["cellulare"],
            &["telefone"],
            &["telem\u{f3}vel"],
            &["telefoon"],
            &["telefoonnummer"],
        ],
        PiiKind::UsSsn => {
            &[&["ssn"], &["social", "security"], &["social", "security", "number"], &["social", "security", "no"]]
        }
        PiiKind::UsItin => {
            &[&["itin"], &["taxpayer", "identification"], &["taxpayer", "identification", "number"], &["tax", "id"]]
        }
        PiiKind::UkNhs => &[&["nhs"], &["nhs", "number"], &["nhs", "no"]],
        PiiKind::CaSin => &[&["social", "insurance", "number"], &["social", "insurance", "no"], &["sin"]],
        PiiKind::DeSteuerId => {
            &[&["steuer", "id"], &["steueridentifikationsnummer"], &["identifikationsnummer"], &["idnr"]]
        }
        PiiKind::Iban => &[&["iban"]],
        PiiKind::AbaRouting => &[&["aba"], &["routing"], &["routing", "number"], &["rtn"]],
        PiiKind::Card => &[
            &["card"],
            &["credit", "card"],
            &["debit", "card"],
            &["pan"],
            &["cc"],
            &["kreditkarte"],
            &["carte", "bancaire"],
            &["carte", "de", "cr\u{e9}dit"],
            &["tarjeta"],
            &["tarjeta", "de", "cr\u{e9}dito"],
            &["carta", "di", "credito"],
            &["cart\u{e3}o"],
            &["creditcard"],
            &["american", "express"],
            &["amex"],
            &["visa"],
            &["mastercard"],
        ],
        PiiKind::Imei => &[&["imei"], &["imei", "number"], &["imei", "no"], &["imei", "code"]],
        PiiKind::Ipv4 | PiiKind::Ipv6 => &[&["ip"], &["ip", "address"], &["ipv4"], &["ipv6"]],
        PiiKind::Mac => &[&["mac"], &["mac", "address"], &["bssid"], &["hwaddr"]],
        PiiKind::BtcAddress => &[&["btc"], &["bitcoin"], &["bitcoin", "address"]],
        PiiKind::EthAddress => &[&["eth"], &["ethereum"], &["ethereum", "address"]],
        PiiKind::AwsAccessKey => &[&["aws"], &["access", "key"], &["aws", "access", "key"]],
        PiiKind::GithubToken => &[&["github"], &["github", "token"], &["gh", "token"], &["pat"]],
        PiiKind::Jwt => &[&["jwt"], &["bearer"], &["id", "token"], &["access", "token"]],
        PiiKind::UrlCredential => &[&["url"], &["uri"], &["dsn"], &["connection", "string"]],
        PiiKind::EsDni => &[&["dni"]],
        PiiKind::EsNie => &[&["nie"]],
        PiiKind::EsCif => &[&["cif"]],
        PiiKind::DePersonalausweis => &[&["personalausweis"], &["ausweisnummer"]],
        PiiKind::FrNir => &[&["nir"]],
        PiiKind::FrSiren => &[&["siren"]],
        PiiKind::FrSiret => &[&["siret"]],
        PiiKind::BrCpf => &[&["cpf"]],
        PiiKind::BrCnpj => &[&["cnpj"]],
        PiiKind::Bic => {
            &[&["bic", "swift"], &["swift", "bic"], &["bic", "code"], &["swift", "code"], &["swift"], &["bic"]]
        }
        PiiKind::Vin => {
            &[&["vin"], &["vehicle", "identification", "number"], &["vehicle", "id"], &["chassis", "number"]]
        }
        PiiKind::TrackingNumber => &[
            &["tracking", "number"],
            &["tracking", "no"],
            &["tracking"],
            &["ups"],
            &["fedex"],
            &["usps"],
            &["shipment"],
            &["waybill"],
        ],
        PiiKind::UsEin => {
            &[&["ein"], &["fein"], &["employer", "identification", "number"], &["employer", "id"], &["tax", "id"]]
        }
        PiiKind::Url => &[&["url"], &["link"], &["website"], &["web", "site"], &["site"]],
        PiiKind::UsPassport | PiiKind::PassportNumber => {
            &[&["passport", "number"], &["passport", "no"], &["passport", "card"], &["passport"]]
        }
        PiiKind::UsDriversLicence => &[
            &["driver's", "license"],
            &["driver\u{2019}s", "license"],
            &["drivers", "license"],
            &["driver", "license"],
            &["driver's", "licence"],
            &["drivers", "licence"],
            &["driver", "licence"],
            &["driving", "licence"],
            &["license", "number"],
            &["licence", "number"],
            &["license", "no"],
            &["licence", "no"],
            &["dl"],
            &["dln"],
        ],
        PiiKind::UsZip => &[&["zip", "code"], &["zip"], &["zipcode"], &["postal", "code"]],
        PiiKind::PhoneExtension => &[&["ext"], &["extn"], &["extension"]],
        PiiKind::Age => &[&["age"], &["aged"]],
        PiiKind::StreetAddress => {
            &[&["address"], &["street", "address"], &["mailing", "address"], &["home", "address"]]
        }
        PiiKind::Date => &[&["date"], &["date", "of", "birth"], &["dob"], &["born"]],
        PiiKind::Currency => &[&["amount"], &["balance"], &["salary"], &["payment"]],
        PiiKind::State => &[&["state"], &["state", "of", "residence"]],
        PiiKind::County => &[&["county"], &["county", "of", "residence"]],
        PiiKind::City => &[&["city"], &["city", "of", "residence"], &["town"]],
        PiiKind::Custom(_) => &[],
    }
}
