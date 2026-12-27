// The kinds of PII that the server finds, in words. The keys are the names
// in docs/pii.md; a kind with no entry here goes by its own name.

/** An article, the name of one, and the name of several. */
type Name = readonly [article: "a" | "an", one: string, many: string];

const plural = (article: "a" | "an", one: string): Name => [article, one, /(s|x|ch)$/.test(one) ? `${one}es` : one.endsWith("y") ? `${one.slice(0, -1)}ies` : `${one}s`];

export const NAMES: Readonly<Record<string, Name>> = {
  jwt: plural("a", "JSON web token"),
  "aws-access-key": ["an", "AWS access key", "AWS access keys"],
  "github-token": plural("a", "GitHub token"),
  "url-credential": ["a", "password in a web address", "passwords in a web address"],
  email: plural("an", "e-mail address"),
  iban: plural("an", "IBAN"),
  imei: plural("an", "IMEI"),
  card: plural("a", "card number"),
  "btc-address": plural("a", "Bitcoin address"),
  "eth-address": plural("an", "Ethereum address"),
  mac: plural("a", "MAC address"),
  ipv6: plural("an", "IPv6 address"),
  ipv4: plural("an", "IPv4 address"),
  "us-ssn": plural("a", "US social security number"),
  "us-itin": plural("a", "US taxpayer number"),
  "uk-nhs": plural("an", "NHS number"),
  "de-steuer-id": plural("a", "German tax number"),
  "es-dni": plural("a", "Spanish DNI"),
  "es-nie": plural("a", "Spanish NIE"),
  "es-cif": plural("a", "Spanish company number"),
  "de-personalausweis": plural("a", "German identity card number"),
  "fr-nir": plural("a", "French social security number"),
  "fr-siren": plural("a", "French company number"),
  "fr-siret": plural("a", "French company site number"),
  "pl-pesel": plural("a", "Polish PESEL number"),
  "se-personnummer": plural("a", "Swedish personal identity number"),
  "dk-cpr": plural("a", "Danish CPR number"),
  "no-fodselsnummer": plural("a", "Norwegian national identity number"),
  "fi-henkilotunnus": plural("a", "Finnish personal identity code"),
  "nl-bsn": plural("a", "Dutch citizen service number"),
  "it-codice-fiscale": plural("an", "Italian tax code"),
  // Slovakia has numbers of the same form, and the server has one kind for both.
  "cz-rodne-cislo": plural("a", "Czech or Slovak birth number"),
  "br-cpf": plural("a", "Brazilian CPF"),
  "br-cnpj": plural("a", "Brazilian company number"),
  bic: plural("a", "BIC"),
  "ca-sin": plural("a", "Canadian social insurance number"),
  "aba-routing": plural("a", "US bank routing number"),
  phone: plural("a", "phone number"),
  vin: plural("a", "vehicle identification number"),
  "tracking-number": plural("a", "parcel number"),
  "us-ein": plural("a", "US employer number"),
  url: plural("a", "web address"),
  "passport-number": plural("a", "passport number"),
  "us-passport": plural("a", "US passport number"),
  "us-drivers-licence": plural("a", "US driver's licence number"),
  "us-zip": plural("a", "US ZIP code"),
  "phone-extension": plural("a", "phone extension"),
  age: plural("an", "age"),
  "street-address": plural("a", "street address"),
  date: plural("a", "date"),
  currency: ["an", "amount of money", "amounts of money"],
  state: plural("a", "US state"),
  county: plural("a", "US county"),
  city: plural("a", "city"),
};

const of = (kind: string): Name => NAMES[kind] ?? ["a", kind, kind];

/** `card number` */
export const one = (kind: string): string => of(kind)[1];

/** `card number` for one of them, `card numbers` for more. */
export const named = (kind: string, n: number): string => of(kind)[n === 1 ? 1 : 2];

/** Exceptions to the usual single check digit. */
const CHECKS: Readonly<Record<string, string>> = { "es-dni": "a check letter", "es-nie": "a check letter", "es-cif": "a check character", vin: "a check character", iban: "two check digits", "fr-nir": "two check digits", "no-fodselsnummer": "two check digits", "fi-henkilotunnus": "a check character", "it-codice-fiscale": "a check letter", "br-cpf": "two check digits", "br-cnpj": "two check digits", "btc-address": "a checksum", "eth-address": "a checksum" };

/** `a check digit`, `two check digits`: what a piece of this kind is checked by. */
export const checkOf = (kind: string): string => CHECKS[kind] ?? "a check digit";

const NUMBERS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
/** A small count in words. */
export const words = (n: number): string => NUMBERS[n] ?? String(n);

/** `a card number`, `two card numbers`. */
export const some = (kind: string, n: number): string => (n === 1 ? `${of(kind)[0]} ${of(kind)[1]}` : `${words(n)} ${of(kind)[2]}`);
