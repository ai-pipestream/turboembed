# Mixed PII evaluation set (partial work for #968)

Ten documents (`49,093` UTF-8 bytes) and their span-level annotations
(`labels.tsv`, `147` gold mentions across 30 built-in `PiiKind`
variants), scored by `precision_and_recall_on_human_written_text` in
`analysis/pii/tests/precision_recall.rs` (`docs/pii.md`,
`docs/licences.md`).

The evaluation set is a mixed corpus:
- Five third-party MASC 3.0.0 documents (`34,969` bytes, `21` gold spans,
  `12` `phone`, `7` `us-zip` and `2` `street-address`, across `masc-att2`, `masc-hsus4`, `masc-united1`, and
  `masc-nyt6`, plus `masc-lsc-access` with `0` gold spans as a statutory
  and CFR citation false-positive stress document).
- Two project-adapted specification summaries (`4,360` bytes, `18` gold
  spans: `10` `eth-address` in `eip-55.txt` and `8` `btc-address` in
  `bip-173-350.txt`) embedding the canonical test vectors from ERC-55
  (CC0-1.0) and BIP-173 / BIP-350 (BSD-2-Clause).
- One project-authored US identifier memo file (`us-identifiers-memos.txt`,
  `2,635` bytes, `31` gold spans, #1878) and one project-authored operational memo collection (`operational-memos.txt`,
  `6,072` bytes, `57` gold spans: `3` `phone` spans and every gold
  mention of 17 other built-in kinds).
- One project-authored clinic intake memo file (`intake-memos.txt`,
  `1,057` bytes, `14` gold spans: `7` `age` and `7` `street-address`,
  #1886).
- Six `url` gold spans in the MASC, specification and operational memo
  documents, beside the counts above.

On its own, this mixed corpus does not complete #968's requirement
for licensed human-written text with labelled spans per kind; the
external partition below does. Within the mixed set only `phone`,
`us-zip` and `street-address` have unedited third-party prose coverage; the separate external partition below
adds unedited third-party coverage for every built-in kind:
`aba-routing`, `aws-access-key`, `btc-address`, `ca-sin`, `card`,
`de-steuer-id`, `email`, `eth-address`, `github-token`, `iban`,
`imei`, `ipv4`, `ipv6`, `jwt`, `mac`, `uk-nhs`, `url-credential`,
`us-itin`, `us-ssn` and further `phone`. The ITIN and Steuer-ID
Wikipedia articles remain zero-gold precision documents; the positive
external specimens for those kinds are in the validator READMEs below.
The adapted
crypto summaries and authored memos remain useful, separately
labelled test partitions; the adapted summaries no longer carry
the crypto kinds on their own now that the whole BIP-173, BIP-350
and ERC-55 texts are in the external partition. The test
function's historical name does not change that scope.

Any future external source must preserve the policy for safe specimen
values, record provenance and redistribution terms, and pin the actual source
text and gold byte offsets.

## Documents and provenance

| ID | File | Bytes | UTF-8 SHA-256 | Source and licence |
|---|---|---:|---|---|
| `masc-att2` | `masc-att2.escaped` | 2,980 | `f8f2cfd3ca288dcb9728092365b5c6d315de7b8b399f9f34bfc1da15302750ee` | [MASC 3.0.0](https://anc.org/data/masc/) `data/written/letters/solicitation-brochures/att2.txt` (AT&T solicitation letter, CC BY 3.0 US). |
| `masc-hsus4` | `masc-hsus4.escaped` | 6,933 | `88f06a9dc3c1338f01959b2599c0a3b6b10058c77a1c5e5811c5ff9f0aa0d700` | [MASC 3.0.0](https://anc.org/data/masc/) `data/written/letters/solicitation-brochures/hsus4.txt` (Humane Society solicitation letter and state charity-registration notices, CC BY 3.0 US). |
| `masc-united1` | `masc-united1.escaped` | 2,279 | `f9f0a966371aadd4ea29166109700d0ff77cc9e6d2899da90b204d945756ffaf` | [MASC 3.0.0](https://anc.org/data/masc/) `data/written/letters/solicitation-brochures/united1.txt` (United Airlines Mileage Plus letter, CC BY 3.0 US). |
| `masc-nyt6` | `masc-nyt6.escaped` | 9,095 | `d380182bfb346fb3e73bcf2189964dbab1adf1b269abe5b4c77ff0befba3bb2f` | [MASC 3.0.0](https://anc.org/data/masc/) `data/written/newspaper/nyt/NYTnewswire6.txt` (New York Times News Service travel dispatch, CC BY 3.0 US). |
| `masc-lsc-access` | `masc-lsc-access.escaped` | 13,682 | `ec16a1e1e8d0deca3db0d6e25800e815e518441c29b7187b4bed6fd2773275f3` | [MASC 3.0.0](https://anc.org/data/masc/) `data/written/govt-docs/LSC-Protocol_Regarding_Access.txt` (Legal Services Corporation protocol with CFR and statutory citations, CC BY 3.0 US). |
| `eip-55` | `eip-55.txt` | 2,164 | `5359191d91cf2c6e707bc4a790ef90155da0499e788b386805ba10022ef6b848` | Project-adapted summary (Apache-2.0) embedding the canonical test vectors from [ERC-55](https://eips.ethereum.org/EIPS/eip-55) by Vitalik Buterin and Alex Van de Sande (2016-01-14, CC0-1.0), plus invalid mixed-case checksum near misses and the detector's all-zero burn-address exclusion. |
| `bip-173-350` | `bip-173-350.txt` | 2,196 | `a8d1e9b7621ff57df9a51e67fe636cd08cd7bd14ed1ef7014473a0402a9d14ae` | Project-adapted summary (Apache-2.0) embedding the canonical test vectors from [BIP-173](https://github.com/bitcoin/bips/blob/master/bip-0173.mediawiki) and [BIP-350](https://github.com/bitcoin/bips/blob/master/bip-0350.mediawiki) by Pieter Wuille and Greg Maxwell (BSD-2-Clause), plus synthetic Base58Check vectors and invalid Bech32/Bech32m near misses. |
| `operational-memos` | `operational-memos.txt` | 6,072 | `260fc461b579030279741b25a1b1c7f03c4fa5c3929fb5585bf12ee38dc3fe9c` | Project-authored incident, treasury, network, tax/payroll, clinical and mobile fleet memos (Apache-2.0) using documentation, test, and synthetic checksum-valid specimen identifiers (RFC 2606, RFC 5737, RFC 3849, RFC 7042, RFC 7519, AWS documentation example keys, ISO 13616 / Bundesbank specimen IBANs, Federal Reserve routing numbers, NHS test numbers, ISO 7064 test Steuer-IDs, SIN `046 454 286`, and Luhn-valid test IMEIs). |
| `us-identifiers-memos` | `us-identifiers-memos.txt` | 2,635 | `248776341fb8d0d4759f319e758a5c42453ee9c80da5ac3d0628286301c02232` | Project-authored fleet, shipping, vendor and web-portal memos (Apache-2.0, #1878) with synthetic VINs and tracking numbers carrying valid check digits, the UPS sample number `1Z999AA10123456784`, made up EINs with assigned prefixes and RFC 2606 domains, plus marked near misses. Gold: `4` `vin`, `9` `tracking-number`, `3` `us-ein`, `4` `url`, `2` `passport-number` (the memo names no country; labelled `us-passport` before that kind existed), `2` `us-drivers-licence`, `3` `us-zip`, `2` `phone`, `2` `phone-extension`. |
| `intake-memos` | `intake-memos.txt` | 1,057 | `5fdc30947b05300e1d392a941232cfb2718f72e318f2c92481111000646297c0` | Project-authored clinic intake memos (Apache-2.0, #1886) with made up ages, street addresses and post office boxes, plus marked near misses. Gold: `7` `age`, `7` `street-address`. |
| `places-memos` | `places-memos.txt` | 742 | `5b6d7e9f28069ea39d9fd63fe1f8dcb27e2d7d873fe755211a456a7cd823fb8b` | Project-authored intake memos (Apache-2.0, #1886) naming real US states and counties in made up sentences, plus marked near misses. Scored only for the Places pack (`places_eval.rs`), gold in `labels-places.tsv`: `9` `county`, `7` `state`, `3` `city`. |
| `places-person-names` | `places-person-names.txt` | 1273 | `1bb27bed8ad4f40e981f2273f13f9d41136c6dec5bc021d48421125b605f983d` | Project-authored staff notes (Apache-2.0, #2295) with made up people who share a city's name (`we met Madison`, `Salem, who`, `Paris's mother`) and city uses of the same names; #2312 added names standing alone (`Paris won the race`, `we saw Madison`) and cities beside them. Scored only for the Places pack (`places_eval.rs`, with and without person spans of the PII head), gold in `labels-places-person.tsv`: `13` `city`, every person use unlabelled. |
| `places-person-names-2` | `places-person-names-2.txt` | 928 | `89695bbd13868aaea4170178cb94dc73f38a4dd530ef1d4d2f9ccb4e7c4eec68` | Project-authored roster notes (Apache-2.0, #2398), a held-out second memo with other names (`Adelaide`, `Raleigh`, `Verona`, `Kingston`, `Milan`), written before the PII head was run on it: person uses the rules see, city uses after a place word, names standing alone, and cities with no place word before them. Scored only for the Places pack (`places_eval.rs`) and by the gated head test, gold in `labels-places-person-2.tsv`: `8` `city`, every person use unlabelled. |
| `places-person-names-3` | `places-person-names-3.txt` | 647 | `7694b99c36e3f1648197f71654ef431213c03c71f01857e5cf9f7730a3a48662` | Project-authored field trip notes (Apache-2.0, #2398), a third memo with other names again (`Vienna`, `Kobe`, `Denton`, `Windsor`, `Irvine`), written before the refitted PII head was run on it: people as subjects at a sentence's start and inside it, city uses after a place word and after a verb, and one name in both roles in one sentence (`Irvine says Irvine is prettier`). Scored only for the Places pack (`places_eval.rs`) and by the gated head test, gold in `labels-places-person-3.tsv`: `8` `city`, every person use unlabelled. |
| `shared-names-holdout` | `shared-names-holdout.txt` | 51,553 | `eb7e18f29c3c3868e6e6d65cb2056fb4577cdcf866a7da67f130605d7c99e069` | Generated documents (Apache-2.0, #2596), one a line, `300` in all, from the frozen holdout of `trainer/recipes/src/nemotron_pii/shared_names.rs`: pinned lists (`HOLDOUT_*`) of `15` names a person and a city share, `4` given names, `4` cities and `14` name templates. From version 3 of the refit on, no training or development document has one of those names or templates; the plain sentences and joining words, which carry no name, are common to all parts. It cannot judge version 2 (`turbo-en-nemotron-pii-modernbert-base-2`), whose training documents came from the lists before the split and hold `5` of these shared names, all `8` given names and cities and all `14` templates. The `23` names also occur in `Nemotron-PII` training as ordinary gold spans, so the holdout measures new sentences on these names, not unseen names. Gold in `labels-shared-names-holdout.tsv`: `734` `city`, `802` `first-name`, on `391` different name-bearing sentences; a score here describes those `23` names and `14` templates, not `1,536` independent cases. `the_checked_in_holdout_is_the_generated_one` and `the_frozen_holdout_keeps_its_lists` fail on any change; a new holdout gets a new file name and row here. |

The five MASC documents are stored in `turbo_goldens::escape` encoding
(`.escaped`, identical to their files in `analysis/goldens/data/inputs/masc/`)
because the original MASC files use CRLF line endings; `precision_recall.rs`
unescapes them before hashing and scoring so byte offsets match the exact
MASC 3.0.0 bytes.

The `city` rows of `labels-places.tsv` mark every reference to a city in
the documents the Places pack is scored on, whatever stands around it
(`in Rouen`, `the Boston area`, `San Francisco chefs`, a dateline). They
leave out a city inside an organisation's name (`The San Francisco
Chronicle`, `Legal Services of New York City`) and the District, which the
`state` rows already mark (`Washington, D.C.`). So `city` recall counts the
bare names the scanner does not read as misses.

## Annotation format

`labels.tsv` has five tab-separated columns:

```text
doc_id	start_byte	end_byte	kind	covered_text
```

Offsets are UTF-8 byte indices into the unescaped document text. Each gold
mention represents an actual occurrence of that `PiiKind` in the prose
(including formatting variants that the current scanners do not yet match,
such as dot-separated US telephone numbers `973.504.6215` and parenthesised
qualifier labels `SIN (ON) 046 454 286`), while secondary overlapping kinds
produced only as side effects of another kind (such as an `email` span inside
`https://user:pass@host/path`, a `card` match on a 15-digit IMEI, or a `phone`
match on a German Steuer-ID) are not in `labels.tsv` and are counted as false
positives.

## External prose partition (#968)

Twenty-three further whole third-party documents (`496,469` UTF-8 bytes, `491` gold
mentions in `labels-external.tsv`, same five columns except that newlines
inside covered text are escaped as `\n`), scored separately by
`precision_and_recall_on_external_prose` (`analysis/pii/tests/external_prose.rs`)
so this partition never pools with the mixed set above. The documents are
committed byte for byte as retrieved (no escaping, no edits); the SHA-256
of each file is pinned in the test.

| ID | File | Bytes | UTF-8 SHA-256 | Source and licence |
|---|---|---:|---|---|
| `rfc7519` | `rfc7519.txt` | 63,039 | `fecd930e9ccf2276b95c0017c6c4ff5d09352e4bc3c7629946447894e0f97248` | [RFC 7519](https://www.rfc-editor.org/rfc/rfc7519.txt), JSON Web Token (JWT), IETF Trust, May 2015 (BCP 78; RFC text may be copied and furnished). Gold: `7` `email`, `2` `jwt` (the signed and unsecured examples in sections 3.1 and 6.1, line-wrapped for display and labelled over their whole wrapped spans). Encoded JOSE header and payload parts printed on their own are not JWTs and are not labelled; the Appendix A encrypted and nested examples are JWE compact serializations and are not labelled `jwt`. |
| `rfc5737` | `rfc5737.txt` | 7,036 | `9d16217614a74a9b064eff900e5cd07a525793cf8227dca1267100e880f0c410` | [RFC 5737](https://www.rfc-editor.org/rfc/rfc5737.txt), IPv4 Address Blocks Reserved for Documentation, IETF Trust, January 2010. Gold: `8` `ipv4` (the address part of each documentation prefix; the `/24` or `/16` length suffix is outside the span), `3` `email`, `2` `phone` (authors' address blocks). |
| `rfc3849` | `rfc3849.txt` | 7,872 | `b0741fc609be565b356c62d2f9b9ef30469f3fe7bde386c2690e173751bb1941` | [RFC 3849](https://www.rfc-editor.org/rfc/rfc3849.txt), IPv6 Address Prefix Reserved for Documentation, The Internet Society (2004), BCP 78 / RFC 3667; original copyright and rights notice retained. Gold: `3` `ipv6` (each `2001:DB8::` address part of the documentation prefix), `4` `email`, including the full display-wrapped `ietf-\n   ipr@ietf.org` at bytes 7658..7679; the suffix is not a separate address. |
| `rfc7042` | `rfc7042.txt` | 53,488 | `8ad7b042253d1204cef2a5eddd6682072a5d4f9edc3b749df15df7bccdeca1df` | [RFC 7042](https://www.rfc-editor.org/rfc/rfc7042.txt), IANA Considerations and IETF Protocol and Documentation Usage for IEEE 802 Parameters, IETF Trust, October 2013. Gold: `29` `mac` (whole EUI-48 dash forms only, including range endpoints; OUIs, EUI-64 identifiers, and wildcard patterns such as `02-00-5E-FE-xx-xx-xx-xx` are not 48-bit MAC occurrences and are not labelled), `4` `email`, `3` `phone` (authors' addresses and the example application's telephone field). |
| `wikipedia-iban` | `wikipedia-iban.wikitext` | 81,871 | `bdb116257bb8d25897a11b61de009167c673856ce0458183d83d336d73d8e7b1` | Wikipedia article "International Bank Account Number", wikitext at revision `1376647818` (2026-09-25), CC BY-SA 4.0, retrieved through the MediaWiki action API with the revision pinned. Gold: `4` `iban` (the complete Irish and Burundi specimen IBANs in human-readable and machine-readable form). The worked British example is split across colour templates in the wikitext and is not one contiguous occurrence; format patterns in the country table are not IBAN occurrences. |

| `wikipedia-social-security-number` | `wikipedia-social-security-number.wikitext` | 41,705 | `91728bbdc40693f8f721bf57e1d128d72812a30c18a48b887e2a515c33687de5` | Wikipedia article "Social Security number", wikitext at revision `1379210528` (2026-10-08), CC BY-SA 4.0. Gold: `3` `us-ssn` (the first issued SSN `001-01-0001` in the history prose and the Woolworth specimen `078-05-1120` twice). |
| `wikipedia-social-insurance-number` | `wikipedia-social-insurance-number.wikitext` | 8,663 | `fe5d23a52f0a7c7b73dc2bbe6a10aceaf7498cef6d9d42574127ce8cfecc6988` | Wikipedia article "Social insurance number", wikitext at revision `1370583551` (2026-08-21), CC BY-SA 4.0. Gold: `2` `ca-sin` (the format example `123-456-789` and the fictitious but valid specimen `046 454 286` of the checksum walkthrough; the multiplier row `121 212 121` in that walkthrough is not a SIN and is not labelled). |
| `wikipedia-nhs-number` | `wikipedia-nhs-number.wikitext` | 7,862 | `0112ee5ee1c94040591ececad7135a4028f5ee3a6ec1b0d4fe9699a42f42cad5` | Wikipedia article "NHS number", wikitext at revision `1331543281` (2026-01-06), CC BY-SA 4.0. Gold: `4` `uk-nhs` (the given example `987 654 4321`, the checksum walkthrough number `943 476 5919`, and the reserved test-range endpoints `999 000 0000` and `999 999 9999`). Nine-digit issued-range bounds are not complete NHS numbers; the Scottish CHI range endpoints are a different identifier; neither is labelled. |
| `wikipedia-imei` | `wikipedia-imei.wikitext` | 30,537 | `bb82b401cc09ee2fca976b0f49dafa1aaea2080f769f524f9c9eb12d9d9aceb7` | Wikipedia article "International Mobile Equipment Identity", wikitext at revision `1378684149` (2026-10-05), CC BY-SA 4.0. Gold: `2` `imei` (the old-style example `35-209900-176148-1` and the new-style example `49-015420-323751-8`). The 16-digit IMEISV example and the 14-digit check-digit walkthrough prefixes are not complete IMEIs and are not labelled. |

| `wikipedia-routing-transit-number` | `wikipedia-routing-transit-number.wikitext` | 22,864 | `75e90f864f2d7896f6ac5ab10a77d6f9392de4e78266d7fc26d2bf6ae41b67af` | Wikipedia article "Routing transit number", wikitext at revision `1376931544` (2026-09-27), CC BY-SA 4.0. Gold: `8` `aba-routing` (the check-image MICR example `129131673` twice, `021200025` three times, `111000025`, and the dashed forms `0260-0959-3` and `2260-7352-3`). The eight-digit shorthand `0212-0002` without its check digit is not a complete routing number and is not labelled. |

| `bip-0173` | `bip-0173.mediawiki` | 20,803 | `b19eab06b264bbd15ad7f7d640fa34de8f4a8809fba8a6ecc3e165545b27a543` | [BIP-173](https://github.com/bitcoin/bips/blob/master/bip-0173.mediawiki), Base32 address format for native v0-16 witness outputs, by Pieter Wuille and Greg Maxwell, at bitcoin/bips commit `24e96e870fffaa257b465ce1f0370c14aac588e8` (BSD-2-Clause, stated in the document header). Gold: `6` `btc-address` (the mainnet P2WPKH and P2WSH examples, the uppercase valid-list address, and the version 1, 2 and 16 addresses of the document's own valid list, which encode with the original bech32 checksum that BIP-350 later replaced for version 1 and up), `2` `email` (the authors' header addresses). Testnet (`tb1`) addresses are not mainnet occurrences and are not labelled; neither is any entry of the document's invalid list. |
| `bip-0350` | `bip-0350.mediawiki` | 26,836 | `63634b06aa8bae88b31929674736e74964c4598684269ac2b0b140c43a7a0dec` | [BIP-350](https://github.com/bitcoin/bips/blob/master/bip-0350.mediawiki), Bech32m format for v1+ witness addresses, by Pieter Wuille, at bitcoin/bips commit `24e96e870fffaa257b465ce1f0370c14aac588e8` (BSD-2-Clause, stated in the document header). Gold: `5` `btc-address` (the mainnet entries of the valid list: version 0 uppercase, version 1 and 2 and 16 bech32m, and the version 1 taproot example), `1` `email` (the author's header address). Testnet addresses and the invalid list (including checksum-valid strings with invalid program lengths or padding) are not labelled. |
| `erc-55` | `erc-55.md` | 3,674 | `54a9b25ffcd12966c60d6abd6584734d2793734f266fbe41118e6ee52b05dc9e` | [ERC-55](https://eips.ethereum.org/EIPS/eip-55), Mixed-case checksum address encoding, by Vitalik Buterin and Alex Van de Sande (2016-01-14), at ethereum/EIPs commit `8dd085d159cb123f545c272c0d871a5339550e79` (CC0-1.0). Gold: `14` `eth-address` (every `0x` address occurrence: the four checksummed specification vectors, the worked lower-case to checksummed example pair, and the all-caps, all-lower and normal test-case lists), `2` `email` (the authors' header addresses). |

| `everything-curl-urls-auth` | `everything-curl-urls-auth.md` | 763 | `a41c44bf531e319c86a35370c28b2628d6dba9179b37c7ee7f265907ea84d373` | [Everything curl](https://everything.curl.dev/), the URL authentication chapter (the cmdline/urls/auth.md file) by Daniel Stenberg and contributors, at bagder/everything-curl commit `d857700386035dffc3d5a4259e310512b2cb0454` (CC BY 4.0). Gold: `1` `url-credential` (the userinfo `user:password` of the `ftp://user:password@example.com/` example at bytes 337..350). The `-u user:password` command-line forms elsewhere in the book are not credentials in a URL and are not in this chapter. |
| `wikipedia-individual-taxpayer-identification-number` | `wikipedia-individual-taxpayer-identification-number.wikitext` | 8,308 | `da242546a591c44a593770fae0b710afc8fee59ffc5e36df90af170bc39a199e` | Wikipedia article "Individual Taxpayer Identification Number", wikitext at revision `1356638247` (2026-05-28), CC BY-SA 4.0. Gold: none. The article prints only format patterns (`9XX-XX-XXXX`, `9XX-78-XXXX`) and no complete ITIN, so it measures `us-itin` precision and negative behaviour only; neither does IRS Publication 1915 print a specimen. |
| `wikipedia-steuerliche-identifikationsnummer` | `wikipedia-steuerliche-identifikationsnummer.wikitext` | 35,818 | `0a56d623f8bf1c840c5b36388db2e5db19c476eafa948e54e279126318849c85` | German Wikipedia article "Steuerliche Identifikationsnummer", wikitext at revision `270826794` (2026-09-27), CC BY-SA 4.0. Gold: none. The article gives the ISO 7064 MOD 11,10 check algorithm in prose and pseudocode without a complete 11-digit specimen, so it measures `de-steuer-id` precision and negative behaviour only. |
| `wikipedia-payment-card-number` | `wikipedia-payment-card-number.wikitext` | 21,676 | `5e4014b449a3df6330c6d4e73d9502a7d6f299a707da11077ade9adba427b43a` | Wikipedia article "Payment card number", wikitext at revision `1380242769` (2026-10-14), CC BY-SA 4.0. Gold: none. The article prints issuer identification ranges and length rules but no complete card number, so it measures `card` precision and negative behaviour only; its 14-digit archive timestamps include Luhn-valid strings, the same false-positive class as in the IMEI article. |

| `awsdocs-eks-install-awscli` | `awsdocs-eks-install-awscli.adoc` | 4,258 | `1c537abb5ca8d1d14936c74526c6b34c0250b8bbe7e1d24edf280cdea1d9ab72` | [Amazon EKS User Guide](https://docs.aws.amazon.com/eks/latest/userguide/), the install-AWS-CLI chapter (the latest/ug/getting-started/install-awscli.adoc file) at awsdocs/amazon-eks-user-guide commit `4553d6483b1e7fc781b633106bcf80f1a4782ce5` (CC BY-SA 4.0). Gold: `2` `aws-access-key` (the canonical AWS documentation example key, in the `aws configure` prompt answer and again as the `UserId` of the example `sts get-caller-identity` output, where the guide reuses the same published example string). The example secret access key beside it is not an access key ID and is not labelled. |
| `awsdocs-rekognition-cloudtrail` | `awsdocs-rekognition-cloudtrail.md` | 8,402 | `355de027b081c4b29765be8d71c74d5374861f1de771c11d1a94824c5cffa690` | [Amazon Rekognition Developer Guide](https://docs.aws.amazon.com/rekognition/latest/dg/), the CloudTrail logging chapter (the doc_source/logging-using-cloudtrail.md file) at awsdocs/amazon-rekognition-developer-guide commit `8ca760f370aebf48c0f852617188c6181fb7c556` (CC BY-SA 4.0). Gold: `2` `aws-access-key` (the `accessKeyId` of the two example log records, the canonical AWS example key), `2` `ipv4` (the records' `sourceIPAddress` documentation address `192.0.2.0`). The example account ID `111122223333` is not an occurrence of any built-in kind. |

| `github-docs-credentials` | `github-docs-credentials.json` | 3,852 | `6264abec023c7028ad236ff545a802aeea01653e83cfcc3990fc480ab6797102` | [GitHub Docs](https://docs.github.com/) REST API data for the credentials-revoke endpoint (the src/rest/data/fpt-2022-11-28/credentials.json file) at github/docs commit `e6d6a89c2a7f36382ac7a99d6b3f5e44fd312781` (CC BY 4.0). Gold: `5` `github-token` (the example credentials of the revoke request body: one classic personal access token, one fine-grained token, and one token each for the OAuth, user-to-server and refresh prefixes). They are documentation example values published for revocation examples, not live credentials. |

| `test-payment-cards` | `test-payment-cards.md` | 33,961 | `abaec7984e9e161615ff93bf3db98e826cab1f281f0c239b333a2d7b2b12825f` | [Test Payment Cards](https://github.com/drmonkeyninja/test-payment-cards), the gateway test-card list (the readme.md file) at commit `323dc3096578ea156cd872641e7aea98f5ec65ca` (CC BY-SA 4.0, stated at the end of the document). Gold: `355` `card` (every 13-to-19-digit number the tables publish as a test card number, contiguous, space-grouped or hyphen-grouped as printed; five of them fail Luhn and 36 begin with a digit outside the scanner's 2-to-6 or 81 rule (34 Pay360 test-range numbers in 9905/9900 and two 1-series UATP numbers), and those 41 are the measured misses). Expiry dates and card codes in the same tables are too short to be card occurrences and are not labelled. |

| `uphold-itin-validator` | `uphold-itin-validator.md` | 1,872 | `7a242147969ec14571e3441eae125170a117c5785d2a2857e1360781fa7b0df8` | [Uphold itin-validator](https://github.com/uphold/itin-validator) README at commit `43b8dd9bce125adb64f5acc85a2ae255c0b1da7c` (MIT; notice retained as `LICENSE.uphold-itin-validator`). Gold: `4` `us-itin` (the valid example `900-70-0000` twice and its compact form `900700000` twice). The malformed `9-0-0700000` examples and masked outputs are not ITIN occurrences and are not labelled. |
| `kontist-validate-steuerid` | `kontist-validate-steuerid.md` | 1,309 | `61c8f50c947ceda570bb9e8d905a786aad1036e9691b90c2cb9cff43e1a38105` | [Kontist validate-steuerid](https://github.com/kontist/validate-steuerid) README at commit `b22c90029c9c63229de714b7da3eececfd6dc13f` (MIT; notice retained as `LICENSE.kontist-validate-steuerid`). Gold: `2` `de-steuer-id` (the valid examples `65929970489` and `26954371827`). The checksum-invalid `65299970480` example is not a Steuer-ID occurrence and is not labelled. |

Annotation method: every occurrence of every built-in kind in these
twenty-three documents was enumerated by independent shape searches over the pinned text
and read in context before labelling; spans the search shapes could not
produce (the display-wrapped JWTs, address parts of CIDR prefixes) were
located from the documents' own example sections. Values are as their
sources publish them: documentation address blocks, specimen IBANs, the
RFC example JWT, and the RFC authors' public contact addresses. Nothing was
rewritten, so no replacement transformation needs recording. Detector output
played no part in choosing gold spans.

## `url` gold (#1878)

The `url` kind came after these annotations. Every web address with a
scheme or a `www.` host in the mixed set is `url` gold (six in the
existing documents: `www.universalcard.com` in `masc-att2`,
`www.copia.org` in `masc-nyt6`, the source links of `eip-55` and
`bip-173-350`, and `https://example.com:8443/health` in
`operational-memos`), each checked by hand. Bare domains such as
`creativecommons.org/publicdomain/zero/1.0` are not URLs by the scanner's
rule and carry no gold. `labels-external.tsv` has no `url` gold, so the
external partition counts its `url` mentions without scoring them.

## `us-zip` gold (#1878)

Every five-digit run in the MASC letters is a ZIP code after a state code
(`NY 10009` in `masc-united1`; `DC 20037`, `MD 21401`, `NY 10271`,
`VA 23209`, `WA 98504-0422` and `WV 25305` in `masc-hsus4`). These seven
are `us-zip` gold, each checked by hand.
